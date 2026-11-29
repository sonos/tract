//! Layout planner: decides per region whether convolutions and the ops around them run NCHW or NHWC (channel-first or
//! channel-last, with or without the batch axis).
//!
//! Declutter leaves convolutions in the layout the model declares. [`TypedModel::optimize`] first calls [`plan`] on the
//! decluttered model with [`CnnLayout::Mincut`] when the CPU has an NHWC depthwise kernel, [`CnnLayout::Keep`] otherwise;
//! before lowering, the CUDA transform calls it with [`CnnLayout::Mincut`], the Metal transform with
//! [`CnnLayout::Nhwc`] and the wgpu transform with [`CnnLayout::Nchw`]. The layouts themselves do not depend on the host.
//! [`TRACT_CNN_LAYOUT`] overrides the layout every caller asks for.
//!
//! A seed is a convolution the requested layout may move: for [`CnnLayout::Rule`] and [`CnnLayout::Nhwc`] an NCHW
//! depthwise convolution, for [`CnnLayout::Nchw`] an NHWC convolution. Its region is
//! the move propagated by `change_axes` with the model interfaces locked, so the seeds of one block share a region and
//! a region reaching an input or output stays as it is. Under the rule, a region is flipped when most of its depthwise
//! work, weighted by multiply-adds, is in convolutions that [`prefer_nhwc`].

use std::collections::HashSet;

use crate::internal::*;
use crate::ops::change_axes::AxisChange;
use crate::ops::cnn::Conv;
use crate::ops::nn::DataFormat;
use crate::optim::change_axes::change_axes;
use tract_data::knobs::KnobValue;

pub mod mincut;

crate::declare_knob!(
    scopable TRACT_CNN_LAYOUT,
    Option<CnnLayout>,
    None,
    "CNN layout the layout planner applies on every backend, overriding the one it is asked for: keep, rule, nhwc, \
     nchw or mincut. Unset, the CPU uses mincut (keep without an NHWC depthwise kernel), CUDA rule, Metal nhwc, wgpu nchw. keep and \
     nchw also keep Metal and CUDA dense convolutions NCHW. Read when the model is optimized or lowered to a GPU."
);

/// Which regions [`plan`] flips, and which way. Named in [`TRACT_CNN_LAYOUT`] by the lowercase variant name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CnnLayout {
    /// No region: every convolution keeps its layout.
    #[default]
    Keep,
    /// NHWC, the regions whose depthwise convolutions [`prefer_nhwc`].
    Rule,
    /// NHWC, every region.
    Nhwc,
    /// NCHW, every region, for backends whose convolution kernels are NCHW.
    Nchw,
    /// The labelling of [`mincut`]: each tensor kept or flipped to minimise op and transpose costs.
    Mincut,
}

impl CnnLayout {
    const NAMES: [(&'static str, CnnLayout); 5] = [
        ("keep", CnnLayout::Keep),
        ("rule", CnnLayout::Rule),
        ("nhwc", CnnLayout::Nhwc),
        ("nchw", CnnLayout::Nchw),
        ("mincut", CnnLayout::Mincut),
    ];

    /// The axis move at the input of `conv` that starts a region moving to this layout.
    fn request(self, model: &TypedModel, conv: &TypedNode) -> TractResult<Option<(InOut, AxisOp)>> {
        let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
        match self {
            CnnLayout::Keep | CnnLayout::Mincut => return Ok(None),
            CnnLayout::Rule | CnnLayout::Nhwc => return Ok(op.channel_last_request()),
            CnnLayout::Nchw => (),
        }
        let format = op.pool_spec.data_format;
        if !format.c_is_last() {
            return Ok(None);
        }
        let rank = model.outlet_fact(conv.inputs[0])?.rank();
        Ok(Some((InOut::In(0), AxisOp::Move(rank - 1, format.has_n() as usize))))
    }

    /// Whether `conv` is in this layout.
    fn reached(self, model: &TypedModel, conv: &str) -> bool {
        let channel_last = model
            .node_by_name(conv)
            .ok()
            .and_then(|n| n.op_as::<Conv>())
            .is_some_and(|c| c.pool_spec.data_format.c_is_last());
        channel_last != (self == CnnLayout::Nchw)
    }
}

impl KnobValue for CnnLayout {
    const TYPE_NAME: &'static str = "keep|rule|nhwc|nchw|mincut";
    fn parse_knob(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        Self::NAMES.iter().find(|(name, _)| *name == s).map(|(_, p)| *p)
    }
    fn render_knob(&self) -> String {
        Self::NAMES.iter().find(|(_, p)| p == self).unwrap().0.to_string()
    }
}

/// Fewest channels for a depthwise convolution to prefer NHWC.
pub const MIN_NHWC_CHANNELS: usize = 64;

/// Whether a depthwise convolution with `channels` channels and output rows `width` long prefers NHWC, and its
/// multiply-adds. NHWC vectorizes and threads along the channels and NCHW along the rows, so it prefers the layout whose
/// innermost axis is longer, with at least [`MIN_NHWC_CHANNELS`] channels to fill vector lanes and cores. A strided
/// convolution always prefers NHWC: NCHW reads its rows with a stride, NHWC still reads contiguous channels.
pub fn prefer_nhwc(model: &TypedModel, conv: &TypedNode) -> TractResult<Option<(bool, usize)>> {
    let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
    let input =
        op.pool_spec.data_format.shape(model.outlet_fact(conv.inputs[0])?.shape.to_tvec())?;
    let output = op.pool_spec.data_format.shape(conv.outputs[0].fact.shape.to_tvec())?;
    let (Ok(channels), Some(Ok(width)), Ok(points)) = (
        input.c().to_usize(),
        output.hw_dims().last().map(|w| w.to_usize()),
        output.hw_dims().iter().product::<TDim>().to_usize(),
    ) else {
        return Ok(None);
    };
    let taps: usize = op.pool_spec.kernel_shape.iter().product();
    let strided = op.pool_spec.strides().iter().any(|s| *s > 1);
    let channel_last = strided || channels >= MIN_NHWC_CHANNELS.max(width);
    Ok(Some((channel_last, channels * points * taps)))
}

const WRAP_IN: &str = "cnn_layout_in";
const WRAP_OUT: &str = "cnn_layout_out";

/// The data format of `format` in the layout `layout` moves regions to, batch axis kept.
fn target_format(layout: CnnLayout, format: DataFormat) -> DataFormat {
    match (layout == CnnLayout::Nchw, format) {
        (false, DataFormat::NCHW) => DataFormat::NHWC,
        (false, DataFormat::CHW) => DataFormat::HWC,
        (true, DataFormat::NHWC) => DataFormat::NCHW,
        (true, DataFormat::HWC) => DataFormat::CHW,
        (_, format) => format,
    }
}

/// The move taking the input of convolution `conv` to the format `layout` moves regions to, `None` if it is in it.
fn move_to_target(
    model: &TypedModel,
    conv: &TypedNode,
    layout: CnnLayout,
) -> TractResult<Option<AxisOp>> {
    let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
    if layout == CnnLayout::Keep || in_target_format(layout, conv) {
        return Ok(None);
    }
    let last = model.outlet_fact(conv.inputs[0])?.rank() - 1;
    let c_first = op.pool_spec.data_format.has_n() as usize;
    Ok(Some(if layout == CnnLayout::Nchw {
        AxisOp::Move(last, c_first)
    } else {
        AxisOp::Move(c_first, last)
    }))
}

/// The patch running convolution `conv` in the layout `layout` moves regions to: its input moved to that layout, the
/// convolution in it, and its output moved back. `None` when `conv` is in that layout already.
fn wrap(model: &TypedModel, conv: &str, layout: CnnLayout) -> TractResult<Option<TypedModelPatch>> {
    let node = model.node_by_name(conv)?;
    let Some(into) = move_to_target(model, node, layout)? else { return Ok(None) };
    let mut wrapped = node.op_as::<Conv>().unwrap().clone();
    wrapped.pool_spec.data_format = target_format(layout, wrapped.pool_spec.data_format);
    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    inputs[0] = patch.wire_node(format!("{conv}.{WRAP_IN}"), into.clone(), &[inputs[0]])?[0];
    let y = patch.wire_node(conv, wrapped, &inputs)?;
    let y = patch.wire_node(format!("{conv}.{WRAP_OUT}"), into.recip(), &y)?;
    patch.shunt_outside(model, node.id.into(), y[0])?;
    Ok(Some(patch))
}

fn in_target_format(layout: CnnLayout, node: &TypedNode) -> bool {
    node.op_as::<Conv>()
        .is_some_and(|c| c.pool_spec.data_format.c_is_last() == (layout != CnnLayout::Nchw))
}

/// The move that takes the input of `conv`, a convolution in the target format of `layout`, from the other format.
fn into_move(model: &TypedModel, conv: &TypedNode) -> TractResult<AxisOp> {
    let format = conv.op_as::<Conv>().unwrap().pool_spec.data_format;
    let last = model.outlet_fact(conv.inputs[0])?.rank() - 1;
    let c_first = format.has_n() as usize;
    Ok(if format.c_is_last() { AxisOp::Move(c_first, last) } else { AxisOp::Move(last, c_first) })
}

/// Cancels the moves around the convolutions in the target format of `layout`, as [`wrap`] or a backend's own rewrite
/// leaves them: each move is propagated out into the graph by `change_axes`, with the model interfaces and those
/// convolutions' own wires locked, so the output move of one convolution cancels the input move of the next. A move that
/// reaches a locked wire or an op that cannot carry it stays where it is. The identity and axis ops the propagation
/// leaves are decluttered locally; the rest of the model is not.
pub fn cancel_wraps(model: &mut TypedModel, layout: CnnLayout) -> TractResult<()> {
    Rewriter::<CnnLayout>::default()
        .with_rule_for("cnn_layout_cancel", cancel_wrap)
        .rewrite(&layout, model)?;
    Rewriter::default()
        .with_rule_for("declutter_identity", declutter_identity)
        .with_rule_for("declutter_axis_op", declutter_axis_op)
        .rewrite(&(), model)
}

fn cancel_wrap(
    layout: &CnnLayout,
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &AxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    let succs = &node.outputs[0].successors;
    let into_conv = succs.len() == 1 && succs[0].slot == 0 && {
        let conv = model.node(succs[0].node);
        in_target_format(*layout, conv) && into_move(model, conv)? == *op
    };
    let producer = model.node(node.inputs[0].node);
    let out_of_conv =
        in_target_format(*layout, producer) && into_move(model, producer)?.recip() == *op;
    let change = if into_conv {
        AxisChange { outlet: node.inputs[0], op: op.clone() }
    } else if out_of_conv {
        AxisChange { outlet: node.id.into(), op: op.recip() }
    } else {
        return Ok(None);
    };
    let mut locked: TVec<OutletId> = model.input_outlets()?.into();
    locked.extend(model.output_outlets()?.iter().copied());
    for conv in model.nodes().iter().filter(|n| in_target_format(*layout, n)) {
        locked.push(conv.inputs[0]);
        locked.push(conv.id.into());
    }
    Ok(change_axes(model, &change, &locked, &[], &mut HashSet::default())?.map(|(patch, _)| patch))
}

pub(super) fn declutter_identity(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &crate::ops::identity::Identity,
) -> TractResult<Option<TypedModelPatch>> {
    op.declutter(model, node)
}

pub(super) fn declutter_axis_op(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &AxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    op.declutter(model, node)
}

/// Moves every convolution of the decluttered `model` that `select` picks to the layout `layout` moves regions to,
/// whatever is left: each is wrapped, and the wraps are cancelled as far as they go, a move that does not cancel staying
/// in place. For backends whose kernels for some convolutions only exist in one layout, as GPU NHWC dense convolutions.
/// Returns the names of the convolutions moved. Nothing moves when [`TRACT_CNN_LAYOUT`] is `keep` or targets the other
/// layout.
pub fn flip_convs(
    model: &mut TypedModel,
    layout: CnnLayout,
    select: impl Fn(&TypedModel, &TypedNode) -> TractResult<bool>,
) -> TractResult<HashSet<String>> {
    if let Some(forced) = TRACT_CNN_LAYOUT.get()
        && (forced == CnnLayout::Keep || (forced == CnnLayout::Nchw) != (layout == CnnLayout::Nchw))
    {
        return Ok(HashSet::default());
    }
    let mut convs = vec![];
    for node in model.nodes() {
        if move_to_target(model, node, layout)?.is_some() && select(model, node)? {
            convs.push(node.name.clone());
        }
    }
    if convs.is_empty() {
        return Ok(HashSet::default());
    }
    for conv in &convs {
        if let Some(patch) = wrap(model, conv, layout)? {
            patch.apply(model)?;
        }
    }
    cancel_wraps(model, layout)?;
    Ok(convs.into_iter().collect())
}

/// Copy of `model` with the seed `conv` wrapped and its two wrap moves cancelled where they can be, and whether one is
/// left. Only those two moves are tried, so the copy is not cleaned up: a cancelled move stays as an identity.
fn trial(model: &TypedModel, conv: &str, layout: CnnLayout) -> TractResult<(TypedModel, bool)> {
    let mut model = model.clone();
    if let Some(patch) = wrap(&model, conv, layout)? {
        patch.apply(&mut model)?;
    }
    for wrap_name in [WRAP_IN, WRAP_OUT] {
        let name = format!("{conv}.{wrap_name}");
        let node = model.node_by_name(&name)?;
        let Some(op) = node.op_as::<AxisOp>() else { continue };
        if let Some(patch) = cancel_wrap(&layout, &model, node, &name, op)? {
            patch.apply(&mut model)?;
        }
    }
    let leftover = [WRAP_IN, WRAP_OUT]
        .iter()
        .any(|w| model.node_by_name(format!("{conv}.{w}")).is_ok_and(|n| n.op_is::<AxisOp>()));
    Ok((model, leftover))
}

/// Copy of `model` with `convs` wrapped and the wraps cancelled, and whether a wrap move of theirs is left.
fn wrapped(
    model: &TypedModel,
    convs: &[String],
    layout: CnnLayout,
) -> TractResult<(TypedModel, bool)> {
    let mut model = model.clone();
    for conv in convs {
        if let Some(patch) = wrap(&model, conv, layout)? {
            patch.apply(&mut model)?;
        }
    }
    cancel_wraps(&mut model, layout)?;
    let leftover = convs.iter().any(|c| {
        [WRAP_IN, WRAP_OUT].iter().any(|w| model.node_by_name(format!("{c}.{w}")).is_ok())
    });
    Ok((model, leftover))
}

/// One region the planner considered: the convolutions it covers and whether it was flipped.
#[derive(Clone, Debug)]
pub struct RegionPlan {
    pub convs: Vec<String>,
    pub flipped: bool,
}

/// Flip the regions of the decluttered `model` that `layout`, or [`TRACT_CNN_LAYOUT`] when set, selects, and return
/// the regions considered.
pub fn plan(model: &mut TypedModel, layout: CnnLayout) -> TractResult<Vec<RegionPlan>> {
    let layout = TRACT_CNN_LAYOUT.get().unwrap_or(layout);
    if layout == CnnLayout::Mincut {
        return mincut::plan(model, &mincut::LayoutCosts::CPU.or_knob()?);
    }
    let mut seeds: Vec<String> = vec![];
    for node in model.nodes() {
        if layout.request(model, node)?.is_some() {
            seeds.push(node.name.clone());
        }
    }
    let mut regions: Vec<RegionPlan> = vec![];
    for seed in &seeds {
        if regions.iter().any(|r| r.convs.contains(seed)) {
            continue;
        }
        let (tried, leftover) = trial(model, seed, layout)?;
        if leftover {
            continue;
        }
        let convs: Vec<String> =
            seeds.iter().filter(|s| layout.reached(&tried, s)).cloned().collect();
        let (mut for_cl, mut total) = (0, 0);
        for conv in &convs {
            if let Some((cl, work)) = prefer_nhwc(model, model.node_by_name(conv)?)? {
                total += work;
                for_cl += cl as usize * work;
            }
        }
        let flipped = layout != CnnLayout::Rule || (total > 0 && 2 * for_cl >= total);
        regions.push(RegionPlan { convs, flipped });
    }
    let flipped: Vec<String> =
        regions.iter().filter(|r| r.flipped).map(|r| r.convs[0].clone()).collect();
    if !flipped.is_empty() {
        *model = wrapped(model, &flipped, layout)?.0;
    }
    for r in &regions {
        info!(
            "Layout region {:?} ({layout:?}): {}",
            r.convs,
            if r.flipped { "flipped" } else { "kept" }
        );
    }
    Ok(regions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::PaddingSpec;
    use crate::ops::cnn::PoolSpec;
    use crate::ops::cnn::conv::KernelFormat;

    fn conv_op(
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        c_in: usize,
        c_out: usize,
        group: usize,
        kernel: usize,
    ) -> OutletId {
        let k: Vec<f32> = (0..c_out * (c_in / group) * kernel * kernel)
            .map(|i| ((i as f32 * 0.091).cos()) * 0.3)
            .collect();
        let salt = name.bytes().map(|b| b as f32).sum::<f32>() * 0.001;
        let b: Vec<f32> = (0..c_out).map(|i| (i as f32 * 0.05) - 0.1 + salt).collect();
        let k = model
            .add_const(
                format!("{name}.k"),
                Tensor::from_shape(&[c_out, c_in / group, kernel, kernel], &k).unwrap(),
            )
            .unwrap();
        let b = model
            .add_const(format!("{name}.b"), Tensor::from_shape(&[c_out], &b).unwrap())
            .unwrap();
        let pool_spec = PoolSpec {
            data_format: DataFormat::NCHW,
            kernel_shape: tvec!(kernel, kernel),
            padding: PaddingSpec::SameUpper,
            dilations: None,
            strides: None,
            input_channels: c_in,
            output_channels: c_out,
        };
        let conv = Conv { pool_spec, kernel_fmt: KernelFormat::OIHW, group, q_params: None };
        model.wire_node(name, conv, &[input, k, b]).unwrap()[0]
    }

    fn depthwise_in(model: &TypedModel) -> Option<&Conv> {
        model
            .nodes
            .iter()
            .filter_map(|n| n.op_as::<Conv>())
            .find(|c| c.group > 1 && c.group == c.input_channels())
    }

    fn pw_dw_pw(channels: usize, side: usize) -> TypedModel {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, channels, side, side])).unwrap();
        let x = conv_op(&mut model, "pw1", x, channels, channels, 1, 1);
        let x = conv_op(&mut model, "dw", x, channels, channels, channels, 3);
        let x = conv_op(&mut model, "pw2", x, channels, channels, 1, 1);
        model.select_output_outlets(&[x]).unwrap();
        model
    }

    #[test]
    fn depthwise_prefers_channel_last_when_channels_outnumber_row() {
        use crate::optim::cnn_layout::prefer_nhwc;
        for (channels, side, expected) in [(256, 8, true), (32, 8, false), (256, 512, false)] {
            let model = pw_dw_pw(channels, side);
            let dw = model.node_by_name("dw").unwrap();
            assert_eq!(
                prefer_nhwc(&model, dw).unwrap().map(|p| p.0),
                Some(expected),
                "{channels} channels, rows of {side}"
            );
        }
    }

    fn plan_all(model: TypedModel) -> TypedModel {
        let mut model = model.into_decluttered().unwrap();
        crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Nhwc)
            .unwrap();
        model
    }

    #[test]
    fn declutter_leaves_depthwise_channel_first() {
        let model = pw_dw_pw(256, 8).into_decluttered().unwrap();
        assert!(!depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), "{model}");
    }

    #[test]
    fn depthwise_flips_channel_last_in_chain() {
        let model = plan_all(pw_dw_pw(32, 8));
        let dw = depthwise_in(&model).expect("depthwise conv was lowered too early");
        assert!(dw.pool_spec.data_format.c_is_last(), "{model}");
        assert!(
            model.nodes.iter().all(|n| !matches!(n.op_as::<AxisOp>(), Some(AxisOp::Move(..)))),
            "{model}"
        );
    }

    #[test]
    fn depthwise_keeps_its_layout_under_keep() {
        let scope = tract_data::knobs::KnobScope::new([("TRACT_CNN_LAYOUT", "keep")]).unwrap();
        let model = scope.enter(|| plan_all(pw_dw_pw(256, 8)));
        assert!(!depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), "{model}");
    }

    #[test]
    fn flip_convs_moves_selected_convs_unless_forced_to_keep() {
        use crate::optim::cnn_layout::CnnLayout;
        use crate::optim::cnn_layout::flip_convs;
        let dense_pair = || {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([1, 8, 8, 8])).unwrap();
            let x = conv_op(&mut model, "c1", x, 8, 8, 1, 3);
            let x = conv_op(&mut model, "c2", x, 8, 8, 1, 3);
            model.select_output_outlets(&[x]).unwrap();
            model.into_decluttered().unwrap()
        };
        let dense =
            |_: &TypedModel, n: &TypedNode| Ok(n.op_as::<Conv>().is_some_and(|c| c.group == 1));
        let mut model = dense_pair();
        let moved = flip_convs(&mut model, CnnLayout::Nhwc, dense).unwrap();
        assert_eq!(moved.len(), 2, "{moved:?} {model}");
        let scope = tract_data::knobs::KnobScope::new([("TRACT_CNN_LAYOUT", "keep")]).unwrap();
        let mut model = dense_pair();
        let moved = scope.enter(|| flip_convs(&mut model, CnnLayout::Nhwc, dense)).unwrap();
        assert!(moved.is_empty(), "{moved:?}");
    }

    #[test]
    fn cnn_layout_knob_values_are_variant_names() {
        use crate::optim::cnn_layout::CnnLayout;
        use tract_data::knobs::KnobValue;
        for (name, layout) in [
            ("keep", CnnLayout::Keep),
            ("rule", CnnLayout::Rule),
            ("nhwc", CnnLayout::Nhwc),
            ("nchw", CnnLayout::Nchw),
        ] {
            assert_eq!(CnnLayout::parse_knob(name), Some(layout));
            assert_eq!(layout.render_knob(), name);
        }
        assert_eq!(CnnLayout::parse_knob("all"), None);
    }

    #[test]
    fn strided_depthwise_prefers_channel_last() {
        use crate::optim::cnn_layout::prefer_nhwc;
        let mut model = pw_dw_pw(32, 64);
        let dw = model.node_id_by_name("dw").unwrap();
        let conv = model.node_mut(dw).op_as_mut::<Conv>().unwrap();
        conv.pool_spec.strides = Some(tvec!(2, 2));
        model.refresh_output_facts().unwrap();
        let dw = model.node_by_name("dw").unwrap();
        assert_eq!(prefer_nhwc(&model, dw).unwrap().map(|p| p.0), Some(true), "{model}");
    }

    #[test]
    fn mincut_flips_only_depthwise_convs_that_prefer_nhwc() {
        for (channels, flipped) in [(256, true), (32, false)] {
            let mut model = pw_dw_pw(channels, 8).into_decluttered().unwrap();
            crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Mincut)
                .unwrap();
            let dw = depthwise_in(&model).unwrap();
            assert_eq!(
                dw.pool_spec.data_format.c_is_last(),
                flipped,
                "{channels} channels: {model}"
            );
            assert!(
                model.nodes.iter().all(|n| !matches!(n.op_as::<AxisOp>(), Some(AxisOp::Move(..)))),
                "{model}"
            );
        }
    }

    #[test]
    fn layout_planner_flips_only_preferred_regions() {
        for (channels, flipped) in [(256, true), (32, false)] {
            let mut model = pw_dw_pw(channels, 8).into_decluttered().unwrap();
            let regions = crate::optim::cnn_layout::plan(
                &mut model,
                crate::optim::cnn_layout::CnnLayout::Rule,
            )
            .unwrap();
            assert_eq!(regions.len(), 1);
            assert_eq!(regions[0].flipped, flipped);
            assert_eq!(depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), flipped);
        }
    }

    #[test]
    fn nchw_layout_restores_a_flipped_region() {
        let flipped = plan_all(pw_dw_pw(32, 8));
        let mut model = flipped.clone();
        crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Nchw)
            .unwrap();
        assert!(
            model
                .nodes
                .iter()
                .filter_map(|n| n.op_as::<Conv>())
                .all(|c| !c.pool_spec.data_format.c_is_last()),
            "{model}"
        );
        let x: Vec<f32> = (0..32 * 8 * 8).map(|i| (i % 13) as f32 - 6.).collect();
        let x = Tensor::from_shape(&[1, 32, 8, 8], &x).unwrap();
        let want = flipped.into_runnable().unwrap().run(tvec![x.clone().into()]).unwrap();
        let got = model.into_runnable().unwrap().run(tvec![x.into()]).unwrap();
        want[0].close_enough(&got[0], true).unwrap();
    }

    #[test]
    fn nchw_layout_keeps_an_nhwc_model() {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8, 8, 32])).unwrap();
        let k = model.add_const("dw.k", Tensor::zero::<f32>(&[32, 1, 3, 3]).unwrap()).unwrap();
        let b = model.add_const("dw.b", Tensor::zero::<f32>(&[32]).unwrap()).unwrap();
        let pool_spec = PoolSpec {
            data_format: DataFormat::NHWC,
            kernel_shape: tvec!(3, 3),
            padding: PaddingSpec::SameUpper,
            dilations: None,
            strides: None,
            input_channels: 32,
            output_channels: 32,
        };
        let conv = Conv { pool_spec, kernel_fmt: KernelFormat::OIHW, group: 32, q_params: None };
        let y = model.wire_node("dw", conv, &[x, k, b]).unwrap();
        model.select_output_outlets(&y).unwrap();
        let mut model = model.into_decluttered().unwrap();
        let regions =
            crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Nchw)
                .unwrap();
        assert!(regions.is_empty(), "{regions:?}");
        assert!(depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), "{model}");
    }

    /// A regular conv forwards the c-to-last move to its own input instead of
    /// absorbing it, so a depthwise conv sitting directly behind a stem keeps
    /// propagating until it hits the locked model input and the planner finds
    /// no region: the depthwise conv stays NCHW.
    #[test]
    fn depthwise_behind_regular_stem_stays_nchw() {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 3, 16, 16])).unwrap();
        let x = conv_op(&mut model, "stem", x, 3, 32, 1, 3);
        let x = conv_op(&mut model, "dw", x, 32, 32, 32, 3);
        model.select_output_outlets(&[x]).unwrap();
        let model = plan_all(model);
        let dw = depthwise_in(&model).expect("depthwise conv was lowered too early");
        assert!(!dw.pool_spec.data_format.c_is_last(), "{model}");
    }

    /// A depthwise conv bounded by pointwise convs flips even when the chain
    /// starts behind a regular conv: the neighbouring 1x1 convs lower to
    /// `EinSum`, which swallows the axis change at its interface, so the move
    /// never reaches the locked model input (the stem stays NCHW).
    #[test]
    fn depthwise_flips_channel_last_between_pointwise() {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 3, 16, 16])).unwrap();
        let x = conv_op(&mut model, "stem", x, 3, 32, 1, 3);
        let x = conv_op(&mut model, "pw1", x, 32, 32, 1, 1);
        let x = conv_op(&mut model, "dw", x, 32, 32, 32, 3);
        let x = conv_op(&mut model, "pw2", x, 32, 32, 1, 1);
        model.select_output_outlets(&[x]).unwrap();
        let model = plan_all(model);
        let dw = depthwise_in(&model).expect("depthwise conv was lowered too early");
        assert!(dw.pool_spec.data_format.c_is_last(), "{model}");
        let stem = model
            .nodes
            .iter()
            .filter_map(|n| n.op_as::<Conv>())
            .find(|c| c.group == 1)
            .expect("stem conv was lowered");
        assert!(!stem.pool_spec.data_format.c_is_last(), "{model}");
    }

    #[test]
    fn depthwise_below_16_channels_stays_nchw() {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8, 8, 8])).unwrap();
        let x = conv_op(&mut model, "dw", x, 8, 8, 8, 3);
        model.select_output_outlets(&[x]).unwrap();
        let model = plan_all(model);
        let dw = depthwise_in(&model).expect("depthwise conv was lowered too early");
        assert!(!dw.pool_spec.data_format.c_is_last(), "{model}");
    }

    #[test]
    fn nhwc_depthwise_matches_nchw() {
        let x: Vec<f32> = (0..32 * 8 * 8).map(|i| ((i as f32 * 0.137).sin()) * 0.7).collect();
        let x = Tensor::from_shape(&[1, 32, 8, 8], &x).unwrap().into_tvalue();
        let optimized = |layout: &str| {
            let scope = tract_data::knobs::KnobScope::new([("TRACT_CNN_LAYOUT", layout)]).unwrap();
            scope.enter(|| pw_dw_pw(32, 8).into_optimized()).unwrap()
        };
        let nhwc = optimized("nhwc");
        assert!(
            nhwc.nodes.iter().any(|n| n.op().name() == "DepthWiseConv"
                && n.outputs[0].fact.shape.last() == Some(&32.into())),
            "expected an NHWC DepthWise node in {nhwc}"
        );
        let want =
            optimized("keep").into_runnable().unwrap().run(tvec![x.clone()]).unwrap().remove(0);
        let got = nhwc.into_runnable().unwrap().run(tvec![x]).unwrap().remove(0);
        let want = want.to_plain_array_view::<f32>().unwrap();
        let got = got.to_plain_array_view::<f32>().unwrap();
        let max_abs = want.iter().zip(got.iter()).map(|(w, g)| (w - g).abs()).fold(0f32, f32::max);
        assert!(max_abs < 1e-5, "max_abs={max_abs}");
    }
}
