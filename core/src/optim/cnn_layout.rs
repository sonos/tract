//! Layout planner: decides per region whether convolutions and the ops around them run NCHW or NHWC (channel-first or
//! channel-last, with or without the batch axis).
//!
//! Declutter leaves convolutions in the layout the model declares. [`TypedModel::optimize`] first calls [`plan`] on the
//! decluttered model with [`CnnLayout::Rule`] when the CPU has an NHWC depthwise kernel, [`CnnLayout::Keep`] otherwise;
//! before lowering, the CUDA transform calls it with [`CnnLayout::Rule`], the Metal transform with [`CnnLayout::Nhwc`]
//! and the wgpu transform with [`CnnLayout::Nchw`]. The layouts themselves do not depend on the host.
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
use crate::optim::change_axes::change_axes;
use tract_data::knobs::KnobValue;

crate::declare_knob!(
    scopable TRACT_CNN_LAYOUT,
    Option<CnnLayout>,
    None,
    "CNN layout the layout planner applies on every backend, overriding the one it is asked for: keep, rule, nhwc or \
     nchw. Unset, the CPU uses rule (keep without an NHWC depthwise kernel), CUDA rule, Metal nhwc, wgpu nchw. Read when \
     the model is optimized or lowered to a GPU."
);

/// Which regions [`plan`] flips, and which way. Named in [`TRACT_CNN_LAYOUT`] by the lowercase variant name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CnnLayout {
    /// No region: every convolution keeps its layout.
    Keep,
    /// NHWC, the regions whose depthwise convolutions [`prefer_nhwc`].
    Rule,
    /// NHWC, every region.
    Nhwc,
    /// NCHW, every region, for backends whose convolution kernels are NCHW.
    Nchw,
}

impl CnnLayout {
    const NAMES: [(&'static str, CnnLayout); 4] = [
        ("keep", CnnLayout::Keep),
        ("rule", CnnLayout::Rule),
        ("nhwc", CnnLayout::Nhwc),
        ("nchw", CnnLayout::Nchw),
    ];

    /// The axis move at the input of `conv` that starts a region moving to this layout.
    fn request(self, model: &TypedModel, conv: &TypedNode) -> TractResult<Option<(InOut, AxisOp)>> {
        let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
        match self {
            CnnLayout::Keep => return Ok(None),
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
    const TYPE_NAME: &'static str = "keep|rule|nhwc|nchw";
    fn parse_knob(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        Self::NAMES.iter().find(|(name, _)| *name == s).map(|(_, p)| *p)
    }
    fn render_knob(&self) -> String {
        Self::NAMES.iter().find(|(_, p)| p == self).unwrap().0.to_string()
    }
}

/// Fewest channels for a depthwise convolution to prefer NHWC.
pub const MIN_NHWC_CHANNELS: usize = 128;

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

/// The patch propagating the request `layout` makes for convolution `conv` through the decluttered `model`, if it
/// propagates.
fn seed_patch(
    model: &TypedModel,
    conv: &str,
    layout: CnnLayout,
) -> TractResult<Option<TypedModelPatch>> {
    let node = model.node_by_name(conv)?;
    let Some((io, op)) = layout.request(model, node)? else {
        return Ok(None);
    };
    let mut interfaces = model.output_outlets()?.to_vec();
    interfaces.extend(model.input_outlets()?.iter());
    let change = AxisChange { outlet: io.as_outlet(node), op };
    Ok(change_axes(model, &change, &interfaces, &[], &mut HashSet::default())?
        .map(|(patch, _)| patch))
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
        let Some(patch) = seed_patch(model, seed, layout)? else { continue };
        let mut patched = model.clone();
        patch.apply(&mut patched)?;
        let convs: Vec<String> =
            seeds.iter().filter(|s| layout.reached(&patched, s)).cloned().collect();
        if !convs.contains(seed) {
            continue;
        }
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
    if regions.iter().any(|r| r.flipped) {
        for region in regions.iter().filter(|r| r.flipped) {
            if let Some(patch) = seed_patch(model, &region.convs[0], layout)? {
                patch.apply(model)?;
            }
        }
        model.declutter()?;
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
