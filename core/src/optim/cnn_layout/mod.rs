//! Layout planner: decides whether convolutions and the ops around them run NCHW or NHWC (channel-first or
//! channel-last, with or without the batch axis), by the minimum cut of [`mincut`].
//!
//! Declutter leaves convolutions in the layout the model declares. [`TypedModel::optimize`] first calls [`plan`] on the
//! decluttered model with [`CnnLayout::Mincut`] when the CPU has an NHWC depthwise kernel, [`CnnLayout::Keep`] otherwise;
//! before lowering, the CUDA, Metal and wgpu transforms call [`plan_with`] with [`CnnLayout::Mincut`] and their own
//! [`mincut::LayoutCosts`]. The layouts themselves do not depend on the host.
//! [`TRACT_CNN_LAYOUT`] overrides the layout every caller asks for.

use crate::internal::*;
use crate::ops::cnn::Conv;
use tract_data::knobs::KnobValue;

pub mod mincut;

crate::declare_knob!(
    prepare TRACT_CNN_LAYOUT,
    Option<CnnLayout>,
    None,
    "CNN layout the layout planner applies on every backend, overriding the one it is asked for: keep, nhwc, nchw \
     or mincut. Unset, the CPU uses mincut (keep without an NHWC depthwise kernel), CUDA, Metal and wgpu mincut. Only \
     mincut applies the convolutions a runtime pins to NHWC. Read when the model is optimized or lowered to a GPU."
);

/// Which regions [`plan`] flips, and which way. Named in [`TRACT_CNN_LAYOUT`] by the lowercase variant name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CnnLayout {
    /// Every convolution keeps its layout.
    #[default]
    Keep,
    /// Every depthwise convolution NHWC, whatever the transposes cost: the minimum cut with [`mincut::LayoutCosts::NHWC`].
    Nhwc,
    /// Every convolution NCHW, whatever the transposes cost: the minimum cut with [`mincut::LayoutCosts::NCHW`].
    Nchw,
    /// The labelling of [`mincut`]: each tensor kept or flipped to minimise op and transpose costs.
    Mincut,
}

impl CnnLayout {
    const NAMES: [(&'static str, CnnLayout); 4] = [
        ("keep", CnnLayout::Keep),
        ("nhwc", CnnLayout::Nhwc),
        ("nchw", CnnLayout::Nchw),
        ("mincut", CnnLayout::Mincut),
    ];
}

impl KnobValue for CnnLayout {
    const TYPE_NAME: &'static str = "keep|nhwc|nchw|mincut";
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

/// Whether a depthwise convolution with `channels` channels and output rows `width` long prefers NHWC. NHWC vectorizes and threads along the channels and NCHW along the rows, so it prefers the layout whose
/// innermost axis is longer, with at least [`MIN_NHWC_CHANNELS`] channels to fill vector lanes and cores. A strided
/// convolution always prefers NHWC: NCHW reads its rows with a stride, NHWC still reads contiguous channels.
pub fn prefer_nhwc(model: &TypedModel, conv: &TypedNode) -> TractResult<Option<bool>> {
    let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
    let input =
        op.pool_spec.data_format.shape(model.outlet_fact(conv.inputs[0])?.shape.to_tvec())?;
    let output = op.pool_spec.data_format.shape(conv.outputs[0].fact.shape.to_tvec())?;
    let (Ok(channels), Some(Ok(width))) =
        (input.c().to_usize(), output.hw_dims().last().map(|w| w.to_usize()))
    else {
        return Ok(None);
    };
    let strided = op.pool_spec.strides().iter().any(|s| *s > 1);
    Ok(Some(strided || channels >= MIN_NHWC_CHANNELS.max(width)))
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

/// Move the decluttered `model` to `layout`, or to [`TRACT_CNN_LAYOUT`] when set.
pub fn plan(model: &mut TypedModel, layout: CnnLayout) -> TractResult<()> {
    plan_with(model, layout, &mincut::LayoutCosts::CPU)
}

// The kernels are portable; changing a graph's layout is a separately measured policy.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn use_planar_pins(
    layout: CnnLayout,
    explicit_layout: Option<CnnLayout>,
    apple_silicon_mac: bool,
    threads: usize,
    kernel_enabled: bool,
    plain_graph: impl FnOnce() -> bool,
) -> bool {
    layout == CnnLayout::Mincut
        && explicit_layout.is_none()
        && apple_silicon_mac
        && threads == 1
        && kernel_enabled
        && plain_graph()
}

/// CPU native layout planning. Other backends and explicit layout overrides are unaffected.
/// Native Apple Silicon Macs may change layouts for these kernels. Other CPUs can use the
/// portable kernel where the existing planner already produces planar tensors.
pub(crate) fn plan_cpu(model: &mut TypedModel, layout: CnnLayout) -> TractResult<()> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if use_planar_pins(
        layout,
        TRACT_CNN_LAYOUT.get(),
        true, // This branch is built only for macOS AArch64.
        tract_linalg::multithread::current_executor_threads(),
        crate::ops::cnn::conv::depthwise9_enabled() || crate::ops::cnn::conv::depthwise7_enabled(),
        // A post-lowering device graph can be passed through TypedModel::optimize.
        // Do not install a CPU layout pin even on its residual host convolutions.
        || model.nodes().iter().all(|node| node.outputs.iter().all(|out| out.fact.is_plain())),
    ) {
        return plan_with(
            model,
            layout,
            &mincut::LayoutCosts { nchw_pin: Some(planar_ocr_conv), ..mincut::LayoutCosts::CPU },
        );
    }
    plan(model, layout)
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(crate) fn supports_planar9(channels: usize, side: usize) -> bool {
    matches!((channels, side), (256, 20 | 36 | 40 | 72 | 80 | 144) | (64, 80 | 144))
}

#[cfg(any(test, target_arch = "aarch64"))]
pub(crate) fn supports_planar7(channels: usize, side: usize) -> bool {
    channels == 96 && matches!(side, 40 | 72 | 80 | 144)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn planar_ocr_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    use crate::ops::cnn::conv::{depthwise7_enabled, depthwise9_enabled};
    Ok((depthwise9_enabled() && planar9_conv(model, node)?)
        || (depthwise7_enabled() && planar7_conv(model, node)?))
}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn planar9_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    let Some(op) = node.op_as::<Conv>() else { return Ok(false) };
    let spec = &op.pool_spec;
    if op.quantized
        || op.out_dt != DatumType::F32
        || op.compute_dt.is_some_and(|dt| dt != DatumType::F32)
        || op.group <= 1
        || op.group != spec.input_channels
        || op.group != spec.output_channels
        || spec.kernel_shape.as_slice() != [9, 9]
        || spec.strides().as_ref() != [1, 1]
        || spec.dilations().as_ref() != [1, 1]
    {
        return Ok(false);
    }
    let input = model.outlet_fact(node.inputs[0])?;
    let Some(shape) = input.shape.as_concrete() else { return Ok(false) };
    let shape = spec.data_format.shape(shape)?;
    if input.datum_type != DatumType::F32
        || shape.n().copied().unwrap_or(1) != 1
        || !matches!(shape.hw_dims(), [h, w] if h == w && supports_planar9(*shape.c(), *h))
        || !spec
            .computed_padding(shape.hw_dims())
            .iter()
            .all(|p| p.pad_before == 4 && p.pad_after == 4)
    {
        return Ok(false);
    }
    // Skip dynamic/non-finite kernels: the implementation would not take those.
    let kernel = model.outlet_fact(node.inputs[1])?;
    let Some(kernel) = kernel.konst.as_ref().and_then(|k| k.as_plain_ram()) else {
        return Ok(false);
    };
    Ok(kernel.datum_type() == DatumType::F32
        && kernel.as_slice::<f32>()?.iter().all(|w| w.is_finite()))
}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn planar7_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    let Some(op) = node.op_as::<Conv>() else { return Ok(false) };
    let spec = &op.pool_spec;
    if op.quantized
        || op.out_dt != DatumType::F32
        || op.compute_dt.is_some_and(|dt| dt != DatumType::F32)
        || op.group <= 1
        || op.group != spec.input_channels
        || op.group != spec.output_channels
        || spec.kernel_shape.as_slice() != [7, 7]
        || spec.strides().as_ref() != [1, 1]
        || spec.dilations().as_ref() != [1, 1]
    {
        return Ok(false);
    }
    let input = model.outlet_fact(node.inputs[0])?;
    let Some(shape) = input.shape.as_concrete() else { return Ok(false) };
    let shape = spec.data_format.shape(shape)?;
    if input.datum_type != DatumType::F32
        || shape.n().copied().unwrap_or(1) != 1
        || !matches!(shape.hw_dims(), [h, w] if h == w && supports_planar7(*shape.c(), *h))
        || !spec
            .computed_padding(shape.hw_dims())
            .iter()
            .all(|p| p.pad_before == 3 && p.pad_after == 3)
    {
        return Ok(false);
    }
    // Skip dynamic/non-finite kernels: the implementation would not take those.
    let kernel = model.outlet_fact(node.inputs[1])?;
    let Some(kernel) = kernel.konst.as_ref().and_then(|k| k.as_plain_ram()) else {
        return Ok(false);
    };
    Ok(kernel.datum_type() == DatumType::F32
        && kernel.as_slice::<f32>()?.iter().all(|w| w.is_finite()))
}

/// [`plan`], with the cost constants `costs` for [`CnnLayout::Mincut`]. The other layouts ignore them.
pub fn plan_with(
    model: &mut TypedModel,
    layout: CnnLayout,
    costs: &mincut::LayoutCosts,
) -> TractResult<()> {
    let costs = match TRACT_CNN_LAYOUT.get().unwrap_or(layout) {
        CnnLayout::Keep => return Ok(()),
        CnnLayout::Nhwc => mincut::LayoutCosts::NHWC,
        CnnLayout::Nchw => mincut::LayoutCosts::NCHW,
        CnnLayout::Mincut => costs.or_knob()?,
    };
    mincut::plan(model, &costs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::PaddingSpec;
    use crate::ops::cnn::PoolSpec;
    use crate::ops::cnn::conv::KernelFormat;
    use crate::ops::nn::DataFormat;

    fn conv_op(
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        c_in: usize,
        c_out: usize,
        group: usize,
        kernel: usize,
    ) -> OutletId {
        conv_op_in(model, name, input, c_in, c_out, group, kernel, DataFormat::NCHW)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_op_in(
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        c_in: usize,
        c_out: usize,
        group: usize,
        kernel: usize,
        data_format: DataFormat,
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
            data_format,
            kernel_shape: tvec!(kernel, kernel),
            padding: PaddingSpec::SameUpper,
            dilations: None,
            strides: None,
            input_channels: c_in,
            output_channels: c_out,
        };
        let conv =
            Conv::with_default_compute(pool_spec, KernelFormat::OIHW, group, f32::datum_type());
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
    fn planar_pins_require_native_apple_silicon_plain_graph_and_no_override() {
        assert!(use_planar_pins(CnnLayout::Mincut, None, true, 1, true, || true));
        assert!(!use_planar_pins(CnnLayout::Mincut, None, true, 1, true, || false));
        // Even explicitly enabled kernels must not install a pin on other CPUs.
        assert!(!use_planar_pins(CnnLayout::Mincut, None, false, 1, true, || true));
        assert!(!use_planar_pins(CnnLayout::Mincut, None, true, 2, true, || true));
        assert!(!use_planar_pins(CnnLayout::Mincut, None, true, 1, false, || true));
        assert!(!use_planar_pins(CnnLayout::Keep, None, true, 1, true, || true));
        for layout in [CnnLayout::Keep, CnnLayout::Nchw, CnnLayout::Nhwc, CnnLayout::Mincut] {
            assert!(!use_planar_pins(CnnLayout::Mincut, Some(layout), true, 1, true, || true));
        }
    }

    #[test]
    fn planar9_pin_does_not_change_other_convolutions_or_layout_overrides() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        let mut model = TypedModel::default();
        for (name, c, k, n) in [
            ("eligible", 256, 9, 40),
            ("small_kernel", 256, 3, 40),
            ("other_channels", 128, 9, 40),
            ("multiple_batches", 256, 9, 40),
        ] {
            let b = if name == "multiple_batches" { 2 } else { 1 };
            let x = model.add_source(format!("{name}.input"), f32::fact([b, n, n, c])).unwrap();
            let y = conv_op_in(&mut model, name, x, c, c, c, k, DataFormat::NHWC);
            let mut outputs = model.output_outlets().unwrap().to_vec();
            outputs.push(y);
            model.select_output_outlets(&outputs).unwrap();
        }
        for n in model.nodes.iter().filter(|n| n.op_as::<Conv>().is_some()) {
            assert_eq!(planar9_conv(&model, n).unwrap(), n.name == "eligible", "{n:?}");
        }
        let call = |model: &mut TypedModel, forced: &[(&str, &str)]| {
            let scope = tract_data::knobs::KnobScope::new(forced.iter().copied()).unwrap();
            scope
                .enter(|| {
                    plan_with(
                        model,
                        CnnLayout::Mincut,
                        &LayoutCosts { nchw_pin: Some(planar9_conv), ..LayoutCosts::CPU },
                    )
                })
                .unwrap();
        };
        let report = |model: &TypedModel| {
            model
                .nodes
                .iter()
                .filter_map(|n| {
                    n.op_as::<Conv>().map(|c| {
                        (c.pool_spec.kernel_shape[0], c.group, c.pool_spec.data_format.c_is_last())
                    })
                })
                .collect::<Vec<_>>()
        };
        let mut forced = model.clone();
        call(&mut forced, &[("TRACT_CNN_LAYOUT", "nhwc")]);
        assert!(report(&forced).iter().all(|&(_, _, last)| last));
        let mut auto = model.clone();
        call(&mut auto, &[]);
        let rows = report(&auto);
        assert_eq!(rows.iter().filter(|&&(_, _, last)| !last).count(), 1);
        assert!(rows.contains(&(9, 256, false)));
        // Non-macOS/other architecture CPU dispatch doesn't install the pin.
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            plan_cpu(&mut model, CnnLayout::Mincut).unwrap();
            assert!(report(&model).iter().all(|&(_, _, last)| last));
        }
    }

    #[test]
    fn planar7_pin_selects_only_eligible_convolutions() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        let mut model = TypedModel::default();
        for (name, b, c, k, n) in [
            ("eligible", 1, 96, 7, 40),
            ("small_kernel", 1, 96, 3, 40),
            ("large_kernel", 1, 96, 9, 40),
            ("other_channels", 1, 128, 7, 40),
            ("other_side", 1, 96, 7, 48),
            ("multiple_batches", 2, 96, 7, 40),
        ] {
            let x = model.add_source(format!("{name}.input"), f32::fact([b, n, n, c])).unwrap();
            let y = conv_op_in(&mut model, name, x, c, c, c, k, DataFormat::NHWC);
            let mut outputs = model.output_outlets().unwrap().to_vec();
            outputs.push(y);
            model.select_output_outlets(&outputs).unwrap();
        }
        for n in model.nodes.iter().filter(|n| n.op_as::<Conv>().is_some()) {
            assert_eq!(planar7_conv(&model, n).unwrap(), n.name == "eligible", "{n:?}");
        }
        plan_with(
            &mut model,
            CnnLayout::Mincut,
            &LayoutCosts { nchw_pin: Some(planar7_conv), ..LayoutCosts::CPU },
        )
        .unwrap();
        let planar = model
            .nodes
            .iter()
            .filter_map(|n| n.op_as::<Conv>())
            .filter(|c| !c.pool_spec.data_format.c_is_last())
            .map(|c| (c.pool_spec.kernel_shape[0], c.group))
            .collect::<Vec<_>>();
        assert_eq!(planar, [(7, 96)]);
    }

    #[test]
    fn depthwise_prefers_channel_last_when_channels_outnumber_row() {
        use crate::optim::cnn_layout::prefer_nhwc;
        for (channels, side, expected) in [(256, 8, true), (32, 8, false), (256, 512, false)] {
            let model = pw_dw_pw(channels, side);
            let dw = model.node_by_name("dw").unwrap();
            assert_eq!(
                prefer_nhwc(&model, dw).unwrap(),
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
    fn mincut_moves_pinned_convs_to_nhwc_unless_forced_to_keep() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        fn dense(_: &TypedModel, n: &TypedNode) -> TractResult<bool> {
            Ok(n.op_as::<Conv>().is_some_and(|c| c.group == 1))
        }
        let dense_pair = || {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([1, 8, 8, 8])).unwrap();
            let x = conv_op(&mut model, "c1", x, 8, 8, 1, 3);
            let x = conv_op(&mut model, "c2", x, 8, 8, 1, 3);
            model.select_output_outlets(&[x]).unwrap();
            model.into_decluttered().unwrap()
        };
        let nhwc_convs = |model: &TypedModel| {
            model
                .nodes
                .iter()
                .filter_map(|n| n.op_as::<Conv>())
                .filter(|c| c.pool_spec.data_format.c_is_last())
                .count()
        };
        for (pin, forced, expected) in
            [(None, None, 0), (Some(dense as _), None, 2), (Some(dense as _), Some("keep"), 0)]
        {
            let costs = LayoutCosts { nhwc_pin: pin, ..LayoutCosts::CPU };
            let mut model = dense_pair();
            let scope =
                tract_data::knobs::KnobScope::new(forced.map(|f| ("TRACT_CNN_LAYOUT", f))).unwrap();
            scope.enter(|| plan_with(&mut model, CnnLayout::Mincut, &costs)).unwrap();
            assert_eq!(
                nhwc_convs(&model),
                expected,
                "pin {} forced {forced:?}: {model}",
                pin.is_some()
            );
        }
    }

    fn dyn_quant_in(
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        channels: usize,
    ) -> OutletId {
        let gemm = tract_linalg::dyn_quant::DynQuantGemm::new(
            &vec![0i8; channels * channels],
            channels,
            channels,
            vec![0.01; channels],
            Some(vec![0.0; channels]),
        )
        .unwrap();
        let op = crate::ops::matmul::dyn_quant::DynQuantLinear::new(std::sync::Arc::new(gemm), 1);
        model.wire_node(name, op, &[input]).unwrap()[0]
    }

    fn pw_dw_pw_dql(channels: usize, side: usize, names: [&str; 4]) -> TypedModel {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, channels, side, side])).unwrap();
        let x = conv_op(&mut model, names[0], x, channels, channels, 1, 1);
        let x = conv_op(&mut model, names[1], x, channels, channels, channels, 3);
        let x = conv_op(&mut model, names[2], x, channels, channels, 1, 1);
        let x = dyn_quant_in(&mut model, names[3], x, channels);
        model.select_output_outlets(&[x]).unwrap();
        model
    }

    fn conv_is_last(model: &TypedModel, name: &str) -> bool {
        model.node_by_name(name).unwrap().op_as::<Conv>().unwrap().pool_spec.data_format.c_is_last()
    }

    #[test]
    fn mincut_keeps_layouts_around_dyn_quant_linear() {
        let mut model =
            pw_dw_pw_dql(256, 8, ["pw1", "dw", "pw2", "dql"]).into_decluttered().unwrap();
        plan(&mut model, CnnLayout::Mincut).unwrap();
        assert!(!conv_is_last(&model, "dw"), "{model}");
        assert!(
            model.nodes.iter().all(|n| !matches!(n.op_as::<AxisOp>(), Some(AxisOp::Move(..)))),
            "{model}"
        );
    }

    #[test]
    fn mincut_still_flips_components_away_from_dyn_quant_linear() {
        let mut model = TypedModel::default();
        let xa = model.add_source("xa", f32::fact([1, 256, 8, 8])).unwrap();
        let xa = conv_op(&mut model, "pw1", xa, 256, 256, 1, 1);
        let xa = conv_op(&mut model, "dw", xa, 256, 256, 256, 3);
        let xa = conv_op(&mut model, "pw2", xa, 256, 256, 1, 1);
        let xb = model.add_source("xb", f32::fact([1, 256, 8, 8])).unwrap();
        let xb = conv_op(&mut model, "bw1", xb, 256, 256, 1, 1);
        let xb = conv_op(&mut model, "bdw", xb, 256, 256, 256, 3);
        let xb = conv_op(&mut model, "bw2", xb, 256, 256, 1, 1);
        let xb = dyn_quant_in(&mut model, "dql", xb, 256);
        model.select_output_outlets(&[xa, xb]).unwrap();
        let mut model = model.into_decluttered().unwrap();
        plan(&mut model, CnnLayout::Mincut).unwrap();
        assert!(conv_is_last(&model, "dw"), "{model}");
        assert!(!conv_is_last(&model, "bdw"), "{model}");
    }

    #[test]
    fn runtime_pin_forces_layout_despite_dyn_quant_linear() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        fn dense(_: &TypedModel, n: &TypedNode) -> TractResult<bool> {
            Ok(n.op_as::<Conv>().is_some_and(|c| c.group == 1))
        }
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 256, 8, 8])).unwrap();
        let x = conv_op(&mut model, "dw", x, 256, 256, 256, 3);
        let x = conv_op(&mut model, "dense", x, 256, 256, 1, 3);
        let x = dyn_quant_in(&mut model, "dql", x, 256);
        model.select_output_outlets(&[x]).unwrap();
        let mut model = model.into_decluttered().unwrap();
        let costs = LayoutCosts { nhwc_pin: Some(dense), ..LayoutCosts::CPU };
        plan_with(&mut model, CnnLayout::Mincut, &costs).unwrap();
        assert!(conv_is_last(&model, "dense"), "{model}");
    }

    #[test]
    fn explicit_layout_knob_overrides_dyn_quant_linear_keep() {
        let mut model =
            pw_dw_pw_dql(256, 8, ["pw1", "dw", "pw2", "dql"]).into_decluttered().unwrap();
        let scope = tract_data::knobs::KnobScope::new([("TRACT_CNN_LAYOUT", "nhwc")]).unwrap();
        scope.enter(|| plan(&mut model, CnnLayout::Mincut)).unwrap();
        assert!(conv_is_last(&model, "dw"), "{model}");
    }

    #[test]
    fn mincut_moves_nchw_pinned_convs_back_from_nhwc() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        fn dense(_: &TypedModel, n: &TypedNode) -> TractResult<bool> {
            Ok(n.op_as::<Conv>().is_some_and(|c| c.group == 1))
        }
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8, 8, 8])).unwrap();
        let x = conv_op(&mut model, "c1", x, 8, 8, 1, 3);
        let x = conv_op(&mut model, "c2", x, 8, 8, 1, 3);
        model.select_output_outlets(&[x]).unwrap();
        let reference = model.into_decluttered().unwrap();
        let mut model = reference.clone();
        plan_with(
            &mut model,
            CnnLayout::Mincut,
            &LayoutCosts { nhwc_pin: Some(dense), ..LayoutCosts::CPU },
        )
        .unwrap();
        let convs = |model: &TypedModel| -> Vec<bool> {
            model
                .nodes
                .iter()
                .filter_map(|n| n.op_as::<Conv>())
                .map(|c| c.pool_spec.data_format.c_is_last())
                .collect()
        };
        assert_eq!(convs(&model), [true, true], "{model}");
        plan_with(
            &mut model,
            CnnLayout::Mincut,
            &LayoutCosts { nchw_pin: Some(dense), ..LayoutCosts::CPU },
        )
        .unwrap();
        assert_eq!(convs(&model), [false, false], "{model}");
        let x = Tensor::from_shape(
            &[1, 8, 8, 8],
            &(0..512).map(|i| (i % 7) as f32).collect::<Vec<_>>(),
        )
        .unwrap();
        let want = reference.into_runnable().unwrap().run(tvec![x.clone().into()]).unwrap();
        let got = model.into_runnable().unwrap().run(tvec![x.into()]).unwrap();
        want[0].close_enough(&got[0], true).unwrap();
    }

    #[test]
    fn cnn_layout_knob_values_are_variant_names() {
        use crate::optim::cnn_layout::CnnLayout;
        use tract_data::knobs::KnobValue;
        for (name, layout) in [
            ("keep", CnnLayout::Keep),
            ("nhwc", CnnLayout::Nhwc),
            ("nchw", CnnLayout::Nchw),
            ("mincut", CnnLayout::Mincut),
        ] {
            assert_eq!(CnnLayout::parse_knob(name), Some(layout));
            assert_eq!(layout.render_knob(), name);
        }
        assert_eq!(CnnLayout::parse_knob("rule"), None);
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
        assert_eq!(prefer_nhwc(&model, dw).unwrap(), Some(true), "{model}");
    }

    /// A pointwise convolution between two dense ones in an NHWC model makes the minimum cut move the model to NCHW
    /// when the matmul order of channels-first convolutions is cheaper, and leaves it NHWC when the order is neutral.
    /// A squeeze-excitation projection, a matmul whose single-pixel spatial axes are summed away (`IHW,OI->O`), has a
    /// size-one `m` axis that the orientation cost still reads, and the plan stays exact.
    #[test]
    fn mincut_gemm_orientation_cost_takes_single_pixel_matmuls() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([64, 1, 1])).unwrap();
        let x = conv_op_in(&mut model, "c", x, 64, 64, 1, 3, DataFormat::CHW);
        let w = model
            .add_const("w", Tensor::from_shape(&[32, 64], &[0.01f32; 32 * 64]).unwrap())
            .unwrap();
        let einsum =
            crate::ops::einsum::EinSum::new("IHW,OI->O".parse().unwrap(), f32::datum_type());
        let x = model.wire_node("se", einsum, &[x, w]).unwrap()[0];
        model.select_output_outlets(&[x]).unwrap();
        let reference = model.into_decluttered().unwrap();
        let mut model = reference.clone();
        let costs = LayoutCosts { gemm_other: 4.0, ..LayoutCosts::CPU };
        plan_with(&mut model, CnnLayout::Mincut, &costs).unwrap();
        let x = Tensor::from_shape(&[64, 1, 1], &(0..64).map(|i| i as f32).collect::<Vec<_>>())
            .unwrap();
        let want = reference.into_runnable().unwrap().run(tvec![x.clone().into()]).unwrap();
        let got = model.into_runnable().unwrap().run(tvec![x.into()]).unwrap();
        want[0].close_enough(&got[0], true).unwrap();
    }

    #[test]
    fn mincut_gemm_orientation_cost_moves_an_nhwc_model_to_nchw() {
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8, 8, 64])).unwrap();
        let x = conv_op_in(&mut model, "c1", x, 64, 64, 1, 3, DataFormat::NHWC);
        let x = conv_op_in(&mut model, "pw", x, 64, 64, 1, 1, DataFormat::NHWC);
        let x = conv_op_in(&mut model, "c2", x, 64, 64, 1, 3, DataFormat::NHWC);
        model.select_output_outlets(&[x]).unwrap();
        let reference = model.into_decluttered().unwrap();
        let channels_first_gemm = |model: &TypedModel| {
            let node =
                model.nodes.iter().find(|n| n.op_is::<crate::ops::einsum::EinSum>()).unwrap();
            let shape = |o: OutletId| model.outlet_fact(o).unwrap().shape.to_tvec();
            let channels = 64.to_dim();
            shape(node.inputs[0])[1] == channels && shape(node.id.into())[1] == channels
        };
        for (gemm_other, expected) in [(1.0, false), (4.0, true)] {
            let costs = LayoutCosts { gemm_other, ..LayoutCosts::CPU };
            let mut model = reference.clone();
            plan_with(&mut model, CnnLayout::Mincut, &costs).unwrap();
            assert_eq!(channels_first_gemm(&model), expected, "gemm_other {gemm_other}: {model}");
            let x: Vec<f32> = (0..64 * 8 * 8).map(|i| (i % 13) as f32 - 6.).collect();
            let x = Tensor::from_shape(&[1, 8, 8, 64], &x).unwrap();
            let want =
                reference.clone().into_runnable().unwrap().run(tvec![x.clone().into()]).unwrap();
            let got = model.into_runnable().unwrap().run(tvec![x.into()]).unwrap();
            want[0].close_enough(&got[0], true).unwrap();
        }
    }

    /// A flipped depthwise convolution feeding several pointwise convolutions has its output move folded into each
    /// of them, so no transpose is left.
    #[test]
    fn mincut_absorbs_a_move_into_every_einsum_consumer() {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 256, 8, 8])).unwrap();
        let x = conv_op(&mut model, "pw1", x, 256, 256, 1, 1);
        let x = conv_op(&mut model, "dw", x, 256, 256, 256, 3);
        let a = conv_op(&mut model, "pw2a", x, 256, 64, 1, 1);
        let b = conv_op(&mut model, "pw2b", x, 256, 32, 1, 1);
        model.select_output_outlets(&[a, b]).unwrap();
        let reference = model.into_decluttered().unwrap();
        let mut model = reference.clone();
        crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Mincut)
            .unwrap();
        assert!(depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), "{model}");
        assert!(
            model.nodes.iter().all(|n| !matches!(n.op_as::<AxisOp>(), Some(AxisOp::Move(..)))),
            "{model}"
        );
        let x: Vec<f32> = (0..256 * 8 * 8).map(|i| (i % 13) as f32 - 6.).collect();
        let x = Tensor::from_shape(&[1, 256, 8, 8], &x).unwrap();
        let want = reference.into_runnable().unwrap().run(tvec![x.clone().into()]).unwrap();
        let got = model.into_runnable().unwrap().run(tvec![x.into()]).unwrap();
        for (w, g) in want.iter().zip(got.iter()) {
            w.close_enough(g, true).unwrap();
        }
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
    fn mincut_depthwise_preference_overrides_the_shape_rule() {
        use crate::optim::cnn_layout::mincut::DepthwisePreference;
        use crate::optim::cnn_layout::mincut::LayoutCosts;
        for (depthwise, channels, flipped) in [
            (DepthwisePreference::NhwcFrom(16), 32, true),
            (DepthwisePreference::NhwcFrom(16), 8, false),
            (DepthwisePreference::Nchw, 256, false),
        ] {
            let costs = LayoutCosts { depthwise, ..LayoutCosts::CPU };
            let mut model = pw_dw_pw(channels, 8).into_decluttered().unwrap();
            crate::optim::cnn_layout::plan_with(&mut model, CnnLayout::Mincut, &costs).unwrap();
            assert_eq!(
                depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(),
                flipped,
                "{channels} channels: {model}"
            );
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
    fn nchw_layout_moves_an_nhwc_model() {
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
        let conv = Conv::with_default_compute(pool_spec, KernelFormat::OIHW, 32, f32::datum_type());
        let y = model.wire_node("dw", conv, &[x, k, b]).unwrap();
        model.select_output_outlets(&y).unwrap();
        let mut model = model.into_decluttered().unwrap();
        crate::optim::cnn_layout::plan(&mut model, crate::optim::cnn_layout::CnnLayout::Nchw)
            .unwrap();
        assert!(!depthwise_in(&model).unwrap().pool_spec.data_format.c_is_last(), "{model}");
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
