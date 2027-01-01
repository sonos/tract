use std::any::TypeId;
use std::collections::HashMap;
use std::fmt::Debug;
use std::str::FromStr;
use std::sync::OnceLock;

use crate::context::try_metal_context;
use crate::context::with_metal_stream;
use crate::kernels::matmul::{
    GemmKernel, GgmlGemm, MetalGemmImplKind, MfaGemm, MlxGemm, MppGemm, ggml_quant_of_fact,
};
use crate::{kernels, ops};
use tract_core::dyn_clone::clone_box;
use tract_core::internal::translator::Translate;
use tract_core::internal::*;
use tract_core::ops::cnn::KernelFormat;
use tract_core::ops::cnn::conv::rewrite_kernel_conv_in_oihw;
use tract_core::ops::cnn::conv::rewrite_kernel_deconv_in_oihw;
use tract_core::ops::cnn::{Conv, Deconv, rewrite_conv_with_n_axis};
use tract_core::ops::einsum::prefix_matmul::{
    PrefixMatMul, PrefixMatMulTarget, rewrite_einsum_to_prefix_matmul,
};
use tract_core::ops::konst::Const;
use tract_core::ops::nn::{GroupNorm, Reduce, rewrite_nearest_upsample_to_broadcast};
use tract_core::transform::ModelTransform;
use tract_gpu::fact::{DeviceFact, DeviceTypedFactExt};
use tract_gpu::ops::deconv::{GpuDeconv, wire_gpu_deconv};
use tract_gpu::ops::group_norm::{
    GpuGroupNormApply, GpuGroupNormStats, GroupNormParams, wire_gpu_group_norm,
};
use tract_gpu::rewrite_rules::float_gather_indices::float_gather_nd_indices;
use tract_gpu::rewrite_rules::layer_norm::fuse_layer_norm_affine;
use tract_gpu::rewrite_rules::rewire_syncs::rewire_syncs;
use tract_gpu::rewrite_rules::rms_norm::{
    fuse_rms_norm_residual, fuse_rms_norm_scale, fuse_rms_norm_split_scale,
    fuse_scaled_rms_norm_in_cast, fuse_scaled_rms_norm_out_cast, remove_rms_norm_cast,
};
use tract_gpu::rewrite_rules::scaled_masked_softmax::drop_unit_axes_of_scaled_masked_softmax;
use tract_gpu::sync::{
    DeviceSync, DeviceSyncKind, sync_inputs_if_required, sync_model_outputs_if_required,
};
use tract_gpu::tensor::{DeviceTensor, IntoDevice};

use crate::rewrite_rules;

/// A registered translator that can convert a core op into a Metal GPU op.
/// Each kernel module submits one (or more) of these via [`register_metal_op!`].
#[allow(clippy::type_complexity)]
pub struct MetalOpTranslator {
    pub type_id: TypeId,
    pub try_make: fn(&TypedModel, &TypedNode) -> TractResult<Option<Box<dyn TypedOp>>>,
}

inventory::collect!(MetalOpTranslator);

/// Register a translator for a core op type. The closure receives `(source, node, op)`
/// where `op` is already downcast to `$op_type`. Return `Ok(Some(gpu_op))` to translate,
/// `Ok(None)` to skip.
#[macro_export]
macro_rules! register_metal_op {
    ($op_type:ty, |$source:ident, $node:ident, $op:ident| $body:expr) => {
        inventory::submit! {
            $crate::transform::MetalOpTranslator {
                type_id: std::any::TypeId::of::<$op_type>(),
                try_make: |$source, $node| {
                    let Some($op) = $node.op_as::<$op_type>() else {
                        return Ok(None);
                    };
                    $body
                },
            }
        }
    };
}

/// Metal-local SDPA flattening: explode only the `Sdpa` nodes neither fused
/// kernel can take (MLX port first, vendored MFA metallib second), leaving
/// fusable ones for the chooser translator in `kernels::matmul::mlx_sdpa`.
/// (The shared `tract_gpu` `rewire_sdpa` explodes all of them; the cuda
/// transform carries the same local rule.)
fn flatten_unfused_sdpa(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &tract_transformers::ops::sdpa::Sdpa,
) -> TractResult<Option<TypedModelPatch>> {
    let in_facts = model.node_input_facts(node.id)?;
    if crate::kernels::matmul::mlx_sdpa::mlx_sdpa_supported(op, &in_facts)
        || crate::kernels::matmul::mfa::mfa_sdpa_supported(op, &in_facts)
    {
        Ok(None) // leave intact for the fused-Sdpa translator
    } else {
        op.patch_sdpa(model, node) // explode (same as the shared rewire_sdpa)
    }
}

/// An exported causal LLM feeds `Sdpa` an f32 mask next to f16 activations, but
/// the fused kernels template the mask on the activation type. Cast it to the
/// query dtype so the constant folds and the node stays fusable.
fn cast_sdpa_mask_to_query_dt(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    _op: &tract_transformers::ops::sdpa::Sdpa,
) -> TractResult<Option<TypedModelPatch>> {
    let in_facts = model.node_input_facts(node.id)?;
    if !(4..=5).contains(&in_facts.len()) {
        return Ok(None);
    }
    let (q_dt, mask_dt) = (in_facts[0].datum_type, in_facts[3].datum_type);
    if mask_dt == q_dt || !q_dt.is_float() || !mask_dt.is_float() {
        return Ok(None);
    }
    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    inputs[3] = patch.wire_node(
        format!("{name}.mask_cast"),
        tract_core::ops::cast::cast(q_dt),
        &[inputs[3]],
    )?[0];
    let out = patch.wire_node(&node.name, node.op.clone(), &inputs)?;
    patch.shunt_outside(model, node.id.into(), out[0])?;
    Ok(Some(patch))
}

/// Metal-local kernel reordering: the shared rule puts every conv kernel in
/// `OIHW`, which the direct kernel indexes, but the ported MLX kernel wants
/// `OHWI`. Eligible convs are moved to `OHWI` instead; everything else falls
/// through to the shared rule. The kernel is normally a constant, so the
/// reorder folds.
fn rewrite_conv_kernel_metal(
    ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    conv: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    let in_facts = model.node_input_facts(node.id)?;
    // A depthwise kernel is already laid out the way the ported kernel wants it
    // once the shared rule has put it in OIHW, so only regular convs are moved.
    if crate::kernels::conv::mlx_conv::mlx_conv_eligible(conv, &in_facts) {
        if conv.kernel_fmt == KernelFormat::OHWI {
            return Ok(None);
        }
        // Reorder the constant here rather than wiring an axis move: the metal
        // transform does not declutter afterwards, so a wired move would stay
        // in the graph and run on every inference.
        if let Some(kernel) = in_facts[1].konst.as_ref() {
            let ohwi = match conv.kernel_fmt {
                // [O,I,H,W] -> [O,H,W,I]
                KernelFormat::OIHW => kernel.clone().into_tensor().move_axis(1, 3)?,
                // [H,W,I,O] -> [O,H,W,I]
                KernelFormat::HWIO => kernel.clone().into_tensor().move_axis(3, 0)?,
                KernelFormat::OHWI => kernel.clone().into_tensor(),
            };
            let mut patch = TypedModelPatch::default();
            let mut wire = patch.taps(model, &node.inputs)?;
            wire[1] = patch.add_const(format!("{name}.kernel_ohwi"), ohwi)?;
            let new = Conv { kernel_fmt: KernelFormat::OHWI, ..conv.clone() };
            let wire = patch.wire_node(name, new, &wire)?;
            patch.shunt_outside(model, node.id.into(), wire[0])?;
            return Ok(Some(patch));
        }
    }
    rewrite_kernel_conv_in_oihw(ctx, model, node, name, conv)
}

fn rewire_sdpa_metal(model: &mut TypedModel) -> TractResult<()> {
    Rewriter::default()
        .with_rule_for("cast-sdpa-mask-to-query-dt", cast_sdpa_mask_to_query_dt)
        .with_rule_for("flatten-unfused-sdpa", flatten_unfused_sdpa)
        .rewrite(&(), model)
}

impl MetalGemmImplKind {
    pub fn variants() -> Vec<MetalGemmImplKind> {
        vec![Self::Mlx, Self::Mfa, Self::Ggml, Self::Mpp]
    }

    pub fn variants_str() -> Vec<&'static str> {
        Self::variants().into_iter().map(|it| it.to_str()).collect()
    }

    pub fn to_str(&self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Mfa => "mfa",
            Self::Ggml => "ggml",
            Self::Mpp => "mpp",
        }
    }
}

#[derive(Debug, Default)]
pub struct MetalTransform {
    pub gemm_impl: Option<MetalGemmImplKind>,
}

impl ModelTransform for MetalTransform {
    fn name(&self) -> StaticName {
        "metal-transform".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        // The pool translators live in `kernels::nn::pool`, which nothing else calls
        // into; without a reference the linker drops the module and with it the
        // inventory registrations.
        crate::kernels::nn::pool::link_translators();

        self.transform_up_to_phase(model, usize::MAX)?;
        // Folding constants evaluates device ops on this thread's stream. A model served from
        // other threads, each on a stream of its own, must find those constants written.
        with_metal_stream(|stream| stream.wait_until_completed())
    }
}

impl FromStr for MetalTransform {
    type Err = TractError;
    fn from_str(str: &str) -> TractResult<Self> {
        let gemm_impl = match str {
            "mlx" => Some(MetalGemmImplKind::Mlx),
            "ggml" => Some(MetalGemmImplKind::Ggml),
            "mfa" => Some(MetalGemmImplKind::Mfa),
            "mpp" => Some(MetalGemmImplKind::Mpp),
            "" => None,
            _ => bail!("Unknown backend"),
        };
        Ok(MetalTransform { gemm_impl })
    }
}

/// Layout costs on Metal: dense convolutions and depthwise convolutions of 16 channels or more run several times
/// faster NHWC, depthwise convolutions of fewer channels NCHW.
const METAL_LAYOUT_COSTS: tract_core::optim::cnn_layout::mincut::LayoutCosts =
    tract_core::optim::cnn_layout::mincut::LayoutCosts {
        depthwise: tract_core::optim::cnn_layout::mincut::DepthwisePreference::NhwcFrom(16),
        nhwc_pin: Some(rewrite_rules::nhwc_conv),
        depthwise_other: 4.0,
        dense_nhwc: 0.25,
        ..tract_core::optim::cnn_layout::mincut::LayoutCosts::CPU
    };

impl MetalTransform {
    pub fn transform_up_to_phase(
        &self,
        model: &mut TypedModel,
        stop_at_phase: usize,
    ) -> TractResult<()> {
        // Init Metal Context if not done previously
        try_metal_context()?;
        Rewriter::default()
            .with_rule_for("rewrite_conv_1d_for_nhwc", rewrite_rules::rewrite_conv_1d_for_nhwc)
            .rewrite(&(), model)?;
        tract_core::optim::cnn_layout::plan_with(
            model,
            tract_core::optim::cnn_layout::CnnLayout::Mincut,
            &METAL_LAYOUT_COSTS,
        )?;

        rewire_sdpa_metal(model)?;
        Rewriter::default()
            .with_rule_for(
                "deconv_as_matmul",
                tract_gpu::rewrite_rules::deconv_as_matmul::deconv_as_matmul,
            )
            .with_rule_for("lower_moe_ffn", crate::kernels::routing::lower_moe_ffn)
            .rewrite(&(), model)?;
        rewrite_einsum_to_prefix_matmul(model, PrefixMatMulTarget::Device)?;
        if stop_at_phase == 0 {
            return Ok(());
        }

        Rewriter::<MetalTransform>::default()
            .with_rule_for("untranspose-matmul-output", rewrite_rules::untranspose_matmul_output)
            .with_rule_for("add-broadcast-pre-matmul", rewrite_rules::add_broadcast_pre_matmul)
            .rewrite(self, model)?;

        Rewriter::default()
            .with_rule_for("rewrite_conv_kernel_metal", rewrite_conv_kernel_metal)
            .with_rule_for(
                "align_implicit_gemm_channels",
                rewrite_rules::align_implicit_gemm_channels,
            )
            .with_rule_for("rewrite_conv_with_n_axis", rewrite_conv_with_n_axis)
            .with_rule_for("rewrite_kernel_deconv_in_oihw", rewrite_kernel_deconv_in_oihw)
            .with_rule_for(
                "drop_unit_axes_of_scaled_masked_softmax",
                drop_unit_axes_of_scaled_masked_softmax,
            )
            .with_rule_for("fuse_rms_norm_scale", fuse_rms_norm_scale)
            .with_rule_for("fuse_layer_norm_affine", fuse_layer_norm_affine)
            .with_rule_for("fuse_rms_norm_split_scale", fuse_rms_norm_split_scale)
            .with_rule_for("remove_rms_norm_cast", remove_rms_norm_cast)
            .with_rule_for("fuse_scaled_rms_norm_in_cast", fuse_scaled_rms_norm_in_cast)
            .with_rule_for("fuse_scaled_rms_norm_out_cast", fuse_scaled_rms_norm_out_cast)
            .with_rule_for("split_multi_axis_reduce", split_multi_axis_reduce)
            .with_rule_for(
                "fold_gdn_beta_sigmoid",
                tract_gpu::rewrite_rules::fold_gdn_beta_sigmoid::fold_gdn_beta_sigmoid,
            )
            .with_rule_for("nearest_upsample_to_broadcast", rewrite_nearest_upsample_to_broadcast)
            .with_rule_for("float_gather_nd_indices", float_gather_nd_indices)
            .rewrite(&(), model)?;

        if stop_at_phase == 1 {
            return Ok(());
        }

        *model = self.translate_model(model)?;

        if stop_at_phase == 2 {
            return Ok(());
        }

        Rewriter::default()
            .with_rule_for("fuse_guided_upsample", rewrite_rules::fuse_guided_upsample)
            .rewrite(&(), model)?;

        // After elementwise fusion: only residual adds that stayed standalone
        // dispatches are worth absorbing into their norm consumer.
        Rewriter::default()
            .with_rule_for("fuse_rms_norm_residual", fuse_rms_norm_residual)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_move_axis", rewrite_rules::fuse_move_axis)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_window_into_gemm", rewrite_rules::fuse_window_into_gemm)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_axis_op", rewrite_rules::fuse_axis_op)
            .rewrite(&(), model)?;

        rewire_syncs(model)?;
        Rewriter::default()
            .with_rule_for("bypass-host-axis-roundtrip", bypass_host_axis_roundtrip)
            .rewrite(&(), model)?;

        Rewriter::default()
            .with_rule_for("window_kv_cache_output", window_kv_cache_output)
            .with_rule_for("window_fused_kv_cache_output", window_fused_kv_cache_output)
            .rewrite(&(), model)?;
        Ok(())
    }
}

/// Looks up the node's op TypeId in the inventory of registered `MetalOpTranslator`s.
/// Returns `Some(gpu_op)` if a translator matches and succeeds, `None` otherwise.
fn try_make_metal_op(
    source: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<Box<dyn TypedOp>>> {
    type TranslateFn = fn(&TypedModel, &TypedNode) -> TractResult<Option<Box<dyn TypedOp>>>;
    static MAP: OnceLock<HashMap<TypeId, Vec<TranslateFn>>> = OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m: HashMap<TypeId, Vec<TranslateFn>> = HashMap::new();
        for t in inventory::iter::<MetalOpTranslator> {
            m.entry(t.type_id).or_default().push(t.try_make);
        }
        m
    });

    let input_facts = source.node_input_facts(node.id)?;
    rule_if!(input_facts.iter().all(|f| is_metal_dt(f.datum_type)));

    // Copy-based ops are fully generic (no backend-specific dispatch needed).
    if let Some(op) = tract_gpu::ops::copy_based::try_make_copy_based_op(source, node)? {
        return Ok(Some(op));
    }

    if let Some(fns) = map.get(&(*node.op).type_id()) {
        for f in fns {
            if let Some(op) = f(source, node)? {
                return Ok(Some(op));
            }
        }
    }
    Ok(None)
}

tract_core::declare_knob!(
    prepare TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE,
    bool,
    false,
    "Keep plain Metal model outputs in owned GPU storage without host synchronization."
);

fn metal_model_outputs(
    source: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    outlets: TVec<OutletId>,
) -> TractResult<TVec<OutletId>> {
    if !TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE.get() {
        return sync_model_outputs_if_required(source, node, target, outlets);
    }
    outlets
        .into_iter()
        .enumerate()
        .map(|(slot, outlet)| {
            if source.outputs.contains(&OutletId::new(node.id, slot)) {
                let fact = target.outlet_fact(outlet)?.to_device_fact()?;
                let op = tract_gpu::owned_output::DeviceOwnedOutput {
                    backend_name: "Metal",
                    force_copy: fact.is_state_owned(),
                };
                Ok(target.wire_node(
                    format!("{}.device-output-{slot}", node.name),
                    op,
                    &[outlet],
                )?[0])
            } else {
                Ok(outlet)
            }
        })
        .collect()
}

impl Translate<TypedFact, Box<dyn TypedOp>, TypedFact, Box<dyn TypedOp>> for MetalTransform {
    fn translate_node(
        &self,
        source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
    ) -> TractResult<TVec<OutletId>> {
        // Special multi-node ops handled first
        let input_facts = source.node_input_facts(node.id)?;
        if let Some(op) = node.op_as::<PrefixMatMul>() {
            let facts: Vec<TypedFact> = input_facts.iter().map(|f| (*f).clone()).collect();
            if !op.transpose_c && check_matmul_in_dts(&facts) {
                let mut device_inputs =
                    sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
                let outlet_ids = convert_matmul_to_metal(
                    source,
                    node,
                    target,
                    &mut device_inputs,
                    op,
                    self.gemm_impl,
                )?;
                return metal_model_outputs(source, node, target, outlet_ids);
            }
        }
        if let Some(conv) = node.op_as::<Conv>()
            && input_facts.iter().all(|f| is_metal_dt(f.datum_type))
            && is_metal_float(input_facts[0].datum_type)
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids =
                ops::conv::wire_metal_conv(source, node, target, &device_inputs, conv)?;
            return metal_model_outputs(source, node, target, outlet_ids);
        }
        if let Some(op) = node.op_as::<GroupNorm>()
            && kernels::nn::group_norm::is_supported_dt(input_facts[0].datum_type)
            && let Some(params) = GroupNormParams::from_core(op, input_facts[0])
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let stats = GpuGroupNormStats {
                params,
                backend_name: "Metal",
                dispatch: kernels::nn::metal_group_norm_stats_dispatch,
            };
            let apply = GpuGroupNormApply {
                params,
                eps: op.eps.clone(),
                backend_name: "Metal",
                dispatch: kernels::nn::metal_group_norm_apply_dispatch,
            };
            let outlet_ids =
                wire_gpu_group_norm(target, &node.name, device_inputs[0], stats, apply)?;
            return metal_model_outputs(source, node, target, outlet_ids);
        }
        if let Some(op) = node.op_as::<Deconv>()
            && GpuDeconv::is_supported_layout(op, &input_facts)
            && is_metal_float(input_facts[0].datum_type)
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let deconv = GpuDeconv {
                op: op.clone(),
                backend_name: "Metal",
                dispatch: crate::kernels::conv::metal_deconv_launch,
            };
            let bias_add = Box::new(crate::kernels::bin_ops::metal_bin_op(Box::new(
                tract_core::ops::math::Add,
            )));
            let outlet_ids =
                wire_gpu_deconv(source, node, target, &device_inputs, deconv, bias_add)?;
            return metal_model_outputs(source, node, target, outlet_ids);
        }
        // Resize bakes its plan, so it keeps only the data input: the scales /
        // sizes input it drops is a TDim const with no device equivalent.
        if let Some(gpu_op) = crate::kernels::array::metal_resize(source, node)? {
            let mut input = mapping[&node.inputs[0]];
            if target.outlet_fact(input)?.as_device_fact().is_none() {
                input = target.wire_node(
                    format!("{}.to-device-0", node.name),
                    DeviceSync::new(DeviceSyncKind::ToDevice),
                    &[input],
                )?[0];
            }
            let outlet_ids = target.wire_node(node.name.clone(), gpu_op, &[input])?;
            return metal_model_outputs(source, node, target, outlet_ids);
        }
        // Const: inline conversion, not a GPU op
        if let Some(op) = node.op_as::<Const>()
            && is_metal_dt(op.val().datum_type())
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids =
                target.wire_node(node.name.clone(), convert_const(op)?, &device_inputs)?;
            return metal_model_outputs(source, node, target, outlet_ids);
        }

        // Single-op translation.  See the matching CUDA path for rationale:
        // pre-check the gpu_op's output_facts against the already-translated
        // target-side input shapes before wiring, so a stale Reshape (e.g.
        // after pulsification has changed an upstream axis size) falls back
        // to CPU rather than aborting the whole Metal transform.
        let target_inputs: TVec<TypedFact> = node
            .inputs
            .iter()
            .map(|i| target.outlet_fact(mapping[i]).cloned())
            .collect::<TractResult<_>>()?;
        // Mirror sync_inputs_if_required(ToDevice): wrap non-device facts as
        // device facts so the GPU op's `output_facts` sees uniform device
        // inputs, matching what it'll receive after sync nodes are wired.
        // Mixed inputs (e.g. host kv-cache + device current activation) make
        // `output_facts` bail with "Inconsistent facts", wrongly tripping CPU
        // fallback.
        let target_inputs_post_sync: TVec<TypedFact> = target_inputs
            .iter()
            .map(|f| -> TractResult<TypedFact> {
                if f.as_device_fact().is_some() {
                    Ok(f.clone())
                } else {
                    Ok(tract_gpu::fact::DeviceFact::from_host(f.clone())?.into_exotic_fact())
                }
            })
            .collect::<TractResult<_>>()?;
        let target_input_post_sync_refs: TVec<&TypedFact> =
            target_inputs_post_sync.iter().collect();
        if let Some(gpu_op) = try_make_metal_op(source, node)?
            && gpu_op.output_facts(&target_input_post_sync_refs).is_ok()
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids = target.wire_node(node.name.clone(), gpu_op, &device_inputs)?;
            metal_model_outputs(source, node, target, outlet_ids)
        } else {
            let cpu_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToHost)?;
            target.wire_node(&node.name, node.op.clone(), &cpu_inputs)
        }
    }
}

pub(crate) fn metal_cast_new(to: DatumType) -> Option<tract_gpu::ops::cast::GpuCast> {
    tract_gpu::ops::cast::GpuCast::new(
        to,
        "Metal",
        kernels::array::metal_cast_dispatch,
        kernels::array::Cast::is_supported_dt,
    )
}

fn check_matmul_in_dts(in_facts: &[TypedFact]) -> bool {
    let mut in_facts = in_facts.to_vec();
    if let Some(ix) = mixed_bf16_operand(&in_facts) {
        in_facts[ix] = TypedFact { datum_type: DatumType::F32, ..in_facts[ix].without_value() };
    }
    MlxGemm.is_supported_dts(&in_facts)
        || MfaGemm.is_supported_dts(&in_facts)
        || GgmlGemm.is_supported_dts(&in_facts)
        || GgmlGemm.is_supported_dts(&[in_facts[1].clone(), in_facts[0].clone()])
}

/// The bf16 operand of a product whose other operand is not plain bf16 (f32, f16, or
/// block-quantized weights). No Metal GEMM mixes bf16 with another type, so that operand
/// goes up to f32.
fn mixed_bf16_operand(facts: &[TypedFact]) -> Option<usize> {
    (0..2).find(|&ix| {
        facts[ix].is_plain()
            && kernels::is_metal_bf16(facts[ix].datum_type)
            && (facts[1 - ix].datum_type != DatumType::BF16 || !facts[1 - ix].is_plain())
    })
}

fn is_input_broadcast(facts: TVec<&TypedFact>) -> bool {
    let rank = facts[0].rank();
    rank > 2
        && facts[1].rank() == rank
        && rewrite_rules::is_ggml_batch_broadcast(
            &facts[0].shape.dims()[..rank - 2],
            &facts[1].shape.dims()[..rank - 2],
        )
}

pub fn resolve_gemm_impl(
    gemm_impl: Option<MetalGemmImplKind>,
    input_facts: TVec<&TypedFact>,
) -> TractResult<MetalGemmImplKind> {
    if let Some(gemm) = gemm_impl {
        Ok(gemm)
    } else if ggml_quant_of_fact(input_facts[0]).is_some()
        || ggml_quant_of_fact(input_facts[1]).is_some()
        || input_facts[0].datum_type != input_facts[1].datum_type
        || is_input_broadcast(input_facts)
    {
        Ok(MetalGemmImplKind::Ggml)
    } else if MppGemm::is_available() {
        Ok(MetalGemmImplKind::Mpp)
    } else {
        Ok(MetalGemmImplKind::Mlx)
    }
}

fn convert_matmul_to_metal(
    model: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    inputs: &mut [OutletId],
    op: &PrefixMatMul,
    gemm_impl: Option<MetalGemmImplKind>,
) -> TractResult<TVec<OutletId>> {
    let mut owned_facts: TVec<TypedFact> =
        model.node_input_facts(node.id)?.iter().map(|f| (*f).clone()).collect();

    // The metal GEMMs accumulate in their input dtype, so a matmul asking for a wider
    // `compute_dt` than its inputs must have them cast up: an SDPA scores matmul is
    // wired f32 precisely because its f16 products can leave f16 range, and a f16 GEMM
    // would saturate them to inf.
    if let Some(acc) = op.compute_dt {
        for i in 0..2 {
            let dt = owned_facts[i].datum_type;
            if dt.is_float() && acc.is_float() && dt.size_of() < acc.size_of() {
                inputs[i] = target.wire_node(
                    format!("{}.cast_acc_{i}", node.name),
                    metal_cast_new(acc).with_context(|| format!("No metal cast to {acc:?}"))?,
                    &[inputs[i]],
                )?[0];
                owned_facts[i] = owned_facts[i].without_value();
                owned_facts[i] = TypedFact { datum_type: acc, ..owned_facts[i].without_value() };
            }
        }
    }
    if let Some(ix) = mixed_bf16_operand(&owned_facts) {
        inputs[ix] = target.wire_node(
            format!("{}.cast_bf16_{ix}", node.name),
            metal_cast_new(DatumType::F32).context("No metal cast to F32")?,
            &[inputs[ix]],
        )?[0];
        owned_facts[ix] = owned_facts[ix].without_value();
        owned_facts[ix] =
            TypedFact { datum_type: DatumType::F32, ..owned_facts[ix].without_value() };
    }

    let resolved_gemm_impl = resolve_gemm_impl(gemm_impl, owned_facts.iter().collect())?;
    // The ggml kernels, which take broadcast batches, have no bf16 variant.
    if matches!(resolved_gemm_impl, MetalGemmImplKind::Ggml) {
        for ix in 0..2 {
            if owned_facts[ix].is_plain() && owned_facts[ix].datum_type == DatumType::BF16 {
                inputs[ix] = target.wire_node(
                    format!("{}.cast_bf16_{ix}", node.name),
                    metal_cast_new(DatumType::F32).context("No metal cast to F32")?,
                    &[inputs[ix]],
                )?[0];
                owned_facts[ix] = owned_facts[ix].without_value();
                owned_facts[ix] =
                    TypedFact { datum_type: DatumType::F32, ..owned_facts[ix].without_value() };
            }
        }
    }
    let mut input_facts: TVec<&TypedFact> = owned_facts.iter().collect();

    if matches!(
        resolved_gemm_impl,
        MetalGemmImplKind::Mlx | MetalGemmImplKind::Mfa | MetalGemmImplKind::Mpp
    ) && (input_facts[0].datum_type != input_facts[1].datum_type)
    {
        ensure!(
            input_facts[0].datum_type == DatumType::F16
                || input_facts[1].datum_type == DatumType::F16
        );
        let inp_to_cast = if input_facts[0].datum_type == DatumType::F16 {
            &mut inputs[0]
        } else {
            &mut inputs[1]
        };
        *inp_to_cast = target.wire_node(
            node.name.clone() + ".cast_input",
            metal_cast_new(DatumType::F32).unwrap(),
            &[*inp_to_cast],
        )?[0];
    }

    let mut matmul_output = match resolved_gemm_impl {
        MetalGemmImplKind::Mlx => {
            let op = ops::MetalGemm::<MlxGemm>::new(op.transpose_a, op.transpose_b);
            target.wire_node(node.name.clone(), op, inputs)?
        }
        MetalGemmImplKind::Mpp => {
            let op = ops::MetalGemm::<MppGemm>::new(op.transpose_a, op.transpose_b);
            target.wire_node(node.name.clone(), op, inputs)?
        }
        MetalGemmImplKind::Mfa => {
            let op = ops::MetalGemm::<MfaGemm>::new(op.transpose_a, op.transpose_b);
            target.wire_node(node.name.clone(), op, inputs)?
        }
        MetalGemmImplKind::Ggml => {
            let mut swap_inputs = false;
            if !GgmlGemm.is_supported_dts(&[input_facts[0].clone(), input_facts[1].clone()])
                && GgmlGemm.is_supported_dts(&[input_facts[1].clone(), input_facts[0].clone()])
            {
                input_facts.swap(0, 1);
                inputs.swap(0, 1);
                swap_inputs = true;
            }

            let a_pos = swap_inputs as usize;
            let b_pos = 1 - swap_inputs as usize;
            if op.transpose_a {
                ensure!(
                    ggml_quant_of_fact(input_facts[a_pos]).is_none(),
                    "Cannot transpose a block-quant tensor"
                );

                let rank = input_facts[a_pos].rank();
                let perm_a_op =
                    tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
                let perm_a_name = node.name.clone() + ".perm_a";
                inputs[a_pos] = target.wire_node(perm_a_name, perm_a_op, &[inputs[a_pos]])?[0];
            }

            // The GGML kernels now consume f16 activations directly (and emit
            // f16 output via output_dt), so no f16->f32 activation upcast is
            // inserted here anymore.

            if !op.transpose_b {
                ensure!(
                    ggml_quant_of_fact(input_facts[b_pos]).is_none(),
                    "Cannot transpose a block-quant tensor"
                );

                let rank = input_facts[b_pos].rank();
                let perm_b_op =
                    tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
                let perm_b_name = node.name.clone() + ".perm_b";
                inputs[b_pos] = target.wire_node(perm_b_name, perm_b_op, &[inputs[b_pos]])?[0];
            }
            let op = ops::MetalGemm::<GgmlGemm>::new(false, true);
            let mut matmul_output = target.wire_node(node.name.clone(), op, inputs)?;

            if swap_inputs {
                let out_fact = target.outlet_fact(matmul_output[0])?;
                let rank = &out_fact
                    .exotic_fact
                    .clone()
                    .map(|fact| fact.clarify_dt_shape().unwrap().1.len())
                    .unwrap();

                let perm_out_op =
                    tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
                matmul_output = target.wire_node(
                    node.name.clone() + ".perm_out",
                    perm_out_op,
                    &matmul_output,
                )?;
            }
            matmul_output
        }
    };

    let out_fact = target.outlet_fact(matmul_output[0])?;
    let out_dt = out_fact.as_device_fact().map(|f| f.datum_type).unwrap_or(out_fact.datum_type);

    let expected_dt = model.node_output_facts(node.id)?[0].datum_type;

    if out_dt != expected_dt {
        ensure!(
            kernels::array::Cast::is_supported_dt(out_dt),
            "Matmul output type cannot be casted to expected type"
        );
        let cast_op = metal_cast_new(model.node_output_facts(node.id)?[0].datum_type).unwrap();
        matmul_output =
            target.wire_node(node.name.clone() + ".out_cast", cast_op, &matmul_output)?
    }
    Ok(matmul_output)
}

pub(crate) fn convert_const(op: &Const) -> TractResult<Const> {
    let typed_fact: TypedFact = Arc::clone(op.val()).try_into()?;
    let metal_fact = if let Some(of) = op.exotic_fact() {
        DeviceFact::from_host(typed_fact.with_exotic_fact(clone_box(of)))?
    } else {
        DeviceFact::from_host(typed_fact)?
    };

    let metal_const = op.val().clone().into_device()?.into_tensor().into_arc_tensor();
    Const::new_with_exotic_fact(metal_const, Box::new(metal_fact))
}

/// Rewrites a `Reduce` over several axes into a chain of single-axis reduces, which is
/// what `GpuReduce` accepts. Only reducers that compose per axis qualify (`Mean` does, as
/// every slice of an axis has the same size): `MeanOfSquares` over a chain is not the
/// multi-axis result.
fn split_multi_axis_reduce(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &Reduce,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.axes.len() > 1);
    use tract_core::ops::nn::Reducer::*;
    rule_if!(matches!(op.reducer, Sum | Mean | Prod | Min | Max | Any | All));
    let mut patch = TypedModelPatch::default();
    let mut wire = patch.tap_model(model, node.inputs[0])?;
    let mut axes = op.axes.clone();
    axes.sort();
    for (i, &axis) in axes.iter().rev().enumerate() {
        let single = Reduce::new(tvec![axis], op.reducer);
        wire = patch.wire_node(format!("{node_name}.axis_{i}"), single, &[wire])?[0];
    }
    patch.shunt_outside(model, node.id.into(), wire)?;
    Ok(Some(patch))
}

/// The MLX kernels read K and V through strides, so a cache feeding one may hand
/// out a window of its buffer instead of packing the live prefix every turn. A
/// sync to host packs on the way out, so a cache the application also holds is
/// served too. MFA is not here: it reads K and V packed.
///
/// Runs after `rewire_syncs`, or a cache that is also a model output would look
/// like it had no consumer but the attention.
fn window_kv_cache_output(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &tract_gpu::ops::dyn_kv_cache::GpuDynKVCache,
) -> TractResult<Option<TypedModelPatch>> {
    tract_gpu::ops::dyn_kv_cache::window_output_for(model, node, op, reads_kv_window)
}

/// `window_kv_cache_output` for a cache wrapped with axis ops fused on its input, as a
/// value row transposed into its cache ends up.
fn window_fused_kv_cache_output(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &crate::ops::MetalFusedAxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(cache = op.op.downcast_ref::<tract_gpu::ops::dyn_kv_cache::GpuDynKVCache>());
    rule_if_some!(
        cache = tract_gpu::ops::dyn_kv_cache::windowed(model, node, cache, reads_kv_window)?
    );
    let fused = crate::ops::MetalFusedAxisOp {
        grouped_axis_ops: op.grouped_axis_ops.clone(),
        op: Box::new(cache),
    };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, fused).map(Some)
}

fn reads_kv_window(succ: &TypedNode) -> bool {
    succ.op_is::<crate::kernels::matmul::mlx_sdpa::MetalMlxSdpa>()
        || succ.op_is::<tract_gpu::sync::DeviceSync>()
}

/// Keep shape-only host branches on the host when they immediately undo an upload.
fn bypass_host_axis_roundtrip(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    op: &crate::ops::MetalFusedAxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(
        op.op.downcast_ref::<DeviceSync>().is_some_and(|sync| sync.kind == DeviceSyncKind::ToHost)
    );
    rule_if!(node.inputs.len() == 1 && op.grouped_axis_ops.len() == 1);
    let upload = model.node(node.inputs[0].node);
    rule_if!(
        upload.op_as::<DeviceSync>().is_some_and(|sync| sync.kind == DeviceSyncKind::ToDevice)
    );
    let mut patch = TypedModelPatch::default();
    let mut output = patch.tap_model(model, upload.inputs[0])?;
    for (ix, axis) in op.grouped_axis_ops[0].iter().enumerate() {
        output =
            patch.wire_node(format!("{name}.host_axis_{ix}"), axis.inner.clone(), &[output])?[0];
    }
    patch.shunt_outside(model, node.id.into(), output)?;
    Ok(Some(patch))
}

/// Types Metal kernels compute on: the shared device types, and bf16 where the device compiles
/// `bfloat`. Each op's own gate still decides whether it has a kernel for the type.
/// F32, F16, or BF16 where the device compiles `bfloat`.
pub(crate) fn is_metal_float(dt: DatumType) -> bool {
    matches!(dt, DatumType::F16 | DatumType::F32) || kernels::is_metal_bf16(dt)
}

pub(crate) fn is_metal_dt(dt: DatumType) -> bool {
    DeviceTensor::is_supported_dt(dt) || crate::kernels::is_metal_bf16(dt)
}
