use std::any::TypeId;
use std::collections::HashMap;
use std::sync::OnceLock;

use crate::context::cuda_context;
use crate::ops::wire_cuda_conv;
use crate::utils::as_ggml_q_fact;
use crate::{kernels, ops, rewrite_rules};
use DatumType::{BF16, F16, F32};
use tract_core::dyn_clone::clone_box;
use tract_core::internal::*;
use tract_core::model::translator::Translate;
use tract_core::ops::cnn::conv::rewrite_kernel_conv_in_oihw;
use tract_core::ops::cnn::conv::rewrite_kernel_deconv_in_oihw;
use tract_core::ops::cnn::{
    Conv, Deconv, rewrite_conv_drop_unit_spatial_axis, rewrite_conv_with_n_axis,
};
use tract_core::ops::einsum::prefix_matmul::{
    PrefixMatMul, PrefixMatMulTarget, rewrite_einsum_to_prefix_matmul,
};
use tract_core::ops::konst::Const;

tract_core::declare_knob!(
    prepare TRACT_CUDA_FORCE_CPU,
    String,
    String::new(),
    "Comma-separated node-name substrings forced onto the CPU instead of CUDA."
);
tract_core::declare_knob!(
    prepare TRACT_CUDA_TRANSLATE_DEBUG,
    bool,
    false,
    "Log nodes that fail output-fact validation during CUDA translation."
);
use tract_core::ops::nn::{GroupNorm, Reduce, rewrite_nearest_upsample_to_broadcast};
use tract_core::transform::ModelTransform;
use tract_gpu::fact::{DeviceFact, DeviceTypedFactExt};
use tract_gpu::ops::deconv::{GpuDeconv, wire_gpu_deconv};
use tract_gpu::ops::group_norm::{
    GpuGroupNormApply, GpuGroupNormStats, GroupNormParams, wire_gpu_group_norm,
};
use tract_gpu::ops::nan_replace::GpuNanReplace;
use tract_gpu::rewrite_rules::float_gather_indices::float_gather_nd_indices;
use tract_gpu::rewrite_rules::gather_elements::read_indices_before_broadcast;
use tract_gpu::rewrite_rules::layer_norm::{
    fuse_layer_norm_affine, fuse_layer_norm_residual, remove_layer_norm_cast,
};
use tract_gpu::rewrite_rules::rewire_syncs::rewire_syncs;
use tract_gpu::rewrite_rules::rms_norm::{
    fuse_rms_norm_residual, fuse_rms_norm_scale, fuse_rms_norm_split_scale,
    fuse_scaled_rms_norm_in_cast, fuse_scaled_rms_norm_out_cast, remove_rms_norm_cast,
};
use tract_gpu::rewrite_rules::scaled_masked_softmax::drop_unit_axes_of_scaled_masked_softmax;
use tract_gpu::sync::{
    DeviceSync, DeviceSyncKind, sync_inputs_if_required, sync_model_outputs_if_required,
};
use tract_gpu::tensor::IntoDevice;
use tract_transformers::ops::sdpa::Sdpa;

/// A registered translator that can convert a core op into a CUDA GPU op.
/// Each kernel module submits one (or more) of these via [`register_cuda_op!`].
pub struct CudaOpTranslator {
    pub type_id: TypeId,
    #[allow(clippy::type_complexity)]
    pub try_make: fn(&TypedModel, &TypedNode) -> TractResult<Option<Box<dyn TypedOp>>>,
}

inventory::collect!(CudaOpTranslator);

/// Register a translator for a core op type. The closure receives `(source, node, op)`
/// where `op` is already downcast to `$op_type`. Return `Ok(Some(gpu_op))` to translate,
/// `Ok(None)` to skip.
#[macro_export]
macro_rules! register_cuda_op {
    ($op_type:ty, |$source:ident, $node:ident, $op:ident| $body:expr) => {
        inventory::submit! {
            $crate::transform::CudaOpTranslator {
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

#[derive(Debug, Default)]
pub struct CudaTransform;

impl ModelTransform for CudaTransform {
    fn name(&self) -> StaticName {
        "cuda-transform".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        self.transform_up_to_phase(model, usize::MAX)
    }
}

/// Layout costs on CUDA: the CPU constants, with the convolutions cuDNN only runs fast in NHWC pinned there, and
/// depthwise convolutions preferring NHWC, where they run a dedicated kernel instead of cuDNN.
const CUDA_LAYOUT_COSTS: tract_core::optim::cnn_layout::mincut::LayoutCosts =
    tract_core::optim::cnn_layout::mincut::LayoutCosts {
        nhwc_pin: Some(rewrite_rules::nhwc_conv),
        depthwise: tract_core::optim::cnn_layout::mincut::DepthwisePreference::Nhwc,
        depthwise_other: 4.0,
        ..tract_core::optim::cnn_layout::mincut::LayoutCosts::CPU
    };

impl CudaTransform {
    pub fn transform_up_to_phase(
        &self,
        model: &mut TypedModel,
        stop_at_phase: usize,
    ) -> TractResult<()> {
        // Init CUDA Context if not done previously
        cuda_context();
        tract_core::optim::cnn_layout::plan_with(
            model,
            tract_core::optim::cnn_layout::CnnLayout::Mincut,
            &CUDA_LAYOUT_COSTS,
        )?;

        rewire_sdpa_cuda(model)?;
        Rewriter::default()
            .with_rule_for(
                "deconv_as_matmul",
                tract_gpu::rewrite_rules::deconv_as_matmul::deconv_as_matmul,
            )
            .with_rule_for("lower_moe_ffn", kernels::routing::lower_moe_ffn)
            .rewrite(&(), model)?;
        rewrite_einsum_to_prefix_matmul(model, PrefixMatMulTarget::Device)?;
        if stop_at_phase == 0 {
            return Ok(());
        }

        Rewriter::default()
            .with_rule_for("untranspose_matmul_output", rewrite_rules::untranspose_matmul_output)
            .with_rule_for("add_broadcast_pre_matmul", rewrite_rules::add_broadcast_pre_matmul)
            .with_rule_for("rewrite_kernel_conv_in_oihw", rewrite_kernel_conv_in_oihw)
            .with_rule_for("rewrite_kernel_deconv_in_oihw", rewrite_kernel_deconv_in_oihw)
            .with_rule_for("rewrite_conv_with_n_axis", rewrite_conv_with_n_axis)
            .with_rule_for(
                "rewrite_conv_drop_unit_spatial_axis",
                rewrite_conv_drop_unit_spatial_axis,
            )
            .with_rule_for(
                "drop_unit_axes_of_scaled_masked_softmax",
                drop_unit_axes_of_scaled_masked_softmax,
            )
            .with_rule_for("nearest_upsample_to_broadcast", rewrite_nearest_upsample_to_broadcast)
            .with_rule_for("float_gather_nd_indices", float_gather_nd_indices)
            .rewrite(&(), model)?;

        Rewriter::default()
            .with_rule_for("fuse_rms_norm_scale", fuse_rms_norm_scale)
            .with_rule_for("fuse_layer_norm_affine", fuse_layer_norm_affine)
            .with_rule_for("remove_layer_norm_cast", remove_layer_norm_cast)
            .with_rule_for("fuse_rms_norm_split_scale", fuse_rms_norm_split_scale)
            .with_rule_for("remove_rms_norm_cast", remove_rms_norm_cast)
            .with_rule_for("fuse_scaled_rms_norm_in_cast", fuse_scaled_rms_norm_in_cast)
            .with_rule_for("fuse_scaled_rms_norm_out_cast", fuse_scaled_rms_norm_out_cast)
            .with_rule_for("split_multi_axis_reduce", split_multi_axis_reduce)
            .with_rule_for(
                "fold_gdn_beta_sigmoid",
                tract_gpu::rewrite_rules::fold_gdn_beta_sigmoid::fold_gdn_beta_sigmoid,
            )
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("rewrite_nhwc_kernel_to_ohwi", rewrite_rules::nhwc_kernel_to_ohwi)
            .rewrite(&(), model)?;

        if stop_at_phase == 1 {
            return Ok(());
        }

        let translated = self.translate_model(model);
        crate::with_cuda_stream(|stream| {
            stream.release_upload_staging();
            Ok(())
        })?;
        *model = translated?;

        if stop_at_phase == 2 {
            return Ok(());
        }

        Rewriter::default()
            .with_rule_for("fuse_gemm_bias", rewrite_rules::fuse_gemm_bias)
            .with_rule_for("fuse_silu_mul", rewrite_rules::fuse_silu_mul)
            .with_rule_for("fold_apply_rope_casts", rewrite_rules::fold_apply_rope_casts)
            .with_rule_for("read_indices_before_broadcast", read_indices_before_broadcast)
            .rewrite(&(), model)?;
        // After elementwise fusion: only residual adds that stayed standalone
        // dispatches are worth absorbing into their norm consumer.
        Rewriter::default()
            .with_rule_for("fuse_rms_norm_residual", fuse_rms_norm_residual)
            .with_rule_for("fuse_layer_norm_residual", fuse_layer_norm_residual)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_move_axis", rewrite_rules::fuse_move_axis)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_output_axis_op", tract_gpu::ops::fused_output::fuse_output_axis_op)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_window_into_gemm", rewrite_rules::fuse_window_into_gemm)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("fuse_axis_op", rewrite_rules::fuse_axis_op)
            .rewrite(&(), model)?;

        rewire_syncs(model)?;

        Rewriter::default()
            .with_rule_for("pad_ggml_q_weights", rewrite_rules::pad_ggml_q_weights)
            .rewrite(&(), model)?;
        Rewriter::default()
            .with_rule_for("window_kv_cache_output", window_kv_cache_output)
            .with_rule_for("window_fused_kv_cache_output", window_fused_kv_cache_output)
            .rewrite(&(), model)?;
        Ok(())
    }
}

/// Looks up the node's op TypeId in the inventory of registered `CudaOpTranslator`s.
/// Returns `Some(gpu_op)` if a translator matches and succeeds, `None` otherwise.
fn try_make_cuda_op(
    source: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<Box<dyn TypedOp>>> {
    type TranslateFn = fn(&TypedModel, &TypedNode) -> TractResult<Option<Box<dyn TypedOp>>>;
    static MAP: OnceLock<HashMap<TypeId, Vec<TranslateFn>>> = OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m: HashMap<TypeId, Vec<TranslateFn>> = HashMap::new();
        for t in inventory::iter::<CudaOpTranslator> {
            m.entry(t.type_id).or_default().push(t.try_make);
        }
        m
    });

    let input_facts = source.node_input_facts(node.id)?;
    rule_if!(input_facts.iter().all(|f| crate::kernels::is_cuda_dt(f.datum_type)));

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

fn convert_const(op: &Const) -> TractResult<Const> {
    let typed_fact: TypedFact = Arc::clone(op.val()).try_into()?;
    let cuda_fact = if let Some(of) = op.exotic_fact() {
        DeviceFact::from_host(typed_fact.with_exotic_fact(clone_box(of)))?
    } else {
        DeviceFact::from_host(typed_fact)?
    };

    let cuda_const = op.val().clone().into_device()?.into_tensor().into_arc_tensor();
    Const::new_with_exotic_fact(cuda_const, Box::new(cuda_fact))
}

pub(crate) fn cuda_cast_new(to: DatumType) -> Option<tract_gpu::ops::cast::GpuCast> {
    tract_gpu::ops::cast::GpuCast::new(
        to,
        "Cuda",
        kernels::array::cuda_cast_dispatch,
        kernels::array::Cast::is_supported_dt,
    )
}

fn cuda_mask_cast_new(to: DatumType) -> Option<tract_gpu::ops::cast::GpuCast> {
    tract_gpu::ops::cast::GpuCast::new(
        to,
        "CudaMask",
        kernels::array::cuda_mask_cast_dispatch,
        kernels::array::Cast::is_supported_dt,
    )
}

fn can_convert_to_cuda_gemm(facts: &[TypedFact]) -> bool {
    assert!(facts.len() == 2, "Ggml: Expected 2 inputs for Matmul");

    let regular_types_support = facts[0].is_plain()
        && facts[1].is_plain()
        && matches!(
            (facts[0].datum_type, facts[1].datum_type),
            (F32, F32) | (F16, F16) | (F16, F32) | (F32, BF16) | (BF16, BF16)
        );

    regular_types_support
        || (as_ggml_q_fact(&facts[1]).is_some() && matches!(facts[0].datum_type, F16 | BF16 | F32))
}

fn convert_matmul_to_cuda(
    model: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    inputs: &mut [OutletId],
    op: &PrefixMatMul,
) -> TractResult<TVec<OutletId>> {
    let mut input_facts = model.node_input_facts(node.id)?;
    // GGML kernel expects weights in second position and activations in first position
    // This avoid output transposition due to GGML column-major data expectations

    let mut swap_inputs = false;
    if !can_convert_to_cuda_gemm(&[input_facts[0].clone(), input_facts[1].clone()])
        && can_convert_to_cuda_gemm(&[input_facts[1].clone(), input_facts[0].clone()])
    {
        input_facts.swap(0, 1);
        inputs.swap(0, 1);
        swap_inputs = true;
    }

    let act_fact = input_facts[0];
    let weight_fact = input_facts[1];
    let outlets = inputs.split_at_mut(1);
    let act_outlet = &mut outlets.0[0];
    let weights_outlet = &mut outlets.1[0];

    let transpose_act = if swap_inputs { !op.transpose_b } else { op.transpose_a };
    let transpose_weight = if swap_inputs { !op.transpose_a } else { op.transpose_b };

    if transpose_act {
        let rank = act_fact.rank();
        let perm_act_op =
            tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
        let perm_act_name = node.name.clone() + ".perm_activs";
        *act_outlet = target.wire_node(perm_act_name, perm_act_op, &[*act_outlet])?[0];
    }

    if matches!(act_fact.datum_type, F16 | BF16) && as_ggml_q_fact(weight_fact).is_some() {
        let in_cast_op = cuda_cast_new(DatumType::F32).unwrap();
        *act_outlet =
            target.wire_node(node.name.clone() + ".in_cast", in_cast_op, &[*act_outlet])?[0];
    } else if act_fact.datum_type == DatumType::F16 && weight_fact.datum_type == DatumType::F32 {
        let in_cast_op = cuda_cast_new(DatumType::F16).unwrap();
        *weights_outlet =
            target.wire_node(node.name.clone() + ".in_cast", in_cast_op, &[*weights_outlet])?[0];
    } else if act_fact.datum_type == DatumType::F32 && weight_fact.datum_type == DatumType::BF16 {
        let in_cast_op = cuda_cast_new(DatumType::F32).unwrap();
        *weights_outlet =
            target.wire_node(node.name.clone() + ".in_cast", in_cast_op, &[*weights_outlet])?[0];
    } else if act_fact.datum_type == DatumType::BF16
        && model.node_output_facts(node.id)?[0].datum_type != DatumType::BF16
    {
        // A wider declared output must not see the product rounded to bf16 first.
        for (outlet, suffix) in
            [(&mut *act_outlet, ".in_cast_a"), (&mut *weights_outlet, ".in_cast_w")]
        {
            let cast = cuda_cast_new(DatumType::F32).unwrap();
            *outlet = target.wire_node(node.name.clone() + suffix, cast, &[*outlet])?[0];
        }
    }

    if !transpose_weight {
        ensure!(as_ggml_q_fact(weight_fact).is_none(), "Cannot transpose a block-quant tensor");

        let rank = weight_fact.rank();
        let perm_weights_op =
            tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
        let perm_weights_name = node.name.clone() + ".perm_weights";
        *weights_outlet =
            target.wire_node(perm_weights_name, perm_weights_op, &[*weights_outlet])?[0];
    }

    if as_ggml_q_fact(weight_fact).is_some() {
        let device_fact = target.outlet_fact(*act_outlet)?.to_device_fact()?;
        let quant_op = ops::CudaGgmlQuantQ81::new(device_fact.shape.clone())?;
        *act_outlet =
            target.wire_node(node.name.clone() + ".quant_activs", quant_op, &[*act_outlet])?[0];
    }
    let mut matmul_output =
        target.wire_node(node.name.clone(), *Box::new(ops::CudaGgmlGemm), inputs)?;

    if swap_inputs {
        let out_fact = target.outlet_fact(matmul_output[0])?;
        let rank = &out_fact
            .exotic_fact
            .clone()
            .map(|fact| fact.clarify_dt_shape().unwrap().1.len())
            .unwrap();

        let perm_out_op =
            tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Move(rank - 2, rank - 1));
        matmul_output =
            target.wire_node(node.name.clone() + ".perm_out", perm_out_op, &matmul_output)?;
    }

    let out_fact = target.outlet_fact(matmul_output[0])?;
    let out_dt = out_fact.as_device_fact().map(|f| f.datum_type).unwrap_or(out_fact.datum_type);

    let expected_dt = model.node_output_facts(node.id)?[0].datum_type;
    if out_dt != expected_dt {
        ensure!(
            kernels::array::Cast::is_supported_dt(out_dt),
            "Matmul output type cannot be casted to expected type"
        );
        let cast_op = cuda_cast_new(model.node_output_facts(node.id)?[0].datum_type).unwrap();
        matmul_output =
            target.wire_node(node.name.clone() + ".out_cast", cast_op, &matmul_output)?
    }
    Ok(matmul_output)
}

/// Shapes `CudaFlashAttention` takes: three or four inputs, rank 3 or 4 Q/K/V, K and V alike,
/// and a head dim the kernel is instantiated for (see `CudaFlashAttn::padded_head_dim`).
/// Everything else is exploded into primitives by `flatten_unfused_sdpa` instead.
fn cuda_flash_attn_supported(facts: &[&TypedFact], op: &Sdpa) -> bool {
    if !matches!(facts.len(), 3 | 4) {
        return false;
    }
    let [qf, kf, vf] = [facts[0], facts[1], facts[2]];
    if kf.datum_type() != vf.datum_type() || kf.shape != vf.shape {
        return false;
    }
    if [qf, kf, vf].iter().any(|f| !matches!(f.rank(), 3 | 4)) {
        return false;
    }
    let masked_or_causal = facts.len() == 4 || op.is_causal;
    kf.shape[kf.rank() - 1].to_usize().is_ok_and(|head_dim| {
        kernels::flash_attn::CudaFlashAttn::padded_head_dim(head_dim, masked_or_causal).is_some()
    })
}

/// Explode the `Sdpa` nodes the fused kernel cannot take into primitives, so an unsupported
/// head dim runs on the generic path rather than aborting the whole CUDA translation. The
/// metal transform carries the same rule.
fn flatten_unfused_sdpa(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &Sdpa,
) -> TractResult<Option<TypedModelPatch>> {
    if cuda_flash_attn_supported(&model.node_input_facts(node.id)?, op) {
        Ok(None)
    } else {
        op.patch_sdpa(model, node)
    }
}

fn rewire_sdpa_cuda(model: &mut TypedModel) -> TractResult<()> {
    Rewriter::default()
        .with_rule_for("flatten-unfused-sdpa", flatten_unfused_sdpa)
        .rewrite(&(), model)
}

fn convert_sdpa_to_cuda_flash_attn(
    model: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    inputs: &mut [OutletId],
    op: &Sdpa,
) -> TractResult<TVec<OutletId>> {
    let facts = model.node_input_facts(node.id)?;
    ensure!(
        cuda_flash_attn_supported(&facts, op),
        "Sdpa shape the flash-attention kernel cannot take"
    );

    let [qf, kf, vf] = [facts[0], facts[1], facts[2]];

    let mask_fact = if facts.len() == 4 { Some(facts[3]) } else { None };

    let (q, k, v, m_opt) = match &mut inputs[..] {
        [q, k, v, m, ..] => (q, k, v, Some(m)),
        [q, k, v] => (q, k, v, None),
        _ => bail!("unexpected number of inputs"),
    };

    fn name(base: &str, suffix: &str) -> String {
        format!("{base}{suffix}")
    }

    fn mut_cast(
        target: &mut TypedModel,
        node_name: &str,
        dst: &mut OutletId,
        have: DatumType,
        want: DatumType,
        suffix: &str,
    ) -> TractResult<()> {
        if have != want {
            *dst =
                target.wire_node(name(node_name, suffix), cuda_cast_new(want).unwrap(), &[*dst])?
                    [0];
        }
        Ok(())
    }

    fn add_head_axis_if_rank3(
        target: &mut TypedModel,
        node_name: &str,
        dst: &mut OutletId,
        fact: &TypedFact,
        suffix: &str,
    ) -> TractResult<bool> {
        if fact.rank() == 3 {
            let ax = tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Add(1));
            *dst = target.wire_node(name(node_name, suffix), ax, &[*dst])?[0];
            Ok(true)
        } else {
            ensure!(fact.rank() == 4, "Q/K/V must be rank 3 or 4");
            Ok(false)
        }
    }

    // ----- casts
    let q_dt = qf.datum_type().unwrap();
    let kv_dt = kf.datum_type().unwrap();
    let attn_dt = if q_dt == kv_dt && kernels::flash_attn::CudaFlashAttn::is_supported_dt(q_dt) {
        q_dt
    } else {
        DatumType::F16
    };
    mut_cast(target, &node.name, k, kv_dt, attn_dt, ".cast_k")?;
    mut_cast(target, &node.name, v, kv_dt, attn_dt, ".cast_v")?;
    mut_cast(target, &node.name, q, q_dt, attn_dt, ".cast_q")?;

    // ----- rank normalize
    let mut added_head_axis = false;
    added_head_axis |= add_head_axis_if_rank3(target, &node.name, q, qf, ".reshape_q")?;
    added_head_axis |= add_head_axis_if_rank3(target, &node.name, k, kf, ".reshape_k")?;
    added_head_axis |= add_head_axis_if_rank3(target, &node.name, v, vf, ".reshape_v")?;

    let out_dim = kf.shape[kf.rank() - 1].to_i64()?;

    // ----- mask: cast & reshape
    if let Some(mf) = mask_fact {
        let m = m_opt.unwrap();
        if mf.datum_type().unwrap() != attn_dt {
            let cast = cuda_mask_cast_new(attn_dt).unwrap();
            *m = target.wire_node(name(&node.name, ".cast_m"), cast, &[*m])?[0];
        }
        if mf.rank() != 4 {
            let ax = tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Add(1));
            *m = target.wire_node(name(&node.name, ".reshape_m"), ax, &[*m])?[0];
        }
    }

    // ----- scale & op
    let scale = op
        .scale
        .as_ref()
        .map(|s| *s.try_as_plain_ram().unwrap().to_scalar::<f32>().unwrap())
        .unwrap_or(1.0 / (out_dim as f32).sqrt());
    let sdpa = ops::CudaFlashAttention::new(scale, op.is_causal);

    let mut out = target.wire_node(node.name.clone(), sdpa, inputs)?;

    if added_head_axis {
        out = target.wire_node(
            name(&node.name, ".reshape_out"),
            tract_gpu::ops::change_axes::GpuAxisOp::new(AxisOp::Rm(1)),
            &out,
        )?;
    }

    if q_dt != attn_dt {
        out =
            target.wire_node(name(&node.name, ".cast_out"), cuda_cast_new(q_dt).unwrap(), &out)?;
    }

    Ok(out)
}

impl Translate<TypedFact, Box<dyn TypedOp>, TypedFact, Box<dyn TypedOp>> for CudaTransform {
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
            if !op.transpose_c
                && (can_convert_to_cuda_gemm(&facts)
                    || can_convert_to_cuda_gemm(&[facts[1].clone(), facts[0].clone()]))
            {
                let mut device_inputs =
                    sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
                let outlet_ids =
                    convert_matmul_to_cuda(source, node, target, &mut device_inputs, op)?;
                return sync_model_outputs_if_required(source, node, target, outlet_ids);
            }
        }
        if let Some(op) = node.op_as::<Sdpa>()
            && cuda_flash_attn_supported(&input_facts, op)
        {
            let mut device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids =
                convert_sdpa_to_cuda_flash_attn(source, node, target, &mut device_inputs, op)?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        if let Some(conv) = node.op_as::<Conv>()
            && input_facts.iter().all(|f| crate::kernels::is_cuda_dt(f.datum_type))
            && matches!(input_facts[0].datum_type, F16 | BF16 | F32)
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids = wire_cuda_conv(source, node, target, &device_inputs, conv)?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        if let Some(op) = node.op_as::<GroupNorm>()
            && crate::kernels::nn::is_group_norm_supported_dt(input_facts[0].datum_type)
            && let Some(params) = GroupNormParams::from_core(op, input_facts[0])
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let stats = GpuGroupNormStats {
                params,
                backend_name: "Cuda",
                dispatch: crate::kernels::nn::cuda_group_norm_stats_dispatch,
            };
            let apply = GpuGroupNormApply {
                params,
                eps: op.eps.clone(),
                backend_name: "Cuda",
                dispatch: crate::kernels::nn::cuda_group_norm_apply_dispatch,
            };
            let outlet_ids =
                wire_gpu_group_norm(target, &node.name, device_inputs[0], stats, apply)?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        // Resize bakes its plan, so it keeps only the data input: the scales /
        // sizes input it drops is a TDim const with no device equivalent.
        if let Some(gpu_op) = crate::kernels::array::cuda_resize(source, node)? {
            let mut input = mapping[&node.inputs[0]];
            if target.outlet_fact(input)?.as_device_fact().is_none() {
                input = target.wire_node(
                    format!("{}.to-device-0", node.name),
                    DeviceSync::new(DeviceSyncKind::ToDevice),
                    &[input],
                )?[0];
            }
            let outlet_ids = target.wire_node(node.name.clone(), gpu_op, &[input])?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        if let Some(op) = node.op_as::<Deconv>()
            && GpuDeconv::is_supported_layout(op, &input_facts)
            && matches!(input_facts[0].datum_type, F16 | BF16 | F32)
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let deconv = GpuDeconv {
                op: op.clone(),
                backend_name: "Cuda",
                dispatch: crate::kernels::deconv::cuda_deconv_launch,
            };
            let bias_add =
                Box::new(crate::kernels::binary::cuda_bin_op(Box::new(tract_core::ops::math::Add)));
            let outlet_ids =
                wire_gpu_deconv(source, node, target, &device_inputs, deconv, bias_add)?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        // Only `x` goes to the device: the IsNan condition is left unused.
        if let Some(value) = crate::kernels::nn::nan_replace_fill(source, node)? {
            let mut input = mapping[&node.inputs[2]];
            if target.outlet_fact(input)?.as_device_fact().is_none() {
                input = target.wire_node(
                    format!("{}.to-device-0", node.name),
                    DeviceSync::new(DeviceSyncKind::ToDevice),
                    &[input],
                )?[0];
            }
            let op =
                GpuNanReplace::new(value, "Cuda", crate::kernels::nn::cuda_nan_replace_dispatch);
            let outlet_ids = target.wire_node(node.name.clone(), op, &[input])?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }
        // Const: inline conversion, not a GPU op
        if let Some(op) = node.op_as::<Const>()
            && crate::kernels::is_cuda_dt(op.val().datum_type())
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids =
                target.wire_node(node.name.clone(), convert_const(op)?, &device_inputs)?;
            return sync_model_outputs_if_required(source, node, target, outlet_ids);
        }

        // Single-op translation.  Pre-check that the gpu_op accepts the
        // already-translated target-side input facts: some translators
        // (notably the AxisOp path: GpuAxisOp can carry a `Reshape(from,
        // to)` whose dims were synthesised from the source shape, but an
        // upstream node may have been translated into a different shape
        // — e.g. pulsification of an upstream matmul producing a smaller
        // axis).  Without the pre-check, those stale reshapes pass
        // try_make_cuda_op and then bail inside `wire_node`'s output_facts
        // call, aborting the entire CUDA transform.  Fall back to the CPU
        // op so the model stays runnable.
        // Snapshot target-side input facts before any further mutation; clone
        // out so we release the borrow on `target` before wiring below.
        let target_inputs: TVec<TypedFact> = node
            .inputs
            .iter()
            .map(|i| target.outlet_fact(mapping[i]).cloned())
            .collect::<TractResult<_>>()?;
        // Mirror what `sync_inputs_if_required(ToDevice)` will do at wire time:
        // wrap any non-device input as a device fact so the GPU op's
        // `output_facts` sees the same uniform device-fact inputs it will get
        // after sync nodes are inserted.  Without this, mixed host/device
        // inputs (e.g. an LLM kv-cache concat: host past + device current) make
        // `output_facts` bail with "Inconsistent facts", wrongly tripping the
        // CPU fallback.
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
        let force_cpu = TRACT_CUDA_FORCE_CPU
            .get()
            .split(',')
            .any(|pat| !pat.is_empty() && node.name.contains(pat));
        let maybe_gpu_op = if force_cpu { None } else { try_make_cuda_op(source, node)? };
        if let Some(ref op) = maybe_gpu_op
            && TRACT_CUDA_TRANSLATE_DEBUG.get()
            && let Err(e) = op.output_facts(&target_input_post_sync_refs)
        {
            eprintln!(
                "cuda-translate-fallback: {} ({}) inputs={:?} -> {e:?}",
                node.name,
                op.name(),
                target_inputs_post_sync,
            );
        }
        if let Some(gpu_op) = maybe_gpu_op
            && gpu_op.output_facts(&target_input_post_sync_refs).is_ok()
        {
            let device_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
            let outlet_ids = target.wire_node(node.name.clone(), gpu_op, &device_inputs)?;
            sync_model_outputs_if_required(source, node, target, outlet_ids)
        } else {
            let cpu_inputs =
                sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToHost)?;
            target.wire_node(&node.name, node.op.clone(), &cpu_inputs)
        }
    }
}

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
    // Reduce axes from highest to lowest so indices stay valid
    let mut axes = op.axes.clone();
    axes.sort();
    for (i, &axis) in axes.iter().rev().enumerate() {
        let single = Reduce::new(tvec![axis], op.reducer);
        wire = patch.wire_node(format!("{node_name}.axis_{i}"), single, &[wire])?[0];
    }
    patch.shunt_outside(model, node.id.into(), wire)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_prefix_matmul_transform_f32_f16() -> TractResult<()> {
        let mut model = TypedModel::default();
        let (b, m, k, n) = (1, 16, 128, 32);

        let a_fact = TypedFact::dt_shape(DatumType::F32, [b, m, k]);
        let b_fact = TypedFact::dt_shape(DatumType::F16, [b, k, n]);

        let source_a = model.add_source("a", a_fact)?;
        let source_b = model.add_source("b", b_fact)?;

        let op = PrefixMatMul {
            transpose_a: false,
            transpose_b: false,
            transpose_c: false,
            compute_dt: Some(DatumType::F32),
        };

        let matmul_out = model.wire_node("matmul", op, &[source_a, source_b])?;
        model.select_output_outlets(&matmul_out)?;

        let tensor_a = Tensor::zero::<f32>(&[b, m, k])?;
        let tensor_b = Tensor::zero::<f16>(&[b, k, n])?;
        let inputs = tvec!(tensor_a.into(), tensor_b.into());

        let transform = CudaTransform;
        transform.transform(&mut model)?;

        let cuda_runnable = model.into_runnable()?;
        let _ = cuda_runnable.run(inputs)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_transformers::ops::dyn_kv_cache::DynKeyValueCache;

    /// The relative positions of an attention, bucketed on the device, stay there until their
    /// gather, although the ONNX loader casts them to TDim and a branch of an `If` passes them.
    #[test]
    fn relative_positions_stay_on_the_device() -> TractResult<()> {
        use tract_core::ops::array::{GatherElements, MultiBroadcastTo};
        use tract_core::ops::cast::cast;
        use tract_core::ops::identity::Identity;
        use tract_core::ops::logic::IfThenElse;
        use tract_core::ops::math::{add, max, min, neg};
        for dt in [f32::datum_type(), f16::datum_type()] {
            let mut model = TypedModel::default();
            let s = model.symbols.sym("S");
            let scores = model.add_source("scores", dt.fact(dims!(1, 4, s, 8)))?;
            let distances = model.add_source("distances", dt.fact(dims!(1, 1, s, s)))?;
            let buckets = model.wire_node("buckets", add(), &[distances, distances])?;
            let ids = model.wire_node("cast", cast(TDim::datum_type()), &buckets)?[0];
            let mut branch = TypedModel { symbols: model.symbols.clone(), ..TypedModel::default() };
            let same = branch.add_source("ids", model.outlet_fact(ids)?.clone())?;
            let same = branch.wire_node("identity.0", Identity, &[same])?;
            let same = branch.wire_node("identity.1", Identity, &same)?;
            branch.select_output_outlets(&same)?;
            let either = IfThenElse {
                then_body: branch.clone(),
                then_input_mapping: vec![1],
                else_body: branch,
                else_input_mapping: vec![1],
            };
            let known = model.add_const("known", tensor0(true))?;
            let ids = model.wire_node("if", either, &[known, ids])?;
            let mut ids = model.wire_node("neg", neg(), &ids)?[0];
            for (name, op, value) in [("add", add(), 4), ("max", max(), 0), ("min", min(), 7)] {
                let value = tensor0(value.to_dim()).broadcast_into_rank(4)?;
                let value = model.add_const(format!("{name}.value"), value)?;
                ids = model.wire_node(name, op, &[ids, value])?[0];
            }
            let shape = dims!(1, 4, s, s);
            let ids = model.wire_node("expand", MultiBroadcastTo { shape }, &[ids])?[0];
            let output = model.wire_node("gather", GatherElements::new(3), &[scores, ids])?;
            model.select_output_outlets(&output)?;
            let input = |shape: &[usize], value: fn(usize) -> f32| -> TractResult<TValue> {
                let values: Vec<f32> = (0..shape.iter().product()).map(value).collect();
                Ok(Tensor::from_shape(shape, &values)?.cast_to_dt(dt)?.into_owned().into_tvalue())
            };
            let inputs = tvec!(
                input(&[1, 4, 5, 8], |i| i as f32)?,
                input(&[1, 1, 5, 5], |i| i as f32 % 7. - 3.)?
            );
            let expected = model.clone().into_runnable()?.run(inputs.clone())?;
            let mut model = model.into_decluttered()?;
            CudaTransform.transform(&mut model)?;
            let gather = model
                .nodes
                .iter()
                .find_map(|n| n.op_as::<tract_gpu::ops::gather_elements::GpuGatherElements>());
            ensure!(gather.is_some_and(|op| op.indices_shape.is_some()), "{model}");
            for node in &model.nodes {
                if let Some(sync) = node.op_as::<DeviceSync>() {
                    match sync.kind {
                        DeviceSyncKind::ToDevice => {
                            ensure!(model.input_outlets()?.contains(&node.inputs[0]), "{model}");
                        }
                        DeviceSyncKind::ToHost => {
                            ensure!(model.output_outlets()?.contains(&node.id.into()), "{model}");
                        }
                    }
                }
            }
            let found = model.into_runnable()?.run(inputs)?;
            found[0].close_enough(&expected[0], Approximation::Exact)?;
        }
        Ok(())
    }

    /// The lowest f32 number in a mask is out of reach of the f16 the attention runs in. The rows it
    /// fills must not give NaN, and the others must ignore the keys it masks.
    #[test]
    fn a_finite_mask_value_gives_no_nan() -> TractResult<()> {
        let (s, d, kept) = (70, 64, 40);
        let mut model = TypedModel::default();
        let (mut inputs, mut values) = (tvec!(), tvec!());
        for (ix, name) in ["q", "k", "v"].into_iter().enumerate() {
            inputs.push(model.add_source(name, f32::fact([1, 2, s, d]))?);
            let ramp = (0..2 * s * d).map(|i| ((i * 7 + ix) % 23) as f32 / 8. - 1.4);
            let ramp = Tensor::from_shape(&[1, 2, s, d], &ramp.collect::<Vec<_>>())?;
            values.push(ramp.into_tvalue());
        }
        inputs.push(model.add_source("mask", f32::fact([1, 1, s, s]))?);
        let mask = (0..s * s).map(|i| if i / s < kept && i % s < kept { 0. } else { f32::MIN });
        let mask = Tensor::from_shape(&[1, 1, s, s], &mask.collect::<Vec<_>>())?;
        values.push(mask.into_tvalue());
        let scale = Some(tensor0(0.125f32));
        let op = Sdpa { scale, out_dt: F32, compute_dt: Some(F32), is_causal: false };
        let output = model.wire_node("attention", op, &inputs)?;
        model.select_output_outlets(&output)?;

        let expected = model.clone().into_runnable()?.run(values.clone())?;
        CudaTransform.transform(&mut model)?;
        assert!(model.nodes.iter().any(|n| n.op_is::<ops::CudaFlashAttention>()), "{model}");
        let found = model.into_runnable()?.run(values)?;
        assert!(found[0].try_as_plain_ram()?.as_slice::<f32>()?.iter().all(|x| x.is_finite()));
        let expected = expected[0].slice(2, 0, kept)?;
        found[0].slice(2, 0, kept)?.close_enough(&expected, Approximation::Custom(2e-3, 2e-3, 0.))
    }

    fn sdpa_model(head_dim: usize) -> TractResult<(TypedModel, TVec<TValue>)> {
        let (heads, seq) = (4usize, 32usize);
        let shape = [1, heads, seq, head_dim];
        let fact = f32::fact(shape.iter().map(|d| TDim::from(*d as i64)).collect::<TVec<_>>());
        let mut model = TypedModel::default();
        let q = model.add_source("q", fact.clone())?;
        let k = model.add_source("k", fact.clone())?;
        let v = model.add_source("v", fact.clone())?;
        let out = model.wire_node(
            "sdpa",
            Sdpa {
                scale: None,
                out_dt: f32::datum_type(),
                compute_dt: Some(f32::datum_type()),
                is_causal: false,
            },
            &[q, k, v],
        )?;
        model.select_output_outlets(&out)?;
        let mk = |seed: i64| -> TractResult<TValue> {
            let data: Vec<f32> = (0..heads * seq * head_dim)
                .map(|i| (((i as i64 * 2654435761 + seed).rem_euclid(1000)) as f32 / 1000.0) - 0.5)
                .collect();
            Ok(Tensor::from_shape(&shape, &data)?.into_tvalue())
        };
        Ok((model, tvec!(mk(1)?, mk(2)?, mk(3)?)))
    }

    /// A cache whose K (or V) feeds the flash-attention kernel may hand out a
    /// window; one whose consumer is the exploded attention may not, because
    /// those primitives read a packed tensor.
    /// With `transposed_value`, the value row comes in sequence-first and is transposed into
    /// its cache, an axis op the transform fuses into the cache node.
    fn kv_cache_sdpa_model(head_dim: usize, transposed_value: bool) -> TractResult<TypedModel> {
        let (heads, seq) = (4usize, 32usize);
        let dims = |s: &[usize]| s.iter().map(|d| TDim::from(*d as i64)).collect::<TVec<_>>();
        let q_fact = f16::fact(dims(&[1, heads, seq, head_dim]));
        let step_fact = f16::fact(dims(&[1, heads, 1, head_dim]));
        let mut model = TypedModel::default();
        let q = model.add_source("q", q_fact)?;
        let mut cached = tvec!();
        for name in ["k", "v"] {
            let src = if name == "v" && transposed_value {
                let row = model.add_source(name, f16::fact(dims(&[1, 1, heads, head_dim])))?;
                model.wire_node("v_heads", AxisOp::Move(1, 2), &[row])?[0]
            } else {
                model.add_source(name, step_fact.clone())?
            };
            cached.push(
                model.wire_node(
                    format!("{name}_cache"),
                    DynKeyValueCache {
                        name: format!("{name}_cache"),
                        axis: 2,
                        past_sequence_fact: f16::fact(dims(&[1, heads, seq - 1, head_dim])),
                        input_sequence_fact: step_fact.clone(),
                    },
                    &[src],
                )?[0],
            );
        }
        let out = model.wire_node(
            "sdpa",
            Sdpa {
                scale: None,
                out_dt: f16::datum_type(),
                compute_dt: Some(f32::datum_type()),
                is_causal: false,
            },
            &[q, cached[0], cached[1]],
        )?;
        model.select_output_outlets(&out)?;
        Ok(model)
    }

    fn caches_window_their_output(model: &TypedModel) -> Vec<bool> {
        model
            .nodes()
            .iter()
            .filter_map(|n| {
                type Cache = tract_gpu::ops::dyn_kv_cache::GpuDynKVCache;
                n.op_as::<Cache>()
                    .or_else(|| n.op_as::<ops::CudaFusedAxisOp>()?.op.downcast_ref::<Cache>())
            })
            .map(|op| op.window_output)
            .collect()
    }

    #[test]
    fn kv_cache_feeding_flash_attention_windows_its_output() -> TractResult<()> {
        let cuda = CudaTransform.transform_into(kv_cache_sdpa_model(64, false)?)?;
        let windowing = caches_window_their_output(&cuda);
        assert_eq!(windowing.len(), 2, "expected the K and V caches to survive");
        assert!(windowing.iter().all(|w| *w), "a cache feeding flash attention should window");
        Ok(())
    }

    #[test]
    fn transposed_value_cache_feeding_flash_attention_windows_its_output() -> TractResult<()> {
        let cuda = CudaTransform.transform_into(kv_cache_sdpa_model(64, true)?)?;
        let windowing = caches_window_their_output(&cuda);
        assert_eq!(windowing.len(), 2, "expected the K and V caches to survive");
        assert!(windowing.iter().all(|w| *w), "a transposed value cache should window too");
        Ok(())
    }

    #[test]
    fn kv_cache_feeding_exploded_attention_packs_its_output() -> TractResult<()> {
        let cuda = CudaTransform.transform_into(kv_cache_sdpa_model(8, false)?)?;
        let windowing = caches_window_their_output(&cuda);
        assert_eq!(windowing.len(), 2, "expected the K and V caches to survive");
        assert!(
            windowing.iter().all(|w| !*w),
            "the exploded attention reads packed tensors, so its caches must pack"
        );
        Ok(())
    }

    #[test]
    fn sdpa_at_supported_head_dim_routes_to_flash_attention() -> TractResult<()> {
        let (model, _) = sdpa_model(64)?;
        let cuda = CudaTransform.transform_into(model)?;
        assert!(
            cuda.nodes().iter().any(|n| n.op_is::<ops::CudaFlashAttention>()),
            "a head dim of 64 should reach CudaFlashAttention"
        );
        Ok(())
    }

    #[test]
    fn sdpa_at_unsupported_head_dim_explodes_and_matches_cpu() -> TractResult<()> {
        let (model, inputs) = sdpa_model(8)?;
        let expected = model.clone().into_runnable()?.run(inputs.clone())?;
        let cuda = CudaTransform.transform_into(model)?;
        assert!(
            !cuda.nodes().iter().any(|n| n.op_is::<ops::CudaFlashAttention>()),
            "a head dim of 8 must not reach CudaFlashAttention"
        );
        let found = cuda.into_runnable()?.run(inputs)?;
        found[0].close_enough(&expected[0], Approximation::Approximate)?;
        Ok(())
    }

    fn ramp(shape: &[usize]) -> TractResult<Tensor> {
        let len = shape.iter().product::<usize>();
        let values = (0..len).map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0).collect::<Vec<_>>();
        Tensor::from_shape(shape, &values)?.cast_to_dt(DatumType::BF16).map(|t| t.into_owned())
    }

    /// cuDNN refuses bf16 on the cards without bf16 tensor cores, those before 8.0.
    #[test]
    fn bf16_conv_over_a_unit_spatial_axis_runs_in_two_dimensions() -> TractResult<()> {
        if cuda_context().properties().major < 8 {
            return Ok(());
        }
        use tract_core::ops::cnn::{KernelFormat, PaddingSpec, PoolSpec};
        use tract_core::ops::nn::DataFormat;
        let mut model = TypedModel::default();
        let x = model.add_source("x", TypedFact::dt_shape(DatumType::BF16, [1, 8, 1, 6, 6]))?;
        let kernel = model.add_const("kernel", ramp(&[4, 8, 1, 3, 3])?)?;
        let bias = model.add_const("bias", ramp(&[4])?)?;
        let conv = Conv {
            pool_spec: PoolSpec {
                data_format: DataFormat::NCHW,
                kernel_shape: tvec![1, 3, 3],
                padding: PaddingSpec::Explicit(tvec![0, 1, 1], tvec![0, 1, 1]),
                dilations: None,
                strides: None,
                input_channels: 8,
                output_channels: 4,
            },
            kernel_fmt: KernelFormat::OIHW,
            group: 1,
            compute_dt: None,
            out_dt: DatumType::BF16,
            quantized: false,
        };
        let y = model.wire_node("conv", conv, &[x, kernel, bias])?;
        model.select_output_outlets(&y)?;
        let input = tvec!(ramp(&[1, 8, 1, 6, 6])?.into_tvalue());
        let expected = model.clone().into_runnable()?.run(input.clone())?;
        let cuda = CudaTransform.transform_into(model)?;
        let conv =
            cuda.nodes().iter().find(|n| n.op.name() == "CudaConv").context("no CudaConv")?;
        assert_eq!(conv.outputs[0].fact.rank(), 4, "the unit spatial axis should be dropped");
        let found = cuda.into_runnable()?.run(input)?;
        found[0].close_enough(&expected[0], Approximation::Approximate)
    }

    /// `x + 1`, then the `host*` nodes `wire_host` adds forced onto the CPU,
    /// then a sum over the last axis: run on CUDA, it must match the CPU.
    fn run_host_nodes_between_device_ops(
        wire_host: impl FnOnce(&mut TypedModel, OutletId) -> TractResult<OutletId>,
    ) -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([4, 64]))?;
        let one = model.add_const("one", rctensor2(&[[1f32]]))?;
        let a = model.wire_node("a", tract_core::ops::math::add(), &[x, one])?[0];
        let host = wire_host(&mut model, a)?;
        let sum = Reduce::new(tvec!(1), tract_core::ops::nn::Reducer::Sum);
        let b = model.wire_node("b", sum, &[host])?[0];
        model.select_output_outlets(&[b])?;

        let x = Tensor::from_shape(&[4, 64], &(0..256).map(|i| i as f32).collect::<Vec<_>>())?;
        let expected = model.clone().into_runnable()?.run(tvec!(x.clone().into_tvalue()))?;
        let scope = tract_core::knobs::KnobScope::new([("TRACT_CUDA_FORCE_CPU", "host")])?;
        let cuda = scope.enter(|| crate::CudaRuntime.prepare(model))?;
        let found = cuda.spawn()?.run(tvec!(x.into_tvalue()))?;
        found[0].close_enough(&expected[0], Approximation::Exact)
    }

    #[test]
    fn host_reshape_between_device_ops() -> TractResult<()> {
        run_host_nodes_between_device_ops(|model, wire| {
            let reshape =
                AxisOp::Reshape(0, tvec!(4.into(), 64.into()), tvec!(64.into(), 4.into()));
            Ok(model.wire_node("host_reshape", reshape, &[wire])?[0])
        })
    }

    #[test]
    fn host_in_place_add_between_device_ops() -> TractResult<()> {
        run_host_nodes_between_device_ops(|model, wire| {
            let row = Tensor::from_shape(
                &[1, 64],
                &(0..64).map(|i| 100. * i as f32).collect::<Vec<_>>(),
            )?;
            let row = model.add_const("row", row)?;
            Ok(model.wire_node("host_add", tract_core::ops::math::add(), &[wire, row])?[0])
        })
    }
}

/// The flash attention kernel takes the K and V plane stride as an argument, so
/// a cache feeding one may hand out a window of its buffer instead of packing
/// the live prefix every turn. A sync to host packs on the way out, so a cache
/// the application also holds is served too.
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
    op: &crate::ops::CudaFusedAxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(cache = op.op.downcast_ref::<tract_gpu::ops::dyn_kv_cache::GpuDynKVCache>());
    rule_if_some!(
        cache = tract_gpu::ops::dyn_kv_cache::windowed(model, node, cache, reads_kv_window)?
    );
    let fused = crate::ops::CudaFusedAxisOp {
        grouped_axis_ops: op.grouped_axis_ops.clone(),
        op: Box::new(cache),
    };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, fused).map(Some)
}

fn reads_kv_window(succ: &TypedNode) -> bool {
    succ.op_is::<crate::ops::flash_attn::CudaFlashAttention>()
        || succ.op_is::<tract_gpu::sync::DeviceSync>()
}
