use tract_core::internal::*;
use tract_core::ops::cast::Cast;
use tract_core::ops::math::{Add, Mul};
use tract_core::ops::nn::LayerNorm;

use super::rms_norm::axis_vector_const;
use crate::fact::DeviceTypedFactExt;
use crate::ops::binary::GpuBinOp;
use crate::ops::layer_norm::GpuLayerNorm;
use crate::rule_ensure;

/// Search pattern => LAYER_NORM(A) [* W] [+ B] (W, B per-axis const vectors, the learned
/// `gamma` and `beta`, at least one of them). Rewrites to the affine `LayerNorm(A, W, B)` so
/// GPU backends run norm and affine part as one kernel; a missing W is ones, a missing B zeros.
/// Only folds ops that keep the norm's datum type.
pub fn fuse_layer_norm_affine(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &LayerNorm,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(node.inputs.len() == 1);
    let in_fact = model.node_input_facts(node.id)?[0];
    let (rank, dt) = (in_fact.rank(), in_fact.datum_type);
    rule_if_some!(dim = in_fact.shape[op.axis].to_usize().ok());
    let keeps_dt = |n: &TypedNode| n.outputs[0].fact.datum_type == dt;
    let mut last = node;
    let mut scale = None;
    if let Some(mul) = model.single_succ(last.id)?.filter(|n| keeps_dt(n))
        && let Some(w) = axis_vector_const::<Mul>(model, mul, rank, op.axis, dim)
    {
        scale = Some(w.val().clone());
        last = mul;
    }
    let mut bias = None;
    if let Some(add) = model.single_succ(last.id)?.filter(|n| keeps_dt(n))
        && let Some(b) = axis_vector_const::<Add>(model, add, rank, op.axis, dim)
    {
        bias = Some(b.val().clone());
        last = add;
    }
    rule_if!(last.id != node.id);
    let as_vector = |t: Option<Arc<Tensor>>, fill: f32| -> TractResult<Arc<Tensor>> {
        Ok(match t {
            Some(t) => t.cast_to::<f32>()?.into_owned().into_shape(&[dim])?.into_arc_tensor(),
            None => tensor1(&vec![fill; dim]).into_arc_tensor(),
        })
    };
    let mut patch = TypedModelPatch::default();
    let x = patch.tap_model(model, node.inputs[0])?;
    let scale = patch.add_const(format!("{node_name}.scale"), as_vector(scale, 1.0)?)?;
    let bias = patch.add_const(format!("{node_name}.bias"), as_vector(bias, 0.0)?)?;
    let y = patch.wire_node(format!("{node_name}.affine"), op.clone(), &[x, scale, bias])?;
    patch.shunt_outside(model, last.id.into(), y[0])?;
    Ok(Some(patch))
}

/// Search pattern => CAST(LAYER_NORM(CAST(A, F32), ..), H) with A of half-precision float type H
/// (F16 or BF16). Rewrites to LAYER_NORM(A, ..), which computes in F32 whatever its input type
/// and rounds once, to that type, on output.
pub fn remove_layer_norm_cast(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &LayerNorm,
) -> TractResult<Option<TypedModelPatch>> {
    let cast_in = model.node(node.inputs[0].node);
    rule_if!(cast_in.op_as::<Cast>().is_some_and(|cast| cast.to == DatumType::F32));
    let half = model.node_input_facts(cast_in.id)?[0].datum_type;
    rule_if!(matches!(half, DatumType::F16 | DatumType::BF16));
    rule_if!(!model.outputs.contains(&node.id.into()));
    rule_if_some!(cast_out = model.single_succ(node.id)?);
    rule_if!(cast_out.op_as::<Cast>().is_some_and(|cast| cast.to == half));

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &cast_in.inputs)?;
    inputs.extend(patch.taps(model, &node.inputs[1..])?);
    let out = patch.wire_node(format!("{node_name}.without-cast"), op.clone(), &inputs)?;
    patch.shunt_outside(model, cast_out.id.into(), out[0])?;
    Ok(Some(patch))
}

/// Search pattern => LAYER_NORM(A + B, ..), A and B of the same shape and type, their sum read
/// by the norm only: the residual add of a post-norm transformer block. Rewrites to the
/// `has_residual` form, which sums as it reads.
pub fn fuse_layer_norm_residual(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &GpuLayerNorm,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(!op.has_residual);
    rule_ensure!(op.backend_name == "Cuda");
    let add = model.node(node.inputs[0].node);
    rule_ensure!(add.op_as::<GpuBinOp>().is_some_and(|bin| bin.mini_op.is::<Add>()));
    rule_ensure!(!model.outputs.contains(&add.id.into()));
    rule_ensure!(model.single_succ(add.id)?.is_some());
    rule_if_some!(sum = model.outlet_fact(node.inputs[0])?.as_device_fact());
    for addend in model.node_input_facts(add.id)? {
        rule_if_some!(addend = addend.as_device_fact());
        rule_ensure!(addend.shape == sum.shape && addend.datum_type == sum.datum_type);
    }

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &add.inputs)?;
    inputs.extend(patch.taps(model, &node.inputs[1..])?);
    let fused = GpuLayerNorm { has_residual: true, ..op.clone() };
    let out = patch.wire_node(format!("{node_name}.residual"), fused, &inputs)?;
    patch.shunt_outside(model, node.id.into(), out[0])?;
    Ok(Some(patch))
}
