use tract_core::internal::*;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::apply_rope::GpuApplyRope;
use tract_gpu::ops::cast::GpuCast;
use tract_gpu::rule_ensure;

use crate::kernels::nn::ApplyRope;

/// Search pattern => CAST(APPLY_ROPE(CAST(X, F32), COS, SIN), H), X of half type H (F16 or
/// BF16), COS and SIN F32: a rotary embedding computed in F32 between two casts, as models
/// written for half precision with f32 rotary tables export it. Rewrites to one APPLY_ROPE on
/// X with the F32 tables, which the kernel computes in F32 and rounds once to H: the same
/// arithmetic, without the two casts' round trips through memory.
///
/// Runs on translated device ops, before the axis-op fusions wrap the casts.
pub fn fold_apply_rope_casts(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &GpuApplyRope,
) -> TractResult<Option<TypedModelPatch>> {
    let dt = |o: OutletId| -> TractResult<DatumType> {
        let f = model.outlet_fact(o)?;
        Ok(f.as_device_fact().map(|d| d.datum_type).unwrap_or(f.datum_type))
    };
    let cast_in = model.node(node.inputs[0].node);
    rule_ensure!(cast_in.op_as::<GpuCast>().is_some_and(|c| c.to == DatumType::F32));
    let half = dt(cast_in.inputs[0])?;
    rule_ensure!(matches!(half, DatumType::F16 | DatumType::BF16));
    rule_ensure!(dt(node.inputs[1])? == DatumType::F32 && dt(node.inputs[2])? == DatumType::F32);
    rule_ensure!(ApplyRope::is_supported_cos_dt(half, DatumType::F32));

    rule_if_some!(cast_out = model.single_succ(node.id)?);
    rule_ensure!(cast_out.op_as::<GpuCast>().is_some_and(|c| c.to == half));

    let mut patch = TypedModelPatch::default();
    let inputs = [
        patch.tap_model(model, cast_in.inputs[0])?,
        patch.tap_model(model, node.inputs[1])?,
        patch.tap_model(model, node.inputs[2])?,
    ];
    let out = patch.wire_node(format!("{node_name}.casts-folded"), op.clone(), &inputs)?;
    patch.shunt_outside(model, cast_out.id.into(), out[0])?;
    Ok(Some(patch))
}
