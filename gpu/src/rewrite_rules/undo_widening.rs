use tract_core::internal::*;

use crate::fact::DeviceTypedFactExt;
use crate::ops::cast::GpuCast;
use crate::ops::change_axes::GpuAxisOp;

/// Search pattern => CAST(AXIS_OPS(CAST(X, F32)), H), X of a half type H (F16 or BF16), with nothing
/// else reading what is between the casts. Rewrites to AXIS_OPS(X), whose values are the same. A model
/// in H that asks for its attention in F32 has this around each of its inputs and its output, once the
/// attention is translated to a kernel in H.
///
/// Runs on translated device ops, before the axis-op fusions wrap the casts.
pub fn undo_widening(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &GpuCast,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(matches!(op.to, DatumType::F16 | DatumType::BF16));
    let mut axis_ops = tvec![];
    let mut wide = model.node(node.inputs[0].node);
    while wide.op_is::<GpuAxisOp>() {
        rule_if!(!model.output_outlets()?.contains(&wide.id.into()));
        rule_if!(model.single_succ(wide.id)?.is_some());
        axis_ops.push(wide);
        wide = model.node(wide.inputs[0].node);
    }
    rule_if!(wide.op_as::<GpuCast>().is_some_and(|cast| cast.to == DatumType::F32));
    let half = model.outlet_fact(wide.inputs[0])?;
    let half = half.as_device_fact().map_or(half.datum_type, |fact| fact.datum_type);
    rule_if!(half == op.to);

    let mut patch = TypedModelPatch::default();
    let mut wire = patch.taps(model, &wide.inputs)?;
    for axis_op in axis_ops.iter().rev() {
        wire = patch.wire_node(&axis_op.name, axis_op.op.clone(), &wire)?;
    }
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}
