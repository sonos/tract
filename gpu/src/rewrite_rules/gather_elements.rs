use crate::fact::DeviceTypedFactExt;
use crate::ops::broadcast::GpuMultiBroadcastTo;
use crate::ops::gather_elements::GpuGatherElements;
use tract_core::internal::*;

/// Lets a `GatherElements` read its indices before the broadcast that copies them, for instance
/// over the heads of an attention.
pub fn read_indices_before_broadcast(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &GpuGatherElements,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.indices_shape.is_none());
    let copies = model.node(node.inputs[1].node);
    rule_if_some!(broadcast = copies.op_as::<GpuMultiBroadcastTo>());
    let indices = model.outlet_fact(copies.inputs[0])?;
    rule_if_some!(indices = indices.as_device_fact());
    rule_if!(indices.rank() == broadcast.shape.rank());
    let op = GpuGatherElements { indices_shape: Some(broadcast.shape.clone()), ..op.clone() };
    TypedModelPatch::replace_single_op(model, node, &[node.inputs[0], copies.inputs[0]], op)
        .map(Some)
}
