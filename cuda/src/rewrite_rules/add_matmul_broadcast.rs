use tract_core::internal::*;
use tract_core::ops::array::MultiBroadcastTo;
use tract_core::ops::einsum::prefix_matmul::PrefixMatMul;
use tract_gpu::rule_ensure;

/// Broadcasts the inputs of a matmul to the batch axes of its output, so that the GEMM, which folds
/// the batch axes of each side into one, sees equal batches. Block-quantized weights stay as they
/// are.
pub fn add_broadcast_pre_matmul(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &PrefixMatMul,
) -> TractResult<Option<TypedModelPatch>> {
    let in_facts = model.node_input_facts(node.id)?;
    let rank = in_facts[0].rank();
    rule_ensure!(rank > 2);
    rule_ensure!(in_facts[1].rank() == rank);
    let batch = &node.outputs[0].fact.shape.dims()[..rank - 2];
    let to_broadcast: TVec<usize> = (0..2)
        .filter(|&slot| in_facts[slot].is_plain())
        .filter(|&slot| in_facts[slot].shape.dims()[..rank - 2] != *batch)
        .collect();
    rule_ensure!(!to_broadcast.is_empty());

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    for slot in to_broadcast {
        let matrix = &in_facts[slot].shape.dims()[rank - 2..];
        let brd = MultiBroadcastTo { shape: batch.iter().chain(matrix).cloned().collect() };
        let name = format!("{node_name}.broadcast_{slot}");
        inputs[slot] = patch.wire_node(name, brd, &[inputs[slot]])?[0];
    }
    let mm_out = patch.wire_node(node_name, *op, &inputs)?[0];
    patch.shunt_outside(model, node.id.into(), mm_out)?;
    Ok(Some(patch))
}
