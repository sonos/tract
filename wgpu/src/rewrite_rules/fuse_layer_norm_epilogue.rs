use tract_core::internal::*;
use tract_gpu::ops::element_wise::GpuElementWise;
use tract_gpu::rule_ensure;

use crate::kernels::element_wise::ELEMENT_WISE_OPS;
use crate::kernels::shaders::ChainStep;
use crate::ops::layer_norm::WgpuLayerNorm;

/// Folds a following unary elementwise into the LayerNorm store. Binary
/// epilogues stay separate: the norm's bindings are already the input and the
/// optional affine pair.
pub fn fuse_layer_norm_epilogue(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &WgpuLayerNorm,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(std::env::var("TRACT_DISABLE_WGPU_LN_FUSE").is_err());
    rule_ensure!(op.epilogue.is_empty());
    let Some(succ) = model.single_succ(node.id)? else { return Ok(None) };
    rule_ensure!(succ.inputs.len() == 1 && succ.inputs[0].node == node.id);
    let Some(ew) = succ.op_as::<GpuElementWise>() else { return Ok(None) };
    let name = ew.mini_op.name().to_lowercase();
    rule_ensure!(ELEMENT_WISE_OPS.contains(&name.as_str()));

    let mut patch = TypedModelPatch::default();
    let inputs = patch.taps(model, &node.inputs)?;
    let mut fused = op.clone();
    fused.epilogue = vec![ChainStep::Unary(name)];
    let out = patch.wire_node(format!("{node_name}.epilogue"), fused, &inputs)?[0];
    patch.shunt_outside(model, succ.id.into(), out)?;
    Ok(Some(patch))
}
