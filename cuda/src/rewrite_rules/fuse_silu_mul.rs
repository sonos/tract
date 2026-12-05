use tract_core::internal::*;
use tract_core::ops::math::Mul;
use tract_core::ops::nn::Silu;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::element_wise::GpuElementWise;
use tract_gpu::rule_ensure;

use crate::kernels::silu_mul::SiluMul;
use crate::ops::CudaSiluMul;

/// Search pattern => SILU(A) * B, A and B of one shape and of type F32, F16 or BF16, the SILU
/// feeding nothing but the multiply: the gate of a SwiGLU feed-forward. Rewrites to
/// SILU_MUL(A, B), one pass that never writes SILU(A) to memory.
///
/// Runs on translated device ops, before the axis-op fusions, so A and B are still packed.
pub fn fuse_silu_mul(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &GpuBinOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(op.mini_op.is::<Mul>());
    let is_silu = |o: OutletId| {
        let n = model.node(o.node);
        n.op_as::<GpuElementWise>().is_some_and(|ew| ew.mini_op.is::<Silu>())
            && n.outputs[0].successors.len() == 1
    };
    rule_if_some!(slot = (0..2).find(|&s| is_silu(node.inputs[s])));
    let silu = model.node(node.inputs[slot].node);
    let (a, b) = (silu.inputs[0], node.inputs[1 - slot]);

    let fact = |o: OutletId| -> TractResult<TypedFact> {
        let f = model.outlet_fact(o)?;
        Ok(f.as_device_fact().map(|d| (**d).clone()).unwrap_or_else(|| f.clone()))
    };
    let (a_fact, b_fact) = (fact(a)?, fact(b)?);
    rule_ensure!(SiluMul::is_supported_dt(a_fact.datum_type));
    rule_ensure!(a_fact.datum_type == b_fact.datum_type);
    rule_ensure!(a_fact.shape == b_fact.shape && a_fact.is_plain() && b_fact.is_plain());

    let mut patch = TypedModelPatch::default();
    let inputs = [patch.tap_model(model, a)?, patch.tap_model(model, b)?];
    let out = patch.wire_node(format!("{node_name}.silu_mul"), CudaSiluMul, &inputs)?;
    patch.shunt_outside(model, node.id.into(), out[0])?;
    Ok(Some(patch))
}
