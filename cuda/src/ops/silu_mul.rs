use crate::kernels::silu_mul::SiluMul;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

/// `silu(a) * b` for two device tensors of one shape and type, as one kernel. Wired by
/// [`crate::rewrite_rules::fuse_silu_mul`] in place of a SiLU and the multiply it feeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaSiluMul;

impl Op for CudaSiluMul {
    fn name(&self) -> StaticName {
        "CudaSiluMul".into()
    }

    op_as_typed_op!();
}

impl EvalOp for CudaSiluMul {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (a_val, b_val) = args_2!(inputs);
        let a = a_val.to_device_tensor()?;
        let b = b_val.to_device_tensor()?;
        let output = tract_gpu::turn_handler::make_tensor_for_node(ctx, a.datum_type(), a.shape())?;
        crate::with_cuda_stream(|stream| SiluMul.dispatch_eval(stream, a, b, &output))?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for CudaSiluMul {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            ensure!(facts[0].datum_type == facts[1].datum_type);
            ensure!(facts[0].shape == facts[1].shape);
            Ok(tvec!(facts[0].datum_type.fact(facts[0].shape.clone())))
        })
    }

    as_op!();
}
