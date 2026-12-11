use crate::kernels::array::dispatch_gather_q4_0;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

/// `Gather` on axis 0 of a Q4_0 matrix held on the device, dequantized to
/// `output_dt`: output row `n` is the first `k` values of row `indices[n]`, so
/// the output shape is the indices' shape followed by `k`.
///
/// The data is read as rows of its last axis, whatever its rank, and those rows
/// may be longer than `k`: the padded weight `pad_ggml_q_weights` makes for a
/// GEMM serves a tied embedding as it is. Indices wrap as in `Gather`; one
/// still out of range yields a row of zeros.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CudaGatherQ40 {
    pub k: usize,
    pub output_dt: DatumType,
}

impl Op for CudaGatherQ40 {
    fn name(&self) -> StaticName {
        "CudaGatherQ40".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("k={} output={:?}", self.k, self.output_dt)])
    }

    op_as_typed_op!();
}

impl EvalOp for CudaGatherQ40 {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (data_val, indices_val) = args_2!(inputs);
        let data = data_val.to_device_tensor()?;
        let indices = indices_val.to_device_tensor()?;
        ensure!(data.is_exotic(), "CudaGatherQ40 wants Q4_0 data");
        let row_len = *data.shape().last().context("CudaGatherQ40 on a scalar")?;
        ensure!(row_len % 32 == 0 && self.k <= row_len);
        let mut shape: TVec<usize> = indices.shape().into();
        shape.push(self.k);
        let output = tract_gpu::turn_handler::make_tensor_for_node(ctx, self.output_dt, &shape)?;
        crate::with_cuda_stream(|stream| {
            dispatch_gather_q4_0(
                stream,
                data,
                data.len() / row_len,
                row_len / 32,
                self.k,
                indices,
                &output,
            )
        })?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for CudaGatherQ40 {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            ensure!(facts.len() == 2 && facts[1].datum_type == i64::datum_type());
            let mut shape = facts[1].shape.to_tvec();
            shape.push(self.k.to_dim());
            Ok(tvec!(self.output_dt.fact(shape)))
        })
    }

    as_op!();
}
