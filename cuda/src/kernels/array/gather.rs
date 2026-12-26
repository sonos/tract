use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::utils::cuda_launch_cfg_for_cpy;
use crate::kernels::{LibraryName, MAX_THREADS, get_cuda_view};
use anyhow::ensure;
use cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};
use std::fmt;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::weight_format::GpuWeightFormat;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Gather;

impl fmt::Display for Gather {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Gather {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16 | DatumType::I64)
    }

    pub fn kernel_name(&self, dt: DatumType) -> TractResult<String> {
        ensure!(Self::is_supported_dt(dt), "Unsupported dt {:?} for cuda gather op", dt);
        let tname = DeviceTensor::tname(dt)?;
        Ok(format!("gather_{tname}"))
    }

    pub fn eval(
        &self,
        stream: &TractCudaStream,
        data: &DeviceTensor,
        indices: &DeviceTensor,
        axis: usize,
    ) -> TractResult<DeviceTensor> {
        ensure!(data.rank() > axis);
        let mut out_shape: TVec<usize> = data.shape()[..axis].into();
        out_shape.extend(indices.shape().iter().copied());
        out_shape.extend(data.shape()[axis + 1..].iter().copied());
        let output = unsafe { DeviceTensor::uninitialized_dt(data.datum_type(), &out_shape)? };
        self.dispatch_eval(stream, data, indices, axis, &output)?;
        stream.synchronize()?;
        Ok(output)
    }

    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        data: &DeviceTensor,
        indices: &DeviceTensor,
        axis: usize,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        ensure!(data.rank() > axis);
        ensure!(indices.datum_type() == i64::datum_type());
        ensure!(output.datum_type() == data.datum_type());

        let data_shape = data.shape();
        let pre: usize = data_shape[..axis].iter().product();
        let a_size: usize = data_shape[axis];
        let post: usize = data_shape[axis + 1..].iter().product();
        let n_indices: usize = indices.shape().iter().product();

        // Output volume must match (pre, n_indices, post) under natural strides;
        // the GpuGather::output_facts code computes this same shape.
        let expected: usize = pre * n_indices * post;
        ensure!(
            output.shape().iter().product::<usize>() == expected,
            "Gather output shape mismatch: data={:?} axis={} indices={:?} output={:?}",
            data_shape,
            axis,
            indices.shape(),
            output.shape()
        );
        if expected == 0 {
            return Ok(());
        }

        let d_view = get_cuda_view(data);
        let i_view = get_cuda_view(indices);
        let o_view = get_cuda_view(output);

        let func = cuda_context()
            .load_pipeline(LibraryName::Array, self.kernel_name(data.datum_type())?)?;

        let mut launch_args = TractLaunchArgs::new(stream, &func);
        launch_args.push_view(&d_view);
        launch_args.push_view(&i_view);
        launch_args.push_view(&o_view);
        launch_args.push::<i32>(pre as i32);
        launch_args.push::<i32>(a_size as i32);
        launch_args.push::<i32>(post as i32);
        launch_args.push::<i32>(n_indices as i32);

        launch_args.launch(cuda_launch_cfg_for_cpy(&[pre * n_indices, post]))
    }
}

/// Gathers rows of the Q4_0 matrix `data`, `rows` rows of `row_blocks` blocks
/// each, into `output` dequantized: output row `n` is the first `k` values of
/// row `indices[n]`.
pub fn dispatch_gather_q4_0(
    stream: &TractCudaStream,
    data: &DeviceTensor,
    rows: usize,
    row_blocks: usize,
    k: usize,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    ensure!(indices.datum_type() == i64::datum_type());
    ensure!(k <= row_blocks * 32);
    let n_indices = indices.len();
    ensure!(output.len() == n_indices * k);
    if n_indices == 0 {
        return Ok(());
    }
    let d_view = get_cuda_view(data);
    let i_view = get_cuda_view(indices);
    let o_view = get_cuda_view(output);
    let kernel = format!("gather_q4_0_{}", DeviceTensor::tname(output.datum_type())?);
    let func = cuda_context().load_pipeline(LibraryName::Array, kernel)?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(&d_view);
    launch_args.push_view(&i_view);
    launch_args.push_view(&o_view);
    launch_args.push::<i32>(rows as i32);
    launch_args.push::<i32>(row_blocks as i32);
    launch_args.push::<i32>(k as i32);
    let block_x = k.clamp(32, MAX_THREADS);
    let cfg = LaunchConfig {
        grid_dim: (n_indices as _, k.div_ceil(block_x) as _, 1),
        block_dim: (block_x as _, 1, 1),
        shared_mem_bytes: 0,
    };
    launch_args.launch(cfg)
}

pub fn cuda_gather_dispatch(
    data: &DeviceTensor,
    indices: &DeviceTensor,
    axis: usize,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| Gather.dispatch_eval(stream, data, indices, axis, output))
}

crate::register_cuda_op!(tract_core::ops::array::Gather, |source, node, op| {
    let facts = source.node_input_facts(node.id)?;
    if let Some(bqf) = crate::utils::as_ggml_q_fact(facts[0])
        && GpuWeightFormat::of_block_quant(&*bqf.format) == Some(GpuWeightFormat::Q40)
    {
        rule_if!(op.axis == 0 && bqf.shape().len() == 2);
        rule_if!(facts[1].datum_type == i64::datum_type());
        rule_if_some!(output_dt = op.output_type);
        rule_if!(matches!(output_dt, DatumType::F32 | DatumType::F16 | DatumType::BF16));
        return Ok(Some(Box::new(crate::ops::CudaGatherQ40 { k: bqf.shape()[1], output_dt })));
    }
    // Plain-tensor path only.  The CPU op also handles block-quant and packed
    // matrix storage; those decompose into a dequantization step that the GPU
    // path doesn't (yet) cover.
    rule_if!(facts[0].is_plain());
    rule_if!(Gather::is_supported_dt(facts[0].datum_type));
    rule_if!(facts[1].datum_type == i64::datum_type());
    rule_if!(op.output_type.is_none() || op.output_type == Some(facts[0].datum_type));
    Ok(Some(Box::new(tract_gpu::ops::gather::GpuGather::new(
        op.axis,
        "Cuda",
        cuda_gather_dispatch,
    ))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use tract_core::internal::Tensor;
    use tract_core::ops::array::Gather as CpuGather;
    use tract_gpu::tensor::IntoDevice;

    fn run_against_cpu(
        data_shape: &[usize],
        indices_shape: &[usize],
        indices_data: &[i64],
        axis: usize,
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let n: usize = data_shape.iter().product();
            let data = Tensor::from_shape(
                data_shape,
                &(0..n).map(|i| i as f32 / 10.0).collect::<Vec<_>>(),
            )?;
            let indices = Tensor::from_shape(indices_shape, indices_data)?;
            let cuda_data = data.clone().into_device()?;
            let cuda_indices = indices.clone().into_device()?;

            let cpu_op = CpuGather::new(axis);
            let cpu_out = cpu_op.eval(
                &EvalContext::out_of_plan(),
                tvec![data.into_tvalue(), indices.into_tvalue()],
            )?[0]
                .clone()
                .into_tensor();
            let cuda_out = Gather.eval(stream, &cuda_data, &cuda_indices, axis)?;
            cpu_out
                .close_enough(&cuda_out.to_host()?.into_tensor(), Approximation::Exact)
                .with_context(|| {
                    format!(
                        "data={data_shape:?} indices={indices_shape:?} axis={axis} \
                         indices_data={indices_data:?}"
                    )
                })
        })
    }

    /// Embedding lookup: rank-2 table, rank-2 index — the nemotron decoder shape.
    #[test]
    fn test_gather_embedding() -> TractResult<()> {
        run_against_cpu(&[1025, 640], &[1, 1], &[42], 0)
    }

    /// Multi-batch embedding lookup.
    #[test]
    fn test_gather_embedding_multi() -> TractResult<()> {
        run_against_cpu(&[100, 16], &[2, 3], &[0, 1, 99, 50, 25, 7], 0)
    }

    /// Non-zero axis: pre-batch axes flatten correctly.
    #[test]
    fn test_gather_axis_1() -> TractResult<()> {
        run_against_cpu(&[3, 10, 4], &[2], &[0, 9], 1)
    }

    /// Negative indices wrap (axis size = 100, so -1 → 99, -100 → 0).
    #[test]
    fn test_gather_negative_indices() -> TractResult<()> {
        run_against_cpu(&[100, 4], &[3], &[-1, -100, -50], 0)
    }

    /// Scalar index input (rank-0).
    #[test]
    fn test_gather_scalar_index() -> TractResult<()> {
        run_against_cpu(&[5, 8], &[], &[3], 0)
    }

    /// More indices, and more axes before the gathered one, than a grid dimension other than x
    /// holds.
    #[test]
    fn test_gather_beyond_a_grid_dimension() -> TractResult<()> {
        let indices: Vec<i64> = (0..70000).map(|i| i * 7 % 10).collect();
        run_against_cpu(&[2, 10, 3], &[70000], &indices, 1)?;
        run_against_cpu(&[70000, 10], &[2], &[9, 0], 1)
    }

    /// Rows a block does not hold, and rows it holds a few of.
    #[test]
    fn test_gather_row_lengths() -> TractResult<()> {
        for post in [1, 3, 100, 255, 256, 257, 1000] {
            run_against_cpu(&[2, 7, post], &[5], &[6, -1, 0, 3, -7], 1)?;
        }
        Ok(())
    }

    #[test]
    fn test_gather_no_index() -> TractResult<()> {
        run_against_cpu(&[5, 8], &[0], &[], 0)
    }

    #[test]
    fn test_gather_out_of_range_indices_yield_zeros() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let data = Tensor::from_shape(&[4, 2], &(1..=8).map(|i| i as f32).collect::<Vec<_>>())?;
            let indices = tensor1(&[4i64, -5, 1, i64::MAX, i64::MIN, 1 << 40]);
            let out = Gather.eval(stream, &data.into_device()?, &indices.into_device()?, 0)?;
            let expected =
                Tensor::from_shape(&[6, 2], &[0f32, 0., 0., 0., 3., 4., 0., 0., 0., 0., 0., 0.])?;
            expected.close_enough(&out.to_host()?.into_tensor(), Approximation::Exact)
        })
    }
}
