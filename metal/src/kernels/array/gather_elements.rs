use crate::encoder::EncoderExt;
use crate::kernels::is_metal_bf16;
use crate::{LibraryName, MetalStream};
use metal::{MTLSize, NSUInteger};
use tract_core::internal::*;
use tract_core::ops::array::GatherElements;
use tract_gpu::ops::gather_elements::{GpuGatherElements, MAX_RANK};
use tract_gpu::tensor::DeviceTensor;

pub fn is_supported_dt(dt: DatumType) -> bool {
    matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::I64) || is_metal_bf16(dt)
}

pub fn kernel_name(dt: DatumType) -> TractResult<String> {
    ensure!(is_supported_dt(dt), "Unsupported dt {dt:?} for metal gather_elements");
    Ok(format!("array_ops::gather_elements_{}", DeviceTensor::tname(dt)?))
}

fn dispatch_eval(
    stream: &MetalStream,
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    stream.retain_tensor(data);
    stream.retain_tensor(indices);
    stream.retain_tensor(output);

    let rank = data.rank();
    ensure!(axis < rank && rank <= MAX_RANK);
    ensure!(indices.datum_type() == i64::datum_type());
    ensure!(output.datum_type() == data.datum_type());
    ensure!(indices.rank() == rank && output.shape() == indices.shape());
    ensure!(
        (0..rank).all(|ax| ax == axis || output.shape()[ax] <= data.shape()[ax]),
        "GatherElements indices {:?} reach out of data {:?} off axis {axis}",
        output.shape(),
        data.shape()
    );
    let len = output.len();
    let padding = MAX_RANK - rank;
    let mut params = [0i64; 3 + 3 * MAX_RANK];
    params[0] = len as i64;
    params[1] = data.shape()[axis] as i64;
    params[2] = data.strides()[axis] as i64;
    params[3..3 + padding].fill(1);
    for ax in 0..rank {
        params[3 + padding + ax] = output.shape()[ax] as i64;
        params[3 + MAX_RANK + padding + ax] =
            if ax == axis { 0 } else { data.strides()[ax] as i64 };
        params[3 + 2 * MAX_RANK + padding + ax] = indices.strides()[ax] as i64;
    }

    let pipeline = stream.load_pipeline(LibraryName::ArrayOps, &kernel_name(data.datum_type())?)?;
    let width = (len as NSUInteger).min(pipeline.max_total_threads_per_threadgroup());
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, data, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, indices, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, output, metal::MTLResourceUsage::Write);
        encoder.set_slice(3, &params);
        let grid_size = MTLSize { width: (len as NSUInteger).div_ceil(width), height: 1, depth: 1 };
        let group_size = MTLSize { width, height: 1, depth: 1 };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}

pub fn metal_gather_elements_dispatch(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| dispatch_eval(stream, axis, data, indices, output))
}

crate::register_metal_op!(GatherElements, |source, node, op| {
    let facts = source.node_input_facts(node.id)?;
    rule_if!(is_supported_dt(facts[0].datum_type));
    rule_if!(GpuGatherElements::is_supported(&facts));
    Ok(Some(Box::new(GpuGatherElements::new(op.axis, "Metal", metal_gather_elements_dispatch))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::with_borrowed_metal_stream;
    use tract_gpu::tensor::IntoDevice;

    fn gather(data: Tensor, indices: Tensor, axis: usize) -> TractResult<Tensor> {
        with_borrowed_metal_stream(|stream| {
            let data = data.into_device()?;
            let indices = indices.into_device()?;
            let output =
                unsafe { DeviceTensor::uninitialized_dt(data.datum_type(), indices.shape())? };
            dispatch_eval(stream, axis, &data, &indices, &output)?;
            stream.wait_until_completed()?;
            Ok(output.to_host()?.into_tensor())
        })
    }

    fn run_against_cpu(
        dt: DatumType,
        data_shape: &[usize],
        indices_shape: &[usize],
        axis: usize,
    ) -> TractResult<()> {
        let len: usize = data_shape.iter().product();
        let data = Tensor::from_shape(data_shape, &(0..len as i64).collect::<Vec<_>>())?
            .cast_to_dt(dt)?
            .into_owned();
        let axis_len = data_shape[axis] as i64;
        let indices: Vec<i64> = (0..indices_shape.iter().product::<usize>() as i64)
            .map(|i| (i * 7 + i / 5) % (2 * axis_len) - axis_len)
            .collect();
        let indices = Tensor::from_shape(indices_shape, &indices)?;
        let cpu = GatherElements::new(axis)
            .eval(
                &EvalContext::out_of_plan(),
                tvec!(data.clone().into_tvalue(), indices.clone().into_tvalue()),
            )?
            .remove(0);
        cpu.close_enough(&gather(data, indices, axis)?, Approximation::Exact)
    }

    #[test]
    fn test_gather_elements_relative_positions() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[2, 12, 40, 63], &[2, 12, 40, 40], 3)
    }

    #[test]
    fn test_gather_elements_middle_axis_of_smaller_indices() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[4, 5, 6], &[3, 9, 2], 1)
    }

    #[test]
    fn test_gather_elements_dts_and_ranks() -> TractResult<()> {
        let dts = [DatumType::F16, DatumType::BF16, DatumType::I64];
        for dt in dts.into_iter().filter(|dt| is_supported_dt(*dt)) {
            run_against_cpu(dt, &[17], &[5], 0)?;
            run_against_cpu(dt, &[17], &[1000], 0)?;
            run_against_cpu(dt, &[70, 50], &[65, 50], 1)?;
            run_against_cpu(dt, &[2, 1, 2, 3, 1, 5], &[2, 1, 2, 2, 1, 7], 5)?;
        }
        Ok(())
    }

    #[test]
    fn test_gather_elements_out_of_range_indices_yield_zeros() -> TractResult<()> {
        let data = tensor2(&[[1f32, 2., 3.], [4., 5., 6.]]);
        let indices = tensor2(&[[3i64, -4, 1, i64::MAX], [-1, 1 << 40, i64::MIN, 0]]);
        let expected = tensor2(&[[0f32, 0., 2., 0.], [6., 0., 0., 4.]]);
        expected.close_enough(&gather(data, indices, 1)?, Approximation::Exact)
    }
}
