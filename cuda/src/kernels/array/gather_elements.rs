use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view};
use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_core::ops::array::GatherElements;
use tract_core::tract_data::itertools::izip;
use tract_gpu::ops::gather_elements::{GpuGatherElements, MAX_RANK};
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::compute_broadcast_strides;

pub fn is_supported_dt(dt: DatumType) -> bool {
    matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16 | DatumType::I64)
}

pub fn kernel_name(dt: DatumType) -> TractResult<String> {
    ensure!(is_supported_dt(dt), "Unsupported dt {dt:?} for cuda gather_elements");
    Ok(format!("gather_elements_{}", DeviceTensor::tname(dt)?))
}

fn dispatch_eval(
    stream: &TractCudaStream,
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let rank = data.rank();
    ensure!(axis < rank && rank <= MAX_RANK);
    ensure!(indices.datum_type() == i64::datum_type());
    ensure!(output.datum_type() == data.datum_type());
    ensure!(indices.rank() == rank && output.rank() == rank);
    ensure!(
        izip!(indices.shape(), output.shape()).all(|(from, to)| from == to || *from == 1),
        "GatherElements indices {:?} do not broadcast to {:?}",
        indices.shape(),
        output.shape()
    );
    ensure!(
        (0..rank).all(|ax| ax == axis || output.shape()[ax] <= data.shape()[ax]),
        "GatherElements indices {:?} reach out of data {:?} off axis {axis}",
        output.shape(),
        data.shape()
    );
    let data_strides = data.strides();
    let index_strides: TVec<isize> = compute_broadcast_strides(indices.shape(), indices.strides())?;
    // The elements are numbered as the output lays them out, whatever the order of its axes.
    let mut axes: TVec<usize> = (0..rank).filter(|&ax| output.shape()[ax] != 1).collect();
    axes.sort_by_key(|&ax| std::cmp::Reverse(output.strides()[ax]));
    let mut contiguous = 1;
    for &ax in axes.iter().rev() {
        ensure!(output.strides()[ax] == contiguous, "Output of GatherElements with gaps");
        contiguous *= output.shape()[ax] as isize;
    }
    // The coordinates of the outer axes cost a division each: merge those that both inputs have
    // contiguous.
    let mut dims: TVec<usize> = tvec!();
    let mut strides: [TVec<isize>; 2] = [tvec!(), tvec!()];
    for ax in axes {
        let dim = output.shape()[ax];
        let steps = [if ax == axis { 0 } else { data_strides[ax] }, index_strides[ax]];
        let mergeable = izip!(&strides, steps)
            .all(|(strides, step)| strides.last().is_some_and(|s| *s == step * dim as isize));
        if mergeable {
            *dims.last_mut().unwrap() *= dim;
            izip!(&mut strides, steps).for_each(|(s, step)| *s.last_mut().unwrap() = step);
        } else {
            dims.push(dim);
            izip!(&mut strides, steps).for_each(|(s, step)| s.push(step));
        }
    }
    let padding = MAX_RANK - dims.len();
    dims.insert_many(0, std::iter::repeat_n(1, padding));
    strides.iter_mut().for_each(|s| s.insert_many(0, std::iter::repeat_n(0, padding)));

    let func = cuda_context().load_pipeline(LibraryName::Array, kernel_name(data.datum_type())?)?;
    let d_view = get_cuda_view(data);
    let i_view = get_cuda_view(indices);
    let o_view = get_cuda_view(output);
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&d_view);
    args.push_view(&i_view);
    args.push_view(&o_view);
    args.push::<i64>(data.shape()[axis]);
    args.push::<i64>(data_strides[axis]);
    args.push_slice::<i64>(&dims);
    args.push_slice::<i64>(&strides[0]);
    args.push_slice::<i64>(&strides[1]);

    // Tiles of the last two axes, or runs of the only one.
    let (rows, cols) = (dims[MAX_RANK - 2], dims[MAX_RANK - 1]);
    let (tile_rows, tile_cols) = if rows == 1 { (1, 256) } else { (rows.min(16), 32) };
    let tiles = rows.div_ceil(tile_rows) * cols.div_ceil(tile_cols);
    let outer: usize = dims[..MAX_RANK - 2].iter().product();
    let cfg = LaunchConfig {
        grid_dim: (i32::try_from(outer * tiles)? as _, 1, 1),
        block_dim: (tile_cols as _, tile_rows as _, 1),
        shared_mem_bytes: 0,
    };
    args.launch(cfg)
}

pub fn cuda_gather_elements_dispatch(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| dispatch_eval(stream, axis, data, indices, output))
}

crate::register_cuda_op!(GatherElements, |source, node, op| {
    let facts = source.node_input_facts(node.id)?;
    rule_if!(is_supported_dt(facts[0].datum_type));
    rule_if!(GpuGatherElements::is_supported(&facts));
    Ok(Some(Box::new(GpuGatherElements::new(op.axis, "Cuda", cuda_gather_elements_dispatch))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    fn gather(data: Tensor, indices: Tensor, axis: usize) -> TractResult<Tensor> {
        crate::with_cuda_stream(|stream| {
            let data = data.into_device()?;
            let indices = indices.into_device()?;
            let output =
                unsafe { DeviceTensor::uninitialized_dt(data.datum_type(), indices.shape())? };
            dispatch_eval(stream, axis, &data, &indices, &output)?;
            stream.synchronize()?;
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

    /// Relative position scores of an attention: batch, heads, queries, buckets.
    #[test]
    fn test_gather_elements_relative_positions() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[2, 12, 40, 63], &[2, 12, 40, 40], 3)
    }

    /// Written with its axes in another order.
    #[test]
    fn test_gather_elements_transposed_output() -> TractResult<()> {
        let shape = [2usize, 3, 4, 7];
        let data = tensor1(&(0..2 * 3 * 4 * 5).collect::<Vec<i64>>()).into_shape(&[2, 3, 4, 5])?;
        let indices: Vec<i64> = (0..2 * 3 * 4 * 7).map(|i| (i * 3 + i / 4) % 5).collect();
        let indices = tensor1(&indices).into_shape(&shape)?;
        let expected = gather(data.clone(), indices.clone(), 3)?;
        for order in [[0usize, 1, 3, 2], [3, 2, 1, 0], [2, 0, 3, 1]] {
            let laid_out: TVec<usize> = order.iter().map(|&ax| shape[ax]).collect();
            let found = crate::with_cuda_stream(|stream| {
                let (data, indices) = (data.clone().into_device()?, indices.clone().into_device()?);
                let output =
                    unsafe { DeviceTensor::uninitialized_dt(data.datum_type(), &laid_out)? };
                let strides = (0..4)
                    .map(|ax| output.strides()[order.iter().position(|&o| o == ax).unwrap()])
                    .collect();
                let view = output.reshaped(shape.into())?.restrided(strides)?;
                dispatch_eval(stream, 3, &data, &indices, &view)?;
                stream.synchronize()?;
                Ok(output.to_host()?.into_tensor())
            })?;
            let expected = expected.clone().permute_axes(&order)?;
            expected.close_enough(&found, Approximation::Exact)?;
        }
        Ok(())
    }

    #[test]
    fn test_gather_elements_middle_axis_of_smaller_indices() -> TractResult<()> {
        run_against_cpu(f32::datum_type(), &[4, 5, 6], &[3, 9, 2], 1)
    }

    #[test]
    fn test_gather_elements_dts_and_ranks() -> TractResult<()> {
        for dt in [DatumType::F16, DatumType::BF16, DatumType::I64] {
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
