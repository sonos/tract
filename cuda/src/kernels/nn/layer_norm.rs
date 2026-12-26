use crate::context::cuda_context;
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, MAX_THREADS, WARP_SIZE, get_cuda_view, utils};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

/// Narrow rows share a block of this many warps.
const MIN_WARPS_PER_BLOCK: usize = 4;

pub fn is_supported_dt(dt: DatumType) -> bool {
    matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16)
}

pub fn kernel_names() -> Vec<String> {
    let mut names = vec![];
    for t in ["f32", "f16"] {
        for affine in ["", "_affine"] {
            names.push(format!("layer_norm_rows{affine}_{t}"));
            names.push(format!("layer_norm{affine}_small_{t}"));
            names.push(format!("layer_norm{affine}_{t}"));
        }
    }
    names
}

/// The warps that hold a row, one 16-byte vector per lane, when the rows are contiguous, short
/// enough for a block, and every row, those of the residual, the scale and the bias start on a
/// 16-byte boundary.
fn warps_per_row(
    input: &DeviceTensor,
    residual: Option<&DeviceTensor>,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    output: &DeviceTensor,
    shape_nd3: &[usize],
) -> Option<usize> {
    let elem = input.datum_type().size_of();
    let vec = 16 / elem;
    let cols = shape_nd3[1];
    let aligned = |t: &DeviceTensor| t.buffer_offset::<usize>().is_multiple_of(16);
    let warps = cols.div_ceil(WARP_SIZE * vec);
    (shape_nd3[2] == 1
        && cols.is_multiple_of(vec)
        && warps * WARP_SIZE <= MAX_THREADS
        && aligned(input)
        && residual.is_none_or(aligned)
        && affine.is_none_or(|(scale, bias)| aligned(scale) && aligned(bias))
        && aligned(output))
    .then_some(warps)
}

pub fn cuda_layer_norm_dispatch(
    input: &DeviceTensor,
    residual: Option<&DeviceTensor>,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    axis: usize,
    eps: f32,
    output: &DeviceTensor,
) -> TractResult<()> {
    ensure!(is_supported_dt(input.datum_type()));
    ensure!(output.shape() == input.shape() && output.datum_type() == input.datum_type());
    if let Some(residual) = residual {
        ensure!(residual.shape() == input.shape() && residual.datum_type() == input.datum_type());
    }
    if let Some((scale, bias)) = affine {
        for t in [scale, bias] {
            ensure!(t.datum_type() == DatumType::F32 && t.len() == input.shape()[axis]);
        }
    }
    if output.len() == 0 {
        return Ok(());
    }
    crate::with_cuda_stream(|stream| {
        let tname = DeviceTensor::tname(input.datum_type())?;
        let aname = if affine.is_some() { "_affine" } else { "" };
        let shape_nd3 = utils::reshape_to_rank_3(input.shape(), axis);
        let i_view = get_cuda_view(input);
        let r_view = residual.map(get_cuda_view);
        let o_view = get_cuda_view(output);
        let s_view = affine.map(|(s, _)| get_cuda_view(s)).unwrap_or_else(|| get_cuda_view(output));
        let b_view = affine.map(|(_, b)| get_cuda_view(b)).unwrap_or_else(|| get_cuda_view(output));
        if let Some(warps) = warps_per_row(input, residual, affine, output, &shape_nd3) {
            let rows_per_block = (MIN_WARPS_PER_BLOCK / warps).max(1);
            let func = cuda_context()
                .load_pipeline(LibraryName::NN, format!("layer_norm_rows{aname}_{tname}"))?;
            let mut args = TractLaunchArgs::new(stream, &func);
            args.push_view(&i_view);
            match &r_view {
                Some(view) => args.push_view(view),
                None => args.push_null_ptr(),
            }
            args.push_view(&s_view);
            args.push_view(&b_view);
            args.push_view(&o_view);
            args.push_i32(shape_nd3[0]);
            args.push_i32(shape_nd3[1]);
            args.push_i32(warps);
            args.push::<f32>(eps);
            args.launch(LaunchConfig {
                grid_dim: (shape_nd3[0].div_ceil(rows_per_block) as _, 1, 1),
                block_dim: ((rows_per_block * warps * WARP_SIZE) as _, 1, 1),
                shared_mem_bytes: 0,
            })
        } else {
            let small = shape_nd3[1] < MAX_THREADS;
            let bname = if small { "small_" } else { "" };
            let func = cuda_context()
                .load_pipeline(LibraryName::NN, format!("layer_norm{aname}_{bname}{tname}"))?;
            let mut args = TractLaunchArgs::new(stream, &func);
            args.push_view(&i_view);
            match &r_view {
                Some(view) => args.push_view(view),
                None => args.push_null_ptr(),
            }
            args.push_view(&s_view);
            args.push_view(&b_view);
            args.push_view(&o_view);
            args.push_slice_i32(&shape_nd3);
            args.push_slice_i32(&Tensor::natural_strides(&shape_nd3));
            args.push::<f32>(eps);
            args.launch(LaunchConfig {
                grid_dim: ((shape_nd3[0] * shape_nd3[2]) as _, 1, 1),
                block_dim: (if small { WARP_SIZE } else { MAX_THREADS } as _, 1, 1),
                shared_mem_bytes: 0,
            })
        }
    })
}

crate::register_cuda_op!(tract_core::ops::nn::LayerNorm, |source, node, op| {
    let input_facts = source.node_input_facts(node.id)?;
    rule_if!(is_supported_dt(input_facts[0].datum_type));
    rule_if!(input_facts[1..].iter().all(|f| f.datum_type == DatumType::F32));
    Ok(Some(Box::new(tract_gpu::ops::layer_norm::GpuLayerNorm {
        axis: op.axis,
        eps: op.eps.clone(),
        has_residual: false,
        backend_name: "Cuda",
        dispatch: cuda_layer_norm_dispatch,
    })))
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_tensors() -> TractResult<()> {
        crate::with_cuda_stream(|_| {
            for shape in [[2, 0], [0, 64]] {
                let input = DeviceTensor::uninitialized_dt(f32::datum_type(), &shape)?;
                let output = DeviceTensor::uninitialized_dt(f32::datum_type(), &shape)?;
                cuda_layer_norm_dispatch(&input, None, None, 1, 1e-5, &output)?;
            }
            Ok(())
        })
    }
}
