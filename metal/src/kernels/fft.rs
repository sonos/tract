use crate::encoder::EncoderExt;
use crate::mtl::{ComputePipelineState, MTLSize, NSUInteger};
use crate::{LibraryName, MetalStream};
use tract_core::internal::*;
use tract_core::ops::fft::{Fft, Stft};
use tract_gpu::ops::stft::{GpuFft, GpuStft, is_stockham_len, is_supported_len};
use tract_gpu::tensor::DeviceTensor;

/// Threadgroup size and memory for the direct DFT kernels: about one thread per output
/// bin, and the frame plus its twiddle table.
fn dft_group(pipeline: &ComputePipelineState, n: usize) -> (MTLSize, NSUInteger) {
    let width =
        (n.next_multiple_of(32) as NSUInteger).min(pipeline.max_total_threads_per_threadgroup());
    (MTLSize { width, height: 1, depth: 1 }, (2 * n * 2 * size_of::<f32>()) as NSUInteger)
}

/// Fused STFT on Metal: gather a strided frame, apply the pre-padded window, then a
/// forward FFT (one transform per threadgroup, the frame length satisfying
/// [`is_supported_len`]: the Stockham kernel of that size when there is one, the direct
/// DFT otherwise). `input` is interleaved-complex f32 `[lead.., T, 2]`, `window` the real
/// `[frame]` window, `output` `[lead.., frames, frame, 2]`. The frame length is read from
/// the output shape.
fn dispatch_eval(
    stream: &MetalStream,
    stride: usize,
    input: &DeviceTensor,
    window: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    stream.retain_tensor(input);
    stream.retain_tensor(window);
    stream.retain_tensor(output);

    ensure!(input.datum_type() == DatumType::F32 && output.datum_type() == DatumType::F32);
    ensure!(window.datum_type() == DatumType::F32);
    let rank = input.rank();
    ensure!(rank >= 2 && input.shape()[rank - 1] == 2, "STFT input must be [.., T, 2]");
    let axis = rank - 2;
    ensure!(output.rank() == rank + 1, "STFT output must be [.., frames, frame, 2]");
    let n = output.shape()[axis + 1];
    ensure!(is_supported_len(n), "MetalStft: unsupported frame {n}");
    ensure!(window.len() == n, "STFT window len {} != frame {n}", window.len());
    let batch: usize = input.shape()[..axis].iter().product();
    let t = input.shape()[axis];
    let frames = output.shape()[axis];

    let stockham = is_stockham_len(n);
    let name = if stockham { format!("stft{n}_forward") } else { "stft_dft_forward".into() };
    let pipeline = stream.load_pipeline(LibraryName::Fft, &name)?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, crate::mtl::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, window, crate::mtl::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, output, crate::mtl::MTLResourceUsage::Write);
        let mut scalars = vec![t as i32, frames as i32, stride as i32];
        if !stockham {
            scalars.insert(0, n as i32);
        }
        for (ix, v) in scalars.iter().enumerate() {
            encoder.set_bytes(3 + ix as NSUInteger, 4, v as *const i32 as *const _);
        }

        let grid_size =
            MTLSize { width: frames as NSUInteger, height: batch as NSUInteger, depth: 1 };
        let group_size = if stockham {
            MTLSize { width: (n / 2) as NSUInteger, height: 1, depth: 1 }
        } else {
            let (group_size, memory) = dft_group(&pipeline, n);
            encoder.set_threadgroup_memory_length(0, memory);
            group_size
        };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}

/// Launch the Metal STFT kernel for the backend-agnostic [`GpuStft`].
pub fn metal_stft_dispatch(
    stride: usize,
    input: &DeviceTensor,
    window: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| dispatch_eval(stream, stride, input, window, output))
}

fn metal_stft_op(axis: usize, frame: usize, stride: usize, window: Arc<Tensor>) -> GpuStft {
    GpuStft { axis, frame, stride, window, backend_name: "Metal", dispatch: metal_stft_dispatch }
}

crate::register_metal_op!(Stft, |source, node, op| {
    let in_fact = &source.node_input_facts(node.id)?[0];
    rule_if!(is_supported_len(op.frame));
    rule_if!(in_fact.rank() >= 2 && op.axis == in_fact.rank() - 2);
    rule_if!(in_fact.datum_type == DatumType::F32);
    let window = tract_gpu::ops::stft::padded_window(op.window.as_ref(), op.frame)?;
    Ok(Some(Box::new(metal_stft_op(op.axis, op.frame, op.stride, window))))
});

/// Forward/inverse complex FFT on Metal, the length satisfying [`is_supported_len`]; it is
/// read from the input shape.
fn dispatch_fft(
    stream: &MetalStream,
    inverse: bool,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    stream.retain_tensor(input);
    stream.retain_tensor(output);

    ensure!(input.datum_type() == DatumType::F32 && output.datum_type() == DatumType::F32);
    ensure!(input.shape() == output.shape());
    let rank = input.rank();
    ensure!(rank >= 2 && input.shape()[rank - 1] == 2, "MetalFft expects [batch.., N, 2]");
    let n = input.shape()[rank - 2];
    ensure!(is_supported_len(n), "MetalFft: unsupported FFT length {n}");
    let batch = input.len() / (n * 2);

    let dir = if inverse { "inverse" } else { "forward" };
    let stockham = is_stockham_len(n);
    let name = if stockham { format!("fft{n}_{dir}") } else { format!("dft_{dir}") };
    let pipeline = stream.load_pipeline(LibraryName::Fft, &name)?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, crate::mtl::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, output, crate::mtl::MTLResourceUsage::Write);
        let grid_size = MTLSize { width: batch as NSUInteger, height: 1, depth: 1 };
        let group_size = if stockham {
            MTLSize { width: (n / 2) as NSUInteger, height: 1, depth: 1 }
        } else {
            encoder.set_bytes(2, 4, &(n as i32) as *const i32 as *const _);
            let (group_size, memory) = dft_group(&pipeline, n);
            encoder.set_threadgroup_memory_length(0, memory);
            group_size
        };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}

/// Launch the Metal FFT kernel for the backend-agnostic [`GpuFft`].
pub fn metal_fft_dispatch(
    inverse: bool,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| dispatch_fft(stream, inverse, input, output))
}

fn metal_fft_op(axis: usize, inverse: bool) -> GpuFft {
    GpuFft { axis, inverse, backend_name: "Metal", dispatch: metal_fft_dispatch }
}

crate::register_metal_op!(Fft, |source, node, op| {
    let in_fact = &source.node_input_facts(node.id)?[0];
    let rank = in_fact.rank();
    rule_if!(rank >= 2 && op.axis == rank - 2 && in_fact.shape[rank - 1] == 2.to_dim());
    rule_if!(in_fact.shape[op.axis].to_usize().is_ok_and(is_supported_len));
    rule_if!(in_fact.datum_type == DatumType::F32);
    Ok(Some(Box::new(metal_fft_op(op.axis, op.inverse))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::MetalTransform;
    use tract_core::transform::ModelTransform;
    use tract_gpu::ops::stft::{MAX_DFT_LEN, STOCKHAM_LENS};

    fn tested_lens() -> Vec<usize> {
        STOCKHAM_LENS.iter().copied().chain([3, 100, 400, 480, 1200, MAX_DFT_LEN - 1]).collect()
    }

    #[test]
    fn stft_lowers_and_matches_cpu() -> TractResult<()> {
        for frame in tested_lens() {
            let (stride, win_len) = (160usize, 400usize.min(frame));
            let t = frame + stride * 6;
            let win: Vec<f32> = (0..win_len)
                .map(|k| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * k as f32 / win_len as f32).cos())
                .collect();

            let build = || -> TractResult<TypedModel> {
                let mut m = TypedModel::default();
                let src = m.add_source("sig", f32::fact([1, t, 2]))?;
                let stft = Stft { axis: 1, frame, stride, window: Some(Arc::new(tensor1(&win))) };
                let out = m.wire_node("stft", stft, &[src])?;
                m.select_output_outlets(&out)?;
                Ok(m)
            };

            let mut sig = vec![0f32; t * 2];
            for i in 0..t {
                sig[i * 2] = (0.05 * i as f32).sin();
            }
            let input = Tensor::from_shape(&[1, t, 2], &sig)?;

            let cpu = build()?.into_runnable()?.run(tvec!(input.clone().into_tvalue()))?;

            let mut gpu_model = build()?;
            MetalTransform::default().transform(&mut gpu_model)?;
            assert!(
                gpu_model.nodes().iter().any(|n| n.op_as::<GpuStft>().is_some()),
                "frame {frame}: transform did not lower Stft to GpuStft"
            );
            let gpu = gpu_model.into_runnable()?.run(tvec!(input.into_tvalue()))?;

            let cpu = cpu[0].to_plain_array_view::<f32>()?;
            let gpu = gpu[0].to_plain_array_view::<f32>()?;
            let (cpu, gpu) = (cpu.as_slice().unwrap(), gpu.as_slice().unwrap());
            assert_eq!(cpu.len(), gpu.len());
            let max_err = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max_err < 5e-2, "frame {frame}: max err {max_err} CPU vs GPU STFT");
        }
        Ok(())
    }

    #[test]
    fn fft_lowers_and_matches_cpu() -> TractResult<()> {
        for n in tested_lens() {
            for inverse in [false, true] {
                let build = || -> TractResult<TypedModel> {
                    let mut m = TypedModel::default();
                    let src = m.add_source("x", f32::fact([1, n, 2]))?;
                    let out = m.wire_node("fft", Fft { axis: 1, inverse }, &[src])?;
                    m.select_output_outlets(&out)?;
                    Ok(m)
                };
                let mut data = vec![0f32; n * 2];
                for i in 0..n {
                    data[i * 2] = (0.07 * i as f32).sin();
                    data[i * 2 + 1] = (0.01 * i as f32).cos();
                }
                let input = Tensor::from_shape(&[1, n, 2], &data)?;

                let cpu = build()?.into_runnable()?.run(tvec!(input.clone().into_tvalue()))?;
                let mut gpu_model = build()?;
                MetalTransform::default().transform(&mut gpu_model)?;
                assert!(
                    gpu_model.nodes().iter().any(|nd| nd.op_as::<GpuFft>().is_some()),
                    "n{n} inverse={inverse}: did not lower Fft to GpuFft"
                );
                let gpu = gpu_model.into_runnable()?.run(tvec!(input.into_tvalue()))?;

                let cpu = cpu[0].to_plain_array_view::<f32>()?;
                let gpu = gpu[0].to_plain_array_view::<f32>()?;
                let (cpu, gpu) = (cpu.as_slice().unwrap(), gpu.as_slice().unwrap());
                let max_err = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(max_err < 5e-2, "n{n} inverse={inverse}: max err {max_err}");
            }
        }
        Ok(())
    }
}
