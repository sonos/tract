use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, MAX_THREADS, get_cuda_view};
use anyhow::ensure;
use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

/// `silu(a) * b` in one pass over two packed tensors of one shape: the gated activation of a
/// SwiGLU feed-forward. Computes in f32 and rounds once to the tensors' type.
#[derive(Debug, Clone, Default, Copy, PartialEq, Eq, Hash)]
pub struct SiluMul;

impl SiluMul {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16)
    }

    pub fn kernel_name(&self, dt: DatumType) -> TractResult<String> {
        ensure!(Self::is_supported_dt(dt), "Unsupported dt {dt:?} for cuda silu_mul");
        Ok(format!("silu_mul_{}", DeviceTensor::tname(dt)?))
    }

    pub fn all_functions() -> Vec<String> {
        [DatumType::F32, DatumType::F16, DatumType::BF16]
            .into_iter()
            .filter_map(|dt| SiluMul.kernel_name(dt).ok())
            .collect()
    }

    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        a: &DeviceTensor,
        b: &DeviceTensor,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        let dt = a.datum_type();
        ensure!(b.datum_type() == dt && output.datum_type() == dt);
        ensure!(a.shape() == b.shape() && a.shape() == output.shape());
        let natural = Tensor::natural_strides(a.shape());
        ensure!(
            [a, b, output].iter().all(|t| t.strides() == &*natural),
            "cuda silu_mul expects packed tensors"
        );
        let vectorized =
            [a, b, output].iter().all(|t| t.buffer_offset::<usize>().is_multiple_of(16));
        self.launch(stream, a, b, output, vectorized)
    }

    fn launch(
        &self,
        stream: &TractCudaStream,
        a: &DeviceTensor,
        b: &DeviceTensor,
        output: &DeviceTensor,
        vectorized: bool,
    ) -> TractResult<()> {
        let dt = a.datum_type();
        let n = a.len();
        if n == 0 {
            return Ok(());
        }
        let threads = if vectorized { n.div_ceil(16 / dt.size_of()) } else { n };

        let func = cuda_context().load_pipeline(LibraryName::ElementWise, self.kernel_name(dt)?)?;
        let (a_view, b_view, o_view) = (get_cuda_view(a), get_cuda_view(b), get_cuda_view(output));
        let mut launch_args = TractLaunchArgs::new(stream, &func);
        launch_args.push_view(&a_view);
        launch_args.push_view(&b_view);
        launch_args.push_view(&o_view);
        launch_args.push::<i64>(n as i64);
        launch_args.push_i32(vectorized as i32);
        let block = 256.min(MAX_THREADS);
        launch_args.launch(LaunchConfig {
            grid_dim: (threads.div_ceil(block) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_gpu::tensor::IntoDevice;

    fn reference(a: &Tensor, b: &Tensor, dt: DatumType) -> TractResult<Tensor> {
        let (a, b) = (a.cast_to::<f32>()?, b.cast_to::<f32>()?);
        let out: Vec<f32> = a
            .to_plain_array_view::<f32>()?
            .iter()
            .zip(b.to_plain_array_view::<f32>()?.iter())
            .map(|(x, y)| x / (1.0 + (-x).exp()) * y)
            .collect();
        Ok(Tensor::from_shape(a.shape(), &out)?.cast_to_dt(dt)?.into_owned())
    }

    #[test]
    fn silu_mul_matches_f32_reference() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            for dt in [DatumType::F32, DatumType::F16, DatumType::BF16] {
                for shape in [[3usize, 1000], [4, 1027], [1, 5]] {
                    let n = shape.iter().product::<usize>();
                    let values = |off: usize| -> TractResult<Tensor> {
                        let v: Vec<f32> =
                            (0..n).map(|i| (((i * 37 + off) % 101) as f32 - 50.0) / 6.0).collect();
                        Ok(Tensor::from_shape(&shape, &v)?.cast_to_dt(dt)?.into_owned())
                    };
                    let (a, b) = (values(0)?, values(13)?);
                    let expected = reference(&a, &b, dt)?;
                    let (da, db) = (a.into_device()?, b.into_device()?);
                    for vectorized in [true, false] {
                        let out = unsafe { DeviceTensor::uninitialized_dt(dt, &shape)? };
                        SiluMul.launch(stream, &da, &db, &out, vectorized)?;
                        out.to_host()?.close_enough(&expected, Approximation::Close).with_context(
                            || format!("{dt:?} {shape:?} vectorized: {vectorized}"),
                        )?;
                    }
                }
            }
            Ok(())
        })
    }
}
