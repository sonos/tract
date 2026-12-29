use cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};
use derive_new::new;
use std::fmt;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view, launch_args};

#[derive(Debug, Clone, new, PartialEq, Eq, Hash)]
pub struct Cast;

impl fmt::Display for Cast {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Cast {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        matches!(
            dt,
            DatumType::F32
                | DatumType::F16
                | DatumType::BF16
                | DatumType::U8
                | DatumType::U16
                | DatumType::U32
                | DatumType::U64
                | DatumType::I8
                | DatumType::I16
                | DatumType::I32
                | DatumType::I64
                | DatumType::Bool
        )
    }

    pub fn kernel_name(&self, from_dt: DatumType, to_dt: DatumType) -> TractResult<String> {
        ensure!(
            Self::is_supported_dt(from_dt),
            "Unsupported from_dt {:?} for cuda castop",
            from_dt
        );
        ensure!(Self::is_supported_dt(to_dt), "Unsupported to_dt {:?} for cuda castop", to_dt);
        let from_tname = DeviceTensor::tname(from_dt)?;
        let to_tname = DeviceTensor::tname(to_dt)?;
        Ok(format!("cast_{from_tname}_{to_tname}"))
    }

    pub fn eval(
        &self,
        stream: &TractCudaStream,
        input: &DeviceTensor,
        to_dt: DatumType,
    ) -> TractResult<DeviceTensor> {
        let output = unsafe { DeviceTensor::uninitialized_dt(to_dt, input.shape())? };
        self.dispatch_eval(stream, input, &output)?;
        stream.synchronize()?;
        Ok(output)
    }

    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        input: &DeviceTensor,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        let kernel_name = self.kernel_name(input.datum_type(), output.datum_type())?;
        launch(stream, kernel_name, input, output)
    }
}

fn launch(
    stream: &TractCudaStream,
    kernel_name: String,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    ensure!(
        input.shape() == output.shape(),
        "Cast I/O don't have the same shape in: {:?}, out: {:?}",
        input.shape(),
        output.shape()
    );

    let i_view = get_cuda_view(input);
    let o_view = get_cuda_view(output);
    let len = output.len();
    let func = cuda_context().load_pipeline(LibraryName::Array, kernel_name)?;

    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(&i_view);
    launch_args.push_view(&o_view);
    launch_args.push_i32(len);
    let cfg = LaunchConfig::for_num_elems(len as _);

    launch_args.launch(cfg)
}

/// The kernel that casts an additive mask from `from_dt` to `to_dt`: a finite number too low for
/// `to_dt` becomes its lowest one, and minus infinity stays as it is. `None` for the types without
/// such a kernel, whose masks go through [`Cast`].
pub fn mask_cast_kernel_name(from_dt: DatumType, to_dt: DatumType) -> Option<&'static str> {
    match (from_dt, to_dt) {
        (DatumType::F32, DatumType::F16) => Some("cast_mask_f32_f16"),
        (DatumType::F32, DatumType::BF16) => Some("cast_mask_f32_bf16"),
        _ => None,
    }
}

pub fn cuda_cast_dispatch(input: &DeviceTensor, output: &DeviceTensor) -> TractResult<()> {
    crate::with_cuda_stream(|stream| Cast.dispatch_eval(stream, input, output))
}

/// Casts an additive mask, see [`mask_cast_kernel_name`].
pub fn cuda_mask_cast_dispatch(input: &DeviceTensor, output: &DeviceTensor) -> TractResult<()> {
    let Some(kernel_name) = mask_cast_kernel_name(input.datum_type(), output.datum_type()) else {
        return cuda_cast_dispatch(input, output);
    };
    crate::with_cuda_stream(|stream| launch(stream, kernel_name.to_string(), input, output))
}

crate::register_cuda_op!(tract_core::ops::cast::Cast, |_source, _node, op| {
    Ok(crate::transform::cuda_cast_new(op.to).map(|c| Box::new(c) as _))
});

#[cfg(test)]
mod tests {

    use super::*;
    use tract_gpu::tensor::IntoDevice;
    use tract_itertools::Itertools;

    use num_traits::{FromPrimitive, Zero};

    use tract_core::internal::Tensor;

    fn run_test_case<T0: Datum + Copy + FromPrimitive, T1: Datum>(
        shape: &[usize],
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let len = shape.iter().product::<usize>();
            let data = (0..len).map(|f| T0::from_f32(f as f32 / 2.).unwrap()).collect::<Vec<_>>();
            let input = Tensor::from_shape(shape, &data)?;

            let output = Cast {}.eval(stream, &input.clone().into_device()?, T1::datum_type())?;

            assert_eq!(
                output.to_host()?.into_tensor(),
                input.cast_to_dt(T1::datum_type())?.into_owned()
            );
            Ok(())
        })
    }

    #[test]
    fn a_mask_keeps_its_finite_values_finite() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let mask = [f32::MIN, -1e6, -65504.0, -1.5, 0.0, 1.0, f32::NEG_INFINITY];
            for (dt, lowest) in
                [(DatumType::F16, f16::MIN.to_f32()), (DatumType::BF16, bf16::MIN.to_f32())]
            {
                let input = tensor1(&mask).into_device()?;
                let output = DeviceTensor::uninitialized_dt(dt, &[mask.len()])?;
                let kernel = mask_cast_kernel_name(DatumType::F32, dt).unwrap();
                launch(stream, kernel.to_string(), &input, &output)?;
                stream.synchronize()?;
                let expected = mask.map(|x| if x.is_finite() { x.max(lowest) } else { x });
                let expected = tensor1(&expected).cast_to_dt(dt)?.into_owned();
                assert_eq!(output.to_host()?.into_tensor(), expected);
            }
            Ok(())
        })
    }

    #[test]
    fn test_cast() -> TractResult<()> {
        run_test_case::<f16, f32>(&[3, 4])?;
        run_test_case::<u8, f32>(&[2, 5])?;
        run_test_case::<f16, u32>(&[3, 2, 2])?;
        Ok(())
    }
}
