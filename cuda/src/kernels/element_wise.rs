use cudarc::driver::{LaunchConfig, PushKernelArg};
use tract_core::internal::*;
use tract_core::ops::element_wise::ElementWiseMiniOp;
use tract_gpu::tensor::DeviceTensor;

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::*;

const THREADS_PER_BLOCK: usize = 256;

const ALL_OP_NAMES: &[&str] = &[
    "neg",
    "abs",
    "square",
    "sqrt",
    "rsqrt",
    "recip",
    "ceil",
    "floor",
    "round",
    "roundhalftoeven",
    "exp",
    "sigmoid",
    "sin",
    "sinh",
    "asin",
    "asinh",
    "cos",
    "cosh",
    "acos",
    "acosh",
    "tan",
    "tanh",
    "atan",
    "atanh",
    "erf",
    "ln",
    "silu",
    "geluexact",
    "sign",
    "hardswish",
    "bitnot",
    "not",
];

pub fn all_functions() -> Vec<String> {
    ALL_OP_NAMES
        .iter()
        .flat_map(|kname| {
            crate::kernels::CUDA_DT.into_iter().flat_map(move |dt| {
                let tname = DeviceTensor::tname(dt).ok()?;
                Some(format!("element_wise_{kname}_{tname}"))
            })
        })
        .collect()
}

pub fn is_supported(mini_op: &dyn ElementWiseMiniOp, dt: DatumType) -> bool {
    let name = mini_op.name().to_lowercase();
    ALL_OP_NAMES.contains(&name.as_str())
        && match name.as_str() {
            "bitnot" => dt.is_integer() || dt.is::<bool>(),
            "not" => dt.is::<bool>(),
            "neg" | "abs" | "sign" if dt.is::<i64>() => true,
            _ => matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16),
        }
}

pub fn dispatch_eval(
    stream: &TractCudaStream,
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let vectorized = [input, output].iter().all(|t| t.buffer_offset::<usize>().is_multiple_of(16));
    launch(stream, mini_op, input, output, vectorized)
}

/// Computes 16-byte segments if `vectorized`, which takes buffers aligned to them.
fn launch(
    stream: &TractCudaStream,
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
    vectorized: bool,
) -> TractResult<()> {
    ensure!(output.shape() == input.shape());
    ensure!(output.datum_type() == input.datum_type());

    let op_name = mini_op.name().to_lowercase();
    let tname = DeviceTensor::tname(input.datum_type())?;
    let kname = format!("element_wise_{op_name}_{tname}");

    let func = cuda_context().load_pipeline(LibraryName::ElementWise, kname)?;

    let len = input.len();
    let segment = if vectorized { 16 / input.datum_type().size_of() } else { 1 };

    let i_view = get_cuda_view(input);
    let o_view = get_cuda_view(output);

    let cfg = LaunchConfig {
        grid_dim: (len.max(1).div_ceil(segment * THREADS_PER_BLOCK) as _, 1, 1),
        block_dim: (THREADS_PER_BLOCK as _, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(&i_view);
    launch_args.push_view(&o_view);
    launch_args.push_i32(len);
    launch_args.push_i32(vectorized as i32);

    launch_args.launch(cfg)
}

pub fn cuda_element_wise_dispatch(
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| dispatch_eval(stream, mini_op, input, output))
}

pub fn cuda_element_wise_op(
    mini_op: Box<dyn ElementWiseMiniOp>,
) -> tract_gpu::ops::element_wise::GpuElementWise {
    tract_gpu::ops::element_wise::GpuElementWise::new(mini_op, "Cuda", cuda_element_wise_dispatch)
}

// Generic element-wise fallback — checked after LeakyRelu, GeluApproximate.
crate::register_cuda_op!(tract_core::ops::element_wise::ElementWiseOp, |source, node, op| {
    rule_if!(is_supported(&*op.0, source.node_input_facts(node.id)?[0].datum_type));
    Ok(Some(Box::new(cuda_element_wise_op(op.0.clone()))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::with_cuda_stream;
    use num_traits::AsPrimitive;
    use num_traits::Float;
    use tract_gpu::tensor::IntoDevice;

    fn test_case<F>(mini_op: &dyn ElementWiseMiniOp, shape: &[usize]) -> TractResult<()>
    where
        F: Float + Datum,
        usize: AsPrimitive<f32>,
        f32: AsPrimitive<F>,
    {
        with_cuda_stream(|stream| {
            let len = shape.iter().product::<usize>();
            let input = Tensor::from_shape(
                shape,
                &(0..len)
                    .map(|f| -> F {
                        let v: f32 = f.as_();
                        (v / len as f32).as_()
                    })
                    .collect::<Vec<_>>(),
            )?
            .into_device()?;

            let output =
                unsafe { DeviceTensor::uninitialized_dt(input.datum_type(), input.shape())? };
            dispatch_eval(stream, mini_op, &input, &output)?;
            stream.synchronize()?;

            let out = output.to_host()?.into_tensor();
            assert_eq!(out.shape(), shape);
            Ok(())
        })
    }

    use tract_core::ops::math;
    use tract_core::ops::nn;

    #[test]
    fn test_element_wise_exp() -> TractResult<()> {
        test_case::<f32>(&math::Exp {}, &[4, 4])?;
        test_case::<f16>(&math::Exp {}, &[4, 4])?;
        Ok(())
    }

    #[test]
    fn test_element_wise_sigmoid() -> TractResult<()> {
        test_case::<f32>(&nn::Sigmoid {}, &[4, 4])?;
        test_case::<f16>(&nn::Sigmoid {}, &[4, 4])?;
        Ok(())
    }

    /// The bool ops the `Float` helper above cannot reach. `Not` is the one the
    /// attention mask needs: without it the mask chain leaves the device for a
    /// single negation and comes back.
    #[test]
    fn test_element_wise_not() -> TractResult<()> {
        with_cuda_stream(|stream| {
            let input = tensor1(&[true, false, true, true]).into_device()?;
            let output = unsafe { DeviceTensor::uninitialized_dt(DatumType::Bool, input.shape())? };
            dispatch_eval(stream, &tract_core::ops::logic::Not {}, &input, &output)?;
            stream.synchronize()?;
            let out = output.to_host()?.into_tensor();
            assert_eq!(
                out.as_plain_ram().unwrap().as_slice::<bool>()?,
                &[false, true, false, false]
            );
            Ok(())
        })
    }

    #[test]
    fn test_element_wise_segments() -> TractResult<()> {
        let ops: [(&dyn ElementWiseMiniOp, DatumType); 9] = [
            (&math::Neg {}, f32::datum_type()),
            (&math::Neg {}, f16::datum_type()),
            (&math::Neg {}, bf16::datum_type()),
            (&math::Neg {}, i64::datum_type()),
            (&math::Abs {}, i64::datum_type()),
            (&math::Sign {}, i64::datum_type()),
            (&tract_core::ops::logic::BitNot {}, i64::datum_type()),
            (&tract_core::ops::logic::BitNot {}, u8::datum_type()),
            (&tract_core::ops::logic::Not {}, bool::datum_type()),
        ];
        with_cuda_stream(|stream| {
            for (op, dt) in ops {
                let around_a_block = THREADS_PER_BLOCK * 16 / dt.size_of();
                for len in [1, 2, 15, 16, 17, around_a_block - 1, around_a_block + 1] {
                    let values: Vec<i64> = (0..len as i64).map(|i| i % 100 - 50).collect();
                    let input = tensor1(&values).cast_to_dt(dt)?.into_owned();
                    let device_input = input.clone().into_device()?;
                    let mut expected = input;
                    op.eval_in_place(&mut expected, None)?;
                    for vectorized in [false, true] {
                        let output = DeviceTensor::uninitialized_dt(dt, &[len])?;
                        launch(stream, op, &device_input, &output, vectorized)?;
                        stream.synchronize()?;
                        let output = output.to_host()?.into_tensor();
                        output
                            .close_enough(&expected, Approximation::Exact)
                            .with_context(|| format!("{dt:?} {len} vectorized: {vectorized}"))?;
                    }
                }
            }
            Ok(())
        })
    }

    #[test]
    fn test_element_wise_abs() -> TractResult<()> {
        test_case::<f32>(&math::Abs {}, &[4, 4])?;
        Ok(())
    }
}
