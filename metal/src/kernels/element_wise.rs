use crate::encoder::EncoderExt;
use crate::kernels::is_metal_bf16;
use crate::{LibraryName, MetalStream};
use anyhow::ensure;
use metal::{MTLSize, NSUInteger};
use tract_core::internal::*;
use tract_core::ops::element_wise::ElementWiseMiniOp;
use tract_gpu::tensor::DeviceTensor;

const ALL_OP_NAMES: &[&str] = &[
    "abs",
    "exp",
    "ln",
    "sigmoid",
    "square",
    "sqrt",
    "rsqrt",
    "recip",
    "ceil",
    "floor",
    "round",
    "roundhalftoeven",
    "cos",
    "acos",
    "acosh",
    "cosh",
    "sin",
    "asin",
    "asinh",
    "sinh",
    "tan",
    "atan",
    "atanh",
    "tanh",
    "erf",
    "neg",
    "sign",
    "hardswish",
    "silu",
    "geluexact",
    "bitnot",
    "not",
];

pub fn all_functions() -> Vec<String> {
    ALL_OP_NAMES
        .iter()
        .flat_map(|kname| {
            DeviceTensor::SUPPORTED_DT.into_iter().flat_map(move |dt| {
                let tname = DeviceTensor::tname(dt).ok()?;
                Some(format!("element_wise_ops::{kname}_out_of_place_{tname}"))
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
            "neg" | "abs" | "sign" if dt.is_signed() && !dt.is_quantized() => true,
            _ => matches!(dt, DatumType::F32 | DatumType::F16) || is_metal_bf16(dt),
        }
}

pub fn dispatch_eval(
    stream: &MetalStream,
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    stream.retain_tensor(input);
    stream.retain_tensor(output);

    ensure!(output.shape() == input.shape() && output.datum_type() == input.datum_type());

    let op_name = mini_op.name().to_lowercase();
    let tname = DeviceTensor::tname(input.datum_type())?;
    let kernel_name = format!("element_wise_ops::{op_name}_out_of_place_{tname}");

    let pipeline = stream.load_pipeline(LibraryName::ElementWiseOps, &kernel_name)?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, output, metal::MTLResourceUsage::Write);

        let grid_size = MTLSize { width: output.len() as NSUInteger, height: 1, depth: 1 };
        let group_size = MTLSize { width: 1, height: 1, depth: 1 };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}

pub fn metal_element_wise_dispatch(
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| dispatch_eval(stream, mini_op, input, output))
}

pub fn metal_element_wise_op(
    mini_op: Box<dyn ElementWiseMiniOp>,
) -> tract_gpu::ops::element_wise::GpuElementWise {
    tract_gpu::ops::element_wise::GpuElementWise::new(mini_op, "Metal", metal_element_wise_dispatch)
}

// Generic element-wise fallback — checked after LeakyRelu, GeluApproximate.
crate::register_metal_op!(tract_core::ops::element_wise::ElementWiseOp, |source, node, op| {
    rule_if!(is_supported(&*op.0, source.node_input_facts(node.id)?[0].datum_type));
    Ok(Some(Box::new(metal_element_wise_op(op.0.clone()))))
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::with_borrowed_metal_stream;
    use tract_gpu::tensor::IntoDevice;

    #[test]
    fn test_element_wise_not() -> TractResult<()> {
        with_borrowed_metal_stream(|stream| {
            let input = tensor1(&[true, false, true, true]).into_device()?;
            let output = unsafe { DeviceTensor::uninitialized_dt(DatumType::Bool, input.shape())? };
            dispatch_eval(stream, &tract_core::ops::logic::Not {}, &input, &output)?;
            stream.wait_until_completed()?;
            let out = output.to_host()?.into_tensor();
            assert_eq!(
                out.as_plain_ram().unwrap().as_slice::<bool>()?,
                &[false, true, false, false]
            );
            Ok(())
        })
    }

    #[test]
    fn test_element_wise_signed_integers() -> TractResult<()> {
        let ops: [&dyn ElementWiseMiniOp; 3] = [
            &tract_core::ops::math::Neg {},
            &tract_core::ops::math::Abs {},
            &tract_core::ops::math::Sign {},
        ];
        with_borrowed_metal_stream(|stream| {
            for op in ops {
                for dt in [DatumType::I8, DatumType::I16, DatumType::I32, DatumType::I64] {
                    assert!(is_supported(op, dt));
                    let values: Vec<i64> = (0..37).map(|i| i % 100 - 18).collect();
                    let input = tensor1(&values).cast_to_dt(dt)?.into_owned();
                    let device_input = input.clone().into_device()?;
                    let mut expected = input;
                    op.eval_in_place(&mut expected, None)?;
                    let output = unsafe { DeviceTensor::uninitialized_dt(dt, &[values.len()])? };
                    dispatch_eval(stream, op, &device_input, &output)?;
                    stream.wait_until_completed()?;
                    output
                        .to_host()?
                        .into_tensor()
                        .close_enough(&expected, Approximation::Exact)
                        .with_context(|| format!("{} {dt:?}", op.name()))?;
                }
            }
            Ok(())
        })
    }
}
