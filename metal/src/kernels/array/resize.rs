use crate::encoder::EncoderExt;
use crate::mtl::MTLSize;
use crate::{LibraryName, MetalStream};
use anyhow::ensure;
use std::fmt;
use tract_core::internal::*;
use tract_core::ops::nn::resize::Resize as CoreResize;
use tract_gpu::ops::resize::GpuResize;
use tract_gpu::tensor::DeviceTensor;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResizeAxis;

impl fmt::Display for ResizeAxis {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl ResizeAxis {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        crate::transform::is_metal_float(dt)
    }

    pub fn kernel_name(&self, dt: DatumType) -> TractResult<String> {
        ensure!(Self::is_supported_dt(dt), "Unsupported dt {:?} for metal resize op", dt);
        let tname = DeviceTensor::tname(dt)?;
        Ok(format!("array_ops::resize_axis_{tname}"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_eval(
        &self,
        stream: &MetalStream,
        input: &DeviceTensor,
        axis: usize,
        indices: &DeviceTensor,
        weights: &DeviceTensor,
        window: usize,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        stream.retain_tensor(input);
        stream.retain_tensor(indices);
        stream.retain_tensor(weights);
        stream.retain_tensor(output);

        ensure!(input.rank() > axis);
        ensure!(output.datum_type() == input.datum_type());
        ensure!(indices.datum_type() == i32::datum_type());
        ensure!(weights.datum_type() == f32::datum_type());

        let len_in = input.shape()[axis];
        let len_out = output.shape()[axis];
        let inner: usize = input.shape()[axis + 1..].iter().product();
        let outer: usize = input.shape()[..axis].iter().product();
        ensure!(indices.len() == len_out * window && weights.len() == len_out * window);

        let params: [i32; 5] =
            [outer as i32, len_in as i32, len_out as i32, inner as i32, window as i32];

        let pipeline =
            stream.load_pipeline(LibraryName::ArrayOps, &self.kernel_name(input.datum_type())?)?;
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_metal_tensor(0, input, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(1, output, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(2, indices, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(3, weights, crate::mtl::MTLResourceUsage::Read);
            encoder.set_slice(4, &params);
            let grid_size = MTLSize { width: inner as _, height: len_out as _, depth: outer as _ };
            let group_size = MTLSize { width: 1, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid_size, group_size);
        });
        Ok(())
    }
}

pub fn metal_resize_axis_dispatch(
    input: &DeviceTensor,
    axis: usize,
    indices: &DeviceTensor,
    weights: &DeviceTensor,
    window: usize,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| {
        ResizeAxis.dispatch_eval(stream, input, axis, indices, weights, window, output)
    })
}

/// Translates a core Resize whose plan can be baked. Wired by `transform.rs`
/// rather than `register_metal_op!` because the resulting op drops the
/// scales/sizes input, whose `TDim` datum type has no device equivalent.
pub fn metal_resize(
    source: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<Box<dyn TypedOp>>> {
    let Some(op) = node.op_as::<CoreResize>() else { return Ok(None) };
    let facts = source.node_input_facts(node.id)?;
    rule_if!(facts[0].is_plain());
    rule_if!(ResizeAxis::is_supported_dt(facts[0].datum_type));
    Ok(GpuResize::from_core(source, node, op, "Metal", metal_resize_axis_dispatch)?
        .map(|op| Box::new(op) as Box<dyn TypedOp>))
}
