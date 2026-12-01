use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{WARP_SIZE, get_cuda_view};
use cudarc::driver::{LaunchArgs, LaunchConfig, PushKernelArg};
use downcast_rs::{Downcast, impl_downcast};
use std::any::Any;
use std::fmt::Debug;
use tract_core::dyn_clone::{self, DynClone};
use tract_core::internal::dyn_eq::DynEq;
use tract_core::internal::*;
use tract_core::ops::cnn::Conv;
use tract_gpu::tensor::DeviceTensor;

pub trait ConvKernelScratch: Debug + Downcast {}
impl_downcast!(ConvKernelScratch);

pub trait ConvKernel: 'static + Send + Sync + Debug + DynClone + DynEq {
    fn name(&self) -> StaticName;
    #[allow(clippy::too_many_arguments)]
    fn state(&self) -> Box<dyn ConvKernelScratch>;
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        state: &mut dyn ConvKernelScratch,
        node_id: usize,
        op: &Conv,
        stream: &TractCudaStream,
        input: &DeviceTensor,
        weights: &DeviceTensor,
        bias: Option<&DeviceTensor>,
        output: &DeviceTensor,
    ) -> TractResult<()>;
}
dyn_clone::clone_trait_object!(ConvKernel);
dyn_eq::eq_trait_object!(ConvKernel);

impl ConvKernelScratch for () {}

#[derive(Hash, Clone, Debug, PartialEq, Eq)]
pub struct ConvGeneric;

impl ConvKernel for ConvGeneric {
    fn name(&self) -> StaticName {
        "Generic".into()
    }

    fn state(&self) -> Box<dyn ConvKernelScratch> {
        Box::new(())
    }

    fn dispatch(
        &self,
        _state: &mut dyn ConvKernelScratch,
        _node_id: usize,
        op: &Conv,
        stream: &TractCudaStream,
        input: &DeviceTensor,
        weights: &DeviceTensor,
        bias: Option<&DeviceTensor>,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        let input_shape = op.pool_spec.data_format.shape(input.shape())?;

        let ctx = cuda_context();
        let dt_name = if input.datum_type() == DatumType::F16 { "f16" } else { "f32" };
        let func_name = format!("conv{}d_{}_generic", input_shape.hw_rank(), dt_name);
        let func = ctx.load_pipeline(crate::kernels::LibraryName::Cnn, func_name)?;
        let null = stream.null::<u8>()?;
        let null_view = null.as_view();

        let mut launcher = TractLaunchArgs::new(stream, &func);

        let input = get_cuda_view(input);

        launcher.push_view(&input);
        launcher.push_i32(*input_shape.n().unwrap_or(&1));
        launcher.push_i32(*input_shape.c());
        launcher.push_slice_i32(input_shape.hw_dims());

        launcher.push_i32(*input_shape.n_stride().unwrap_or(&0));
        launcher.push_i32(*input_shape.c_stride());
        launcher.push_slice_i32(input_shape.hw_strides());

        let kfmt = op.kernel_fmt;
        let co_per_group = op.pool_spec.output_channels / op.group;
        let ci_per_group = op.pool_spec.input_channels / op.group;

        let weights_view = get_cuda_view(weights);
        launcher.push_view(&weights_view);
        // split go_i_h_w in g_o_i_h_w
        launcher.push_i32(op.group);
        launcher.push_i32(co_per_group);
        launcher.push_slice_i32(&weights.shape()[1..]);

        let group_stride = weights.strides()[0] as usize * co_per_group;
        launcher.push_i32(group_stride);
        launcher.push_slice_i32(weights.strides());

        let mut bias_view = None;
        if let Some(bias) = &bias {
            bias_view = Some(get_cuda_view(bias));
            launcher.push_view(bias_view.as_ref().unwrap());
            launcher.push_i32(if bias.rank() == 0 {
                0 // scalar bias: stride = 0 is broadcasting
            } else {
                1
            });
        } else {
            launcher.push_view(&null_view);
            launcher.push_i32(0);
        }

        let padding = op.pool_spec.computed_padding(input_shape.hw_dims());
        for d in 0..input_shape.hw_rank() {
            launcher.push_i32(padding[d].pad_before);
        }

        let strides = op.pool_spec.strides();
        launcher.push_slice_i32(&strides);

        let dilations = op.pool_spec.dilations();
        launcher.push_slice_i32(&dilations);

        let output_shape = op.pool_spec.data_format.shape(output.shape())?;
        let output = get_cuda_view(output);
        launcher.push_view(&output);
        launcher.push_i32(*output_shape.n().unwrap_or(&1));
        launcher.push_i32(*output_shape.c());
        launcher.push_slice_i32(output_shape.hw_dims());

        launcher.push_i32(*output_shape.n_stride().unwrap_or(&0));
        launcher.push_i32(*output_shape.c_stride());
        launcher.push_slice_i32(output_shape.hw_strides());

        let cfg = LaunchConfig {
            grid_dim: (
                output_shape.hw_dims().iter().product::<usize>().div_ceil(WARP_SIZE) as u32,
                *output_shape.c() as u32,
                input_shape.n().copied().unwrap_or(1) as u32,
            ),
            block_dim: (WARP_SIZE as u32, 1, 1),
            shared_mem_bytes: 0,
        };

        launcher.launch(cfg)
    }
}

/// A 2D depthwise convolution (`group == input_channels == output_channels`) on contiguous channels-last data, NHWC or
/// HWC. A thread computes two output pixels of a row for one channel, or for two consecutive channels with vector
/// loads when the channel count and the data alignment allow it. Takes any padding, stride, dilation and filter
/// format; the bias, if any, is fused.
#[derive(Hash, Clone, Debug, PartialEq, Eq)]
pub struct ConvDepthwiseNhwc;

impl ConvDepthwiseNhwc {
    pub fn applies(op: &Conv, hw_rank: usize) -> bool {
        op.group > 1
            && op.group == op.input_channels()
            && op.group == op.output_channels()
            && op.pool_spec.data_format.c_is_last()
            && hw_rank == 2
    }
}

impl ConvKernel for ConvDepthwiseNhwc {
    fn name(&self) -> StaticName {
        "DepthwiseNhwc".into()
    }

    fn state(&self) -> Box<dyn ConvKernelScratch> {
        Box::new(())
    }

    fn dispatch(
        &self,
        _state: &mut dyn ConvKernelScratch,
        _node_id: usize,
        op: &Conv,
        stream: &TractCudaStream,
        input: &DeviceTensor,
        weights: &DeviceTensor,
        bias: Option<&DeviceTensor>,
        output: &DeviceTensor,
    ) -> TractResult<()> {
        const BLOCK: usize = 256;
        const PIXELS_PER_THREAD: usize = 2;
        const VEC: usize = 2;
        let input_shape = op.pool_spec.data_format.shape(input.shape())?;
        let output_shape = op.pool_spec.data_format.shape(output.shape())?;
        let dt = if input.datum_type() == DatumType::F16 { "f16" } else { "f32" };
        let vector_bytes = VEC * input.datum_type().size_of();
        let vec = if input_shape.c().is_multiple_of(VEC)
            && input.buffer_offset::<usize>().is_multiple_of(vector_bytes)
            && output.buffer_offset::<usize>().is_multiple_of(vector_bytes)
        {
            VEC
        } else {
            1
        };
        let func = cuda_context().load_pipeline(
            crate::kernels::LibraryName::Cnn,
            format!("depthwise2d_nhwc_{dt}_v{vec}_t{PIXELS_PER_THREAD}"),
        )?;
        let null = stream.null::<u8>()?;
        let null_view = null.as_view();
        let input_view = get_cuda_view(input);
        let weights_view = get_cuda_view(weights);
        let output_view = get_cuda_view(output);
        let bias_view = bias.map(get_cuda_view);

        let mut launcher = TractLaunchArgs::new(stream, &func);
        launcher.push_view(&input_view);
        launcher.push_view(&weights_view);
        match (&bias_view, bias) {
            (Some(view), Some(bias)) => {
                launcher.push_view(view);
                launcher.push_i32(if bias.rank() == 0 { 0 } else { 1 });
            }
            _ => {
                launcher.push_view(&null_view);
                launcher.push_i32(0);
            }
        }
        launcher.push_view(&output_view);
        launcher.push_i32(*input_shape.n().unwrap_or(&1));
        launcher.push_i32(*input_shape.c());
        launcher.push_slice_i32(input_shape.hw_dims());
        launcher.push_slice_i32(output_shape.hw_dims());
        let h_axis = op.kernel_fmt.h_axis();
        launcher.push_slice_i32(&weights.shape()[h_axis..][..2]);
        let padding = op.pool_spec.computed_padding(input_shape.hw_dims());
        launcher.push_i32(padding[0].pad_before);
        launcher.push_i32(padding[1].pad_before);
        launcher.push_slice_i32(&op.pool_spec.strides());
        launcher.push_slice_i32(&op.pool_spec.dilations());
        let strides = weights.strides();
        launcher.push_i32(strides[op.kernel_fmt.o_axis(weights.shape())]);
        launcher.push_i32(strides[h_axis]);
        launcher.push_i32(strides[h_axis + 1]);

        let ow = output_shape.hw_dims()[1];
        let threads = output.len() / ow * ow.div_ceil(PIXELS_PER_THREAD) / vec;
        launcher.launch(LaunchConfig {
            grid_dim: (threads.div_ceil(BLOCK) as u32, 1, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
}
