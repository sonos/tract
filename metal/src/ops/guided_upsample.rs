use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;
use tract_gpu::turn_handler::make_tensor_for_node_output;

use crate::kernels::guided_upsample::metal_guided_upsample_dispatch;

/// The RVM refiner tail as it is stored in the specialized archives: the
/// 4-channel maps are already sliced into rgb and matte, each map is bilinearly
/// upsampled, the rgb map multiplies the image, the matte map multiplies the
/// per-pixel mean, the image is added back, and both results are clipped.
///
/// Inputs are the image, coefficient map `A`, coefficient map `b`, then the
/// packed sampling tables. Outputs are the foreground and the matte.
/// `lo_bits` and `hi_bits` are the clip bounds as `f32` bits.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct MetalGuidedUpsample {
    pub channel_axis: usize,
    pub y_axis: usize,
    pub x_axis: usize,
    pub lo_bits: u32,
    pub hi_bits: u32,
}

impl Op for MetalGuidedUpsample {
    fn name(&self) -> StaticName {
        "MetalGuidedUpsample".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "clip {}..{} channel {} y {} x {}",
            f32::from_bits(self.lo_bits),
            f32::from_bits(self.hi_bits),
            self.channel_axis,
            self.y_axis,
            self.x_axis
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for MetalGuidedUpsample {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let inputs = inputs
            .iter()
            .map(|value| value.to_device_tensor())
            .collect::<TractResult<TVec<_>>>()?;
        let src = inputs[0];
        let dt = src.datum_type();
        let shape = src.shape();
        let mut pha_shape = shape.to_vec();
        pha_shape[self.channel_axis] = 1;
        let fgr = make_tensor_for_node_output(ctx, 0, dt, shape)?;
        let pha = make_tensor_for_node_output(ctx, 1, dt, &pha_shape)?;
        if fgr.len() > 0 {
            crate::with_metal_stream(|stream| {
                metal_guided_upsample_dispatch(
                    stream,
                    src,
                    inputs[1],
                    inputs[2],
                    inputs[3],
                    inputs[4],
                    &fgr,
                    &pha,
                    self.channel_axis,
                    self.y_axis,
                    self.x_axis,
                    f32::from_bits(self.lo_bits),
                    f32::from_bits(self.hi_bits),
                )
            })?;
        }
        Ok(tvec!(fgr.into_tensor().into_tvalue(), pha.into_tensor().into_tvalue()))
    }
}

impl TypedOp for MetalGuidedUpsample {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            let src: TVec<TDim> = facts[0].shape.dims().into();
            ensure!(src.len() == 4 && self.channel_axis < src.len());
            let mut pha = src.clone();
            pha[self.channel_axis] = 1.to_dim();
            Ok(tvec!(facts[0].datum_type.fact(src), facts[0].datum_type.fact(pha)))
        })
        .with_context(|| "Error while computing facts for MetalGuidedUpsample")
    }
}
