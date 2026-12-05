use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;
use tract_gpu::turn_handler::make_tensor_for_node_output;

use crate::kernels::guided_upsample::wgpu_guided_upsample_dispatch;

/// The RVM refiner tail: bilinear upsample of `A` and `b`, `A · [rgb, mean(rgb)] + b`,
/// add the image back onto the first three channels, and clip both results.
/// Inputs are the image, `A`, `b`, then the packed sampling tables: row indices
/// followed by column indices, and the weights in the same order. Outputs are the foreground
/// and the matte. `lo_bits` and `hi_bits` are the clip bounds as `f32` bits.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WgpuGuidedUpsample {
    pub lo_bits: u32,
    pub hi_bits: u32,
}

impl Op for WgpuGuidedUpsample {
    fn name(&self) -> StaticName {
        "WgpuGuidedUpsample".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("clip {}..{}", f32::from_bits(self.lo_bits), f32::from_bits(self.hi_bits))])
    }

    op_as_typed_op!();
}

impl EvalOp for WgpuGuidedUpsample {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let inputs =
            inputs.iter().map(|it| it.to_device_tensor()).collect::<TractResult<TVec<_>>>()?;
        let src = inputs[0];
        let dt = src.datum_type();
        let shape = src.shape();
        let mut pha_shape = shape.to_vec();
        pha_shape[1] = 1;
        let fgr = make_tensor_for_node_output(ctx, 0, dt, shape)?;
        let pha = make_tensor_for_node_output(ctx, 1, dt, &pha_shape)?;
        if fgr.len() > 0 {
            wgpu_guided_upsample_dispatch(
                src,
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                &fgr,
                &pha,
                f32::from_bits(self.lo_bits),
                f32::from_bits(self.hi_bits),
            )?;
        }
        Ok(tvec!(fgr.into_tensor().into_tvalue(), pha.into_tensor().into_tvalue()))
    }
}

impl TypedOp for WgpuGuidedUpsample {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            let src: TVec<TDim> = facts[0].shape.dims().into();
            ensure!(src.len() == 4);
            let mut pha = src.clone();
            pha[1] = 1.to_dim();
            Ok(tvec!(facts[0].datum_type.fact(src), facts[0].datum_type.fact(pha)))
        })
        .with_context(|| "Error while computing facts for WgpuGuidedUpsample")
    }
}
