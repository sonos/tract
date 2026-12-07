use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

use crate::kernels::sdpa::wgpu_flash_sdpa_dispatch;

/// Scaled dot-product attention on the flash kernel. Inputs are Q, K and V,
/// plus an optional additive or bool mask when not causal; the output is shaped as Q
/// with the value head dim. Causal drops a score when `key > query + (sk - sq)`.
#[derive(Debug, Clone, PartialEq)]
pub struct WgpuFlashSdpa {
    pub scale: f32,
    pub causal: bool,
}

impl Eq for WgpuFlashSdpa {}

impl std::hash::Hash for WgpuFlashSdpa {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.scale.to_bits().hash(state);
        self.causal.hash(state);
    }
}

impl Op for WgpuFlashSdpa {
    fn name(&self) -> StaticName {
        "WgpuFlashSdpa".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scale: {}, causal: {}", self.scale, self.causal)])
    }

    op_as_typed_op!();
}

impl EvalOp for WgpuFlashSdpa {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (q, k, v, mask) = if inputs.len() == 4 {
            let (q, k, v, mask) = args_4!(inputs);
            (
                q.to_device_tensor()?.clone(),
                k.to_device_tensor()?.clone(),
                v.to_device_tensor()?.clone(),
                Some(mask.to_device_tensor()?.clone()),
            )
        } else {
            let (q, k, v) = args_3!(inputs);
            (
                q.to_device_tensor()?.clone(),
                k.to_device_tensor()?.clone(),
                v.to_device_tensor()?.clone(),
                None,
            )
        };
        let mut shape = q.shape().to_vec();
        *shape.last_mut().unwrap() = *v.shape().last().unwrap();
        let output = tract_gpu::turn_handler::make_tensor_for_node(ctx, q.datum_type(), &shape)?;
        if output.len() > 0 {
            wgpu_flash_sdpa_dispatch(self.scale, self.causal, &q, &k, &v, mask.as_ref(), &output)?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for WgpuFlashSdpa {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            let mut shape: TVec<_> = facts[0].shape.to_tvec();
            *shape.last_mut().unwrap() = facts[2].shape.last().unwrap().clone();
            Ok(tvec!(facts[0].datum_type.fact(shape)))
        })
        .with_context(|| "Error while computing facts for WgpuFlashSdpa")
    }
}
