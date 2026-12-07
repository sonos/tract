use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensorExt;

use crate::kernels::layer_norm::wgpu_layer_norm_dispatch;
use crate::kernels::shaders::ChainStep;

/// Layer norm on the GPU, with any elementwise ops that followed it applied to
/// each normalized value before it is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WgpuLayerNorm {
    pub axis: usize,
    pub eps: Arc<Tensor>,
    pub epilogue: Vec<ChainStep>,
}

impl Op for WgpuLayerNorm {
    fn name(&self) -> StaticName {
        "WgpuLayerNorm".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = vec![format!("axis: {}, eps: {:?}", self.axis, self.eps)];
        if !self.epilogue.is_empty() {
            info.push(format!("epilogue: {:?}", self.epilogue));
        }
        Ok(info)
    }

    op_as_typed_op!();
}

impl EvalOp for WgpuLayerNorm {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 1 || inputs.len() == 3);
        let input = inputs[0].to_device_tensor()?;
        let affine = if inputs.len() == 3 {
            Some((inputs[1].to_device_tensor()?, inputs[2].to_device_tensor()?))
        } else {
            None
        };
        let output =
            tract_gpu::turn_handler::make_tensor_for_node(ctx, input.datum_type(), input.shape())?;
        wgpu_layer_norm_dispatch(
            input,
            affine,
            self.axis,
            self.eps.cast_to_scalar::<f32>()?,
            &self.epilogue,
            &output,
        )?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for WgpuLayerNorm {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        tract_gpu::utils::facts_to_device_facts(inputs, |facts| {
            Ok(tvec!(facts[0].datum_type.fact(facts[0].shape.clone())))
        })
        .with_context(|| "Error while computing facts for WgpuLayerNorm")
    }
}
