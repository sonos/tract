use crate::tensor::{DeviceTensor, DeviceTensorExt};
use tract_core::internal::*;

/// (input, residual?, (scale, bias)?, axis, eps, output)
pub type DispatchLayerNormFn = fn(
    &DeviceTensor,
    Option<&DeviceTensor>,
    Option<(&DeviceTensor, &DeviceTensor)>,
    usize,
    f32,
    &DeviceTensor,
) -> TractResult<()>;

/// GPU form of core's `LayerNorm`: inputs `[input]`, or `[input, scale, bias]` with F32 rank-1
/// scale and bias along `axis`. With `has_residual`, a second tensor of the shape and type of the
/// input comes right after it, and the op normalizes their sum, rounded to that type.
#[derive(Clone)]
pub struct GpuLayerNorm {
    pub axis: usize,
    pub eps: Arc<Tensor>,
    pub has_residual: bool,
    pub backend_name: &'static str,
    pub dispatch: DispatchLayerNormFn,
}

impl std::fmt::Debug for GpuLayerNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}LayerNorm(axis: {}, eps: {:?})", self.backend_name, self.axis, self.eps)
    }
}

impl PartialEq for GpuLayerNorm {
    fn eq(&self, other: &Self) -> bool {
        self.backend_name == other.backend_name
            && self.axis == other.axis
            && self.eps == other.eps
            && self.has_residual == other.has_residual
    }
}

impl Eq for GpuLayerNorm {}

impl std::hash::Hash for GpuLayerNorm {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.backend_name.hash(state);
        self.axis.hash(state);
        self.eps.hash(state);
        self.has_residual.hash(state);
    }
}

impl Op for GpuLayerNorm {
    fn name(&self) -> StaticName {
        format!("{}LayerNorm", self.backend_name).into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let residual = if self.has_residual { ", with residual" } else { "" };
        Ok(vec![format!("axis: {}, eps: {:?}{residual}", self.axis, self.eps)])
    }

    op_as_typed_op!();
}

impl EvalOp for GpuLayerNorm {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let addends = 1 + self.has_residual as usize;
        ensure!(inputs.len() == addends || inputs.len() == addends + 2);
        let input = inputs[0].to_device_tensor()?;
        let residual = if self.has_residual { Some(inputs[1].to_device_tensor()?) } else { None };
        let affine = match &inputs[addends..] {
            [scale, bias] => Some((scale.to_device_tensor()?, bias.to_device_tensor()?)),
            _ => None,
        };
        let output =
            crate::turn_handler::make_tensor_for_node(ctx, input.datum_type(), input.shape())?;
        let eps = self.eps.cast_to_scalar::<f32>()?;
        (self.dispatch)(input, residual, affine, self.axis, eps, &output)?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for GpuLayerNorm {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            let addends = 1 + self.has_residual as usize;
            ensure!(facts.len() == addends || facts.len() == addends + 2);
            if self.has_residual {
                ensure!(facts[1].datum_type == facts[0].datum_type);
                ensure!(facts[1].shape == facts[0].shape);
            }
            Ok(tvec!(facts[0].datum_type.fact(facts[0].shape.clone())))
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    as_op!();
}
