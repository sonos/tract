use crate::tensor::DeviceTensor;
use crate::tensor::DeviceTensorExt;
use crate::turn_handler::make_tensor_for_node_output;
use tract_core::internal::*;
use tract_core::ops::nn::ClampedSwiGlu;

/// Writes `ClampedSwiGlu` of gate and up (same shape, same float type) into the f32 output,
/// with the given alpha and limit.
pub type DispatchClampedSwiGluFn =
    fn(&DeviceTensor, &DeviceTensor, f32, f32, &DeviceTensor) -> TractResult<()>;

/// Backend-agnostic core `ClampedSwiGlu`: gate and up of one float type and shape in, their
/// clamped SwiGLU out in f32.
#[derive(Clone, Debug)]
pub struct GpuClampedSwiGlu {
    pub backend_name: &'static str,
    pub dispatch: DispatchClampedSwiGluFn,
    pub alpha_bits: u32,
    pub limit_bits: u32,
}

impl GpuClampedSwiGlu {
    /// The GPU op for `op`, if `facts` (gate and up) share a datum type `supports_dt` accepts.
    pub fn from_tract_core(
        op: &ClampedSwiGlu,
        facts: &[&TypedFact],
        backend_name: &'static str,
        dispatch: DispatchClampedSwiGluFn,
        supports_dt: fn(DatumType) -> bool,
    ) -> Option<Self> {
        let dt = facts[0].datum_type;
        (supports_dt(dt) && facts[1].datum_type == dt).then(|| Self {
            backend_name,
            dispatch,
            alpha_bits: op.alpha.to_bits(),
            limit_bits: op.limit.to_bits(),
        })
    }
}

impl PartialEq for GpuClampedSwiGlu {
    fn eq(&self, other: &Self) -> bool {
        self.backend_name == other.backend_name
            && self.alpha_bits == other.alpha_bits
            && self.limit_bits == other.limit_bits
    }
}

impl Eq for GpuClampedSwiGlu {}

impl std::hash::Hash for GpuClampedSwiGlu {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.backend_name.hash(state);
        self.alpha_bits.hash(state);
        self.limit_bits.hash(state);
    }
}

impl Op for GpuClampedSwiGlu {
    fn name(&self) -> StaticName {
        format!("{}ClampedSwiGlu", self.backend_name).into()
    }
    op_as_typed_op!();
}

impl EvalOp for GpuClampedSwiGlu {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (gate, up) = args_2!(inputs);
        let (gate, up) = (gate.to_device_tensor()?, up.to_device_tensor()?);
        let output = make_tensor_for_node_output(ctx, 0, DatumType::F32, gate.shape())?;
        (self.dispatch)(
            gate,
            up,
            f32::from_bits(self.alpha_bits),
            f32::from_bits(self.limit_bits),
            &output,
        )
        .with_context(|| format!("Error while dispatching eval for {}", self.name()))?;
        Ok(tvec![output.into_tensor().into_tvalue()])
    }
}

impl TypedOp for GpuClampedSwiGlu {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            ensure!(facts.len() == 2);
            ensure!(facts[0].datum_type.is_float() && facts[1].datum_type == facts[0].datum_type);
            ensure!(facts[0].shape == facts[1].shape);
            Ok(tvec![DatumType::F32.fact(facts[0].shape.clone())])
        })
        .with_context(|| format!("Error while computing facts for {}", self.name()))
    }
    as_op!();
}
