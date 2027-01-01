use crate::fact::{DeviceFact, DeviceTensorOrigin, DeviceTypedFactExt};
use crate::tensor::{DeviceTensor, DeviceTensorExt};
use tract_core::internal::*;

/// A model boundary whose plain device output must survive arena reuse and later state updates.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct DeviceOwnedOutput {
    pub backend_name: &'static str,
    pub force_copy: bool,
}

impl Op for DeviceOwnedOutput {
    fn name(&self) -> StaticName {
        format!("{}DeviceOutput", self.backend_name).into()
    }

    op_as_typed_op!();
}

impl EvalOp for DeviceOwnedOutput {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let device = input.to_device_tensor()?;
        ensure!(!device.is_exotic(), "Device outputs must have plain storage");
        if !self.force_copy && matches!(device, DeviceTensor::Owned(_)) {
            Ok(tvec![input])
        } else {
            Ok(tvec![device.deep_clone()?.into_tensor().into_tvalue()])
        }
    }
}

impl TypedOp for DeviceOwnedOutput {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1, "Device output requires one input");
        let fact = inputs[0].to_device_fact()?;
        ensure!(fact.fact.exotic_fact.is_none(), "Device outputs must have plain storage");
        Ok(tvec![
            DeviceFact::new(DeviceTensorOrigin::FromDevice, fact.fact.clone())?.into_exotic_fact()
        ])
    }

    as_op!();
}
