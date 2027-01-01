use anyhow::Result;
use tract_core::prelude::IntoTValue;
use tract_gpu::device::DeviceContext;
use tract_gpu::tensor::DeviceTensor;

/// Identity and enabled features of the native WGPU inference device.
#[derive(Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub features: String,
}

/// Return the adapter and enabled device features used by native WGPU inference.
pub fn adapter_info() -> Result<AdapterInfo> {
    let context = tract_wgpu::try_wgpu_context()?;
    let info = context.device().adapter_info();
    Ok(AdapterInfo {
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        features: format!("{:?}", context.device().features()),
    })
}

/// Upload a host tensor to the native WGPU device without changing its dtype or layout.
/// Synchronize before timing a consumer if the upload must be excluded from that timing.
pub fn upload_tensor(tensor: &crate::Tensor) -> Result<crate::Tensor> {
    let context = tract_wgpu::try_wgpu_context()?;
    let tensor = DeviceTensor::Owned(context.tensor_to_device(tensor.0.clone().into_tvalue())?);
    Ok(crate::Tensor(std::sync::Arc::new(tensor.into_tensor())))
}

/// Submit this thread's WGPU commands and wait for GPU completion without reading tensors back.
pub fn synchronize() -> Result<()> {
    tract_wgpu::with_wgpu_queue(|queue| queue.flush())
}

/// Reject a prepared direct plan with a mid-graph GPU readback.
pub fn ensure_coverage(runnable: &crate::Runnable) -> Result<()> {
    use anyhow::Context;
    let plan = runnable.0.typed_plan().context("Coverage requires a direct typed plan")?;
    tract_wgpu::ensure_wgpu_coverage(plan.model())
}
