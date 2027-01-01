//! Native Metal interop. Callers must use the returned device for external resources.

pub use ::metal as native;
use anyhow::Result;

pub use tract_metal::{Normalization, TensorLayout};

mod profile;
pub use profile::{NodeProfile, Profile};

mod run;
pub use run::Run;

/// Completion of commands submitted on the calling thread's Metal stream.
/// Clones may be moved to another thread or used to order another GPU queue.
#[derive(Debug, Clone)]
pub struct Completion(pub(crate) tract_metal::MetalCompletion);

impl Completion {
    /// Query completion without blocking, reporting any observed GPU error.
    pub fn is_complete(&self) -> Result<bool> {
        self.0.is_complete()
    }

    /// Wait on the host for this work and report any GPU error.
    pub fn wait(&self) -> Result<()> {
        self.0.wait()
    }

    /// Create a command buffer on `queue` with a GPU wait for this producer.
    /// Encode consumer work into it, commit it, and retain external backing owners until completion.
    pub fn command_buffer(&self, queue: &native::CommandQueueRef) -> Result<native::CommandBuffer> {
        self.0.command_buffer(queue)
    }

    /// Order later Tract commands on the calling thread after this submission on the GPU.
    pub fn enqueue_wait(&self) -> Result<()> {
        tract_metal::with_metal_stream(|stream| stream.wait_for(&self.0))
    }
}

/// The device used by the shared Metal runtime, retained for use by external resources.
pub fn device() -> Result<native::Device> {
    Ok(tract_metal::try_metal_context()?.device().to_owned())
}

/// Submit commands queued by this thread and return a completion handle.
/// The current work is not awaited; older buffers may apply bounded in-flight backpressure.
pub fn submit() -> Result<Completion> {
    tract_metal::with_metal_stream(|stream| stream.submit().map(Completion))
}

/// Wait for this thread's queued Metal work and report and clear its recorded GPU failure.
pub fn synchronize() -> Result<()> {
    tract_metal::with_metal_stream(|stream| stream.wait_until_completed())
}

/// Upload a host tensor to the Metal device without changing its dtype or layout.
/// Synchronize before timing a consumer if the upload must be excluded from that timing.
pub fn upload_tensor(tensor: &crate::Tensor) -> Result<crate::Tensor> {
    use tract_core::prelude::IntoTValue;
    use tract_gpu::device::DeviceContext;
    use tract_gpu::tensor::DeviceTensor;

    let context = tract_metal::try_metal_context()?;
    let tensor = DeviceTensor::Owned(context.tensor_to_device(tensor.0.clone().into_tvalue())?);
    Ok(crate::Tensor(std::sync::Arc::new(tensor.into_tensor())))
}

/// Queue non-sRGB RGBA8/BGRA8 texture ingest into an owned RGB tensor on this thread.
/// External producers must finish first; retain external backing owners until completion.
/// Consume on this stream or submit and enqueue a completion wait on the consumer stream.
pub fn tensor_from_texture(
    texture: &native::TextureRef,
    dt: crate::DatumType,
    layout: TensorLayout,
    normalization: Normalization,
) -> Result<crate::Tensor> {
    let tensor = tract_metal::tensor_from_texture(
        texture,
        crate::to_internal_dt(dt),
        layout,
        normalization,
    )?;
    Ok(crate::Tensor(std::sync::Arc::new(tensor.into_tensor())))
}

/// Upload tightly packed RGBA8 and normalize on the GPU, directly to f16 or f32 RGB storage.
pub fn tensor_from_rgba8_normalized(
    width: u32,
    height: u32,
    rgba: &[u8],
    dt: crate::DatumType,
    layout: TensorLayout,
    normalization: Normalization,
) -> Result<crate::Tensor> {
    let tensor = tract_metal::tensor_from_rgba8_normalized(
        width,
        height,
        rgba,
        crate::to_internal_dt(dt),
        layout,
        normalization,
    )?;
    Ok(crate::Tensor(std::sync::Arc::new(tensor.into_tensor())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_can_be_waited_on_another_thread() -> Result<()> {
        let completion = submit()?;
        let waiter = std::thread::spawn(move || completion.wait());
        waiter.join().expect("Metal completion waiter panicked")?;
        Ok(())
    }
}

#[cfg(test)]
mod texture_tests;

#[cfg(test)]
mod mask_tests;

pub use tract_metal::LaunchTapeStats;

/// Recording and successful replay counts for the calling thread's stream.
pub fn launch_tape_stats() -> Result<LaunchTapeStats> {
    tract_metal::launch_tape_stats()
}

#[cfg(test)]
mod tape_tests;
