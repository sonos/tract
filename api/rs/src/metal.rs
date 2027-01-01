//! Native Metal interop. Callers must use the returned device for external resources.

pub use ::metal as native;
use anyhow::Result;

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
