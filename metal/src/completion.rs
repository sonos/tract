use metal::{
    CommandBuffer, CommandBufferRef, CommandQueueRef, MTLCommandBufferStatus, SharedEvent,
};
use tract_core::internal::*;

/// Completion of submitted work on one Metal stream, independent of the submitting thread.
/// A dependent queue may wait on the GPU; host reads require `wait` and successful completion.
#[derive(Debug, Clone)]
pub struct MetalCompletion {
    pub(crate) buffers: Vec<CommandBuffer>,
    pub(crate) event: SharedEvent,
    pub(crate) device_id: u64,
}

impl MetalCompletion {
    /// Whether all submitted work has finished, reporting any observed GPU failure.
    pub fn is_complete(&self) -> TractResult<bool> {
        let mut complete = true;
        for buffer in &self.buffers {
            let status = buffer.status();
            ensure!(
                status != MTLCommandBufferStatus::Error,
                "Metal command buffer failed on the GPU: {}",
                objc::rc::autoreleasepool(|| crate::context::command_buffer_error(buffer))
            );
            complete &= status == MTLCommandBufferStatus::Completed;
        }
        Ok(complete)
    }

    /// Wait on the host for this submission, including earlier stream segments, and report errors.
    pub fn wait(&self) -> TractResult<()> {
        for buffer in &self.buffers {
            buffer.wait_until_completed();
        }
        ensure!(self.is_complete()?, "Metal submission did not complete");
        Ok(())
    }

    /// Create an owned command buffer whose first command waits for this submission on the GPU.
    /// The queue must use the producing device. The caller encodes and commits the returned buffer.
    /// GPU dependencies provide ordering; call `wait` to inspect the producer's final error status.
    pub fn command_buffer(&self, queue: &CommandQueueRef) -> TractResult<CommandBuffer> {
        ensure!(queue.device().registry_id() == self.device_id, "Metal queue uses another device");
        self.is_complete()?;
        let buffer = objc::rc::autoreleasepool(|| queue.new_command_buffer().to_owned());
        self.encode_wait(&buffer);
        Ok(buffer)
    }

    pub(crate) fn encode_wait(&self, buffer: &CommandBufferRef) {
        buffer.encode_wait_for_event(&self.event, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalStream;

    struct ReleaseGate(SharedEvent);

    impl Drop for ReleaseGate {
        fn drop(&mut self) {
            self.0.set_signaled_value(1);
        }
    }

    #[test]
    fn submission_and_external_consumer_wait_on_the_gpu() -> TractResult<()> {
        objc::rc::autoreleasepool(|| {
            let context = crate::try_metal_context()?;
            let stream = MetalStream::try_new()?;
            let gate = context.device().new_shared_event();
            let _release = ReleaseGate(gate.clone());
            stream.command_buffer().encode_wait_for_event(&gate, 1);
            let completion = stream.submit()?;
            assert!(!completion.is_complete()?);

            let queue = context.device().new_command_queue();
            let consumer = completion.command_buffer(&queue)?;
            let consumed = context.device().new_shared_event();
            consumer.encode_signal_event(&consumed, 1);
            consumer.commit();
            assert_eq!(consumed.signaled_value(), 0);
            gate.set_signaled_value(1);

            std::thread::spawn(move || completion.wait())
                .join()
                .expect("completion waiter panicked")?;
            consumer.wait_until_completed();
            assert_eq!(consumed.signaled_value(), 1);
            Ok(())
        })
    }

    #[test]
    fn another_stream_tracks_dependencies_without_accumulating_finished_work() -> TractResult<()> {
        let context = crate::try_metal_context()?;
        let producer = MetalStream::try_new()?;
        let consumer = MetalStream::try_new()?;
        let gate = context.device().new_shared_event();
        let _release = ReleaseGate(gate.clone());
        producer.command_buffer().encode_wait_for_event(&gate, 1);
        let produced = producer.submit()?;
        consumer.wait_for(&produced)?;
        let consumed = consumer.submit()?;
        assert!(!consumed.is_complete()?);
        assert_eq!(consumed.buffers.len(), 2);
        gate.set_signaled_value(1);
        consumed.wait()?;
        for _ in 0..16 {
            consumer.wait_for(&consumed)?;
            let next = consumer.submit()?;
            next.wait()?;
            assert_eq!(next.buffers.len(), 1);
        }
        Ok(())
    }
}
