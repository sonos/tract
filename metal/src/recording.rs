use metal::{
    Buffer, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceUsage, MTLSize, Resource,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

pub(crate) enum Command {
    Pipeline(ComputePipelineState),
    Buffer(u64, Option<Buffer>, u64),
    Resource(Resource, MTLResourceUsage),
    Bytes(Rc<dyn Fn(&ComputeCommandEncoderRef)>),
    Tensor(u64, Tensor),
    Memory(u64, u64),
    Groups(MTLSize, MTLSize),
    Threads(MTLSize, MTLSize),
}

#[derive(Default)]
pub(crate) struct Recorder {
    active: Cell<bool>,
    internal: Cell<usize>,
    recording: RefCell<Option<Recording>>,
}

#[derive(Default)]
struct Recording {
    commands: Vec<Command>,
    retained: Vec<DeviceTensor>,
    refused: bool,
}

impl std::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Recorder").field("active", &self.active.get()).finish()
    }
}

impl Recorder {
    pub(crate) fn active(&self) -> bool {
        self.active.get()
    }

    pub(crate) fn start(&self) -> TractResult<()> {
        ensure!(!self.active(), "Metal launch recording is already active");
        *self.recording.borrow_mut() = Some(Recording::default());
        self.active.set(true);
        Ok(())
    }

    pub(crate) fn push(&self, command: Command) {
        if self.active() {
            self.recording
                .borrow_mut()
                .as_mut()
                .expect("active recorder has storage")
                .commands
                .push(command);
        }
    }

    pub(crate) fn retain(&self, tensor: &DeviceTensor) {
        if self.active() {
            self.recording
                .borrow_mut()
                .as_mut()
                .expect("active recorder has storage")
                .retained
                .push(tensor.clone());
        }
    }

    pub(crate) fn refuse(&self) {
        if self.active() {
            self.recording.borrow_mut().as_mut().expect("active recorder has storage").refused =
                true;
        }
    }

    pub(crate) fn finish(&self) -> Option<RecordedLaunches> {
        self.active.set(false);
        let recording = self.recording.borrow_mut().take()?;
        if recording.refused {
            return None;
        }
        Some(RecordedLaunches { commands: recording.commands, retained: recording.retained })
    }
}

/// Captured compute bindings and launches with their native and Rust resource owners.
/// Unrecognized native encoder access refuses capture rather than producing a partial tape.
pub struct RecordedLaunches {
    commands: Vec<Command>,
    retained: Vec<DeviceTensor>,
}

impl std::fmt::Debug for RecordedLaunches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordedLaunches")
            .field("commands", &self.commands.len())
            .field("retained_tensors", &self.retained.len())
            .finish()
    }
}

impl RecordedLaunches {
    /// Re-encode one recorded turn into one command buffer, preserving dispatch order.
    /// `recorder` must be inactive. Input/output isolation is the caller's responsibility.
    pub(crate) fn replay(&self, stream: &crate::MetalStream) {
        let buffer = stream.command_buffer();
        for tensor in &self.retained {
            buffer.retain_tensor(tensor);
        }
        buffer.encode(|encoder| {
            for command in &self.commands {
                match command {
                    Command::Pipeline(p) => encoder.set_compute_pipeline_state(p),
                    Command::Buffer(i, b, offset) => encoder.set_buffer(*i, b.as_deref(), *offset),
                    Command::Resource(resource, usage) => encoder.use_resource(resource, *usage),
                    Command::Bytes(bind) => bind(encoder),
                    Command::Tensor(i, tensor) => encoder.set_tensor(*i, tensor),
                    Command::Memory(i, length) => {
                        encoder.set_threadgroup_memory_length(*i, *length)
                    }
                    Command::Groups(groups, threads) => {
                        encoder.dispatch_thread_groups(*groups, *threads)
                    }
                    Command::Threads(threads, group) => encoder.dispatch_threads(*threads, *group),
                }
            }
        });
    }
}

pub(crate) struct InternalAccess<'a>(Option<&'a Recorder>);
impl Drop for InternalAccess<'_> {
    fn drop(&mut self) {
        if let Some(recorder) = self.0 {
            recorder.internal.set(recorder.internal.get() - 1);
        }
    }
}

impl Recorder {
    pub(crate) fn internal(&self) -> InternalAccess<'_> {
        if self.active() {
            self.internal.set(self.internal.get() + 1);
            InternalAccess(Some(self))
        } else {
            InternalAccess(None)
        }
    }
    pub(crate) fn native_escape(&self) {
        if self.internal.get() == 0 {
            self.refuse();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::array::metal_copy_nd_dispatch;

    fn copy(source: &DeviceTensor, dest: &DeviceTensor) -> TractResult<()> {
        metal_copy_nd_dispatch(source, 0, source.strides(), dest, 0, dest.shape(), dest.strides())
    }

    #[test]
    fn recorded_bindings_replay_with_owned_uniforms_and_buffers() -> TractResult<()> {
        crate::try_metal_context()?;
        let input = DeviceTensor::from_shape(&[4], &[1.0f32, 2.0, 3.0, 4.0])?;
        let output = DeviceTensor::from_shape(&[4], &[0.0f32; 4])?;
        let launches = crate::with_metal_stream(|s| {
            let (_, launches) = s.record_launches(|| copy(&input, &output))?;
            s.wait_until_completed()?;
            launches.context("Copy capture was refused")
        })?;
        assert_eq!(output.to_host()?.as_ref(), &tensor1(&[1.0f32, 2.0, 3.0, 4.0]));
        let update = DeviceTensor::from_shape(&[4], &[9.0f32; 4])?;
        copy(&update, &input)?;
        drop(input);
        drop(update);
        crate::with_metal_stream(|s| {
            s.replay_launches(&launches)?;
            s.wait_until_completed()
        })?;
        assert_eq!(output.to_host()?.as_ref(), &tensor1(&[9.0f32; 4]));
        Ok(())
    }

    #[test]
    fn recording_survives_command_buffer_segmentation() -> TractResult<()> {
        crate::try_metal_context()?;
        let input = DeviceTensor::from_shape(&[4], &[3.0f32; 4])?;
        let output = DeviceTensor::from_shape(&[4], &[0.0f32; 4])?;
        crate::with_metal_stream(|s| {
            let (_, launches) = s.record_launches(|| {
                for _ in 0..12 {
                    copy(&input, &output)?;
                    s.commit_current()?;
                }
                Ok(())
            })?;
            let launches = launches.context("Segmented recording was refused")?;
            s.replay_launches(&launches)?;
            s.wait_until_completed()
        })?;
        assert_eq!(output.to_host()?.as_ref(), &tensor1(&[3.0f32; 4]));
        Ok(())
    }

    #[test]
    fn native_escapes_refuse_capture_and_error_unwind_reset_recording() -> TractResult<()> {
        crate::with_metal_stream(|s| {
            let (_, recorded) = s.record_launches(|| {
                let bytes = 3u32;
                s.command_buffer().encode(|e| e.set_bytes(0, 4, (&bytes as *const u32).cast()));
                Ok(())
            })?;
            assert!(recorded.is_none());
            let (_, recorded) = s.record_launches(|| {
                let _ = s.command_buffer().status();
                Ok(())
            })?;
            assert!(recorded.is_none());
            assert!(s.record_launches::<()>(|| anyhow::bail!("recording test error")).is_err());
            assert!(!s.recorder.active());
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = s.record_launches::<()>(|| panic!("recording test unwind"));
            }));
            assert!(panicked.is_err());
            assert!(!s.recorder.active());
            s.wait_until_completed()
        })
    }
}
