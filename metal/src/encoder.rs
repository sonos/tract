use metal::{ComputeCommandEncoderRef, ComputePipelineStateRef, MTLResourceUsage, MTLSize};
use std::cell::{Cell, RefCell};
use std::ops::Deref;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::recording::{Command, Recorder};
use crate::utils::get_metal_buffer;
use std::rc::Rc;

pub trait EncoderExt {
    fn set_metal_tensor(&self, idx: u64, t: &DeviceTensor, usage: MTLResourceUsage);
    fn set_metal_tensor_with_offset(
        &self,
        idx: u64,
        t: &DeviceTensor,
        offset: u64,
        usage: MTLResourceUsage,
    );
    fn set_tensor(&self, idx: u64, t: &Tensor);
    fn set_slice<T: Copy>(&self, idx: u64, data: &[T]);
}

impl EncoderExt for ComputeCommandEncoderRef {
    fn set_metal_tensor(&self, idx: u64, t: &DeviceTensor, usage: MTLResourceUsage) {
        let buffer = get_metal_buffer(t);
        self.set_buffer(idx, Some(buffer), t.buffer_offset());
        self.use_resource(buffer, usage);
    }

    fn set_metal_tensor_with_offset(
        &self,
        idx: u64,
        t: &DeviceTensor,
        offset: u64,
        usage: MTLResourceUsage,
    ) {
        let buffer = get_metal_buffer(t);
        self.set_buffer(idx, Some(buffer), t.buffer_offset::<u64>() + offset);
        self.use_resource(buffer, usage);
    }

    fn set_tensor(&self, idx: u64, t: &Tensor) {
        self.set_bytes(idx, (t.datum_type().size_of() * t.len()) as _, unsafe {
            t.as_ptr_unchecked::<u8>()
        } as *const _);
    }

    fn set_slice<T: Copy>(&self, idx: u64, data: &[T]) {
        self.set_bytes(idx, std::mem::size_of_val(data) as _, data.as_ptr() as *const _)
    }
}

/// Bound pipeline and launch names shared by all handles of one command buffer.
#[derive(Debug, Default)]
pub(crate) struct CommandBufferTrace {
    pub pipeline: Option<String>,
    pub kernel_names: Vec<String>,
}

/// A compute encoder that retains bound tensor owners and counts kernel launches.
/// Tensor bindings retain their Rust owners on this command buffer; bindings and
/// other encoder configuration do not count as dispatches.
pub struct TComputeCommandEncoder<'a> {
    inner: &'a ComputeCommandEncoderRef,
    dispatches: &'a Cell<usize>,
    retained: &'a RefCell<Vec<DeviceTensor>>,
    trace: &'a RefCell<CommandBufferTrace>,
    recorder: Option<&'a Recorder>,
}

impl<'a> TComputeCommandEncoder<'a> {
    pub(crate) fn new(
        inner: &'a ComputeCommandEncoderRef,
        dispatches: &'a Cell<usize>,
        retained: &'a RefCell<Vec<DeviceTensor>>,
        trace: &'a RefCell<CommandBufferTrace>,
        recorder: Option<&'a Recorder>,
    ) -> Self {
        Self { inner, dispatches, retained, trace, recorder }
    }

    /// Bind a labeled pipeline; its label is recorded for each launch on this buffer.
    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipelineStateRef) {
        self.inner.set_compute_pipeline_state(pipeline);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Pipeline(pipeline.to_owned()));
        }
        if cfg!(test) || log::log_enabled!(target: "tract_metal::context", log::Level::Trace) {
            self.trace.borrow_mut().pipeline = Some(pipeline.label().to_owned());
        } else {
            self.trace.borrow_mut().pipeline = None;
        }
    }

    fn record_launch(&self) {
        self.dispatches.set(self.dispatches.get().saturating_add(1));
        if cfg!(test) || log::log_enabled!(target: "tract_metal::context", log::Level::Trace) {
            let mut trace = self.trace.borrow_mut();
            if let Some(name) = trace.pipeline.clone() {
                trace.kernel_names.push(name);
            }
        }
    }

    /// Bind a tensor and retain its Rust owner on the consuming command buffer.
    pub fn set_metal_tensor(&self, idx: u64, tensor: &DeviceTensor, usage: MTLResourceUsage) {
        self.retained.borrow_mut().push(tensor.clone());
        self.inner.set_metal_tensor(idx, tensor, usage);
        self.record_tensor(idx, tensor, 0, usage);
    }

    /// Bind a tensor at a byte offset and retain its Rust owner on this command buffer.
    pub fn set_metal_tensor_with_offset(
        &self,
        idx: u64,
        tensor: &DeviceTensor,
        offset: u64,
        usage: MTLResourceUsage,
    ) {
        self.retained.borrow_mut().push(tensor.clone());
        self.inner.set_metal_tensor_with_offset(idx, tensor, offset, usage);
        self.record_tensor(idx, tensor, offset, usage);
    }

    fn record_tensor(&self, idx: u64, tensor: &DeviceTensor, offset: u64, usage: MTLResourceUsage) {
        if let Some(recorder) = self.recorder {
            recorder.retain(tensor);
            let buffer = get_metal_buffer(tensor);
            recorder.push(Command::Buffer(
                idx,
                Some(buffer.to_owned()),
                tensor.buffer_offset::<u64>() + offset,
            ));
            let resource: &metal::ResourceRef = buffer;
            recorder.push(Command::Resource(resource.to_owned(), usage));
        }
    }

    /// Bind a native buffer and retain its binding in an active recording.
    pub fn set_buffer(&self, index: u64, buffer: Option<&metal::BufferRef>, offset: u64) {
        self.inner.set_buffer(index, buffer, offset);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Buffer(index, buffer.map(ToOwned::to_owned), offset));
        }
    }

    /// Declare resource usage and retain the resource in an active recording.
    pub fn use_resource(&self, resource: &metal::ResourceRef, usage: MTLResourceUsage) {
        self.inner.use_resource(resource, usage);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Resource(resource.to_owned(), usage));
        }
    }

    /// Set threadgroup storage and capture its byte length.
    pub fn set_threadgroup_memory_length(&self, index: u64, length: u64) {
        self.inner.set_threadgroup_memory_length(index, length);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Memory(index, length));
        }
    }

    /// Bind host tensor bytes, snapshotting their owner for replay.
    pub fn set_tensor(&self, index: u64, tensor: &Tensor) {
        self.inner.set_tensor(index, tensor);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Tensor(index, tensor.clone()));
        }
    }

    /// Bind copied uniform values, owning a snapshot when recording.
    pub fn set_slice<T: Copy + 'static>(&self, index: u64, data: &[T]) {
        self.inner.set_slice(index, data);
        if let Some(recorder) = self.recorder {
            let data = data.to_vec();
            recorder.push(Command::Bytes(Rc::new(move |encoder| encoder.set_slice(index, &data))));
        }
    }

    /// Encode a threadgroup launch and count it toward this buffer's submission threshold.
    pub fn dispatch_thread_groups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        self.inner.dispatch_thread_groups(groups, threads_per_group);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Groups(groups, threads_per_group));
        }
        self.record_launch();
    }

    /// Encode a thread launch and count it toward this buffer's submission threshold.
    pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        self.inner.dispatch_threads(threads, threads_per_group);
        if let Some(recorder) = self.recorder {
            recorder.push(Command::Threads(threads, threads_per_group));
        }
        self.record_launch();
    }
}

impl Deref for TComputeCommandEncoder<'_> {
    type Target = ComputeCommandEncoderRef;

    fn deref(&self) -> &Self::Target {
        if let Some(recorder) = self.recorder {
            recorder.refuse();
        }
        self.inner
    }
}
