//! The `metal` crate surface `tract-metal` already calls, backed by `objc2-metal`.
//!
//! Kernel code keeps the helper calls it already uses. Object lifetime, buffer
//! allocation, and the Objective-C messages live here.

use std::ffi::c_void;
use std::fmt;
use std::path::Path;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::{Retained, Weak};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLBuffer as MTLBufferProtocol, MTLCaptureDescriptor as MTLCaptureDescriptorObject,
    MTLCaptureDestination as ObjcCaptureDestination, MTLCaptureManager as MTLCaptureManagerObject,
    MTLCommandBuffer as MTLCommandBufferProtocol, MTLCommandEncoder,
    MTLCommandQueue as MTLCommandQueueProtocol,
    MTLComputeCommandEncoder as MTLComputeCommandEncoderProtocol,
    MTLComputePassDescriptor as MTLComputePassDescriptorObject,
    MTLComputePassSampleBufferAttachmentDescriptor,
    MTLComputePipelineDescriptor as MTLComputePipelineDescriptorObject,
    MTLComputePipelineState as MTLComputePipelineStateProtocol,
    MTLCounterSampleBuffer as MTLCounterSampleBufferProtocol,
    MTLCounterSampleBufferDescriptor as MTLCounterSampleBufferDescriptorObject,
    MTLCounterSet as MTLCounterSetProtocol, MTLCreateSystemDefaultDevice,
    MTLDevice as MTLDeviceProtocol, MTLEvent, MTLFunction as MTLFunctionProtocol,
    MTLFunctionConstantValues as MTLFunctionConstantValuesObject, MTLLibrary as MTLLibraryProtocol,
    MTLResource, MTLSharedEvent as MTLSharedEventProtocol,
};

pub use objc2_foundation::NSRange;
pub use objc2_metal::{
    MTLCommandBufferStatus, MTLCounterSamplingPoint, MTLResourceOptions, MTLResourceUsage,
};

/// `metal` crate width. Kernel code mixes this with `u64` and `usize`.
pub type NSUInteger = u64;

fn nsu(value: u64) -> objc2_foundation::NSUInteger {
    value as objc2_foundation::NSUInteger
}

/// Function-constant types. Discriminants match Metal so a constant can be
/// passed through as `usize`.
#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MTLDataType {
    Float = 3,
    Half = 16,
    Int = 29,
    UInt = 33,
    UShort = 41,
    Bool = 53,
}

impl MTLDataType {
    fn into_objc(self) -> objc2_metal::MTLDataType {
        objc2_metal::MTLDataType(self as u64 as objc2_foundation::NSUInteger)
    }
}

/// Threadgroup and grid size. Field names match the `metal` crate so kernel
/// launches stay unchanged.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MTLSize {
    pub width: NSUInteger,
    pub height: NSUInteger,
    pub depth: NSUInteger,
}

// `MTLCreateSystemDefaultDevice` is resolved from CoreGraphics.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

impl MTLSize {
    pub fn new(width: NSUInteger, height: NSUInteger, depth: NSUInteger) -> Self {
        Self { width, height, depth }
    }

    fn into_objc(self) -> objc2_metal::MTLSize {
        objc2_metal::MTLSize {
            width: nsu(self.width),
            height: nsu(self.height),
            depth: nsu(self.depth),
        }
    }
}

/// Capture destination names used by the existing helper.
#[derive(Clone, Copy, Debug)]
pub enum MTLCaptureDestination {
    GpuTraceDocument,
}

impl MTLCaptureDestination {
    fn into_objc(self) -> ObjcCaptureDestination {
        match self {
            Self::GpuTraceDocument => ObjcCaptureDestination::GPUTraceDocument,
        }
    }
}

fn nsstring(value: &str) -> Retained<NSString> {
    NSString::from_str(value)
}

fn nserror(error: Retained<objc2_foundation::NSError>) -> String {
    error.localizedDescription().to_string()
}

macro_rules! owned_protocol {
    ($name:ident, $protocol:ident) => {
        #[derive(Clone)]
        pub struct $name(Retained<ProtocolObject<dyn $protocol>>);

        impl $name {
            fn from_retained(inner: Retained<ProtocolObject<dyn $protocol>>) -> Self {
                Self(inner)
            }

            pub fn as_ptr(&self) -> *mut c_void {
                Retained::as_ptr(&self.0) as *mut c_void
            }

            pub fn to_owned(&self) -> Self {
                self.clone()
            }

            pub fn weak(&self) -> Weak<ProtocolObject<dyn $protocol>> {
                Weak::from_retained(&self.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_tuple(stringify!($name)).field(&self.as_ptr()).finish()
            }
        }

        // Metal objects are reference-counted and the previous wrappers were
        // Send + Sync. Buffer identity is shared across tensors and threads.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
    };
}

owned_protocol!(Device, MTLDeviceProtocol);
owned_protocol!(Buffer, MTLBufferProtocol);
owned_protocol!(CommandQueue, MTLCommandQueueProtocol);
owned_protocol!(CommandBuffer, MTLCommandBufferProtocol);
owned_protocol!(ComputeCommandEncoder, MTLComputeCommandEncoderProtocol);
owned_protocol!(Library, MTLLibraryProtocol);
owned_protocol!(Function, MTLFunctionProtocol);
owned_protocol!(ComputePipelineState, MTLComputePipelineStateProtocol);
owned_protocol!(CounterSet, MTLCounterSetProtocol);
owned_protocol!(CounterSampleBuffer, MTLCounterSampleBufferProtocol);
owned_protocol!(SharedEvent, MTLSharedEventProtocol);

impl SharedEvent {
    pub fn set_signaled_value(&self, value: u64) {
        self.0.setSignaledValue(value);
    }
}

pub type CommandBufferRef = CommandBuffer;
pub type ComputeCommandEncoderRef = ComputeCommandEncoder;
pub type ComputePipelineStateRef = ComputePipelineState;
pub type CounterSampleBufferRef = CounterSampleBuffer;

impl Device {
    pub fn system_default() -> Option<Self> {
        MTLCreateSystemDefaultDevice().map(Self::from_retained)
    }

    pub fn as_ref(&self) -> &Self {
        self
    }

    pub fn name(&self) -> String {
        self.0.name().to_string()
    }

    /// `-[MTLDevice architecture].name`, absent before macOS 14.
    pub fn architecture_name(&self) -> Option<String> {
        if !self.0.respondsToSelector(sel!(architecture)) {
            return None;
        }
        Some(self.0.architecture().name().to_string())
    }

    pub fn new_shared_event(&self) -> SharedEvent {
        SharedEvent::from_retained(
            self.0.newSharedEvent().expect("Metal device created no shared event"),
        )
    }

    pub fn new_command_queue(&self) -> CommandQueue {
        CommandQueue::from_retained(
            self.0.newCommandQueue().expect("Metal device created no command queue"),
        )
    }

    pub fn new_library_with_source(
        &self,
        source: &str,
        _options: &CompileOptions,
    ) -> Result<Library, String> {
        self.0
            .newLibraryWithSource_options_error(&nsstring(source), None)
            .map(Library::from_retained)
            .map_err(nserror)
    }

    pub fn new_library_with_data(&self, data: &[u8]) -> Result<Library, String> {
        let dispatch = dispatch2::DispatchData::from_bytes(data);
        self.0.newLibraryWithData_error(&dispatch).map(Library::from_retained).map_err(nserror)
    }

    pub fn new_compute_pipeline_state(
        &self,
        descriptor: &ComputePipelineDescriptor,
    ) -> Result<ComputePipelineState, String> {
        self.0
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor.0,
                objc2_metal::MTLPipelineOption::None,
                None,
            )
            .map(ComputePipelineState::from_retained)
            .map_err(nserror)
    }

    pub fn new_buffer_with_data(
        &self,
        bytes: *const c_void,
        length: NSUInteger,
        options: MTLResourceOptions,
    ) -> Buffer {
        let pointer = NonNull::new(bytes as *mut c_void).expect("Metal buffer bytes pointer");
        let buffer =
            unsafe { self.0.newBufferWithBytes_length_options(pointer, nsu(length), options) }
                .expect("Metal device created no buffer");
        Buffer::from_retained(buffer)
    }

    /// Wrap host bytes. `deallocator` runs when Metal releases the buffer, and
    /// must keep those bytes alive until then.
    pub fn new_buffer_with_bytes_no_copy<F>(
        &self,
        bytes: *const c_void,
        length: NSUInteger,
        options: MTLResourceOptions,
        deallocator: F,
    ) -> Buffer
    where
        F: Fn(*const c_void, NSUInteger) + 'static,
    {
        let pointer = NonNull::new(bytes as *mut c_void).expect("Metal no-copy buffer pointer");
        let block = RcBlock::new(move |ptr: NonNull<c_void>, len: objc2_foundation::NSUInteger| {
            deallocator(ptr.as_ptr() as *const c_void, len as NSUInteger);
        });
        let buffer = unsafe {
            self.0.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer,
                nsu(length),
                options,
                Some(&block),
            )
        }
        .expect("Metal device created no no-copy buffer");
        Buffer::from_retained(buffer)
    }

    pub fn supports_counter_sampling(&self, point: MTLCounterSamplingPoint) -> bool {
        self.0.supportsCounterSampling(point)
    }

    pub fn counter_sets(&self) -> Vec<CounterSet> {
        let Some(sets) = self.0.counterSets() else {
            return Vec::new();
        };
        (0..sets.count())
            .map(|index| CounterSet::from_retained(sets.objectAtIndex(index)))
            .collect()
    }

    pub fn new_counter_sample_buffer_with_descriptor(
        &self,
        descriptor: &CounterSampleBufferDescriptor,
    ) -> Result<CounterSampleBuffer, String> {
        self.0
            .newCounterSampleBufferWithDescriptor_error(&descriptor.0)
            .map(CounterSampleBuffer::from_retained)
            .map_err(nserror)
    }

    pub fn sample_timestamps(&self, cpu: &mut u64, gpu: &mut u64) {
        let cpu = NonNull::from(cpu);
        let gpu = NonNull::from(gpu);
        unsafe { self.0.sampleTimestamps_gpuTimestamp(cpu, gpu) }
    }
}

impl Buffer {
    pub fn length(&self) -> NSUInteger {
        self.0.length() as NSUInteger
    }

    pub fn contents(&self) -> *mut c_void {
        self.0.contents().as_ptr()
    }

    pub fn gpu_address(&self) -> u64 {
        self.0.gpuAddress()
    }
}

impl CommandQueue {
    pub fn new_command_buffer(&self) -> CommandBuffer {
        CommandBuffer::from_retained(
            self.0.commandBuffer().expect("Metal command queue created no command buffer"),
        )
    }
}

impl CommandBuffer {
    pub fn new_compute_command_encoder(&self) -> ComputeCommandEncoder {
        ComputeCommandEncoder::from_retained(
            self.0
                .computeCommandEncoder()
                .expect("Metal command buffer created no compute encoder"),
        )
    }

    pub fn compute_command_encoder_with_descriptor(
        &self,
        descriptor: &ComputePassDescriptor,
    ) -> ComputeCommandEncoder {
        ComputeCommandEncoder::from_retained(
            self.0
                .computeCommandEncoderWithDescriptor(&descriptor.0)
                .expect("Metal command buffer created no compute encoder"),
        )
    }

    pub fn status(&self) -> MTLCommandBufferStatus {
        self.0.status()
    }

    pub fn commit(&self) {
        self.0.commit();
    }

    pub fn wait_until_completed(&self) {
        self.0.waitUntilCompleted();
    }

    pub fn encode_wait_for_event(&self, event: &SharedEvent, value: u64) {
        let event = ProtocolObject::<dyn MTLEvent>::from_ref(&*event.0);
        self.0.encodeWaitForEvent_value(event, value);
    }

    pub fn error_description(&self) -> String {
        match self.0.error() {
            Some(error) => error.localizedDescription().to_string(),
            None => "no error reported".to_string(),
        }
    }
}

impl ComputeCommandEncoder {
    pub fn set_compute_pipeline_state(&self, pipeline: &ComputePipelineState) {
        self.0.setComputePipelineState(&pipeline.0);
    }

    pub fn set_buffer(&self, index: u64, buffer: Option<&Buffer>, offset: u64) {
        unsafe {
            self.0.setBuffer_offset_atIndex(
                buffer.map(|buffer| &*buffer.0),
                nsu(offset),
                nsu(index),
            );
        }
    }

    pub fn set_bytes(&self, index: u64, length: u64, bytes: *const c_void) {
        let pointer = NonNull::new(bytes as *mut c_void).expect("Metal setBytes pointer");
        unsafe {
            self.0.setBytes_length_atIndex(pointer, nsu(length), nsu(index));
        }
    }

    pub fn set_threadgroup_memory_length(&self, index: u64, length: u64) {
        unsafe {
            self.0.setThreadgroupMemoryLength_atIndex(nsu(length), nsu(index));
        }
    }

    pub fn use_resource(&self, buffer: &Buffer, usage: MTLResourceUsage) {
        let resource = ProtocolObject::<dyn MTLResource>::from_ref(&*buffer.0);
        self.0.useResource_usage(resource, usage);
    }

    pub fn dispatch_thread_groups(&self, groups: MTLSize, threads_per_group: MTLSize) {
        self.0.dispatchThreadgroups_threadsPerThreadgroup(
            groups.into_objc(),
            threads_per_group.into_objc(),
        );
    }

    pub fn dispatch_threads(&self, threads: MTLSize, threads_per_group: MTLSize) {
        self.0.dispatchThreads_threadsPerThreadgroup(
            threads.into_objc(),
            threads_per_group.into_objc(),
        );
    }

    pub fn end_encoding(&self) {
        self.0.endEncoding();
    }
}

impl Library {
    pub fn get_function(
        &self,
        name: &str,
        constants: Option<FunctionConstantValues>,
    ) -> Result<Function, String> {
        let name = nsstring(name);
        let function = match constants {
            Some(constants) => self
                .0
                .newFunctionWithName_constantValues_error(&name, &constants.0)
                .map_err(nserror)?,
            None => self
                .0
                .newFunctionWithName(&name)
                .ok_or_else(|| format!("Function '{}' does not exist", name))?,
        };
        Ok(Function::from_retained(function))
    }

    pub fn function_names(&self) -> Vec<String> {
        let names = self.0.functionNames();
        (0..names.count()).map(|index| names.objectAtIndex(index).to_string()).collect()
    }
}

impl ComputePipelineState {
    pub fn label(&self) -> String {
        self.0.label().map(|label| label.to_string()).unwrap_or_default()
    }

    pub fn max_total_threads_per_threadgroup(&self) -> NSUInteger {
        self.0.maxTotalThreadsPerThreadgroup() as NSUInteger
    }

    pub fn thread_execution_width(&self) -> NSUInteger {
        self.0.threadExecutionWidth() as NSUInteger
    }
}

impl CounterSet {
    pub fn name(&self) -> String {
        self.0.name().to_string()
    }
}

impl CounterSampleBuffer {
    /// Resolve `wanted` timestamp samples. Each sample is one `u64`.
    pub fn resolve_timestamps(&self, wanted: usize) -> Result<Vec<u64>, String> {
        let resolved = unsafe { self.0.resolveCounterRange(NSRange::new(0, wanted)) }
            .ok_or_else(|| format!("The device resolved none of {wanted} timestamps sampled"))?;
        let bytes = resolved.to_vec();
        let expected = wanted * std::mem::size_of::<u64>();
        if bytes.len() < expected {
            return Err(format!(
                "The device resolved {} bytes of the {expected} a timestamp range needs",
                bytes.len()
            ));
        }
        let mut timestamps = vec![0u64; wanted];
        for (slot, chunk) in timestamps.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *slot = u64::from_ne_bytes(*chunk);
        }
        Ok(timestamps)
    }
}

#[derive(Clone)]
pub struct CompileOptions;

impl CompileOptions {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Clone)]
pub struct FunctionConstantValues(Retained<MTLFunctionConstantValuesObject>);

impl FunctionConstantValues {
    pub fn new() -> Self {
        Self(MTLFunctionConstantValuesObject::new())
    }

    pub fn set_constant_value_at_index(&self, value: *const c_void, ty: MTLDataType, index: u64) {
        let pointer = NonNull::new(value as *mut c_void).expect("Metal function constant pointer");
        unsafe {
            self.0.setConstantValue_type_atIndex(pointer, ty.into_objc(), nsu(index));
        }
    }
}

#[derive(Clone)]
pub struct ComputePipelineDescriptor(Retained<MTLComputePipelineDescriptorObject>);

impl ComputePipelineDescriptor {
    pub fn new() -> Self {
        Self(MTLComputePipelineDescriptorObject::new())
    }

    pub fn set_compute_function(&self, function: Option<&Function>) {
        self.0.setComputeFunction(function.map(|function| &*function.0));
    }

    pub fn set_label(&self, label: &str) {
        self.0.setLabel(Some(&nsstring(label)));
    }
}

#[derive(Clone)]
pub struct ComputePassDescriptor(Retained<MTLComputePassDescriptorObject>);

impl ComputePassDescriptor {
    pub fn new() -> Self {
        Self(MTLComputePassDescriptorObject::computePassDescriptor())
    }

    pub fn sample_buffer_attachments(&self) -> ComputePassSampleAttachments {
        ComputePassSampleAttachments(self.0.sampleBufferAttachments())
    }
}

pub struct ComputePassSampleAttachments(
    Retained<objc2_metal::MTLComputePassSampleBufferAttachmentDescriptorArray>,
);

impl ComputePassSampleAttachments {
    pub fn object_at(&self, index: usize) -> Option<ComputePassSampleAttachment> {
        let attachment = unsafe { self.0.objectAtIndexedSubscript(nsu(index as u64)) };
        Some(ComputePassSampleAttachment(attachment))
    }
}

pub struct ComputePassSampleAttachment(Retained<MTLComputePassSampleBufferAttachmentDescriptor>);

impl ComputePassSampleAttachment {
    pub fn set_sample_buffer(&self, buffer: &CounterSampleBuffer) {
        self.0.setSampleBuffer(Some(&buffer.0));
    }

    pub fn set_start_of_encoder_sample_index(&self, index: NSUInteger) {
        unsafe { self.0.setStartOfEncoderSampleIndex(nsu(index)) }
    }

    pub fn set_end_of_encoder_sample_index(&self, index: NSUInteger) {
        unsafe { self.0.setEndOfEncoderSampleIndex(nsu(index)) }
    }
}

#[derive(Clone)]
pub struct CounterSampleBufferDescriptor(Retained<MTLCounterSampleBufferDescriptorObject>);

impl CounterSampleBufferDescriptor {
    pub fn new() -> Self {
        Self(MTLCounterSampleBufferDescriptorObject::new())
    }

    pub fn set_counter_set(&self, counter_set: &CounterSet) {
        self.0.setCounterSet(Some(&counter_set.0));
    }

    pub fn set_storage_mode(&self, mode: MTLStorageMode) {
        self.0.setStorageMode(mode);
    }

    pub fn set_sample_count(&self, count: u64) {
        unsafe { self.0.setSampleCount(nsu(count)) }
    }
}

pub use objc2_metal::MTLStorageMode;

pub struct CaptureDescriptor(Retained<MTLCaptureDescriptorObject>);

impl CaptureDescriptor {
    pub fn new() -> Self {
        Self(MTLCaptureDescriptorObject::new())
    }

    pub fn set_destination(&self, destination: MTLCaptureDestination) {
        self.0.setDestination(destination.into_objc());
    }

    pub fn set_capture_device(&self, device: &Device) {
        let object = unsafe { &*(Retained::as_ptr(&device.0) as *const objc2::runtime::AnyObject) };
        unsafe { self.0.setCaptureObject(Some(object)) }
    }

    pub fn set_output_url(&self, path: impl AsRef<Path>) {
        let path = path.as_ref().to_string_lossy();
        let url = NSURL::fileURLWithPath(&nsstring(&path));
        self.0.setOutputURL(Some(&url));
    }
}

pub struct CaptureManager(Retained<MTLCaptureManagerObject>);

impl CaptureManager {
    pub fn shared() -> Self {
        Self(unsafe { MTLCaptureManagerObject::sharedCaptureManager() })
    }

    pub fn start_capture(&self, descriptor: &CaptureDescriptor) -> Result<(), String> {
        self.0.startCaptureWithDescriptor_error(&descriptor.0).map_err(nserror)
    }

    pub fn stop_capture(&self) {
        self.0.stopCapture();
    }
}
