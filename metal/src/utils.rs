#![allow(clippy::missing_safety_doc)]

use crate::context::MetalBuffer;
use crate::mtl::Buffer;
use tract_gpu::tensor::DeviceTensor;

pub fn get_metal_buffer(tensor: &DeviceTensor) -> &Buffer {
    if let Some(metal_buffer) = tensor.device_buffer().downcast_ref::<MetalBuffer>() {
        &metal_buffer.inner
    } else {
        panic!("Non-Metal Buffer accessed during Metal execution")
    }
}
#[cfg(test)]
pub use tests::with_borrowed_metal_stream;

#[cfg(test)]
mod tests {
    use crate::MetalStream;
    use tract_core::internal::*;

    pub fn with_borrowed_metal_stream<T, F: FnOnce(&MetalStream) -> TractResult<T>>(
        f: F,
    ) -> TractResult<T> {
        objc2::rc::autoreleasepool(|_| crate::with_metal_stream(f))
    }
}
