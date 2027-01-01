//! WebGPU backend for tract, built on the `wgpu` crate.
//!
//! Requires a core WebGPU device (Vulkan, Metal, or Direct3D 12), natively
//! and in the browser. Compatibility mode is unsupported: a device whose only
//! backend is OpenGL ES 3.1 or Direct3D 11 cannot run these kernels. On
//! Android that is a phone without a Vulkan 1.1 driver.
//!
//! Native (Vulkan/Metal/DX12): blocking `request_adapter` / `PollType::Wait`.
//! Wasm (`wasm32-unknown-unknown`): enable wgpu's
//! `fragile-send-sync-non-atomic-wasm` feature (on by default here). That is
//! sound **only** because tract's browser CPU tiers compile **without**
//! atomics — `DeviceContext` / `OwnedDeviceTensor` require `Send + Sync`, and
//! wgpu's web types are `!Send`/`!Sync` otherwise.
//!
//! **Mutually exclusive** with the
//! `+atomics,+bulk-memory,+mutable-globals,+simd128` wasm-bindgen-rayon tier
//! (`linalg/MULTITHREAD_BENCHMARKS.md`). In a video call that is the correct
//! trade: inference must not take four CPU cores.
//!
//! Startup is one async (`wgpu_context_async`). After a lost device,
//! `wgpu_context_rebind` drops this thread's queue and installs a new one.
//! Tensors and pipelines from the old device are invalid and must be rebuilt.
//! Fully-covered models stay
//! synchronous: **one await at the end of `run()`**. On web, `PollType::Wait`
//! is a no-op — do not use blocking `to_host` unless Cargo feature `jspi` is
//! on (JSPI suspends across `mapAsync`; Safari 26 lacks it, Safari 27 has it).
//! Await [`to_host_async`] **once** after `run()` on the default wasm path.
//!
//! `DeviceBuffer::ptr()` is an identity of the `wgpu::Buffer` handle, not a
//! GPU address. Kernels downcast `WgpuBuffer` and bind
//! `(buffer, byte_offset as uniform)`.

mod context;
pub mod coverage;
pub mod jspi;
pub mod kernels;
mod launch_tape;
mod memory;
pub mod ops;
mod pipeline;
mod rewrite_rules;
mod tensor;
mod test_utils;
mod tests;
mod transform;
mod utils;
#[cfg(target_arch = "wasm32")]
mod wasm_record;

use tract_core::internal::*;
use tract_core::transform::ModelTransform;

pub use memory::WgpuTurnHandler;

pub use crate::context::{
    CACHE_STATS, KernelTime, WgpuBuffer, WgpuContext, WgpuQueue, clear_wgpu_context,
    compile_pipelines, set_dispatch_capture, take_dispatch_labels, try_wgpu_context, wgpu_context,
    wgpu_context_async, wgpu_context_created, wgpu_context_rebind, with_wgpu_queue,
};
pub use crate::coverage::{UncoveredOp, ensure_wgpu_coverage, mid_graph_readbacks, uncovered_ops};
pub use crate::jspi::{hybrid_fallback_available, jspi_in_browser};
pub use crate::kernels::ingest::{
    Normalization, tensor_from_nv12, tensor_from_rgb565, tensor_from_rgba8,
    tensor_from_rgba8_normalized, tensor_from_texture, tensor_to_texture,
};
#[cfg(target_arch = "wasm32")]
pub use crate::kernels::ingest::{
    tensor_from_external_image, tensor_from_external_image_normalized, tensor_from_video_frame,
    tensor_from_video_frame_region,
};

/// The `GPUDevice` this backend runs on, so a compositor in the page can be
/// built against the same device and read the mask where it already is.
#[cfg(target_arch = "wasm32")]
pub fn webgpu_device() -> Option<wasm_bindgen::JsValue> {
    use wasm_bindgen::JsCast;
    wgpu_context().device().as_webgpu().map(|d| d.clone().unchecked_into())
}

/// A texture this backend can write a mask into, handed to the page as a
/// `GPUTexture`.
#[cfg(target_arch = "wasm32")]
pub fn mask_texture(
    width: u32,
    height: u32,
) -> TractResult<(wgpu::Texture, wasm_bindgen::JsValue)> {
    use wasm_bindgen::JsCast;
    let texture = wgpu_context().device().create_texture(&wgpu::TextureDescriptor {
        label: Some("tract-wgpu-mask"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let handle = texture
        .as_webgpu()
        .context("mask texture is not a WebGPU texture")?
        .clone()
        .unchecked_into();
    Ok((texture, handle))
}
pub use crate::transform::WgpuTransform;

use crate::launch_tape::TapedRunnable;
use crate::utils::get_wgpu_buffer;
use tract_gpu::tensor::DeviceTensor;

/// Single await after `run()` on web (and a blocking poll on native).
pub async fn to_host_async(tensor: &DeviceTensor) -> TractResult<Tensor> {
    let ctx = wgpu_context();
    let buffer = get_wgpu_buffer(tensor).inner.clone();
    let offset = tensor.buffer_offset::<usize>() as u64;
    let len = (tensor.len() * tensor.datum_type().size_of()) as u64;
    let bytes = ctx.download_async(&buffer, offset, len).await?;
    unsafe { Tensor::from_raw_dt(tensor.datum_type(), tensor.shape(), &bytes) }
}

#[derive(Debug)]
struct WgpuRuntime;

impl Runtime for WgpuRuntime {
    fn name(&self) -> StaticName {
        "wgpu".into()
    }

    fn prepare_with_options(
        &self,
        mut model: TypedModel,
        options: &RunOptions,
    ) -> TractResult<Box<dyn Runnable>> {
        WgpuTransform.transform(&mut model)?;
        model = model.into_optimized()?;
        if hybrid_fallback_available() {
            let bad = uncovered_ops(&model)?;
            if !bad.is_empty() {
                let list = bad
                    .iter()
                    .map(|u| format!("{} (node {:?})", u.op, u.node))
                    .collect::<Vec<_>>()
                    .join(", ");
                log::warn!(
                    "tract-wgpu hybrid fallback: running on CPU for {list}. \
                     Covered ops stay on GPU."
                );
            }
        } else {
            ensure_wgpu_coverage(&model)?;
        }

        let options = RunOptions { skip_order_opt_ram: true, ..options.clone() };
        let mut runnable = TypedSimplePlan::build(model, &options)?;
        let handler =
            memory::WgpuTurnHandler::for_plan(&runnable, options.memory_sizing_hints.as_ref())?;
        runnable = runnable.with_turn_handler(handler);

        // Constants computed above must reach the device before another thread's queue reads them.
        with_wgpu_queue(|q| {
            q.submit_before_copy();
            Ok(())
        })?;

        let plan = Arc::new(runnable);
        plan.register_metrics();
        if launch_tape::TRACT_WGPU_LAUNCH_TAPE.get() && TapedRunnable::fits(&plan)? {
            return Ok(Box::new(TapedRunnable::new(plan)));
        }
        Ok(Box::new(plan))
    }

    fn check(&self) -> TractResult<()> {
        try_wgpu_context()?;
        Ok(())
    }
}

register_runtime!(WgpuRuntime = WgpuRuntime);
