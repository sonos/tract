use crate::encoder::EncoderExt;
use crate::kernels::LibraryName;
use crate::kernels::ingest::TensorLayout;
use metal::{
    MTLPixelFormat, MTLResourceUsage, MTLSize, MTLTextureType, MTLTextureUsage, TextureRef,
};
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

/// Queue a dense, batch-one, single-channel f16/f32 mask into an R8Unorm or RGBA8Unorm texture.
/// Dimensions must match exactly, with the runtime's device and shader-write usage.
/// Values clamp to [0,1]; RGBA output repeats the mask in RGB and sets alpha to one.
/// Order the mask producer first and retain external texture backing owners until completion.
pub fn tensor_to_texture(
    mask: &DeviceTensor,
    texture: &TextureRef,
    layout: TensorLayout,
) -> TractResult<()> {
    ensure!(crate::is_metal_tensor(mask), "Mask must use Metal storage");
    ensure!(
        matches!(mask.datum_type(), DatumType::F16 | DatumType::F32),
        "Mask requires f16 or f32"
    );
    ensure!(mask.shape().len() == 4, "Mask requires rank four");
    let shape = mask.shape();
    let (channels, height, width) = match layout {
        TensorLayout::Nchw => (shape[1], shape[2], shape[3]),
        TensorLayout::Nhwc => (shape[3], shape[1], shape[2]),
    };
    ensure!(shape[0] == 1 && channels == 1, "Mask requires batch one and one channel");
    ensure!(width > 0 && height > 0, "Mask dimensions must be positive");
    ensure!(mask.strides() == &*Tensor::natural_strides(shape), "Mask must have dense storage");
    let width: u32 = width.try_into()?;
    let height: u32 = height.try_into()?;
    let count = width.checked_mul(height).context("Mask dimensions overflow")?;
    ensure!(texture.texture_type() == MTLTextureType::D2, "Mask export requires a 2D texture");
    ensure!(
        texture.sample_count() == 1 && texture.array_length() == 1,
        "Mask export requires one image"
    );
    ensure!(!texture.framebuffer_only(), "Framebuffer-only textures cannot receive masks");
    ensure!(
        matches!(texture.pixel_format(), MTLPixelFormat::R8Unorm | MTLPixelFormat::RGBA8Unorm),
        "Mask export requires R8Unorm or RGBA8Unorm"
    );
    ensure!(
        texture.usage().is_empty() || texture.usage().contains(MTLTextureUsage::ShaderWrite),
        "Texture does not allow shader writes"
    );
    ensure!(
        texture.width() == u64::from(width) && texture.height() == u64::from(height),
        "Mask and texture dimensions must match"
    );
    let context = crate::try_metal_context()?;
    ensure!(
        texture.device().registry_id() == context.device().registry_id(),
        "Texture uses another Metal device"
    );
    ensure!(
        crate::utils::get_metal_buffer(mask).device().registry_id()
            == context.device().registry_id(),
        "Mask uses another Metal device"
    );
    ensure!(
        tract_gpu::device::get_context()?.downcast_ref::<crate::MetalContext>().is_some(),
        "Another GPU backend replaced the Metal context"
    );
    crate::with_metal_stream(|stream| {
        let name = format!("mask_export_{}", DeviceTensor::tname(mask.datum_type())?);
        let pipeline = stream.load_pipeline(LibraryName::TextureOps, &name)?;
        let count = u64::from(count);
        let group = count.min(256).min(pipeline.max_total_threads_per_threadgroup());
        stream.command_buffer().encode(|encoder| {
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_metal_tensor(0, mask, MTLResourceUsage::Read);
            encoder.set_texture(0, Some(texture));
            encoder.set_slice(1, &[width, height]);
            encoder.dispatch_threads(MTLSize::new(count, 1, 1), MTLSize::new(group, 1, 1));
        });
        Ok(())
    })
}
