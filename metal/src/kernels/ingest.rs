use crate::encoder::EncoderExt;
use crate::kernels::LibraryName;
use metal::{
    MTLPixelFormat, MTLResourceUsage, MTLSize, MTLTextureType, MTLTextureUsage, TextureRef,
};
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

/// Physical order of the batch-one RGB tensor produced by image ingest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorLayout {
    Nchw,
    Nhwc,
}

/// Per-channel `(rgb_in_0_to_1 - mean) / std`, computed in f32 before the output cast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normalization {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Normalization {
    pub const IDENTITY: Self = Self { mean: [0.0; 3], std: [1.0; 3] };

    fn uniforms(self) -> TractResult<[f32; 8]> {
        ensure!(
            self.mean.iter().all(|value| value.is_finite())
                && self.std.iter().all(|value| value.is_finite() && *value != 0.0),
            "Normalization needs finite means and finite nonzero standard deviations"
        );
        Ok([
            self.mean[0],
            self.mean[1],
            self.mean[2],
            0.0,
            self.std[0],
            self.std[1],
            self.std[2],
            0.0,
        ])
    }
}

impl Default for Normalization {
    fn default() -> Self {
        Self::IDENTITY
    }
}

fn geometry(width: u32, height: u32, layout: TensorLayout) -> TractResult<[u32; 4]> {
    ensure!(width > 0 && height > 0, "Image dimensions must be positive");
    let pixels = width.checked_mul(height).context("Image dimensions overflow")?;
    ensure!(pixels <= u32::MAX / 3, "RGB image indexing overflows");
    Ok([width, height, u32::from(layout == TensorLayout::Nhwc), 0])
}

fn output(dt: DatumType, geometry: &[u32; 4]) -> TractResult<DeviceTensor> {
    ensure!(matches!(dt, DatumType::F16 | DatumType::F32), "Image ingest requires f16 or f32");
    crate::try_metal_context()?;
    ensure!(
        tract_gpu::device::get_context()?.downcast_ref::<crate::MetalContext>().is_some(),
        "Another GPU backend replaced the Metal context"
    );
    let [width, height, layout, _] = *geometry;
    let shape = if layout == 0 {
        [1, 3, height as usize, width as usize]
    } else {
        [1, height as usize, width as usize, 3]
    };
    DeviceTensor::uninitialized_dt(dt, &shape)
}

fn dispatch(
    texture: Option<&TextureRef>,
    bytes: Option<&DeviceTensor>,
    output: &DeviceTensor,
    geometry: &[u32; 4],
    normalization: &[f32; 8],
) -> TractResult<()> {
    crate::with_metal_stream(|stream| {
        let source = if texture.is_some() { "texture" } else { "rgba8" };
        let name = format!("{source}_ingest_{}", DeviceTensor::tname(output.datum_type())?);
        let pipeline = stream.load_pipeline(LibraryName::TextureOps, &name)?;
        let count = u64::from(geometry[0]) * u64::from(geometry[1]);
        let group = count.min(256).min(pipeline.max_total_threads_per_threadgroup());
        stream.command_buffer().encode(|encoder| {
            encoder.set_compute_pipeline_state(&pipeline);
            if let Some(texture) = texture {
                encoder.set_texture(0, Some(texture));
            }
            if let Some(bytes) = bytes {
                encoder.set_metal_tensor(0, bytes, MTLResourceUsage::Read);
            }
            encoder.set_metal_tensor(1, output, MTLResourceUsage::Write);
            encoder.set_slice(2, geometry);
            encoder.set_slice(3, normalization);
            encoder.dispatch_threads(MTLSize::new(count, 1, 1), MTLSize::new(group, 1, 1));
        });
        Ok(())
    })
}

/// Queue full-size RGBA8/BGRA8 non-sRGB texture ingest into owned RGB device storage.
/// The texture must use the runtime's device and allow shader reads. Input alpha is ignored.
/// Keep external backing owners alive until submission completion; order external producers first.
pub fn tensor_from_texture(
    texture: &TextureRef,
    dt: DatumType,
    layout: TensorLayout,
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    let normalization = normalization.uniforms()?;
    ensure!(texture.texture_type() == MTLTextureType::D2, "Ingest requires a 2D texture");
    ensure!(
        texture.sample_count() == 1 && texture.array_length() == 1,
        "Ingest requires one image"
    );
    ensure!(!texture.framebuffer_only(), "Framebuffer-only textures cannot be ingested");
    ensure!(
        matches!(texture.pixel_format(), MTLPixelFormat::RGBA8Unorm | MTLPixelFormat::BGRA8Unorm),
        "Ingest requires RGBA8Unorm or BGRA8Unorm"
    );
    ensure!(
        texture.usage().is_empty() || texture.usage().contains(MTLTextureUsage::ShaderRead),
        "Texture does not allow shader reads"
    );
    let geometry = geometry(texture.width().try_into()?, texture.height().try_into()?, layout)?;
    let context = crate::try_metal_context()?;
    ensure!(
        texture.device().registry_id() == context.device().registry_id(),
        "Texture uses another Metal device"
    );
    let output = output(dt, &geometry)?;
    dispatch(Some(texture), None, &output, &geometry, &normalization)?;
    Ok(output)
}

/// Upload tightly packed RGBA8 bytes and normalize on the GPU without an intermediate float tensor.
/// Requires exactly `width * height * 4` bytes and positive dimensions; input alpha is ignored.
pub fn tensor_from_rgba8_normalized(
    width: u32,
    height: u32,
    rgba: &[u8],
    dt: DatumType,
    layout: TensorLayout,
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    let normalization = normalization.uniforms()?;
    let geometry = geometry(width, height, layout)?;
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .context("RGBA byte size overflows")?;
    ensure!(rgba.len() == expected, "Expected {expected} RGBA bytes, got {}", rgba.len());
    let output = output(dt, &geometry)?;
    let bytes = DeviceTensor::from_shape(&[height as usize, width as usize, 4], rgba)?;
    dispatch(None, Some(&bytes), &output, &geometry, &normalization)?;
    Ok(output)
}
