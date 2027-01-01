//! RGBA8 texture → NCHW f32 ingest.
//!
//! Native: [`Queue::write_texture`] straight from the caller's packed rows.
//! Wasm: same CPU-bytes path, plus [`Queue::copy_external_image_to_texture`]
//! for canvases and bitmaps (one GPU copy), and
//! `tensor_from_video_frame_region`, which samples a `VideoFrame` imported
//! with `importExternalTexture` (no copy). The frame never lands as an f32 CPU
//! tensor.

use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, ModuleKey, ModuleKind, PipelineKey, ShaderDtype, WORKGROUP, pack_u32s,
    preamble,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{wgpu_context, with_wgpu_queue};

/// A per-channel affine map applied to RGB in [0, 1] as it is ingested:
/// `(value - mean) / std`, as vision models document their input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Normalization {
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Normalization {
    pub const IDENTITY: Normalization = Normalization { mean: [0.0; 3], std: [1.0; 3] };

    fn scale_offset(&self) -> TractResult<[f32; 8]> {
        let mut out = [0.0; 8];
        for c in 0..3 {
            ensure!(
                self.std[c].is_finite() && self.std[c] != 0.0 && self.mean[c].is_finite(),
                "normalization needs a finite mean and a finite, nonzero std"
            );
            out[c] = self.std[c].recip();
            out[4 + c] = -self.mean[c] / self.std[c];
        }
        Ok(out)
    }
}

fn packed_image_pixels(width: u32, height: u32) -> TractResult<u32> {
    ensure!(width > 0 && height > 0, "ingest size must be > 0");
    let pixels = width.checked_mul(height).context("ingest dimensions overflow")?;
    pixels.checked_mul(12).context("ingest output byte size exceeds u32")?;
    Ok(pixels)
}

fn ingest_buffer(
    width: u32,
    height: u32,
    bytes: &[u8],
    entry: &'static str,
) -> TractResult<DeviceTensor> {
    with_wgpu_queue(|q| {
        let limits = q.context().device().limits();
        let max_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        ensure!(bytes.len() as u64 <= max_bytes, "ingest input exceeds device buffer limit");
        ensure!(
            u64::from(width) * u64::from(height) * 12 <= max_bytes,
            "ingest output exceeds device buffer limit"
        );
        let input = q.context().create_storage_buffer(bytes);
        let output = output_tensor(width, height)?;
        let pipeline = q.context().pipeline(PipelineKey {
            module: ModuleKey { kind: ModuleKind::IngestBuffer, dtype: ShaderDtype::F32 },
            entry: EntryPoint::plain(entry),
        })?;
        let params = pack_u32s(&[element_offset(&output, 0).try_into()?, width, height, 0]);
        let dyn_off = q.alloc_uniform(&params)?;
        let bg = q.context().bind_group_ingest_buffer(
            &input,
            &get_wgpu_buffer(&output).inner,
            q.uniform(),
        )?;
        q.retain_tensor(&output);
        q.dispatch("ingest-buffer", &pipeline, &bg, dyn_off, u64::from(width) * u64::from(height))?;
        Ok(output)
    })
}

/// Upload tightly packed little-endian RGB565 and produce RGB NCHW f32 in [0, 1].
/// Requires exactly `width * height * 2` bytes and nonzero dimensions.
pub fn tensor_from_rgb565(width: u32, height: u32, bytes: &[u8]) -> TractResult<DeviceTensor> {
    let pixels = packed_image_pixels(width, height)?;
    ensure!(bytes.len() as u64 == u64::from(pixels) * 2, "invalid RGB565 byte length");
    ingest_buffer(width, height, bytes, "rgb565_to_nchw_f32")
}

/// Upload tightly packed NV12 using full-range BT.601 and produce RGB NCHW f32 in [0, 1].
/// Requires positive even dimensions and exactly `width * height * 3 / 2` bytes:
/// a Y plane followed by interleaved Cb/Cr, one pair per 2x2 luma block.
/// Chroma uses nearest-neighbor replication. Limited-range and HDR inputs must
/// be converted by the caller; no transfer-function or primaries conversion is applied.
pub fn tensor_from_nv12(width: u32, height: u32, bytes: &[u8]) -> TractResult<DeviceTensor> {
    let pixels = packed_image_pixels(width, height)?;
    ensure!(width.is_multiple_of(2) && height.is_multiple_of(2), "NV12 dimensions must be even");
    ensure!(bytes.len() as u64 == u64::from(pixels) * 3 / 2, "invalid NV12 byte length");
    ingest_buffer(width, height, bytes, "nv12_to_nchw_f32")
}

fn ingest_usages() -> wgpu::TextureUsages {
    wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_DST
        | wgpu::TextureUsages::RENDER_ATTACHMENT
}

fn create_rgba8_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tract-wgpu-ingest-rgba"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: ingest_usages(),
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// One RGBA texture and one bind group for this size and output buffer.
fn prepare_ingest(
    q: &crate::WgpuQueue,
    width: u32,
    height: u32,
    output: &DeviceTensor,
) -> TractResult<(wgpu::Texture, Arc<wgpu::BindGroup>)> {
    let output_id = get_wgpu_buffer(output).id;
    {
        let slot = q.ingest.borrow();
        if let Some(slot) = slot.as_ref()
            && slot.width == width
            && slot.height == height
            && slot.output_id == output_id
        {
            crate::context::remember_bind_group(slot.bg_id);
            return Ok((slot.texture.clone(), slot.bind_group.clone()));
        }
    }
    let (texture, view) = {
        let existing = q.ingest.borrow();
        match existing.as_ref() {
            Some(slot) if slot.width == width && slot.height == height => {
                (slot.texture.clone(), slot.view.clone())
            }
            _ => {
                let texture = create_rgba8_texture(q.context().device(), width, height);
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                (texture, view)
            }
        }
    };
    let group =
        q.context().bind_group_ingest(&view, &get_wgpu_buffer(output).inner, q.uniform())?;
    *q.ingest.borrow_mut() = Some(crate::context::IngestSlot {
        width,
        height,
        texture: texture.clone(),
        view,
        output_id,
        bind_group: group.clone(),
        bg_id: crate::context::last_bind_group_id(),
    });
    Ok((texture, group))
}

fn prepare_export(
    q: &crate::WgpuQueue,
    mask: &DeviceTensor,
    texture: &wgpu::Texture,
) -> TractResult<Arc<wgpu::BindGroup>> {
    let buffer_id = get_wgpu_buffer(mask).id;
    {
        let slot = q.export_group.borrow();
        if let Some(slot) = slot.as_ref()
            && slot.buffer_id == buffer_id
            && &slot.texture == texture
        {
            crate::context::remember_bind_group(slot.bg_id);
            return Ok(slot.bind_group.clone());
        }
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let group = q.context().bind_group_export(&get_wgpu_buffer(mask).inner, &view, q.uniform())?;
    *q.export_group.borrow_mut() = Some(crate::context::ExportSlot {
        buffer_id,
        texture: texture.clone(),
        bind_group: group.clone(),
        bg_id: crate::context::last_bind_group_id(),
    });
    Ok(group)
}

fn dispatch_rgba_to_nchw(
    q: &crate::WgpuQueue,
    texture: wgpu::Texture,
    bg: &Arc<wgpu::BindGroup>,
    width: u32,
    height: u32,
    output: &DeviceTensor,
    normalization: Normalization,
) -> TractResult<()> {
    let scale_offset = normalization.scale_offset()?;
    q.retain_tensor(output);
    let pipeline = q.context().pipeline(PipelineKey {
        module: ModuleKey { kind: ModuleKind::Ingest, dtype: ShaderDtype::F32 },
        entry: EntryPoint::plain("rgba_to_nchw_f32"),
    })?;
    let mut words = vec![element_offset(output, 0) as u32, width, height, 0];
    words.extend(scale_offset.iter().map(|v| v.to_bits()));
    let params = pack_u32s(&words);
    let dyn_off = q.alloc_uniform(&params)?;
    q.dispatch("ingest", &pipeline, bg, dyn_off, width as u64 * height as u64)?;
    q.retain_texture(texture);
    Ok(())
}

fn output_tensor(width: u32, height: u32) -> TractResult<DeviceTensor> {
    DeviceTensor::uninitialized_dt(DatumType::F32, &[1, 3, height as usize, width as usize])
}

/// Upload tightly packed RGBA8 (`width * height * 4` bytes) and convert to
/// NCHW f32 `[1, 3, H, W]` (alpha dropped). Works native and on wasm.
pub fn tensor_from_rgba8(width: u32, height: u32, rgba: &[u8]) -> TractResult<DeviceTensor> {
    tensor_from_rgba8_normalized(width, height, rgba, Normalization::IDENTITY)
}

/// [`tensor_from_rgba8`], with each channel mapped by `normalization`.
pub fn tensor_from_rgba8_normalized(
    width: u32,
    height: u32,
    rgba: &[u8],
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    ensure!(width > 0 && height > 0, "ingest size must be > 0");
    let row = width.checked_mul(4).context("width overflow")?;
    ensure!(
        (row as usize).checked_mul(height as usize) == Some(rgba.len()),
        "RGBA8 length {} != {width}x{height}x4",
        rgba.len()
    );
    wgpu_context();
    with_wgpu_queue(|q| {
        let output = output_tensor(width, height)?;
        let (texture, group) = prepare_ingest(q, width, height, &output)?;
        q.context().queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        dispatch_rgba_to_nchw(q, texture, &group, width, height, &output, normalization)?;
        Ok(output)
    })
}

/// Convert the upper-left `width` by `height` region of mip level 0 of an
/// existing, single-layer `Rgba8Unorm` 2D texture on `tract-wgpu`'s device
/// into NCHW f32 `[1, 3, height, width]` with per-channel `(value - mean) / std`
/// normalization. The texture must be single-sampled and permit `TEXTURE_BINDING`.
/// No upload or copy of the texture is performed.
///
/// The view is created here rather than supplied by callers: wgpu's portable
/// `TextureView` API exposes the parent texture, but not its selected mip,
/// layer, format or swizzle. A caller-supplied view could therefore disagree
/// with the texture dimensions and normalization semantics checked here.
pub fn tensor_from_texture(
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    let pixels = packed_image_pixels(width, height)?;
    ensure!(
        texture.dimension() == wgpu::TextureDimension::D2 && texture.depth_or_array_layers() == 1,
        "ingest needs a single-layer 2D texture"
    );
    ensure!(texture.sample_count() == 1, "ingest needs a single-sampled texture");
    ensure!(texture.format() == wgpu::TextureFormat::Rgba8Unorm, "ingest needs Rgba8Unorm");
    ensure!(
        texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
        "ingest needs a texture with TEXTURE_BINDING usage"
    );
    ensure!(
        width <= texture.width() && height <= texture.height(),
        "ingest region {width}x{height} exceeds texture {}x{}",
        texture.width(),
        texture.height()
    );
    wgpu_context();
    with_wgpu_queue(|q| {
        let limits = q.context().device().limits();
        let max_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        ensure!(u64::from(pixels) * 12 <= max_bytes, "ingest output exceeds device buffer limit");
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            dimension: Some(wgpu::TextureViewDimension::D2),
            usage: Some(wgpu::TextureUsages::TEXTURE_BINDING),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let output = output_tensor(width, height)?;
        let group =
            q.context().bind_group_ingest(&view, &get_wgpu_buffer(&output).inner, q.uniform())?;
        dispatch_rgba_to_nchw(q, texture.clone(), &group, width, height, &output, normalization)?;
        Ok(output)
    })
}

/// One-GPU-copy ingest from a WebCodecs `VideoFrame` / canvas / bitmap.
/// Requires wgpu's web backend (`copy_external_image_to_texture`).
#[cfg(target_arch = "wasm32")]
pub fn tensor_from_external_image(
    source: wgpu::ExternalImageSource,
    width: u32,
    height: u32,
) -> TractResult<DeviceTensor> {
    tensor_from_external_image_normalized(source, width, height, Normalization::IDENTITY)
}

/// [`tensor_from_external_image`], with each channel mapped by `normalization`.
#[cfg(target_arch = "wasm32")]
pub fn tensor_from_external_image_normalized(
    source: wgpu::ExternalImageSource,
    width: u32,
    height: u32,
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    ensure!(width > 0 && height > 0, "ingest size must be > 0");
    wgpu_context();
    with_wgpu_queue(|q| {
        let output = output_tensor(width, height)?;
        let (texture, group) = prepare_ingest(q, width, height, &output)?;
        q.context().queue().copy_external_image_to_texture(
            &wgpu::CopyExternalImageSourceInfo {
                source,
                origin: wgpu::Origin2d::ZERO,
                flip_y: false,
            },
            wgpu::CopyExternalImageDestInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
                color_space: wgpu::PredefinedColorSpace::Srgb,
                premultiplied_alpha: false,
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        dispatch_rgba_to_nchw(q, texture, &group, width, height, &output, normalization)?;
        Ok(output)
    })
}

#[cfg(target_arch = "wasm32")]
pub fn tensor_from_video_frame(frame: web_sys::VideoFrame) -> TractResult<DeviceTensor> {
    let width = frame.display_width();
    let height = frame.display_height();
    tensor_from_external_image(wgpu::ExternalImageSource::VideoFrame(frame), width, height)
}

/// Samples `crop` (`[x, y, width, height]` in the frame's display pixels) of a
/// WebCodecs `VideoFrame` into NCHW f32 `[1, 3, height, width]`, bilinearly
/// resized and with each channel mapped by `normalization`. The frame is read
/// in place through `importExternalTexture`, without a copy. Samples outside
/// the frame clamp to its edge. The work is submitted before this returns, so
/// the caller may close the frame right after.
#[cfg(target_arch = "wasm32")]
pub fn tensor_from_video_frame_region(
    frame: &web_sys::VideoFrame,
    crop: [f32; 4],
    width: u32,
    height: u32,
    normalization: Normalization,
) -> TractResult<DeviceTensor> {
    ensure!(width > 0 && height > 0, "ingest size must be > 0");
    ensure!(
        frame.display_width() > 0 && frame.display_height() > 0,
        "the VideoFrame is closed or empty"
    );
    ensure!(
        crop.iter().all(|v| v.is_finite()) && crop[2] > 0.0 && crop[3] > 0.0,
        "crop needs a finite origin and a positive size"
    );
    let scale_offset = normalization.scale_offset()?;
    wgpu_context();
    with_wgpu_queue(|q| {
        let source = wgpu::webgpu::ExternalTextureSource::VideoFrame(Clone::clone(frame));
        let external = q
            .context()
            .device()
            .import_external_texture(&source)
            .map_err(|_| anyhow!("importExternalTexture needs the WebGPU backend"))?;
        let output = output_tensor(width, height)?;
        q.retain_tensor(&output);
        let pipeline = q.context().pipeline(PipelineKey {
            module: ModuleKey { kind: ModuleKind::IngestExternal, dtype: ShaderDtype::F32 },
            entry: EntryPoint::plain("external_to_nchw_f32"),
        })?;
        let group = q.context().bind_group_ingest_external(
            &external,
            &get_wgpu_buffer(&output).inner,
            q.uniform(),
        )?;
        let mut words = vec![element_offset(&output, 0) as u32, width, height, 0];
        words.extend(scale_offset.iter().chain(crop.iter()).map(|v| v.to_bits()));
        let dyn_off = q.alloc_uniform(&pack_u32s(&words))?;
        q.dispatch("ingest_external", &pipeline, &group, dyn_off, width as u64 * height as u64)?;
        q.flush()?;
        Ok(output)
    })
}

/// Writes a single-channel tensor into a texture the caller owns, so a mask can
/// be composited on the GPU instead of read back.
pub fn tensor_to_texture(
    mask: &DeviceTensor,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        ensure!(
            mask.len() >= (width * height) as usize,
            "mask of {} values is too small for {width}x{height}",
            mask.len()
        );
        q.retain_tensor(mask);
        let dt = ShaderDtype::from_datum(mask.datum_type())?;
        let pipeline = q.context().pipeline(PipelineKey {
            module: ModuleKey { kind: ModuleKind::Export, dtype: dt },
            entry: EntryPoint::typed("export", dt),
        })?;
        let bg = prepare_export(q, mask, texture)?;
        let params = pack_u32s(&[element_offset(mask, 0) as u32, width, height, 0]);
        let dyn_off = q.alloc_uniform(&params)?;
        q.retain_texture(texture.clone());
        q.dispatch("export", &pipeline, &bg, dyn_off, (width * height) as u64)
    })
}

pub(crate) fn export_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    width: u32,
    height: u32,
    _p: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WORKGROUP})
fn export_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.width * params.height;
    if (i >= n) {{ return; }}
    let x = i % params.width;
    let y = i / params.width;
    let v = clamp(f32(inp[params.off_in + i]), 0.0, 1.0);
    textureStore(dst, vec2<i32>(i32(x), i32(y)), vec4<f32>(v, v, v, 1.0));
}}
"#
    ));
    s
}

pub(crate) fn ingest_wgsl(dt: ShaderDtype) -> String {
    let _ = dt;
    format!(
        r#"
struct Params {{
    off_out: u32,
    width: u32,
    height: u32,
    _p: u32,
    scale: vec4<f32>,
    offset: vec4<f32>,
}}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WORKGROUP})
fn rgba_to_nchw_f32(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.width * params.height;
    if (i >= n) {{ return; }}
    let x = i % params.width;
    let y = i / params.width;
    let px = textureLoad(src, vec2<i32>(i32(x), i32(y)), 0) * params.scale + params.offset;
    let hw = params.width * params.height;
    let o = params.off_out + i;
    outp[o] = px.r;
    outp[o + hw] = px.g;
    outp[o + 2u * hw] = px.b;
}}
"#
    )
}

pub(crate) fn ingest_external_wgsl() -> String {
    format!(
        r#"
struct Params {{
    off_out: u32,
    width: u32,
    height: u32,
    _p: u32,
    scale: vec4<f32>,
    offset: vec4<f32>,
    crop: vec4<f32>,
}}

@group(0) @binding(0) var src: texture_external;
@group(0) @binding(1) var<storage, read_write> outp: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

fn texel(p: vec2<i32>, last: vec2<i32>) -> vec3<f32> {{
    return textureLoad(src, clamp(p, vec2<i32>(0), last)).rgb;
}}

@compute @workgroup_size({WORKGROUP})
fn external_to_nchw_f32(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let hw = params.width * params.height;
    if (i >= hw) {{ return; }}
    let x = i % params.width;
    let y = i / params.width;
    let last = vec2<i32>(textureDimensions(src)) - vec2<i32>(1);
    let step = params.crop.zw / vec2<f32>(f32(params.width), f32(params.height));
    let pos = params.crop.xy + (vec2<f32>(f32(x), f32(y)) + 0.5) * step - 0.5;
    let base = floor(pos);
    let t = pos - base;
    let p = vec2<i32>(base);
    let top = mix(texel(p, last), texel(p + vec2<i32>(1, 0), last), t.x);
    let bottom = mix(texel(p + vec2<i32>(0, 1), last), texel(p + vec2<i32>(1, 1), last), t.x);
    let rgb = mix(top, bottom, t.y) * params.scale.rgb + params.offset.rgb;
    let o = params.off_out + i;
    outp[o] = rgb.r;
    outp[o + hw] = rgb.g;
    outp[o + 2u * hw] = rgb.b;
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;

    use crate::test_utils::close;
    use crate::with_wgpu_queue;

    #[test]
    fn rgba8_ingest_to_nchw_f32() -> TractResult<()> {
        with_wgpu_queue(|q| {
            // 2x2 packed RGBA8. textureLoad of rgba8unorm yields 0..1 floats.
            let rgba: [u8; 16] = [
                255, 0, 0, 255, // (0,0) red
                0, 255, 0, 255, // (1,0) green
                0, 0, 255, 255, // (0,1) blue
                255, 255, 255, 255, // (1,1) white
            ];
            let gpu = crate::tensor_from_rgba8(2, 2, &rgba)?;
            q.flush()?;
            let host = gpu.to_host()?.into_tensor();
            let expected = Tensor::from_shape(
                &[1, 3, 2, 2],
                &[
                    1.0f32, 0.0, 0.0, 1.0, // R
                    0.0, 1.0, 0.0, 1.0, // G
                    0.0, 0.0, 1.0, 1.0, // B
                ],
            )?;
            close(&host, &expected)
        })
    }

    #[test]
    fn rgba8_ingest_odd_width() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let (width, height) = (3u32, 2u32);
            let rgba: Vec<u8> = (0..width * height)
                .flat_map(|i| [i as u8 * 40, 255 - i as u8 * 40, 7, 0])
                .collect();
            let gpu = crate::tensor_from_rgba8(width, height, &rgba)?;
            q.flush()?;
            let host = gpu.to_host()?.into_tensor();
            let planes: Vec<f32> = (0..3)
                .flat_map(|c| rgba.chunks(4).map(move |px| f32::from(px[c]) / 255.))
                .collect();
            let expected = Tensor::from_shape(&[1, 3, height as usize, width as usize], &planes)?;
            close(&host, &expected)?;
            ensure!(crate::tensor_from_rgba8(width, height, &rgba[1..]).is_err());
            Ok(())
        })
    }

    #[test]
    fn rgba8_ingest_applies_normalization() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let rgba: [u8; 8] = [255, 0, 51, 255, 0, 255, 204, 255];
            let normalization =
                crate::Normalization { mean: [0.5, 0.25, 0.0], std: [0.5, 0.25, 2.0] };
            let gpu =
                crate::kernels::ingest::tensor_from_rgba8_normalized(2, 1, &rgba, normalization)?;
            q.flush()?;
            let host = gpu.to_host()?.into_tensor();
            let expected = Tensor::from_shape(&[1, 3, 1, 2], &[1.0f32, -1.0, -1.0, 3.0, 0.1, 0.4])?;
            close(&host, &expected)?;
            let bad = crate::Normalization { mean: [0.0; 3], std: [1.0, 0.0, 1.0] };
            ensure!(
                crate::kernels::ingest::tensor_from_rgba8_normalized(2, 1, &rgba, bad).is_err()
            );
            Ok(())
        })
    }

    #[test]
    fn texture_ingest_applies_normalization() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let rgba: [u8; 8] = [255, 0, 51, 255, 0, 255, 204, 255];
            let texture = q.context().device().create_texture(&wgpu::TextureDescriptor {
                label: Some("tract-wgpu-ingest-test"),
                size: wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            q.context().queue().write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(8),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 },
            );
            let normalization =
                crate::Normalization { mean: [0.5, 0.25, 0.0], std: [0.5, 0.25, 2.0] };
            let gpu = crate::tensor_from_texture(&texture, 2, 1, normalization)?;
            q.flush()?;
            let host = gpu.to_host()?.into_tensor();
            let expected = Tensor::from_shape(&[1, 3, 1, 2], &[1.0f32, -1.0, -1.0, 3.0, 0.1, 0.4])?;
            close(&host, &expected)?;
            ensure!(crate::tensor_from_texture(&texture, 3, 1, normalization).is_err());
            ensure!(crate::tensor_from_texture(&texture, 0, 1, normalization).is_err());
            Ok(())
        })
    }

    #[test]
    fn texture_ingest_base_level_crop_and_repeated_frames() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let texture = q.context().device().create_texture(&wgpu::TextureDescriptor {
                label: Some("tract-wgpu-ingest-mip-test"),
                size: wgpu::Extent3d { width: 4, height: 2, depth_or_array_layers: 1 },
                mip_level_count: 2,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
                texture_binding_view_dimension: None,
            });
            let write = |mip_level, width, height, rgba: &[u8]| {
                q.context().queue().write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                );
            };
            // Mip 1 intentionally has different colors and a smaller extent.
            write(1, 2, 1, &[0, 0, 255, 255, 0, 0, 255, 255]);
            for color in [[255u8, 0, 0, 255], [0, 255, 0, 255]] {
                // Nonuniform texels outside the upper-left crop catch row-stride mistakes.
                let mut pixels = [0u8; 32];
                for (i, pixel) in pixels.chunks_exact_mut(4).enumerate() {
                    pixel.copy_from_slice(if i % 4 < 2 { &color } else { &[255, 255, 255, 255] });
                }
                write(0, 4, 2, &pixels);
                let tensor =
                    crate::tensor_from_texture(&texture, 2, 2, crate::Normalization::IDENTITY)?;
                q.flush()?;
                let host = tensor.to_host()?.into_tensor();
                let expected: Vec<f32> =
                    color[..3].iter().flat_map(|c| [f32::from(*c) / 255.; 4]).collect();
                ensure!(host.shape() == &[1, 3, 2, 2]);
                ensure!(host.try_as_plain_ram()?.as_slice::<f32>()? == expected.as_slice());
            }
            Ok(())
        })
    }

    #[test]
    fn texture_ingest_rejects_incompatible_textures() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let base = wgpu::TextureDescriptor {
                label: Some("tract-wgpu-ingest-invalid-test"),
                size: wgpu::Extent3d { width: 2, height: 2, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            };
            let reject = |desc: wgpu::TextureDescriptor<'_>, expected: &str| -> TractResult<()> {
                let texture = q.context().device().create_texture(&desc);
                let result =
                    crate::tensor_from_texture(&texture, 2, 2, crate::Normalization::IDENTITY);
                let err = result.err().context("incompatible texture accepted")?;
                ensure!(err.to_string().contains(expected), "unexpected ingest error: {err:#}");
                Ok(())
            };
            reject(
                wgpu::TextureDescriptor {
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    ..base.clone()
                },
                "Rgba8Unorm",
            )?;
            reject(
                wgpu::TextureDescriptor { format: wgpu::TextureFormat::Rgba8Uint, ..base.clone() },
                "Rgba8Unorm",
            )?;
            reject(
                wgpu::TextureDescriptor { usage: wgpu::TextureUsages::COPY_DST, ..base.clone() },
                "TEXTURE_BINDING",
            )?;
            reject(
                wgpu::TextureDescriptor {
                    sample_count: 4,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    ..base.clone()
                },
                "single-sampled",
            )?;
            reject(
                wgpu::TextureDescriptor { dimension: wgpu::TextureDimension::D3, ..base.clone() },
                "single-layer 2D",
            )?;
            reject(
                wgpu::TextureDescriptor {
                    size: wgpu::Extent3d { depth_or_array_layers: 2, ..base.size },
                    ..base
                },
                "single-layer 2D",
            )?;
            Ok(())
        })
    }

    #[test]
    fn packed_ingest_rejects_invalid_input() {
        for (width, height, len) in [(0, 2, 0), (2, 0, 0), (2, 2, 7), (2, 2, 9), (u32::MAX, 2, 0)] {
            assert!(crate::tensor_from_rgb565(width, height, &vec![0; len]).is_err());
        }
        for (width, height, len) in
            [(0, 2, 0), (3, 2, 9), (2, 3, 9), (2, 2, 5), (2, 2, 7), (65536, 65536, 0)]
        {
            assert!(crate::tensor_from_nv12(width, height, &vec![0; len]).is_err());
        }
    }

    #[test]
    fn rgb565_ingest_unaligned_slice_and_partial_word() -> TractResult<()> {
        let bytes = [99u8, 0x00, 0xf8, 0xe0, 0x07, 0x1f, 0x00];
        let tensor = crate::tensor_from_rgb565(3, 1, &bytes[1..])?.to_host()?;
        assert_eq!(tensor.shape(), &[1, 3, 1, 3]);
        assert_eq!(
            tensor.try_as_plain_ram()?.as_slice::<f32>()?,
            &[1., 0., 0., 0., 1., 0., 0., 0., 1.]
        );
        Ok(())
    }

    #[test]
    fn rgb565_ingest_all_bit_patterns() -> TractResult<()> {
        let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let tensor = crate::tensor_from_rgb565(256, 256, &bytes)?.to_host()?;
        let values = tensor.try_as_plain_ram()?.as_slice::<f32>()?;
        for pixel in 0..=u16::MAX {
            let expected = [
                f32::from(pixel >> 11) / 31.,
                f32::from((pixel >> 5) & 63) / 63.,
                f32::from(pixel & 31) / 31.,
            ];
            for c in 0..3 {
                assert!((values[c * 65536 + usize::from(pixel)] - expected[c]).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn nv12_ingest_neutral_and_colored_blocks() -> TractResult<()> {
        let bytes = [0u8, 255, 128, 64, 32, 200, 40, 230, 128, 128, 90, 240];
        let tensor = crate::tensor_from_nv12(4, 2, &bytes)?.to_host()?;
        let actual = tensor.try_as_plain_ram()?.as_slice::<f32>()?;
        assert_eq!(tensor.shape(), &[1, 3, 2, 4]);
        let (kr, kb) = (0.299f64, 0.114f64);
        for i in 0..8 {
            let uv = 8 + ((i % 4) / 2) * 2;
            let y = f64::from(bytes[i]);
            let cb = f64::from(bytes[uv]) - 128.;
            let cr = f64::from(bytes[uv + 1]) - 128.;
            let r = y + 2. * (1. - kr) * cr;
            let b = y + 2. * (1. - kb) * cb;
            let g = (y - kr * r - kb * b) / (1. - kr - kb);
            for (c, value) in [r, g, b].into_iter().enumerate() {
                assert!((actual[c * 8 + i] - (value / 255.).clamp(0., 1.) as f32).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn ingested_tensor_survives_to_device_without_a_copy() -> TractResult<()> {
        use tract_gpu::tensor::DeviceTensorExt;
        let input = crate::tensor_from_rgb565(1, 1, &[0, 0xf8])?;
        let ptr = input.device_buffer_ptr();
        let sync = tract_gpu::sync::DeviceSync::new(tract_gpu::sync::DeviceSyncKind::ToDevice);
        let outputs = sync.eval_out_of_plan(tvec![input.into_tensor().into_tvalue()])?.unwrap();
        assert_eq!(outputs[0].to_device_tensor()?.device_buffer_ptr(), ptr);
        Ok(())
    }
}
