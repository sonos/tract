use super::*;
use crate::prelude::*;
use std::path::Path;

pub(super) fn texture(
    format: native::MTLPixelFormat,
    usage: native::MTLTextureUsage,
) -> Result<native::Texture> {
    let descriptor = native::TextureDescriptor::new();
    descriptor.set_texture_type(native::MTLTextureType::D2);
    descriptor.set_width(2);
    descriptor.set_height(1);
    descriptor.set_pixel_format(format);
    descriptor.set_storage_mode(native::MTLStorageMode::Shared);
    descriptor.set_usage(usage);
    Ok(device()?.new_texture(&descriptor))
}

pub(super) fn model(dt: DatumType, layout: TensorLayout) -> Result<Runnable> {
    let name = format!(
        "{}-{}",
        if dt == DatumType::F16 { "f16" } else { "f32" },
        if layout == TensorLayout::Nchw { "nchw" } else { "nhwc" }
    );
    let model = crate::nnef()?.load(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../harness/nnef-test-cases/metal-texture-ingest")
            .join(name),
    )?;
    crate::runtime_for_name("metal")?.prepare_with_options(
        model,
        RunOptions::new().knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true"),
    )
}

fn check(runnable: &Runnable, input: Tensor, dt: DatumType, layout: TensorLayout) -> Result<()> {
    assert!(input.as_bytes().is_err());
    let run = runnable.run_metal([input])?;
    let outputs = run.to_host()?;
    let (_, shape, bytes) = outputs[0].as_bytes()?;
    assert_eq!(shape, if layout == TensorLayout::Nchw { &[1, 3, 1, 2] } else { &[1, 1, 2, 3] });
    let rgb = [[128.0f32 / 255.0, 64.0 / 255.0, 1.0], [0.0, 1.0, 32.0 / 255.0]];
    let norm = Normalization { mean: [0.1, 0.2, 0.3], std: [0.5, 0.25, 2.0] };
    let expected = |i: usize| {
        let (pixel, channel) =
            if layout == TensorLayout::Nchw { (i % 2, i / 2) } else { (i / 3, i % 3) };
        let value = (rgb[pixel][channel] - norm.mean[channel]) / norm.std[channel];
        if dt == DatumType::F16 {
            half::f16::from_f32(2.0 * half::f16::from_f32(value).to_f32()).to_f32()
        } else {
            2.0 * value
        }
    };
    let values: Vec<f32> = if dt == DatumType::F16 {
        bytes
            .chunks_exact(2)
            .map(|b| half::f16::from_ne_bytes(b.try_into().unwrap()).to_f32())
            .collect()
    } else {
        bytes.chunks_exact(4).map(|b| f32::from_ne_bytes(b.try_into().unwrap())).collect()
    };
    for (i, actual) in values.iter().enumerate() {
        let tolerance = if dt == DatumType::F16 { 0.004 } else { 1e-5 };
        assert!(
            (actual - expected(i)).abs() < tolerance,
            "{dt:?} {layout:?} {i}: {actual} != {}",
            expected(i)
        );
    }
    Ok(())
}

#[test]
fn gpu_ingest_matches_rgb_normalization_for_formats_types_and_layouts() -> Result<()> {
    let normalization = Normalization { mean: [0.1, 0.2, 0.3], std: [0.5, 0.25, 2.0] };
    let rgba = [128u8, 64, 255, 0, 0, 255, 32, 255];
    for dt in [DatumType::F16, DatumType::F32] {
        for layout in [TensorLayout::Nchw, TensorLayout::Nhwc] {
            let runnable = model(dt, layout)?;
            check(
                &runnable,
                tensor_from_rgba8_normalized(2, 1, &rgba, dt, layout, normalization)?,
                dt,
                layout,
            )?;
            for format in [native::MTLPixelFormat::RGBA8Unorm, native::MTLPixelFormat::BGRA8Unorm] {
                let image = texture(format, native::MTLTextureUsage::ShaderRead)?;
                let bytes = if format == native::MTLPixelFormat::BGRA8Unorm {
                    [255, 64, 128, 0, 32, 255, 0, 255]
                } else {
                    rgba
                };
                image.replace_region(
                    native::MTLRegion::new_2d(0, 0, 2, 1),
                    0,
                    bytes.as_ptr().cast(),
                    8,
                );
                let input = tensor_from_texture(&image, dt, layout, normalization)?;
                drop(image);
                check(&runnable, input, dt, layout)?;
            }
        }
    }
    Ok(())
}

#[test]
fn ingest_rejects_invalid_arguments() -> Result<()> {
    let norm = Normalization::IDENTITY;
    let ingest = |w, h, bytes: &[u8], dt, n| {
        tensor_from_rgba8_normalized(w, h, bytes, dt, TensorLayout::Nchw, n)
    };
    assert!(ingest(0, 1, &[], DatumType::F32, norm).is_err());
    assert!(ingest(u32::MAX, 2, &[], DatumType::F32, norm).is_err());
    assert!(ingest(2, 1, &[0; 7], DatumType::F32, norm).is_err());
    assert!(ingest(2, 1, &[0; 8], DatumType::U8, norm).is_err());
    assert!(
        ingest(2, 1, &[0; 8], DatumType::F32, Normalization { std: [0.0; 3], ..norm }).is_err()
    );
    assert!(
        ingest(2, 1, &[0; 8], DatumType::F32, Normalization { mean: [f32::NAN; 3], ..norm })
            .is_err()
    );
    for (format, usage) in [
        (native::MTLPixelFormat::RGBA8Unorm_sRGB, native::MTLTextureUsage::ShaderRead),
        (native::MTLPixelFormat::RGBA8Unorm, native::MTLTextureUsage::ShaderWrite),
    ] {
        let image = texture(format, usage)?;
        assert!(tensor_from_texture(&image, DatumType::F32, TensorLayout::Nchw, norm).is_err());
    }
    Ok(())
}
