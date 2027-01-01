#[cfg(not(target_vendor = "apple"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("This example requires an Apple Metal device")
}

#[cfg(target_vendor = "apple")]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use tract::metal::{self, Normalization, TensorLayout, native};
    use tract::prelude::*;

    let path = std::env::args().nth(1).context("Pass a static NCHW f32 RGB-to-mask NNEF model")?;
    let model = tract::nnef()?.load(path)?;
    ensure!(
        model.input_count()? == 1 && model.output_count()? == 1,
        "Expected one input and output"
    );
    let input = model.input_fact(0)?;
    let output = model.output_fact(0)?;
    ensure!(
        input.datum_type()? == DatumType::F32 && output.datum_type()? == DatumType::F32,
        "Expected f32 model"
    );
    let shape = |fact: &tract::Fact| -> anyhow::Result<Vec<usize>> {
        fact.dims()?.map(|d| Ok(usize::try_from(d.to_int64()?)?)).collect()
    };
    let input_shape = shape(&input)?;
    let output_shape = shape(&output)?;
    ensure!(
        input_shape.len() == 4 && input_shape[0] == 1 && input_shape[1] == 3,
        "Expected batch-one NCHW RGB input"
    );
    ensure!(
        output_shape.len() == 4 && output_shape[0] == 1 && output_shape[1] == 1,
        "Expected batch-one NCHW mask output"
    );
    let (height, width) = (input_shape[2], input_shape[3]);
    let (mask_height, mask_width) = (output_shape[2], output_shape[3]);
    ensure!(
        [height, width, mask_height, mask_width].iter().all(|d| (1..=16384).contains(d)),
        "Invalid image dimensions"
    );
    let pixels = width.checked_mul(height).context("Input dimensions overflow")?;
    let mask_pixels = mask_width.checked_mul(mask_height).context("Mask dimensions overflow")?;
    let mut rgba = vec![255u8; pixels.checked_mul(4).context("RGBA size overflows")?];
    let mut rgb = vec![0.0f32; pixels.checked_mul(3).context("RGB size overflows")?];
    for i in 0..pixels {
        for channel in 0..3 {
            let value = ((i % width + i / width + channel * 67) % 256) as u8;
            rgba[4 * i + channel] = value;
            rgb[channel * pixels + i] = f32::from(value) / 255.0;
        }
    }
    let device = metal::device()?;
    let make_texture = |width: usize, height: usize, format, usage| {
        let descriptor = native::TextureDescriptor::new();
        descriptor.set_width(width as u64);
        descriptor.set_height(height as u64);
        descriptor.set_pixel_format(format);
        descriptor.set_storage_mode(native::MTLStorageMode::Shared);
        descriptor.set_usage(usage);
        device.new_texture(&descriptor)
    };
    let source = make_texture(
        width,
        height,
        native::MTLPixelFormat::RGBA8Unorm,
        native::MTLTextureUsage::ShaderRead,
    );
    source.replace_region(
        native::MTLRegion::new_2d(0, 0, width as u64, height as u64),
        0,
        rgba.as_ptr().cast(),
        (width * 4) as u64,
    );
    let mask = make_texture(
        mask_width,
        mask_height,
        native::MTLPixelFormat::R8Unorm,
        native::MTLTextureUsage::ShaderWrite,
    );
    let runnable = tract::runtime_for_name("metal")?.prepare_with_options(
        model.clone(),
        RunOptions::new()
            .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
            .knob("TRACT_GPU_RETAIN_ARENA", "true"),
    )?;
    let mut last = None;
    for _ in 0..16 {
        let input = metal::tensor_from_texture(
            &source,
            DatumType::F32,
            TensorLayout::Nchw,
            Normalization::IDENTITY,
        )?;
        let run = runnable.run_metal([input])?;
        ensure!(run.outputs()[0].as_bytes().is_err(), "Output unexpectedly host-readable");
        last = Some(run.write_mask(0, &mask, TensorLayout::Nchw)?);
    }
    let completion = last.context("No frames submitted")?;
    let queue = device.new_command_queue();
    let consumer = completion.command_buffer(&queue)?;
    consumer.commit();
    consumer.wait_until_completed();
    completion.wait()?;
    ensure!(
        consumer.status() == native::MTLCommandBufferStatus::Completed,
        "External consumer failed"
    );
    let mut actual = vec![0u8; mask_pixels];
    mask.get_bytes(
        actual.as_mut_ptr().cast(),
        mask_width as u64,
        native::MTLRegion::new_2d(0, 0, mask_width as u64, mask_height as u64),
        0,
    );
    let reference = tract::runtime_for_name("cpu")?
        .prepare(model)?
        .run([Tensor::from_slice(&input_shape, &rgb)?])?;
    let (_, _, bytes) = reference[0].as_bytes()?;
    let mut mae = 0.0f32;
    let mut max_error = 0.0f32;
    ensure!(bytes.len() / 4 == actual.len(), "Reference dimensions differ");
    for (actual, reference) in actual.iter().zip(bytes.chunks_exact(4)) {
        let reference = f32::from_ne_bytes(reference.try_into()?).clamp(0.0, 1.0);
        let error = (f32::from(*actual) / 255.0 - reference).abs();
        mae += error;
        max_error = max_error.max(error);
    }
    mae /= mask_pixels as f32;
    println!(
        "frames=16 input={width}x{height} mask={mask_width}x{mask_height} mae={mae:.8} max_error={max_error:.8}"
    );
    ensure!(mae < 0.01 && max_error < 0.05, "Mask differs from CPU reference");
    Ok(())
}
