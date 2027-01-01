use super::*;
use crate::prelude::*;
use std::path::Path;

fn model(dt: DatumType, layout: TensorLayout) -> Result<Runnable> {
    let name = format!(
        "{}-{}",
        if dt == DatumType::F16 { "f16" } else { "f32" },
        if layout == TensorLayout::Nchw { "nchw" } else { "nhwc" }
    );
    let model = crate::nnef()?.load(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../harness/nnef-test-cases/metal-mask-texture-export")
            .join(name),
    )?;
    crate::runtime_for_name("metal")?.prepare_with_options(
        model,
        RunOptions::new()
            .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
            .knob("TRACT_GPU_RETAIN_ARENA", "true"),
    )
}

fn image() -> Result<native::Texture> {
    let image = super::texture_tests::texture(
        native::MTLPixelFormat::RGBA8Unorm,
        native::MTLTextureUsage::ShaderRead,
    )?;
    let rgba = [0u8, 255, 128, 255, 96, 0, 255, 0];
    image.replace_region(native::MTLRegion::new_2d(0, 0, 2, 1), 0, rgba.as_ptr().cast(), 8);
    Ok(image)
}

fn run(runnable: &Runnable, dt: DatumType, layout: TensorLayout) -> Result<Run> {
    let image = image()?;
    let input =
        tensor_from_texture(&image, dt, layout, Normalization { mean: [0.25; 3], std: [0.5; 3] })?;
    runnable.run_metal([input])
}

fn read_texture(image: &native::TextureRef, components: usize) -> Vec<u8> {
    let mut bytes = vec![0; 2 * components];
    image.get_bytes(
        bytes.as_mut_ptr().cast(),
        (2 * components) as u64,
        native::MTLRegion::new_2d(0, 0, 2, 1),
        0,
    );
    bytes
}

fn check_mask(bytes: &[u8], components: usize) {
    for (i, pixel) in bytes.chunks_exact(components).enumerate() {
        let expected = if i == 0 { 0i16 } else { 129 };
        for v in &pixel[..components.min(3)] {
            assert!((i16::from(*v) - expected).abs() <= 1, "{bytes:?}");
        }
        if components == 4 {
            assert_eq!(pixel[3], 255);
        }
    }
}

#[test]
fn textures_round_trip_through_model_and_external_queue_without_host_tensors() -> Result<()> {
    for dt in [DatumType::F16, DatumType::F32] {
        for layout in [TensorLayout::Nchw, TensorLayout::Nhwc] {
            let runnable = model(dt, layout)?;
            let first = run(&runnable, dt, layout)?;
            assert!(first.outputs()[0].as_bytes().is_err());
            for (format, components) in
                [(native::MTLPixelFormat::R8Unorm, 1), (native::MTLPixelFormat::RGBA8Unorm, 4)]
            {
                let mask =
                    super::texture_tests::texture(format, native::MTLTextureUsage::ShaderWrite)?;
                let exported = first.write_mask(0, &mask, layout)?;
                let copied =
                    super::texture_tests::texture(format, native::MTLTextureUsage::ShaderRead)?;
                let queue = device()?.new_command_queue();
                let consumer = exported.command_buffer(&queue)?;
                let blit = consumer.new_blit_command_encoder();
                blit.copy_from_texture(
                    &mask,
                    0,
                    0,
                    native::MTLOrigin { x: 0, y: 0, z: 0 },
                    native::MTLSize::new(2, 1, 1),
                    &copied,
                    0,
                    0,
                    native::MTLOrigin { x: 0, y: 0, z: 0 },
                );
                blit.end_encoding();
                consumer.commit();
                drop(mask);
                consumer.wait_until_completed();
                exported.wait()?;
                assert_eq!(consumer.status(), native::MTLCommandBufferStatus::Completed);
                check_mask(&read_texture(&copied, components), components);
            }
            let high =
                tensor_from_rgba8_normalized(2, 1, &[255; 8], dt, layout, Normalization::IDENTITY)?;
            let next = runnable.run_metal([high])?;
            let mask = super::texture_tests::texture(
                native::MTLPixelFormat::R8Unorm,
                native::MTLTextureUsage::ShaderWrite,
            )?;
            next.write_mask(0, &mask, layout)?.wait()?;
            assert_eq!(read_texture(&mask, 1), [255, 255]);
            first.write_mask(0, &mask, layout)?.wait()?;
            check_mask(&read_texture(&mask, 1), 1);
            assert!(first.outputs()[0].as_bytes().is_err());
        }
    }
    Ok(())
}

#[test]
fn cross_thread_export_returns_while_producer_is_blocked() -> Result<()> {
    use std::sync::mpsc;
    use std::time::Duration;
    let (gate_tx, gate_rx) = mpsc::channel();
    let (export_tx, export_rx) = mpsc::channel();
    let producer = std::thread::spawn(move || -> Result<()> {
        let runnable = model(DatumType::F32, TensorLayout::Nchw)?;
        let gate = device()?.new_shared_event();
        tract_metal::with_metal_stream(|stream| {
            stream.command_buffer().encode_wait_for_event(&gate, 1);
            Ok(())
        })?;
        gate_tx.send(gate)?;
        let run = run(&runnable, DatumType::F32, TensorLayout::Nchw)?;
        let consumer = std::thread::spawn(move || -> Result<()> {
            let mask = super::texture_tests::texture(
                native::MTLPixelFormat::R8Unorm,
                native::MTLTextureUsage::ShaderWrite,
            )?;
            let exported = run.write_mask(0, &mask, TensorLayout::Nchw)?;
            assert!(!exported.is_complete()?);
            export_tx.send((mask, exported))?;
            Ok(())
        });
        consumer.join().expect("Mask consumer panicked")?;
        Ok(())
    });
    let gate = gate_rx.recv_timeout(Duration::from_secs(30))?;
    let result = export_rx.recv_timeout(Duration::from_secs(2));
    gate.set_signaled_value(1);
    producer.join().expect("Mask producer panicked")?;
    let (mask, exported) = result.map_err(|e| anyhow::anyhow!("Export waited on the host: {e}"))?;
    exported.wait()?;
    check_mask(&read_texture(&mask, 1), 1);
    Ok(())
}

#[test]
fn mask_export_rejects_invalid_output_shape_format_usage_and_dimensions() -> Result<()> {
    let runnable = model(DatumType::F32, TensorLayout::Nchw)?;
    let run = run(&runnable, DatumType::F32, TensorLayout::Nchw)?;
    let good = super::texture_tests::texture(
        native::MTLPixelFormat::R8Unorm,
        native::MTLTextureUsage::ShaderWrite,
    )?;
    assert!(run.write_mask(1, &good, TensorLayout::Nchw).is_err());
    assert!(run.write_mask(0, &good, TensorLayout::Nhwc).is_err());
    for (format, usage) in [
        (native::MTLPixelFormat::BGRA8Unorm, native::MTLTextureUsage::ShaderWrite),
        (native::MTLPixelFormat::R8Unorm, native::MTLTextureUsage::ShaderRead),
    ] {
        let bad = super::texture_tests::texture(format, usage)?;
        assert!(run.write_mask(0, &bad, TensorLayout::Nchw).is_err());
    }
    let rgb = super::texture_tests::model(DatumType::F32, TensorLayout::Nchw)?.run_metal([
        tensor_from_rgba8_normalized(
            2,
            1,
            &[0; 8],
            DatumType::F32,
            TensorLayout::Nchw,
            Normalization::IDENTITY,
        )?,
    ])?;
    assert!(rgb.write_mask(0, &good, TensorLayout::Nchw).is_err());
    let descriptor = native::TextureDescriptor::new();
    descriptor.set_pixel_format(native::MTLPixelFormat::R8Unorm);
    descriptor.set_width(1);
    descriptor.set_height(1);
    descriptor.set_usage(native::MTLTextureUsage::ShaderWrite);
    let small = device()?.new_texture(&descriptor);
    assert!(run.write_mask(0, &small, TensorLayout::Nchw).is_err());
    synchronize()?;
    Ok(())
}
