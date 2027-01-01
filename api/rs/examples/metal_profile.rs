#[cfg(not(target_vendor = "apple"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("Metal profiling requires an Apple device")
}

#[cfg(target_vendor = "apple")]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::time::Instant;
    use tract::metal::{self, Normalization, TensorLayout};
    use tract::prelude::*;

    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("Pass a static f16/f32 NNEF model, iteration count, and optional knob JSON")?;
    let iterations: usize = args.next().unwrap_or_else(|| "50".into()).parse()?;
    ensure!((5..=10000).contains(&iterations), "Use 5 to 10000 iterations");
    let knobs: BTreeMap<String, String> =
        serde_json::from_str(&args.next().unwrap_or_else(|| "{}".into()))?;
    let verify = args.next();
    ensure!(verify.as_deref().is_none_or(|a| a == "--verify"), "Expected --verify after knob JSON");
    let verify = verify.is_some();
    let mut nnef = tract::nnef()?;
    nnef.enable_onnx()?;
    nnef.enable_tract_extra()?;
    let start = Instant::now();
    let model = nnef.load(&path)?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let verification_model = verify.then(|| model.clone());
    let output_names = (0..model.output_count()?)
        .map(|i| model.output_name(i))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let mut inputs = Vec::new();
    let mut input_specs = Vec::new();
    let mut recurrent = Vec::new();
    for i in 0..model.input_count()? {
        let name = model.input_name(i)?;
        let fact = model.input_fact(i)?;
        let dt = fact.datum_type()?;
        let shape = fact
            .dims()?
            .map(|d| Ok(usize::try_from(d.to_int64()?)?))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let len = shape
            .iter()
            .try_fold(1usize, |len, d| len.checked_mul(*d))
            .context("Input size overflows")?;
        ensure!(len > 0 && len <= 100_000_000, "Invalid input size");
        ensure!(matches!(dt, DatumType::F16 | DatumType::F32), "Expected f16/f32 inputs");
        let tensor =
            if i == 0 && shape.len() == 4 && shape[0] == 1 && (shape[1] == 3 || shape[3] == 3) {
                let (height, width, layout) = if shape[1] == 3 {
                    (shape[2], shape[3], TensorLayout::Nchw)
                } else {
                    (shape[1], shape[2], TensorLayout::Nhwc)
                };
                let rgba = vec![
                    128u8;
                    width
                        .checked_mul(height)
                        .and_then(|p| p.checked_mul(4))
                        .context("Image size overflows")?
                ];
                metal::tensor_from_rgba8_normalized(
                    width.try_into()?,
                    height.try_into()?,
                    &rgba,
                    dt,
                    layout,
                    Normalization::IDENTITY,
                )?
            } else if dt == DatumType::F16 {
                Tensor::from_slice(&shape, &vec![half::f16::ZERO; len])?
            } else {
                Tensor::from_slice(&shape, &vec![0.0f32; len])?
            };
        if let Some(prefix) = name.strip_suffix('i')
            && let Some(output) = output_names.iter().position(|n| n == &format!("{prefix}o"))
        {
            recurrent.push((i, output));
        }
        input_specs.push(json!({"name":name,"dtype":format!("{dt:?}"),"shape":shape}));
        inputs.push(tensor);
    }
    let mut options = RunOptions::new()
        .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
        .knob("TRACT_GPU_RETAIN_ARENA", "true");
    for (name, value) in &knobs {
        options = options.knob(name, value);
    }
    let start = Instant::now();
    let runnable = tract::runtime_for_name("metal")?.prepare_with_options(model, options)?;
    let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    runnable.compile_metal_pipelines(inputs.clone())?;
    let warmup_ms = start.elapsed().as_secs_f64() * 1e3;
    let verification_inputs = verify.then(|| inputs.clone());
    let mut state = runnable.spawn_state()?;
    let mut encode = Vec::new();
    let mut latency = Vec::new();
    for i in 0..iterations + 5 {
        let start = Instant::now();
        let run = state.run_metal(inputs.clone())?;
        let encode_ms = start.elapsed().as_secs_f64() * 1e3;
        run.completion().wait()?;
        if i >= 5 {
            encode.push(encode_ms);
            latency.push(start.elapsed().as_secs_f64() * 1e3);
        }
        for (input, output) in &recurrent {
            inputs[*input] = run.outputs()[*output].clone();
        }
    }
    let throughput_start = Instant::now();
    let mut tail = None;
    for _ in 0..iterations {
        let run = state.run_metal(inputs.clone())?;
        for (input, output) in &recurrent {
            inputs[*input] = run.outputs()[*output].clone();
        }
        tail = Some(run);
    }
    tail.context("Throughput batch produced no result")?.completion().wait()?;
    let throughput_seconds = throughput_start.elapsed().as_secs_f64();
    let (_, profile) = runnable.profile_metal(inputs)?;
    if let (Some(model), Some(initial)) = (verification_model, verification_inputs) {
        let reference = tract::runtime_for_name("metal")?.prepare_with_options(
            model,
            RunOptions::new()
                .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
                .knob("TRACT_GPU_RETAIN_ARENA", "true"),
        )?;
        let mut actual_inputs = initial.clone();
        let mut reference_inputs = initial;
        for _ in 0..8 {
            let actual = runnable.run_metal(actual_inputs.clone())?;
            let expected = reference.run_metal(reference_inputs.clone())?;
            ensure!(
                actual.to_host()? == expected.to_host()?,
                "Tape outputs differ from ordinary execution"
            );
            for (input, output) in &recurrent {
                actual_inputs[*input] = actual.outputs()[*output].clone();
                reference_inputs[*input] = expected.outputs()[*output].clone();
            }
        }
    }
    let mut nodes: Vec<_> = profile.nodes.iter().map(|n| json!({"id":n.id,"name":n.name,"op":n.op,
        "cpu_ms":n.cpu_duration.as_secs_f64()*1e3,"gpu_ms":n.gpu_duration.as_secs_f64()*1e3,"dispatches":n.dispatches})).collect();
    nodes.sort_by(|a, b| {
        b["gpu_ms"].as_f64().unwrap_or(0.0).total_cmp(&a["gpu_ms"].as_f64().unwrap_or(0.0))
    });
    let stats = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        json!({"p50_ms":values[values.len()/2],"p95_ms":values[(values.len()*95/100).min(values.len()-1)],"samples_ms":values})
    };
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"model":path,"iterations":iterations,"verification_frames":if verify {8} else {0},
        "debug_assertions":cfg!(debug_assertions),
        "tape_stats": {"recordings":metal::launch_tape_stats()?.recordings,"replays":metal::launch_tape_stats()?.replays,"refusals":metal::launch_tape_stats()?.refusals},"knobs":knobs,"inputs":input_specs,"recurrent_inputs":recurrent.len(),
        "scope":"model only; initial image ingest excluded; latency waits per iteration; throughput queues a bounded batch; profiling uses separate passes and a fresh state",
        "load_ms":load_ms,"prepare_ms":prepare_ms,"compile_warmup_ms":warmup_ms,
        "encode":stats(encode),"latency":stats(latency),
        "throughput": {"frames":iterations,"seconds":throughput_seconds,"masks_per_second":iterations as f64/throughput_seconds},"profile_encode_ms":profile.encode_duration.as_secs_f64()*1e3,
        "profile_elapsed_ms":profile.elapsed.as_secs_f64()*1e3,"nodes":nodes})
        )?
    );
    Ok(())
}
