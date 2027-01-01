#[cfg(not(target_vendor = "apple"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("The Metal/WGPU comparison requires an Apple device")
}

#[cfg(target_vendor = "apple")]
fn main() -> anyhow::Result<()> {
    matched::main()
}

#[cfg(target_vendor = "apple")]
mod matched {
    use anyhow::Context;
    use anyhow::ensure;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;
    use tract::prelude::*;

    fn synchronize(backend: &str) -> anyhow::Result<()> {
        match backend {
            "metal" => tract::metal::synchronize(),
            "wgpu" => tract::wgpu::synchronize(),
            _ => anyhow::bail!("Expected metal or wgpu"),
        }
    }

    fn run(state: &mut State, inputs: Vec<Tensor>, backend: &str) -> anyhow::Result<Vec<Tensor>> {
        let outputs = if backend == "metal" {
            state.run_metal(inputs)?.outputs().to_vec()
        } else {
            state.run(inputs)?
        };
        ensure!(
            outputs.iter().all(Tensor::is_device_resident),
            "Model output was materialized on the host"
        );
        Ok(outputs)
    }

    fn feedback(inputs: &mut [Tensor], outputs: &[Tensor], recurrent: &[(usize, usize)]) {
        for &(input, output) in recurrent {
            inputs[input] = outputs[output].clone();
        }
    }

    fn stats(mut values: Vec<f64>) -> serde_json::Value {
        values.sort_by(f64::total_cmp);
        json!({"p50_ms":values[values.len()/2],
        "p95_ms":values[(values.len()*95/100).min(values.len()-1)],"samples_ms":values})
    }

    pub fn main() -> anyhow::Result<()> {
        let mut args = std::env::args().skip(1);
        let backend = args
            .next()
            .context("Pass backend, archive, iterations, knob JSON, optional output directory")?;
        ensure!(matches!(backend.as_str(), "metal" | "wgpu"), "Expected metal or wgpu");
        let path = args.next().context("Missing model archive")?;
        let iterations: usize = args.next().unwrap_or_else(|| "50".into()).parse()?;
        ensure!((5..=10000).contains(&iterations), "Use 5 to 10000 iterations");
        let knobs: BTreeMap<String, String> =
            serde_json::from_str(&args.next().unwrap_or_else(|| "{}".into()))?;
        let mode = args.next();
        let profile = mode.as_deref() == Some("--profile");
        let output_dir = mode.filter(|_| !profile).map(PathBuf::from);
        ensure!(args.next().is_none(), "Unexpected argument");
        let adapter = if backend == "wgpu" {
            pollster::block_on(tract::wgpu::init())?;
            let info = tract::wgpu::adapter_info()?;
            json!({"name":info.name,"backend":info.backend,"device_type":info.device_type,"features":info.features})
        } else {
            json!({"name":tract::metal::device()?.name(),"backend":"Metal"})
        };
        let mut nnef = tract::nnef()?;
        nnef.enable_onnx()?;
        nnef.enable_tract_extra()?;
        let start = Instant::now();
        let model = nnef.load(&path)?;
        let load_ms = start.elapsed().as_secs_f64() * 1e3;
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
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .context("Input size overflows")?;
            ensure!(len > 0 && len <= 100_000_000, "Invalid input size");
            ensure!(matches!(dt, DatumType::F16 | DatumType::F32), "Expected f16/f32 inputs");
            let value = if i == 0 { 128.0f32 / 255.0 } else { 0.0 };
            let host = if dt == DatumType::F16 {
                Tensor::from_slice(&shape, &vec![half::f16::from_f32(value); len])?
            } else {
                Tensor::from_slice(&shape, &vec![value; len])?
            };
            let device = if backend == "metal" {
                tract::metal::upload_tensor(&host)?
            } else {
                tract::wgpu::upload_tensor(&host)?
            };
            if let Some(prefix) = name.strip_suffix('i')
                && let Some(output) = output_names.iter().position(|n| n == &format!("{prefix}o"))
            {
                recurrent.push((i, output));
            }
            input_specs.push(
                json!({"name":name,"dtype":format!("{dt:?}"),"shape":shape,"initial_value":value}),
            );
            inputs.push(device);
        }
        synchronize(&backend)?;
        let initial_inputs = inputs.clone();
        let mut options = RunOptions::new().knob("TRACT_GPU_RETAIN_ARENA", "true");
        if backend == "metal" {
            options = options
                .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
                .knob("TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS", "true");
        }
        for (name, value) in &knobs {
            options = options.knob(name, value);
        }
        let start = Instant::now();
        let runnable = tract::runtime_for_name(&backend)?.prepare_with_options(model, options)?;
        if backend == "wgpu" {
            tract::wgpu::ensure_coverage(&runnable)?;
        }
        let prepare_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        if backend == "metal" {
            runnable.compile_metal_pipelines(inputs.clone())?;
        } else {
            pollster::block_on(tract::wgpu::compile_pipelines(|| {
                runnable.run(inputs.clone()).map(drop)
            }))?;
        }
        synchronize(&backend)?;
        let compile_warmup_ms = start.elapsed().as_secs_f64() * 1e3;
        let mut state = runnable.spawn_state()?;
        let mut encode = Vec::new();
        let mut latency = Vec::new();
        for i in 0..iterations + 5 {
            let start = Instant::now();
            let outputs = run(&mut state, inputs.clone(), &backend)?;
            let encode_ms = start.elapsed().as_secs_f64() * 1e3;
            synchronize(&backend)?;
            if i >= 5 {
                encode.push(encode_ms);
                latency.push(start.elapsed().as_secs_f64() * 1e3);
            }
            feedback(&mut inputs, &outputs, &recurrent);
        }
        let start = Instant::now();
        let mut tail = Vec::new();
        for _ in 0..iterations {
            tail = run(&mut state, inputs.clone(), &backend)?;
            feedback(&mut inputs, &tail, &recurrent);
        }
        synchronize(&backend)?;
        let throughput_seconds = start.elapsed().as_secs_f64();
        drop(tail);
        let gpu_profile = if profile {
            Some(serde_json::from_str::<serde_json::Value>(
                &runnable.profile_gpu_json(&backend, inputs.clone())?,
            )?)
        } else {
            None
        };
        let mut snapshots = Vec::new();
        if let Some(dir) = output_dir {
            std::fs::create_dir_all(&dir)?;
            let mut state = runnable.spawn_state()?;
            let mut inputs = initial_inputs;
            for frame in 1..=8 {
                let outputs = run(&mut state, inputs.clone(), &backend)?;
                synchronize(&backend)?;
                if frame == 1 || frame == 8 {
                    for (index, tensor) in outputs.iter().enumerate() {
                        let host = pollster::block_on(tensor.to_host_async())?;
                        let (dt, shape, bytes) = host.as_bytes()?;
                        let file = dir.join(format!("frame-{frame}-output-{index}.raw"));
                        std::fs::write(&file, bytes)?;
                        snapshots.push(json!({"frame":frame,"name":output_names[index],"dtype":format!("{dt:?}"),"shape":shape,"file":file}));
                    }
                }
                feedback(&mut inputs, &outputs, &recurrent);
            }
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "backend":backend,"adapter":adapter,"model":path,"iterations":iterations,
                "debug_assertions":cfg!(debug_assertions),"knobs":knobs,"inputs":input_specs,
                "recurrent_inputs":recurrent.len(),"outputs":output_names,
                "all_outputs_device_resident":true,"mid_graph_readbacks":0,
                "scope":"warm model only; identical preuploaded host values; five warmup turns; latency waits each turn; throughput queues a bounded batch and waits; no timed host readback",
                "load_ms":load_ms,"prepare_ms":prepare_ms,"compile_warmup_ms":compile_warmup_ms,
                "encode":stats(encode),"latency":stats(latency),
                "throughput":{"frames":iterations,"seconds":throughput_seconds,"masks_per_second":iterations as f64/throughput_seconds},
                "snapshots":snapshots,"gpu_profile":gpu_profile
            }))?
        );
        Ok(())
    }
}
