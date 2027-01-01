use anyhow::Context;
use anyhow::Result;
#[cfg(feature = "unstable-wgpu-async")]
use anyhow::ensure;
use serde_json::json;
#[cfg(feature = "unstable-wgpu-async")]
use std::time::Instant;
#[cfg(feature = "unstable-wgpu-async")]
use tract_core::prelude::IntoArcTensor;
#[cfg(feature = "unstable-wgpu-async")]
use tract_core::prelude::IntoTValue;
use tract_gpu::fact::DeviceTypedFactExt;
#[cfg(feature = "unstable-wgpu-async")]
use tract_gpu::tensor::DeviceTensorExt;
#[cfg(feature = "unstable-wgpu-async")]
use tract_gpu::tensor::LazyHostStorage;

fn graph(runnable: &crate::Runnable) -> Result<serde_json::Value> {
    let plan = runnable.0.typed_plan().context("GPU profiling requires a direct typed plan")?;
    let model = plan.model();
    let mut nodes = Vec::new();
    for id in model.eval_order()? {
        let node = model.node(id);
        let facts = node.outputs.iter().map(|o| {
            let fact = o.fact.as_device_fact().map(|f| &f.fact).unwrap_or(&o.fact);
            json!({"dtype":format!("{:?}",fact.datum_type),"shape":fact.shape.iter().map(ToString::to_string).collect::<Vec<_>>()})
        }).collect::<Vec<_>>();
        nodes.push(json!({"id":id,"name":node.name,"op":node.op.name(),
            "description":if node.op.name()=="Const" {String::new()} else {format!("{:?}",node.op)},
            "inputs":node.inputs.iter().map(|i| json!({"node":i.node,"slot":i.slot,"name":model.node(i.node).name})).collect::<Vec<_>>(),
            "outputs":facts}));
    }
    Ok(json!(nodes))
}

impl crate::Runnable {
    /// Profile a native direct GPU plan with node identities, tensor facts and GPU counter times.
    /// Use `metal` or `wgpu`. Runs a fresh state with the supplied inputs and waits for completion;
    /// instrumentation changes scheduling and must be measured separately from ordinary latency.
    pub fn profile_gpu_json(
        &self,
        backend: &str,
        inputs: impl tract_api::IntoInputs<crate::Tensor>,
    ) -> Result<String> {
        let metadata = graph(self)?;
        let inputs = inputs.into_inputs()?;
        let profile = match backend {
            #[cfg(all(target_vendor = "apple", feature = "unstable-metal"))]
            "metal" => {
                let (_, profile) = self.profile_metal(inputs)?;
                json!({"backend":"metal","encode_ms":profile.encode_duration.as_secs_f64()*1e3,
                    "elapsed_ms":profile.elapsed.as_secs_f64()*1e3,
                    "nodes":profile.nodes.iter().map(|n| json!({"id":n.id,"name":n.name,"op":n.op,
                        "cpu_ms":n.cpu_duration.as_secs_f64()*1e3,"gpu_ms":n.gpu_duration.as_secs_f64()*1e3,
                        "dispatches":n.dispatches})).collect::<Vec<_>>()})
            }
            #[cfg(feature = "unstable-wgpu-async")]
            "wgpu" => {
                let plan = self.0.typed_plan().context("WGPU profiling requires a typed plan")?;
                ensure!(
                    tract_gpu::device::get_context()?.is::<tract_wgpu::WgpuContext>(),
                    "WGPU profiling requires the active WGPU context"
                );
                for tensor in &inputs {
                    let device = tensor.0.as_device_tensor().or_else(|| {
                        tensor.0.storage_as::<LazyHostStorage>().and_then(|lazy| lazy.device())
                    });
                    if let Some(device) = device {
                        ensure!(
                            device.device_buffer().is::<tract_wgpu::WgpuBuffer>(),
                            "Input uses another GPU backend"
                        );
                    }
                }
                ensure!(
                    plan.model().nodes().iter().all(|node| !node.op.name().starts_with("Metal")
                        && !node.op.name().starts_with("Cuda")),
                    "WGPU profiling received a plan for another GPU backend"
                );
                tract_wgpu::ensure_wgpu_coverage(plan.model())?;
                tract_wgpu::with_wgpu_queue(|queue| {
                    let mut nodes = Vec::new();
                    let start = Instant::now();
                    let ((outputs, encode), dispatches) = queue.profile_dispatches(|| {
                        let mut state = plan.spawn()?;
                        let start = Instant::now();
                        let outputs = state.run_plan_with_eval(
                            inputs.into_iter().map(|t| t.0.into_tvalue()).collect(),
                            |ctx, state, node, inputs| {
                                let first = queue.profile_dispatch_count()?;
                                let start = Instant::now();
                                let result = tract_core::plan::eval(ctx,state,node,inputs);
                                let cpu = start.elapsed();
                                let end = queue.profile_dispatch_count()?;
                                nodes.push(json!({"id":node.id,"name":node.name,"op":node.op.name(),
                                    "cpu_ms":cpu.as_secs_f64()*1e3,"first_dispatch":first,"end_dispatch":end}));
                                result
                            },
                        )?;
                        Ok((outputs,start.elapsed()))
                    })?;
                    let elapsed = start.elapsed();
                    let outputs = outputs
                        .into_iter()
                        .map(|v| crate::Tensor(v.into_arc_tensor()))
                        .collect::<Vec<_>>();
                    ensure!(
                        outputs.iter().all(crate::Tensor::is_device_resident),
                        "Profile materialized outputs on the host"
                    );
                    for node in &mut nodes {
                        let first =
                            node["first_dispatch"].as_u64().context("Missing dispatch range")?
                                as usize;
                        let end = node["end_dispatch"].as_u64().context("Missing dispatch range")?
                            as usize;
                        let samples =
                            dispatches.get(first..end).context("Incomplete WGPU profile")?;
                        node["gpu_ms"] = json!(samples.iter().map(|d| d.1).sum::<f64>() / 1e6);
                        node["dispatches"] = json!(samples.len());
                        node["kernels"] = json!(
                            samples
                                .iter()
                                .map(|(label, nanos)| json!({"label":label,"gpu_ms":nanos/1e6}))
                                .collect::<Vec<_>>()
                        );
                    }
                    Ok(json!({"backend":"wgpu","encode_ms":encode.as_secs_f64()*1e3,
                        "elapsed_ms":elapsed.as_secs_f64()*1e3,"nodes":nodes}))
                })?
            }
            _ => anyhow::bail!("GPU backend is unavailable: {backend}"),
        };
        let mut profile = profile;
        profile["graph"] = metadata;
        profile["scope"] = json!(
            "instrumented fresh-state model run; one compute pass per dispatch; counter totals are attribution, not ordinary latency"
        );
        Ok(serde_json::to_string_pretty(&profile)?)
    }
}
