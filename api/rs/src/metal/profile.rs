use super::Run;
use super::run::{check_runnable, checked_inputs};
use crate::prelude::*;
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tract_core::prelude::{IntoArcTensor, IntoTValue};

/// Timings from one instrumented run; GPU counters use a separate compute pass per dispatch.
/// This changes scheduling, so these durations are not an uninstrumented latency benchmark.
#[derive(Debug, Clone)]
pub struct Profile {
    pub encode_duration: Duration,
    pub elapsed: Duration,
    pub nodes: Vec<NodeProfile>,
}

/// Host evaluation and summed dispatch counter time for one prepared graph node.
#[derive(Debug, Clone)]
pub struct NodeProfile {
    pub id: usize,
    pub name: String,
    pub op: String,
    pub cpu_duration: Duration,
    pub gpu_duration: Duration,
    pub dispatches: usize,
}

impl Runnable {
    /// Execute one direct Metal plan with per-node host timings and GPU timestamp counters.
    /// Requires device outputs and a device supporting counter sampling. Drains earlier work,
    /// waits for this run and restores unprofiled execution on success, error or unwind.
    pub fn profile_metal(
        &self,
        inputs: impl tract_api::IntoInputs<Tensor>,
    ) -> Result<(Run, Profile)> {
        check_runnable(&*self.0)?;
        let plan = self.0.typed_plan().context("Metal profiling requires a typed plan")?;
        let inputs = checked_inputs(inputs)?;
        tract_metal::with_metal_stream(|stream| {
            let mut nodes = BTreeMap::new();
            let ((run, encode_duration, elapsed), timings) = stream.profile_run(|| {
                let mut state = plan.spawn()?;
                let start = Instant::now();
                let outputs = state.run_plan_with_eval(
                    inputs.into_iter().map(|t| t.0.into_tvalue()).collect(),
                    |ctx, state, node, inputs| {
                        stream.set_current_node(node.id);
                        let start = Instant::now();
                        let result = tract_core::plan::eval(ctx, state, node, inputs);
                        nodes.insert(
                            node.id,
                            NodeProfile {
                                id: node.id,
                                name: node.name.clone(),
                                op: node.op.name().to_string(),
                                cpu_duration: start.elapsed(),
                                gpu_duration: Duration::ZERO,
                                dispatches: 0,
                            },
                        );
                        result
                    },
                )?;
                let run = Run::finish(
                    outputs.into_iter().map(|v| Tensor(v.into_arc_tensor())).collect(),
                )?;
                let encode_duration = start.elapsed();
                run.completion().wait()?;
                Ok((run, encode_duration, start.elapsed()))
            })?;
            for (id, duration) in timings {
                let node =
                    nodes.get_mut(&id).context("GPU timing references an unevaluated node")?;
                node.gpu_duration += duration;
                node.dispatches += 1;
            }
            Ok((run, Profile { encode_duration, elapsed, nodes: nodes.into_values().collect() }))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scoped_profile_attributes_nodes_and_restores_execution_after_error() -> Result<()> {
        let runnable =
            super::super::texture_tests::model(DatumType::F32, super::super::TensorLayout::Nchw)?;
        let input = Tensor::from_slice(&[1, 3, 1, 2], &[1.0f32; 6])?;
        runnable.compile_metal_pipelines([input.clone()])?;
        let (run, profile) = runnable.profile_metal([input.clone()])?;
        assert_eq!(run.to_host()?[0], Tensor::from_slice(&[1, 3, 1, 2], &[2.0f32; 6])?);
        assert!(profile.nodes.iter().any(|n| n.dispatches > 0 && n.gpu_duration > Duration::ZERO));
        assert!(profile.elapsed >= profile.encode_duration);
        assert!(runnable.profile_metal(Vec::<Tensor>::new()).is_err());
        tract_metal::with_metal_stream(|s| {
            assert!(!s.is_profiling());
            Ok(())
        })?;
        assert_eq!(
            runnable.run_metal([input])?.to_host()?[0],
            Tensor::from_slice(&[1, 3, 1, 2], &[2.0f32; 6])?
        );
        Ok(())
    }
}
