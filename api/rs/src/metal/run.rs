use super::{Completion, submit};
use crate::prelude::*;
use anyhow::{Context, Result, ensure};
use tract_api::IntoInputs;
use tract_core::ops::konst::Const;
use tract_gpu::owned_output::DeviceOwnedOutput;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt, LazyHostStorage};

/// Owned GPU outputs together with their producer completion.
/// Metadata and output handles do not synchronize. Cross-stream consumers must enqueue a GPU wait.
#[derive(Debug, Clone)]
pub struct Run {
    outputs: Vec<Tensor>,
    completion: Completion,
}

impl Run {
    pub(super) fn finish(outputs: Vec<Tensor>) -> Result<Self> {
        for tensor in &outputs {
            let device = tensor.0.to_device_tensor()?;
            ensure!(
                matches!(device, DeviceTensor::Owned(_)) && tract_metal::is_metal_tensor(device),
                "Metal outputs must have owned Metal storage"
            );
        }
        Ok(Self { outputs, completion: submit()? })
    }

    /// Device-backed tensors in the prepared model's output order, without reading their bytes.
    pub fn outputs(&self) -> &[Tensor] {
        &self.outputs
    }

    /// Completion of the work producing these outputs.
    pub fn completion(&self) -> &Completion {
        &self.completion
    }

    /// Order subsequent Tract work on this thread after these outputs on the GPU.
    pub fn enqueue_wait(&self) -> Result<()> {
        self.completion.enqueue_wait()
    }

    /// Hand these outputs to a later run after inserting the current thread's GPU dependency.
    pub fn into_inputs(self) -> Result<Vec<Tensor>> {
        self.enqueue_wait()?;
        Ok(self.outputs)
    }

    /// Export one owned single-channel f16/f32 output to an R8Unorm or RGBA8Unorm texture.
    /// Inserts the producer's GPU dependency on this thread, queues export, and returns its completion.
    /// Texture dimensions must match; values clamp to [0,1], with RGB repeated and opaque RGBA alpha.
    /// Retain external backing owners until completion. Use its command buffer for external queues.
    pub fn write_mask(
        &self,
        output_index: usize,
        texture: &super::native::TextureRef,
        layout: super::TensorLayout,
    ) -> Result<Completion> {
        let mask = self.outputs.get(output_index).context("Mask output index out of range")?;
        self.enqueue_wait()?;
        tract_metal::tensor_to_texture(mask.0.to_device_tensor()?, texture, layout)?;
        submit()
    }

    /// Wait for the producer and return host-readable outputs. Device outputs remain owned and valid.
    pub fn to_host(&self) -> Result<Vec<Tensor>> {
        self.completion.wait()?;
        self.outputs
            .iter()
            .map(|tensor| Ok(Tensor(tensor.0.to_device_tensor()?.to_host()?)))
            .collect()
    }
}

pub(super) fn check_runnable(runnable: &dyn tract_core::runtime::Runnable) -> Result<()> {
    ensure!(
        runnable.is::<std::sync::Arc<tract_core::internal::TypedSimplePlan>>()
            || tract_metal::is_taped_runnable(runnable),
        "Asynchronous Metal execution requires a direct or taped plan on the calling thread"
    );
    let model =
        runnable.typed_model().context("Metal asynchronous execution requires a typed model")?;
    ensure!(
        model.outputs.iter().all(|outlet| {
            let node = model.node(outlet.node);
            node.op_as::<DeviceOwnedOutput>().is_some_and(|op| op.backend_name == "Metal")
                || node.op_as::<Const>().is_some_and(|op| {
                    op.val().as_device_tensor().is_some_and(tract_metal::is_metal_tensor)
                })
        }),
        "Prepare the Metal model with TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE=true"
    );
    tract_metal::try_metal_context()?;
    ensure!(
        tract_gpu::device::get_context()?.downcast_ref::<tract_metal::MetalContext>().is_some(),
        "Another GPU backend replaced the Metal context"
    );
    Ok(())
}

pub(super) fn checked_inputs(inputs: impl IntoInputs<Tensor>) -> Result<Vec<Tensor>> {
    let inputs = inputs.into_inputs()?;
    for tensor in &inputs {
        let device = tensor.0.as_device_tensor().or_else(|| {
            tensor.0.storage_as::<LazyHostStorage>().and_then(|storage| storage.device())
        });
        if let Some(device) = device {
            ensure!(tract_metal::is_metal_tensor(device), "Input uses another GPU backend");
        }
    }
    Ok(inputs)
}

impl Runnable {
    /// Compile pipelines for these input shapes without dispatching GPU work or returning outputs.
    /// Requires a stateless direct Metal plan prepared with device outputs; explicit recurrent
    /// inputs are supported. Drains earlier work on this thread and uses a fresh disposable state.
    pub fn compile_metal_pipelines(&self, inputs: impl IntoInputs<Tensor>) -> Result<()> {
        check_runnable(&*self.0)?;
        let plan = self.0.typed_plan().context("Metal warmup requires a typed plan")?;
        ensure!(
            plan.spawn()?.op_states.iter().all(Option::is_none),
            "Metal pipeline warmup requires a stateless plan"
        );
        let inputs = checked_inputs(inputs)?;
        tract_metal::with_metal_stream(|stream| {
            stream.compile_pipelines(|| self.run(inputs).map(drop))
        })
    }

    /// Run a direct Metal plan prepared with device outputs on the calling thread.
    /// Submit without awaiting the current work. Worker-pool and autobatch wrappers are unsupported.
    pub fn run_metal(&self, inputs: impl IntoInputs<Tensor>) -> Result<Run> {
        check_runnable(&*self.0)?;
        Run::finish(self.run(checked_inputs(inputs)?)?)
    }
}

impl State {
    /// Run a direct Metal state on the calling thread, retaining outputs across later turns.
    /// The model must use device outputs; worker-pool and autobatch wrappers are unsupported.
    pub fn run_metal(&mut self, inputs: impl IntoInputs<Tensor>) -> Result<Run> {
        check_runnable(self.0.as_ref().context("State has been invalidated")?.runnable())?;
        Run::finish(self.run(checked_inputs(inputs)?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn fixture(name: &str) -> Result<Model> {
        crate::nnef()?.load(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../harness/nnef-test-cases").join(name),
        )
    }

    fn prepared() -> Result<Runnable> {
        crate::runtime_for_name("metal")?.prepare_with_options(
            fixture("metal-device-outputs")?,
            RunOptions::new()
                .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
                .knob("TRACT_GPU_RETAIN_ARENA", "true"),
        )
    }

    fn input(value: f32) -> Result<Tensor> {
        Tensor::from_slice(&[1, 1, 2, 2], &[value; 4])
    }

    #[test]
    fn pipeline_warmup_discards_outputs_and_leaves_runs_usable_after_errors() -> Result<()> {
        let runnable = prepared()?;
        runnable.compile_metal_pipelines([input(1.0)?, input(0.0)?])?;
        assert!(runnable.compile_metal_pipelines([input(1.0)?]).is_err());
        let mut state = runnable.spawn_state()?;
        assert_eq!(state.run_metal([input(1.0)?, input(0.0)?])?.to_host()?[1], input(2.0)?);
        let legacy = crate::runtime_for_name("metal")?.prepare(fixture("metal-device-outputs")?)?;
        assert!(legacy.compile_metal_pipelines([input(1.0)?, input(0.0)?]).is_err());
        Ok(())
    }

    #[test]
    fn output_axis_fusion_preserves_the_owned_boundary() -> Result<()> {
        let runnable = crate::runtime_for_name("metal")?.prepare_with_options(
            fixture("metal-device-output-reshape")?,
            RunOptions::new()
                .knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true")
                .knob("TRACT_GPU_RETAIN_ARENA", "true"),
        )?;
        let first = runnable.run_metal([input(1.0)?])?;
        for _ in 0..8 {
            runnable.run_metal([input(3.0)?])?;
        }
        assert_eq!(first.to_host()?[0], Tensor::from_slice(&[1, 1, 4], &[2.0f32; 4])?);
        Ok(())
    }

    #[test]
    fn retained_recurrent_outputs_survive_later_turns_without_materialization() -> Result<()> {
        let runnable = prepared()?;
        let mut state = runnable.spawn_state()?;
        let first = state.run_metal([input(1.0)?, input(0.0)?])?;
        let mut next = first.clone();
        for _ in 0..63 {
            next.enqueue_wait()?;
            let recurrent = next.outputs()[1].clone();
            next = state.run_metal([input(1.0)?, recurrent])?;
        }
        for output in first.outputs().iter().chain(next.outputs()) {
            assert!(matches!(output.0.as_device_tensor(), Some(DeviceTensor::Owned(_))));
            assert!(output.0.storage_as::<LazyHostStorage>().is_none());
            assert!(output.as_bytes().is_err());
        }
        assert_eq!(first.to_host()?[1], input(2.0)?);
        assert_eq!(next.to_host()?[1], input(128.0)?);
        Ok(())
    }

    #[test]
    fn device_output_mode_rejects_host_operators_before_execution() -> Result<()> {
        let error = crate::runtime_for_name("metal")?
            .prepare_with_options(
                fixture("metal-coverage/fallback")?,
                RunOptions::new().knob("TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE", "true"),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("IsNan"), "{error:#}");
        let legacy = crate::runtime_for_name("metal")?.prepare(fixture("metal-device-outputs")?)?;
        assert!(legacy.run_metal([input(1.0)?, input(0.0)?]).is_err());
        assert!(legacy.run([input(1.0)?, input(0.0)?])?[1].as_bytes().is_ok());
        Ok(())
    }

    #[test]
    fn blocked_gpu_producer_returns_owned_outputs_before_completion() -> Result<()> {
        use std::sync::mpsc;
        use std::time::Duration;

        let (gate_tx, gate_rx) = mpsc::channel();
        let (run_tx, run_rx) = mpsc::channel();
        let worker = std::thread::spawn(move || -> Result<()> {
            let runnable = prepared()?;
            let gate = super::super::device()?.new_shared_event();
            tract_metal::with_metal_stream(|stream| {
                stream.command_buffer().encode_wait_for_event(&gate, 1);
                Ok(())
            })?;
            gate_tx.send(gate)?;
            let run = runnable.run_metal([input(1.0)?, input(0.0)?])?;
            assert!(!run.completion().is_complete()?);
            let _metadata = format!("{run:?}");
            run_tx.send(run)?;
            Ok(())
        });
        let gate = gate_rx.recv_timeout(Duration::from_secs(30))?;
        let returned = run_rx.recv_timeout(Duration::from_secs(2));
        gate.set_signaled_value(1);
        worker.join().expect("Metal producer thread panicked")?;
        let run = returned.context("Metal run waited for the blocked GPU producer")?;
        assert_eq!(run.to_host()?[1], input(2.0)?);
        Ok(())
    }
}
