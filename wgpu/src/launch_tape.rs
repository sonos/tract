//! Running a model again without evaluating its graph, behind [`TRACT_WGPU_LAUNCH_TAPE`].
//!
//! A stateless model run on inputs of one shape launches the same kernels every time.
//! [`TapedRunnable`] records the launches of its second run in a row on one shape, the first
//! having uploaded what the model needs, and replays them from the third on. Inputs are copied
//! into buffers the tape owns and outputs out of them, on the GPU, so what a caller holds is
//! never written to.
//!
//! A tape belongs to the thread that recorded it, whose queue keeps it until a run on another
//! shape replaces it or the runnable is dropped. A run that cannot be taped is an ordinary one:
//! one whose model moves values between host and device midway, or that sets a symbol or seats
//! lanes. A model that keeps state from one run to the next, or takes or returns anything but
//! f32 and f16, is not wrapped at all.

use crate::context::{TapedLaunches, with_wgpu_queue};
use crate::kernels::copy::wgpu_copy_nd_dispatch;
use crate::utils::get_wgpu_buffer;
use tract_core::internal::*;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt, IntoDevice, LazyHostStorage};

tract_core::declare_knob!(
    prepare TRACT_WGPU_LAUNCH_TAPE,
    bool,
    false,
    "Replay the launches of a stateless model run over and over on inputs of one shape, instead \
     of evaluating its graph. Takes GPU memory for a copy of the model's inputs, outputs and \
     intermediates per thread running it."
);

/// What a thread knows of a runnable's runs.
pub(crate) enum TapeSlot {
    /// The last run was an ordinary one on these inputs.
    Seen(InputKey),
    Taped(InputKey, Box<LaunchTape>),
    Refused,
}

type InputKey = TVec<(DatumType, TVec<usize>)>;

#[derive(Debug, Clone)]
pub(crate) struct TapedRunnable {
    plan: Arc<TypedSimplePlan>,
    token: Arc<()>,
}

impl TapedRunnable {
    /// Whether the runs of `plan` depend on their inputs alone, and those and its outputs are
    /// tensors a tape can copy.
    pub(crate) fn fits(plan: &Arc<TypedSimplePlan>) -> TractResult<bool> {
        let model = plan.model();
        for outlet in model.inputs.iter().chain(&model.outputs) {
            let fact = model.outlet_fact(*outlet)?;
            let dt = fact.as_device_fact().map(|f| f.datum_type).unwrap_or(fact.datum_type);
            if !matches!(dt, DatumType::F32 | DatumType::F16) || fact.is_exotic() {
                return Ok(false);
            }
        }
        Ok(plan.spawn()?.op_states.iter().all(Option::is_none))
    }

    pub(crate) fn new(plan: Arc<TypedSimplePlan>) -> TapedRunnable {
        TapedRunnable { plan, token: Arc::new(()) }
    }

    /// Replays `inputs`, or hands them to `run`.
    fn run_with(
        &self,
        inputs: TVec<TValue>,
        mut run: impl FnMut(TVec<TValue>) -> TractResult<TVec<TValue>>,
    ) -> TractResult<TVec<TValue>> {
        if inputs.iter().any(|t| t.is_exotic()) || with_wgpu_queue(|q| Ok(q.compiling()))? {
            return run(inputs);
        }
        let key: InputKey = inputs.iter().map(|t| (t.datum_type(), t.shape().into())).collect();
        match with_wgpu_queue(|q| Ok(q.take_tape_slot(&self.token)))? {
            Some(TapeSlot::Taped(taped, tape)) if taped == key => {
                let start = std::time::Instant::now();
                let outputs = tape.replay(&inputs);
                self.plan.report_run(start.elapsed());
                self.set_slot(TapeSlot::Taped(taped, tape))?;
                outputs
            }
            Some(TapeSlot::Seen(seen)) if seen == key => {
                match LaunchTape::record(&inputs, &mut run) {
                    Ok((outputs, tape)) => {
                        let slot = tape
                            .map_or(TapeSlot::Refused, |tape| TapeSlot::Taped(key, Box::new(tape)));
                        self.set_slot(slot)?;
                        Ok(outputs)
                    }
                    Err(error) => {
                        log::debug!("Not taping {:?}: {error:?}", self.plan.model().name());
                        self.set_slot(TapeSlot::Refused)?;
                        run(inputs)
                    }
                }
            }
            Some(TapeSlot::Refused) => {
                self.set_slot(TapeSlot::Refused)?;
                run(inputs)
            }
            _ => {
                let outputs = run(inputs)?;
                self.set_slot(TapeSlot::Seen(key))?;
                Ok(outputs)
            }
        }
    }

    fn set_slot(&self, slot: TapeSlot) -> TractResult<()> {
        with_wgpu_queue(|q| {
            q.set_tape_slot(&self.token, slot);
            Ok(())
        })
    }
}

impl Runnable for TapedRunnable {
    fn run(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.run_with(inputs, |inputs| Runnable::run(&self.plan, inputs))
    }

    fn spawn(&self) -> TractResult<Box<dyn State>> {
        Ok(Box::new(TapedState {
            runnable: self.clone(),
            inner: Runnable::spawn(&self.plan)?,
            ordinary: false,
        }))
    }

    fn typed_plan(&self) -> Option<&Arc<TypedSimplePlan>> {
        Some(&self.plan)
    }

    fn typed_model(&self) -> Option<&Arc<TypedModel>> {
        self.plan.typed_model()
    }
}

#[derive(Debug, Clone)]
struct TapedState {
    runnable: TapedRunnable,
    inner: Box<dyn State>,
    /// Set once the state was given what its inputs do not show.
    ordinary: bool,
}

impl State for TapedState {
    fn run(&mut self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        if self.ordinary {
            return self.inner.run(inputs);
        }
        self.runnable.run_with(inputs, |inputs| self.inner.run(inputs))
    }

    fn resolve_symbol(&mut self, symbol: &Symbol, value: i64) -> TractResult<()> {
        self.ordinary = true;
        self.inner.resolve_symbol(symbol, value)
    }

    fn seat(&mut self, seating: Seating) -> TractResult<()> {
        self.ordinary = true;
        self.inner.seat(seating)
    }

    fn reset_lanes(&mut self, lanes: &[LaneId]) -> TractResult<()> {
        self.ordinary = true;
        self.inner.reset_lanes(lanes)
    }

    fn runnable(&self) -> &dyn Runnable {
        &self.runnable
    }
}

/// The launches of one run, with buffers of its own for what they read and write.
pub(crate) struct LaunchTape {
    taped: Arc<TapedLaunches>,
    inputs: TVec<DeviceTensor>,
    outputs: TVec<DeviceTensor>,
}

impl LaunchTape {
    /// Runs `inputs`, with a tape if the run can be replayed.
    fn record(
        inputs: &[TValue],
        run: impl FnOnce(TVec<TValue>) -> TractResult<TVec<TValue>>,
    ) -> TractResult<(TVec<TValue>, Option<LaunchTape>)> {
        let own: TVec<DeviceTensor> = inputs
            .iter()
            .map(|input| {
                let own = DeviceTensor::uninitialized_dt(input.datum_type(), input.shape())?;
                fill(&own, input)?;
                Ok(own)
            })
            .collect::<TractResult<_>>()?;
        let values = own.iter().map(|t| t.clone().into_tensor().into()).collect();
        let (outputs, taped) = with_wgpu_queue(|q| q.tape_launches(|| run(values)))?;
        let on_gpu: Option<TVec<DeviceTensor>> =
            outputs.iter().map(|output| on_device(output).cloned()).collect();
        let (Some(taped), Some(on_gpu)) = (taped, on_gpu) else { return Ok((outputs, None)) };
        let same = |a, b| get_wgpu_buffer(a).id == get_wgpu_buffer(b).id;
        if on_gpu.iter().any(|output| own.iter().any(|input| same(input, output))) {
            return Ok((outputs, None));
        }
        let tape = LaunchTape { taped: Arc::new(taped), inputs: own, outputs: on_gpu };
        Ok((tape.copy_outputs()?, Some(tape)))
    }

    fn replay(&self, inputs: &[TValue]) -> TractResult<TVec<TValue>> {
        for (own, input) in self.inputs.iter().zip(inputs) {
            fill(own, input)?;
        }
        with_wgpu_queue(|q| q.replay_launches(&self.taped))?;
        self.copy_outputs()
    }

    /// The outputs as an ordinary run returns them: on the GPU in a browser, read back when
    /// first accessed natively.
    fn copy_outputs(&self) -> TractResult<TVec<TValue>> {
        self.outputs
            .iter()
            .map(|output| {
                let copy = DeviceTensor::uninitialized_dt(output.datum_type(), output.shape())?;
                copy_tensor(output, output.strides(), &copy)?;
                if cfg!(target_arch = "wasm32") {
                    Ok(copy.into_tensor().into_tvalue())
                } else {
                    Ok(LazyHostStorage::new(copy)?.into_tensor().into_tvalue())
                }
            })
            .collect()
    }
}

fn on_device(value: &TValue) -> Option<&DeviceTensor> {
    value
        .as_device_tensor()
        .or_else(|| value.storage_as::<LazyHostStorage>().and_then(|lazy| lazy.device()))
}

/// Queues a copy of `input` into `own`. A queue write would land ahead of the launches still
/// pending, which may read `own`.
fn fill(own: &DeviceTensor, input: &TValue) -> TractResult<()> {
    let uploaded;
    let source = match on_device(input) {
        Some(device) => device,
        None => {
            uploaded = input.clone().into_tensor().into_device()?;
            &uploaded
        }
    };
    if source.shape() == own.shape() {
        copy_tensor(source, source.strides(), own)
    } else {
        copy_tensor(source, own.strides(), own)
    }
}

fn copy_tensor(source: &DeviceTensor, strides: &[isize], dest: &DeviceTensor) -> TractResult<()> {
    wgpu_copy_nd_dispatch(source, 0, strides, dest, 0, dest.shape(), dest.strides())
}
