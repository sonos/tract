//! Opt-in replay of stateless device-output plans on repeated input shapes.
//! The second run records owned compute bindings; later runs copy into private inputs,
//! replay one compute pass, and copy outputs into fresh storage. A shape change replaces
//! the tape. Unsupported native encoder access leaves the plan running ordinarily.
//! Tapes are per runnable and calling thread; dead runnable entries are reaped on the
//! next tape access or when the thread's stream is dropped.

use crate::recording::RecordedLaunches;
use tract_core::internal::*;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt, IntoDevice, LazyHostStorage};

tract_core::declare_knob!(
    prepare TRACT_METAL_LAUNCH_TAPE,
    bool,
    false,
    "Replay captured compute launches for a stateless device-output plan on repeated input shapes. \
     Keeps private input, intermediate and output storage per runnable per calling thread."
);

/// Capture and replay counts on the calling thread; refused plans continue ordinary execution.
#[derive(Debug, Clone, Copy, Default)]
pub struct LaunchTapeStats {
    pub recordings: usize,
    pub replays: usize,
    pub refusals: usize,
}

type InputKey = TVec<(DatumType, TVec<usize>)>;

pub(crate) enum TapeSlot {
    Seen(InputKey),
    Taped(InputKey, Box<LaunchTape>),
    Refused,
}
impl std::fmt::Debug for TapeSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Seen(_) => "Seen",
            Self::Taped(..) => "Taped",
            Self::Refused => "Refused",
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TapedRunnable {
    plan: Arc<TypedSimplePlan>,
    token: Arc<()>,
}

impl TapedRunnable {
    pub(crate) fn fits(plan: &Arc<TypedSimplePlan>) -> TractResult<bool> {
        let model = plan.model();
        for outlet in model.inputs.iter().chain(&model.outputs) {
            let fact = model.outlet_fact(*outlet)?;
            let fact = fact.as_device_fact().map(|f| &f.fact).unwrap_or(fact);
            let dt = fact.datum_type;
            if !matches!(dt, DatumType::F32 | DatumType::F16) || fact.is_exotic() {
                return Ok(false);
            }
        }
        Ok(plan.spawn()?.op_states.iter().all(Option::is_none))
    }

    pub(crate) fn new(plan: Arc<TypedSimplePlan>) -> Self {
        Self { plan, token: Arc::new(()) }
    }

    fn run_with(
        &self,
        inputs: TVec<TValue>,
        mut run: impl FnMut(TVec<TValue>) -> TractResult<TVec<TValue>>,
    ) -> TractResult<TVec<TValue>> {
        if inputs
            .iter()
            .any(|v| on_device(v).map_or_else(|| v.is_exotic(), DeviceTensor::is_exotic))
            || crate::with_metal_stream(|s| Ok(s.compiling() || s.is_profiling()))?
        {
            return run(inputs);
        }
        let key: InputKey = inputs
            .iter()
            .map(|v| {
                on_device(v).map_or_else(
                    || (v.datum_type(), v.shape().into()),
                    |d| (d.datum_type(), d.shape().into()),
                )
            })
            .collect();
        match crate::with_metal_stream(|s| Ok(s.take_tape_slot(&self.token)))? {
            Some(TapeSlot::Taped(taped, tape)) if taped == key => {
                let result = self.plan.timed_run(|| tape.replay(&inputs));
                crate::with_metal_stream(|s| {
                    let mut stats = s.tape_stats.get();
                    if result.is_ok() {
                        stats.replays += 1;
                    }
                    s.tape_stats.set(stats);
                    Ok(())
                })?;
                self.set_slot(TapeSlot::Taped(taped, tape))?;
                result
            }
            Some(TapeSlot::Seen(seen)) if seen == key => {
                match LaunchTape::record(&inputs, &mut run) {
                    Ok((outputs, tape)) => {
                        crate::with_metal_stream(|s| {
                            let mut stats = s.tape_stats.get();
                            if tape.is_some() {
                                stats.recordings += 1;
                            } else {
                                stats.refusals += 1;
                            }
                            s.tape_stats.set(stats);
                            Ok(())
                        })?;
                        self.set_slot(
                            tape.map_or(TapeSlot::Refused, |t| TapeSlot::Taped(key, Box::new(t))),
                        )?;
                        Ok(outputs)
                    }
                    Err(error) => {
                        log::debug!("Cannot record Metal launch tape: {error:#}");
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
        crate::with_metal_stream(|s| {
            s.set_tape_slot(&self.token, slot);
            Ok(())
        })
    }
}

impl Runnable for TapedRunnable {
    fn run(&self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.run_with(inputs, |i| Runnable::run(&self.plan, i))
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
    ordinary: bool,
}
impl State for TapedState {
    fn run(&mut self, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        if self.ordinary {
            self.inner.run(inputs)
        } else {
            self.runnable.run_with(inputs, |i| self.inner.run(i))
        }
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

pub(crate) struct LaunchTape {
    launches: RecordedLaunches,
    inputs: TVec<DeviceTensor>,
    outputs: TVec<DeviceTensor>,
}
impl LaunchTape {
    fn record(
        inputs: &[TValue],
        run: impl FnOnce(TVec<TValue>) -> TractResult<TVec<TValue>>,
    ) -> TractResult<(TVec<TValue>, Option<Self>)> {
        let own = inputs
            .iter()
            .map(|v| {
                let (dt, shape) = on_device(v)
                    .map_or_else(|| (v.datum_type(), v.shape()), |d| (d.datum_type(), d.shape()));
                let own = DeviceTensor::uninitialized_dt(dt, shape)?;
                fill(&own, v)?;
                Ok(own)
            })
            .collect::<TractResult<TVec<_>>>()?;
        let values = own.iter().map(|v| v.clone().into_tensor().into_tvalue()).collect();
        let (outputs, launches) = crate::with_metal_stream(|s| s.record_launches(|| run(values)))?;
        let device_outputs: Option<TVec<_>> =
            outputs.iter().map(|v| on_device(v).cloned()).collect();
        let (Some(launches), Some(outputs_on_device)) = (launches, device_outputs) else {
            return Ok((outputs, None));
        };
        let tape = Self { launches, inputs: own, outputs: outputs_on_device };
        Ok((tape.copy_outputs()?, Some(tape)))
    }
    fn replay(&self, inputs: &[TValue]) -> TractResult<TVec<TValue>> {
        for (own, input) in self.inputs.iter().zip(inputs) {
            fill(own, input)?;
        }
        crate::with_metal_stream(|s| s.replay_launches(&self.launches))?;
        self.copy_outputs()
    }
    fn copy_outputs(&self) -> TractResult<TVec<TValue>> {
        self.outputs
            .iter()
            .map(|output| Ok(output.deep_clone()?.into_tensor().into_tvalue()))
            .collect()
    }
}
fn on_device(value: &TValue) -> Option<&DeviceTensor> {
    value
        .as_device_tensor()
        .or_else(|| value.storage_as::<LazyHostStorage>().and_then(LazyHostStorage::device))
}
fn fill(own: &DeviceTensor, input: &TValue) -> TractResult<()> {
    let uploaded;
    let source = match on_device(input) {
        Some(d) => d,
        None => {
            uploaded = input.clone().into_tensor().into_device()?;
            &uploaded
        }
    };
    ensure!(
        crate::is_metal_tensor(source) && crate::is_metal_tensor(own),
        "Launch tape requires Metal storage"
    );
    crate::kernels::array::metal_copy_nd_dispatch(
        source,
        0,
        source.strides(),
        own,
        0,
        own.shape(),
        own.strides(),
    )
}
