//! Running a model again without evaluating its graph, behind [`TRACT_CUDA_LAUNCH_TAPE`].
//!
//! A stateless model run on inputs of one shape launches the same kernels every time.
//! [`TapedRunnable`] captures the launches of its second run in a row on one shape as a CUDA
//! graph, the first having loaded the kernels, and launches the graph from the third on. The graph
//! allocates and frees the memory it computes in, which CUDA shares between the graphs of a stream.
//! Inputs are copied into buffers the tape owns and outputs out of them, so what a caller holds is
//! never written to.
//!
//! A tape belongs to the thread that captured it, whose stream keeps it until a run on another
//! shape replaces it or the runnable is dropped. A run that sets a symbol or seats lanes is an
//! ordinary one. A model that keeps state from one run to the next, that computes on the host, or
//! that has a convolution, whose scratch memory outlives the run, is not wrapped at all.

use crate::context::{TractCudaStream, with_cuda_stream};
use crate::kernels::array::cuda_copy_nd_dispatch;
use crate::kernels::get_cuda_view;
use crate::kernels::get_cuda_view_mut;
use crate::kernels::is_cuda_dt;
use crate::ops::{CudaConv, CudaFusedAxisOp};
use cudarc::driver::CudaGraph;
use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_core::ops::source::TypedSource;
use tract_gpu::fact::DeviceTypedFactExt;
use tract_gpu::sync::DeviceSync;
use tract_gpu::tensor::{DeviceTensor, DeviceTensorExt, LazyHostStorage};

tract_core::declare_knob!(
    prepare TRACT_CUDA_LAUNCH_TAPE,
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
    /// The launches on these inputs could not be captured.
    Refused(InputKey),
}

type InputKey = TVec<(DatumType, TVec<usize>)>;

fn convolves(op: &dyn TypedOp) -> bool {
    op.downcast_ref::<CudaFusedAxisOp>().map_or(op.is::<CudaConv>(), |fused| convolves(&*fused.op))
}

#[derive(Debug, Clone)]
pub(crate) struct TapedRunnable {
    plan: Arc<TypedSimplePlan>,
    token: Arc<()>,
}

impl TapedRunnable {
    /// Whether the runs of `plan` depend on their inputs alone, and move them to the device and the
    /// outputs back without computing anything on the host.
    pub(crate) fn fits(plan: &Arc<TypedSimplePlan>) -> TractResult<bool> {
        let model = plan.model();
        for node in model.nodes() {
            let mut successors = node.outputs.iter().flat_map(|output| &output.successors);
            let fits = if node.op_is::<TypedSource>() {
                is_cuda_dt(node.outputs[0].fact.datum_type)
                    && node.outputs[0].fact.is_plain()
                    && successors.all(|it| model.node(it.node).op_is::<DeviceSync>())
            } else if node.op_is::<Const>() {
                true
            } else if node.outputs.iter().all(|it| it.fact.as_device_fact().is_some()) {
                !convolves(&*node.op)
            } else {
                node.op_is::<DeviceSync>() && successors.next().is_none()
            };
            if !fits {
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
        run: impl FnOnce(TVec<TValue>) -> TractResult<TVec<TValue>>,
    ) -> TractResult<TVec<TValue>> {
        with_cuda_stream(|stream| {
            if inputs.iter().any(|t| t.is_exotic()) || stream.is_profiling() {
                return run(inputs);
            }
            let key: InputKey = inputs.iter().map(|t| (t.datum_type(), t.shape().into())).collect();
            match stream.take_tape_slot(&self.token) {
                Some(TapeSlot::Taped(taped, tape)) if taped == key => {
                    let outputs = self.plan.timed_run(|| tape.replay(stream, &inputs));
                    stream.set_tape_slot(&self.token, TapeSlot::Taped(taped, tape));
                    outputs
                }
                Some(TapeSlot::Seen(seen)) if seen == key => {
                    match LaunchTape::record(stream, &self.plan, &inputs) {
                        Ok((outputs, tape)) => {
                            let slot = TapeSlot::Taped(key, Box::new(tape));
                            stream.set_tape_slot(&self.token, slot);
                            Ok(outputs)
                        }
                        Err(error) => {
                            log::debug!("Not taping {:?}: {error:?}", self.plan.model().name());
                            stream.set_tape_slot(&self.token, TapeSlot::Refused(key));
                            run(inputs)
                        }
                    }
                }
                Some(TapeSlot::Refused(refused)) if refused == key => {
                    stream.set_tape_slot(&self.token, TapeSlot::Refused(refused));
                    run(inputs)
                }
                _ => {
                    let outputs = run(inputs)?;
                    stream.set_tape_slot(&self.token, TapeSlot::Seen(key));
                    Ok(outputs)
                }
            }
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
    inputs: TVec<DeviceTensor>,
    /// Allocated by `launches`, which free them and allocate them again at the same address: to be
    /// dropped before the graph that owns their memory.
    outputs: TVec<DeviceTensor>,
    launches: CudaGraph,
}

impl LaunchTape {
    /// Runs `inputs`, in a state of its own: the memory a state keeps from one run to the next
    /// would go with it.
    fn record(
        stream: &TractCudaStream,
        plan: &Arc<TypedSimplePlan>,
        inputs: &[TValue],
    ) -> TractResult<(TVec<TValue>, LaunchTape)> {
        let own: TVec<DeviceTensor> = inputs
            .iter()
            .map(|input| {
                let own = DeviceTensor::uninitialized_dt(input.datum_type(), input.shape())?;
                fill(stream, &own, input)?;
                Ok(own)
            })
            .collect::<TractResult<_>>()?;
        let values = own.iter().map(|t| t.clone().into_tensor().into()).collect();
        let (outputs, launches) = stream.capture(|| {
            let outputs = Runnable::run(plan, values)?;
            outputs
                .iter()
                .map(|output| on_device(output).cloned().context("An output is on the host"))
                .collect::<TractResult<_>>()
        })?;
        let tape = LaunchTape { inputs: own, outputs, launches };
        Ok((tape.copy_outputs(stream)?, tape))
    }

    fn replay(&self, stream: &TractCudaStream, inputs: &[TValue]) -> TractResult<TVec<TValue>> {
        for (own, input) in self.inputs.iter().zip(inputs) {
            fill(stream, own, input)?;
        }
        self.launches.launch()?;
        self.copy_outputs(stream)
    }

    /// The outputs as an ordinary run returns them, read back when first accessed.
    fn copy_outputs(&self, stream: &TractCudaStream) -> TractResult<TVec<TValue>> {
        self.outputs
            .iter()
            .map(|output| {
                let copy = DeviceTensor::uninitialized_dt(output.datum_type(), output.shape())?;
                copy_tensor(stream, output, &copy)?;
                Ok(LazyHostStorage::new(copy)?.into_tensor().into_tvalue())
            })
            .collect()
    }
}

fn on_device(value: &TValue) -> Option<&DeviceTensor> {
    value
        .as_device_tensor()
        .or_else(|| value.storage_as::<LazyHostStorage>().and_then(|lazy| lazy.device()))
}

fn fill(stream: &TractCudaStream, own: &DeviceTensor, input: &TValue) -> TractResult<()> {
    match on_device(input) {
        Some(device) if device.shape() == own.shape() => copy_tensor(stream, device, own),
        Some(device) => copy_tensor(stream, &device.reshaped(own.shape().into())?, own),
        None => {
            let input = input.try_as_plain_ram()?;
            Ok(stream.memcpy_htod(input.as_bytes(), &mut get_cuda_view_mut(own))?)
        }
    }
}

fn copy_tensor(
    stream: &TractCudaStream,
    source: &DeviceTensor,
    dest: &DeviceTensor,
) -> TractResult<()> {
    if source.strides() == dest.strides() {
        return Ok(stream.memcpy_dtod(&get_cuda_view(source), &mut get_cuda_view_mut(dest))?);
    }
    cuda_copy_nd_dispatch(source, 0, source.strides(), dest, 0, dest.shape(), dest.strides())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc::channel;
    use tract_core::knobs::KnobScope;
    use tract_core::ops::cast::cast;
    use tract_core::ops::einsum::EinSum;
    use tract_core::ops::math::add;
    use tract_core::ops::math::exp;
    use tract_core::ops::math::mul;
    use tract_core::ops::nn::Softmax;
    use tract_core::ops::nn::SoftmaxKind;
    use tract_core::runtime::runtime_for_name;
    use tract_gpu::device::get_context;
    use tract_gpu::tensor::IntoDevice;

    /// A product and a softmax over rows of `ids` and `x`, returned with the sum of the two.
    fn model(rows: impl Fn(&TypedModel) -> TDim) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let rows = rows(&model);
        let ids = model.add_source("ids", i64::fact(dims![rows, 8]))?;
        let x = model.add_source("x", f32::fact(dims![rows, 8]))?;
        let ids = model.wire_node("ids.f32", cast(f32::datum_type()), &[ids])?[0];
        let sum = model.wire_node("sum", add(), &[x, ids])?[0];
        let weights: Vec<f32> = (0..64).map(|i| (i * 37 % 64) as f32 / 64.0 - 0.5).collect();
        let weights = model.add_const("weights", Tensor::from_shape(&[8, 8], &weights)?)?;
        let product = EinSum::new("mk,kn->mn".parse()?, f32::datum_type());
        let product = model.wire_node("product", product, &[sum, weights])?;
        let softmax = Softmax::new(tvec!(1), None, SoftmaxKind::Softmax);
        let softmax = model.wire_node("softmax", softmax, &product)?[0];
        model.select_output_outlets(&[softmax, sum])?;
        Ok(model)
    }

    fn symbolic_model() -> TractResult<TypedModel> {
        model(|model| model.symbols.sym("S").to_dim())
    }

    fn inputs(rows: usize, seed: usize) -> TractResult<TVec<TValue>> {
        let ids: Vec<i64> = (0..rows * 8).map(|i| ((i * 13 + seed) % 7) as i64).collect();
        let x: Vec<f32> = (0..rows * 8).map(|i| ((i * 29 + seed) % 11) as f32 / 11.0).collect();
        Ok(tvec!(
            Tensor::from_shape(&[rows, 8], &ids)?.into_tvalue(),
            Tensor::from_shape(&[rows, 8], &x)?.into_tvalue()
        ))
    }

    fn prepare(model: TypedModel, taped: bool) -> TractResult<Box<dyn Runnable>> {
        let runtime = runtime_for_name("cuda")?.context("No CUDA runtime")?;
        KnobScope::for_tests([("TRACT_CUDA_LAUNCH_TAPE", if taped { "true" } else { "false" })])?
            .enter(|| runtime.prepare(model))
    }

    fn tapes_held() -> TractResult<usize> {
        with_cuda_stream(|stream| Ok(stream.tapes_held()))
    }

    fn check_same(found: &[TValue], expected: &[TValue]) -> TractResult<()> {
        ensure!(found.len() == expected.len());
        found
            .iter()
            .zip(expected)
            .try_for_each(|(found, expected)| found.close_enough(expected, Approximation::Exact))
    }

    /// Runs `model` on every number of rows in turn, on host and device inputs, and checks the
    /// outputs once they have all been computed.
    fn taped_runs_match(model: TypedModel, rows: &[usize]) -> TractResult<()> {
        let (ordinary, taped) = (prepare(model.clone(), false)?, prepare(model, true)?);
        ensure!(taped.is::<TapedRunnable>() && !ordinary.is::<TapedRunnable>());
        let mut state = taped.spawn()?;
        let mut kept = vec![];
        for (seed, &rows) in rows.iter().enumerate() {
            let mut own = inputs(rows, seed)?;
            if seed % 2 == 1 {
                own[1] = own[1].clone().into_tensor().into_device()?.into_tensor().into_tvalue();
            }
            let outputs = if seed % 3 == 0 { taped.run(own)? } else { state.run(own)? };
            kept.push((inputs(rows, seed)?, outputs));
        }
        for (inputs, outputs) in kept {
            check_same(&outputs, &ordinary.run(inputs)?)?;
        }
        Ok(())
    }

    #[test]
    fn replays_a_model_planned_in_an_arena() -> TractResult<()> {
        taped_runs_match(model(|_| 5.to_dim())?, &[5; 8])
    }

    #[test]
    fn follows_the_shape_of_the_inputs() -> TractResult<()> {
        taped_runs_match(symbolic_model()?, &[3, 3, 3, 9, 3, 9, 9, 9, 9, 4, 4, 4])
    }

    #[test]
    fn captures_the_second_run_and_goes_with_the_runnable() -> TractResult<()> {
        let taped = prepare(symbolic_model()?, true)?;
        let mut held = vec![];
        for seed in 0..3 {
            taped.run(inputs(6, seed)?)?;
            held.push(tapes_held()?);
        }
        drop(taped);
        get_context()?.synchronize()?;
        held.push(tapes_held()?);
        ensure!(held == [0, 1, 1, 0], "tapes held: {held:?}");
        Ok(())
    }

    #[test]
    fn tapes_of_two_models_take_turns() -> TractResult<()> {
        let models = [model(|_| 5.to_dim())?, symbolic_model()?];
        let mut pairs = vec![];
        for model in models {
            pairs.push((prepare(model.clone(), false)?, prepare(model, true)?));
        }
        let mut kept = vec![];
        for seed in 0..6 {
            for (ix, (_, taped)) in pairs.iter().enumerate() {
                kept.push((ix, seed, taped.run(inputs(5, seed)?)?));
            }
        }
        ensure!(tapes_held()? == 2);
        for (ix, seed, outputs) in kept {
            check_same(&outputs, &pairs[ix].0.run(inputs(5, seed)?)?)?;
        }
        Ok(())
    }

    /// Outputs of one run are the inputs of the next, still on the device.
    #[test]
    fn carries_an_explicit_state_and_a_scalar() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([256]))?;
        let state = model.add_source("state", f32::fact([256]))?;
        let next = model.wire_node("next", add(), &[x, state])?[0];
        let y = model.wire_node("y", mul(), &[next, x])?[0];
        let scale = model.add_source("scale", f32::scalar_fact())?;
        let scale = model.wire_node("scale.exp", exp(), &[scale])?[0];
        model.select_output_outlets(&[y, next, scale])?;
        let (ordinary, taped) = (prepare(model.clone(), false)?, prepare(model, true)?);
        let zero = Tensor::zero::<f32>(&[256])?.into_tvalue();
        let (mut found, mut expected) = (zero.clone(), zero);
        for seed in 1..6 {
            let x: Vec<f32> = (0..256).map(|i| ((i * seed) % 17) as f32 / 8.0).collect();
            let x = tensor1(&x).into_tvalue();
            let scale = tensor0(seed as f32).into_tvalue();
            let got = taped.run(tvec!(x.clone(), found, scale.clone()))?;
            let want = ordinary.run(tvec!(x, expected, scale))?;
            check_same(&got, &want)?;
            (found, expected) = (got[1].clone(), want[1].clone());
        }
        ensure!(tapes_held()? > 0, "the model was not taped");
        Ok(())
    }

    /// Threads capture and replay while others end and free the outputs that came to them.
    #[test]
    fn threads_do_not_break_the_captures_of_others() -> TractResult<()> {
        let (ordinary, taped) =
            (prepare(symbolic_model()?, false)?, prepare(symbolic_model()?, true)?);
        let expected: Vec<TVec<TValue>> = (0..4)
            .map(|rows| {
                let outputs = ordinary.run(inputs(rows + 2, rows)?)?;
                Ok(outputs.into_iter().map(|it| it.into_tensor().into_tvalue()).collect())
            })
            .collect::<TractResult<_>>()?;
        let (send, receive) = channel::<TVec<Tensor>>();
        std::thread::scope(|scope| {
            let freeing = scope.spawn(move || receive.into_iter().for_each(drop));
            let running: Vec<_> = (0..4)
                .map(|thread| {
                    let (taped, expected, send) = (&taped, &expected, send.clone());
                    scope.spawn(move || -> TractResult<()> {
                        for round in 0..8 {
                            std::thread::scope(|scope| {
                                let short_lived = scope.spawn(|| with_cuda_stream(|_| Ok(())));
                                for run in 0..12 {
                                    let rows = (thread + round + run / 3) % 4;
                                    let outputs = taped.run(inputs(rows + 2, rows)?)?;
                                    check_same(&outputs, &expected[rows])?;
                                    let _ = send.send(
                                        outputs.into_iter().map(|it| it.into_tensor()).collect(),
                                    );
                                }
                                short_lived.join().unwrap()
                            })?;
                        }
                        Ok(())
                    })
                })
                .collect();
            drop(send);
            running.into_iter().try_for_each(|thread| thread.join().unwrap())?;
            freeing.join().unwrap();
            Ok(())
        })
    }

    #[test]
    fn leaves_alone_a_model_that_computes_on_the_host() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8]))?;
        let y = model.wire_node("y", cast(String::datum_type()), &[x])?;
        model.select_output_outlets(&y)?;
        ensure!(!prepare(model, true)?.is::<TapedRunnable>());
        Ok(())
    }

    #[test]
    fn a_stream_still_runs_after_a_capture_failed() -> TractResult<()> {
        let taped = prepare(symbolic_model()?, true)?;
        with_cuda_stream(|stream| {
            let device = tensor1(&[1f32; 64]).into_device()?;
            let copy = || {
                let copy = DeviceTensor::uninitialized_dt(device.datum_type(), device.shape())?;
                copy_tensor(stream, &device, &copy)?;
                TractResult::Ok(copy)
            };
            for _ in 0..3 {
                let upload = stream.capture(|| Ok((copy()?, tensor1(&[1f32; 64]).into_device()?)));
                ensure!(upload.is_err());
                let waited = stream.capture(|| Ok(stream.synchronize()?));
                ensure!(waited.is_err());
                let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    stream.capture(|| -> TractResult<()> {
                        let _copy = copy()?;
                        panic!("in a capture")
                    })
                }));
                ensure!(panicked.is_err());
                ensure!(!stream.is_capturing());
                copy()?.to_host()?.close_enough(&tensor1(&[1f32; 64]), Approximation::Exact)?;
            }
            Ok(())
        })?;
        for seed in 0..3 {
            taped.run(inputs(7, seed)?)?;
        }
        Ok(())
    }
}
