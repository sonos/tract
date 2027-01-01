#[cfg(all(target_vendor = "apple", feature = "unstable-metal"))]
pub mod metal;

#[cfg(all(feature = "unstable-wgpu-async", not(target_arch = "wasm32")))]
mod wgpu_native;

#[cfg(all(
    not(target_arch = "wasm32"),
    any(feature = "unstable-wgpu-async", all(target_vendor = "apple", feature = "unstable-metal"))
))]
mod gpu_profile;

#[cfg(all(feature = "wgpu", target_arch = "wasm32"))]
mod wgpu_web;
#[cfg(all(feature = "wgpu", target_arch = "wasm32"))]
pub use wgpu_web::{WgpuMask, on_wgpu_device_lost, wgpu_device};

#[cfg(all(target_vendor = "apple", feature = "metal"))]
extern crate tract_metal;

#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "cuda"))]
extern crate tract_cuda;
#[cfg(feature = "transformers")]
extern crate tract_transformers;
#[cfg(feature = "wgpu")]
extern crate tract_wgpu;

#[cfg(feature = "onnx")]
use std::borrow::Cow;
#[cfg(feature = "onnx")]
use std::collections::BTreeMap;
use std::fmt::{Debug, Display};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use tract_core::knobs::KnobScope;
#[cfg(feature = "onnx")]
use tract_core::ops::konst::Const;
use tract_core::tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_extra::WithTractExtra;
#[cfg(feature = "profile")]
use tract_libcli::annotations::Annotations;
#[cfg(feature = "profile")]
use tract_libcli::profile::BenchLimits;
#[cfg(feature = "profile")]
use tract_libcli::tensor::RunTensors;
use tract_nnef::internal::Runtime as _;
use tract_nnef::prelude::{
    Framework, IntoArcTensor, IntoTValue, SymbolValues, TDim, TValue, TVec,
    Tensor as InternalTensor, TypedFact, TypedModel,
};
#[cfg(feature = "profile")]
use tract_nnef::prelude::{TractResult, TypedSimplePlan};
#[cfg(feature = "onnx")]
use tract_onnx::prelude::InferenceModelExt;
use tract_onnx_opl::WithOnnx;
#[cfg(feature = "pulse")]
use tract_pulse::WithPulse;
#[cfg(not(feature = "pulse"))]
use tract_pulse_opl::WithPulse;
#[cfg(feature = "transformers")]
use tract_transformers::WithTractTransformers;

use tract_api::*;

mod ndarray_interop;
pub use ndarray_interop::__ndarray_interop;

pub mod prelude {
    // Concrete types
    pub use crate::{
        Dim, Fact, Model, Nnef, Runnable, Runtime, State, Tensor, nnef, runtime_for_name,
    };
    #[cfg(feature = "onnx")]
    pub use crate::{InferenceFact, InferenceModel, Onnx, onnx};

    // User-facing API types
    pub use tract_api::{
        ConstantInput, Datum, DatumType, FloatPrecision, OnnxOptions, OnnxOptionsSpec, Pulse,
        RunOptions, RunOptionsSpec, SetSymbols, TransformSpec, tensor,
    };

    // Traits needed for method resolution — hidden from namespace
    pub use tract_api::{
        DimInterface as _, FactInterface as _, ModelInterface as _, NnefInterface as _,
        RunnableInterface as _, RuntimeInterface as _, StateInterface as _, TensorInterface as _,
    };
    #[cfg(feature = "onnx")]
    pub use tract_api::{
        InferenceFactInterface as _, InferenceModelInterface as _, OnnxInterface as _,
    };
}

/// Creates an instance of an NNEF framework and parser that can be used to load and dump NNEF models.
pub fn nnef() -> Result<Nnef> {
    Ok(Nnef(tract_nnef::nnef()))
}

#[cfg(feature = "onnx")]
pub fn onnx() -> Result<Onnx> {
    Ok(Onnx(tract_onnx::onnx()))
}

pub fn runtime_for_name(name: &str) -> Result<Runtime> {
    if let Some(rt) = tract_core::runtime::runtime_for_name(name)? {
        Ok(Runtime(rt))
    } else {
        anyhow::bail!("Unknown runtime {name} (not compiled in tract?)")
    }
}

/// Set knob `name` to `value` for the whole process. The environment variable
/// of the same name and a deployment config (`TRACT_CONFIG`) still win over
/// it, so a deployer can retune what the application chose. Set it before
/// preparing any model: some
/// knobs are read once. A name no knob carries, a value that does not parse as
/// the knob's type, or a second value for a knob already set is an error. For a
/// knob that tunes one model, prefer [`RunOptions::knob`]. Knob names are not
/// part of the stable API.
pub fn set_global_knob(name: &str, value: &str) -> Result<()> {
    tract_core::knobs::set_app_global(name, value)
}

/// tract version tag
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub struct Nnef(tract_nnef::internal::Nnef);

impl Debug for Nnef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Nnef")
    }
}

#[cfg(feature = "unstable-load-read")]
impl Nnef {
    /// Load a NNEF model from a stream into a tract-core model.
    ///
    /// `reader` yields the content of a NNEF model, as a `tar` file or a `tar.gz` file. It is
    /// read once, front to back, entry by entry, without buffering the archive: it need not be a
    /// file or seekable, so it can be a browser's storage or several sources chained together.
    pub fn load_read(&self, mut reader: impl std::io::Read) -> Result<Model> {
        Ok(Model(self.0.model_for_read(&mut reader)?.into_decluttered()?))
    }
}

impl NnefInterface for Nnef {
    type Model = Model;
    fn load(&self, path: impl AsRef<Path>) -> Result<Model> {
        let m = self.0.model_for_path(path)?.into_decluttered()?;
        Ok(Model(m))
    }

    fn load_buffer(&self, data: &[u8]) -> Result<Self::Model> {
        let m = self.0.model_for_read(&mut Cursor::new(data))?.into_decluttered()?;
        Ok(Model(m))
    }

    fn disable_tract_core(&mut self) -> Result<()> {
        self.0.disable_tract_core();
        Ok(())
    }

    fn enable_tract_extra(&mut self) -> Result<()> {
        self.0.enable_tract_extra();
        Ok(())
    }

    fn enable_tract_transformers(&mut self) -> Result<()> {
        #[cfg(not(feature = "transformers"))]
        anyhow::bail!("Cannot enable tract-transformers without the transformers feature enabled.");
        #[cfg(feature = "transformers")]
        {
            self.0.enable_tract_transformers();
            Ok(())
        }
    }

    fn enable_onnx(&mut self) -> Result<()> {
        self.0.enable_onnx();
        Ok(())
    }

    fn enable_pulse(&mut self) -> Result<()> {
        self.0.enable_pulse();
        Ok(())
    }

    fn enable_extended_identifier_syntax(&mut self) -> Result<()> {
        self.0.allow_extended_identifier_syntax(true);
        Ok(())
    }

    fn write_model_to_dir(&self, path: impl AsRef<Path>, model: &Model) -> Result<()> {
        self.0.write_to_dir(&model.0, path)
    }

    fn write_model_to_tar(&self, path: impl AsRef<Path>, model: &Model) -> Result<()> {
        let file = std::fs::File::create(path)?;
        self.0.write_to_tar(&model.0, file)?;
        Ok(())
    }

    fn write_model_to_tar_gz(&self, path: impl AsRef<Path>, model: &Model) -> Result<()> {
        #[cfg(not(feature = "flate2"))]
        {
            let _ = (path, model);
            anyhow::bail!("Cannot write gzip file without the flate2 feature enabled.")
        }
        #[cfg(feature = "flate2")]
        {
            let file = std::fs::File::create(path)?;
            let gz = flate2::write::GzEncoder::new(file, flate2::Compression::default());
            self.0.write_to_tar(&model.0, gz)?;
            Ok(())
        }
    }
}

#[cfg(feature = "onnx")]
pub struct Onnx(tract_onnx::Onnx);

#[cfg(feature = "onnx")]
impl Debug for Onnx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Onnx")
    }
}

/// Apply `assertions` to a freshly parsed model.
///
/// They are applied after the parse on purpose: an assertion only has to hold
/// before shapes are unified, which happens later, so nothing needs threading a
/// SymbolScope into the ONNX parser.
#[cfg(feature = "onnx")]
fn apply_assertions(
    model: &tract_onnx::prelude::InferenceModel,
    assertions: &[String],
) -> Result<()> {
    for assertion in assertions {
        model
            .symbols
            .add_assertion(assertion)
            .with_context(|| format!("Adding assertion {assertion:?}"))?;
    }
    Ok(())
}

/// Replace each input named in `constant_inputs` by a `Const` holding its value.
#[cfg(feature = "onnx")]
fn apply_constant_inputs(
    model: &mut tract_onnx::prelude::InferenceModel,
    constant_inputs: &BTreeMap<String, ConstantInput>,
) -> Result<()> {
    for (name, input) in constant_inputs {
        let node = model.node_id_by_name(name)?;
        let ix = model
            .inputs
            .iter()
            .position(|outlet| outlet.node == node)
            .with_context(|| format!("{name:?} is not a model input"))?;
        let value = InternalTensor::from_shape(&input.shape, &input.values)
            .with_context(|| format!("Building the value of constant input {name:?}"))?
            .cast_to_dt(to_internal_dt(input.datum_type))?
            .into_owned();
        model.inputs.remove(ix);
        model.nodes[node].op = Box::new(Const::new(value.into_arc_tensor())?);
        model.nodes[node].outputs[0].fact = Default::default();
    }
    Ok(())
}

#[cfg(feature = "onnx")]
impl Onnx {
    /// The loader to parse with.
    ///
    /// Borrows unless an option actually changes something. `Onnx` owns an
    /// `OnnxOpRegister`, a `HashMap<String, OpBuilder>` with 182 entries, and
    /// `with_ignore_value_info` takes `self` by value, so the obvious spelling
    /// copies that map on every load whether or not any option is set. Measured
    /// at 5.6 us per clone against a 19 ms load, so this is tidiness rather than
    /// a fix: a caller that asks for nothing should get exactly what it got
    /// before.
    fn loader(&self, options: &OnnxOptions) -> Cow<'_, tract_onnx::Onnx> {
        if options.ignore_value_info || options.lazy_external_data {
            let onnx = self.0.clone();
            Cow::Owned(
                onnx.with_ignore_value_info(options.ignore_value_info)
                    .with_lazy_external_data(options.lazy_external_data),
            )
        } else {
            Cow::Borrowed(&self.0)
        }
    }
}

#[cfg(feature = "onnx")]
impl OnnxInterface for Onnx {
    type InferenceModel = InferenceModel;

    fn load_with_options(
        &self,
        path: impl AsRef<Path>,
        options: impl Into<OnnxOptionsSpec>,
    ) -> Result<Self::InferenceModel> {
        let options = options.into().parse()?;
        let mut model = self.loader(&options).model_for_path(path)?;
        apply_assertions(&model, &options.assertions)?;
        apply_constant_inputs(&mut model, &options.constant_inputs)?;
        Ok(InferenceModel(model))
    }

    fn load_buffer_with_options(
        &self,
        data: &[u8],
        options: impl Into<OnnxOptionsSpec>,
    ) -> Result<Self::InferenceModel> {
        let options = options.into().parse()?;
        let mut model = self.loader(&options).model_for_read(&mut Cursor::new(data))?;
        apply_assertions(&model, &options.assertions)?;
        apply_constant_inputs(&mut model, &options.constant_inputs)?;
        Ok(InferenceModel(model))
    }
}

#[cfg(feature = "onnx")]
pub struct InferenceModel(tract_onnx::prelude::InferenceModel);

#[cfg(feature = "onnx")]
impl Debug for InferenceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InferenceModel")
    }
}

#[cfg(feature = "onnx")]
impl InferenceModelInterface for InferenceModel {
    type Model = Model;
    type InferenceFact = InferenceFact;

    fn input_count(&self) -> Result<usize> {
        Ok(self.0.inputs.len())
    }

    fn output_count(&self) -> Result<usize> {
        Ok(self.0.outputs.len())
    }

    fn input_name(&self, id: usize) -> Result<String> {
        let node = self.0.inputs.get(id).with_context(|| format!("No input #{id}"))?.node;
        Ok(self.0.node(node).name.to_string())
    }

    fn output_name(&self, id: usize) -> Result<String> {
        let outlet = *self.0.outputs.get(id).with_context(|| format!("No output #{id}"))?;
        let label = self.0.outlet_label(outlet);
        Ok(label.unwrap_or(&self.0.node(outlet.node).name).to_string())
    }

    fn input_fact(&self, id: usize) -> Result<InferenceFact> {
        Ok(InferenceFact(self.0.input_fact(id)?.clone()))
    }

    fn set_input_fact(
        &mut self,
        id: usize,
        fact: impl AsFact<Self, Self::InferenceFact>,
    ) -> Result<()> {
        let fact = fact.as_fact(self)?.0.clone();
        self.0.set_input_fact(id, fact)
    }

    fn output_fact(&self, id: usize) -> Result<InferenceFact> {
        Ok(InferenceFact(self.0.output_fact(id)?.clone()))
    }

    fn set_output_fact(
        &mut self,
        id: usize,
        fact: impl AsFact<Self, Self::InferenceFact>,
    ) -> Result<()> {
        let fact = fact.as_fact(self)?.0.clone();
        self.0.set_output_fact(id, fact)
    }

    fn analyse(&mut self) -> Result<()> {
        self.0.analyse(false)?;
        Ok(())
    }

    fn into_model(self) -> Result<Self::Model> {
        let typed = self.0.into_typed()?.into_decluttered()?;
        Ok(Model(typed))
    }
}

// MODEL
#[derive(Debug, Clone)]
pub struct Model(TypedModel);

impl ModelInterface for Model {
    type Fact = Fact;
    type Runnable = Runnable;
    type Tensor = Tensor;

    fn input_count(&self) -> Result<usize> {
        Ok(self.0.inputs.len())
    }

    fn output_count(&self) -> Result<usize> {
        Ok(self.0.outputs.len())
    }

    fn input_name(&self, id: usize) -> Result<String> {
        let node = self.0.inputs.get(id).with_context(|| format!("No input #{id}"))?.node;
        Ok(self.0.node(node).name.to_string())
    }

    fn output_name(&self, id: usize) -> Result<String> {
        let outlet = *self.0.outputs.get(id).with_context(|| format!("No output #{id}"))?;
        let label = self.0.outlet_label(outlet);
        Ok(label.unwrap_or(&self.0.node(outlet.node).name).to_string())
    }

    fn input_fact(&self, id: usize) -> Result<Fact> {
        Ok(Fact(self.0.input_fact(id)?.clone()))
    }

    fn output_fact(&self, id: usize) -> Result<Fact> {
        Ok(Fact(self.0.output_fact(id)?.clone()))
    }

    fn into_runnable(self) -> Result<Runnable> {
        let runnable = tract_nnef::internal::DefaultRuntime.prepare(self.0)?;
        Ok(Runnable(runnable.into(), KnobScope::current()))
    }

    fn transform(&mut self, spec: impl Into<TransformSpec>) -> Result<()> {
        let transform = spec.into().to_transform_string();
        let transform_obj = if transform.trim_start().starts_with('{') {
            // JSON input: parse, extract name, deserialize params
            let v: serde_json::Value = serde_json::from_str(&transform)?;
            let obj = v.as_object().context("expected JSON object")?;
            let name = obj
                .get("name")
                .and_then(|v| v.as_str())
                .context("missing 'name' field")?
                .to_string();
            let mut params = v.clone();
            params.as_object_mut().unwrap().remove("name");
            let mut erased = <dyn erased_serde::Deserializer>::erase(params);
            tract_core::transform::get_transform_with_params(&name, &mut erased)?
                .with_context(|| format!("transform `{name}' could not be found"))?
        } else {
            // Plain name (no params)
            tract_core::transform::get_transform(&transform)?
                .with_context(|| format!("transform `{transform}' could not be found"))?
        };
        transform_obj.transform(&mut self.0)?;
        self.0.declutter()
    }

    fn parse_fact(&self, spec: &str) -> Result<Fact> {
        let f = spec.as_fact(self)?;
        Ok(Fact(f.0.clone()))
    }

    fn property_keys(&self) -> Result<Vec<String>> {
        Ok(self.0.properties.keys().cloned().collect())
    }

    fn property(&self, name: impl AsRef<str>) -> Result<Tensor> {
        let name = name.as_ref();
        self.0
            .properties
            .get(name)
            .with_context(|| format!("no property for name {name}"))
            .map(|t| Tensor(t.clone()))
    }
}

// RUNTIME
pub struct Runtime(&'static dyn tract_nnef::internal::Runtime);

impl Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Runtime({:?})", self.0.name())
    }
}

impl RuntimeInterface for Runtime {
    type Runnable = Runnable;

    type Model = Model;

    fn name(&self) -> Result<String> {
        Ok(self.0.name().into_owned())
    }

    fn prepare_with_options(
        &self,
        model: Self::Model,
        options: impl Into<RunOptionsSpec>,
    ) -> Result<Self::Runnable> {
        let options = options.into().parse()?;
        let scope =
            KnobScope::for_prepare(options.knobs.iter().map(|(name, value)| (&**name, &**value)))?;
        let mut hints = SymbolValues::default();
        for (name, &value) in &options.memory_sizing_hints {
            anyhow::ensure!(value >= 0, "Negative memory sizing hint for {name}");
            let symbol =
                model.0.symbols.get(name).with_context(|| format!("Unknown symbol {name}"))?;
            hints.set(&symbol, value);
        }
        let options = tract_core::runtime::RunOptions {
            memory_sizing_hints: (!options.memory_sizing_hints.is_empty()).then_some(hints),
            executor: options.threads.map(executor).transpose()?,
            ..Default::default()
        };
        let prepare = || self.0.prepare_with_options(model.0, &options);
        let (runnable, scope) = scope.enter(|| {
            let runnable = match &options.executor {
                Some(executor) => multithread_tract_scope(executor.clone(), prepare)?,
                None => prepare()?,
            };
            Ok::<_, anyhow::Error>((runnable, KnobScope::current()))
        })?;
        Ok(Runnable(runnable.into(), scope))
    }
}

fn executor(threads: usize) -> Result<Executor> {
    match threads {
        0 => anyhow::bail!("RunOptions::threads must be at least 1"),
        1 => Ok(Executor::SingleThread),
        #[cfg(feature = "multithread")]
        _ => Executor::try_multithread_with_name(threads, "tract-model"),
        #[cfg(not(feature = "multithread"))]
        _ => anyhow::bail!("{threads} threads asked, but tract was built without `multithread`"),
    }
}

// RUNNABLE
/// A prepared model, with the knob scope it was prepared in.
#[derive(Debug, Clone)]
pub struct Runnable(
    Arc<dyn tract_nnef::internal::Runnable>,
    #[cfg_attr(not(feature = "unstable-autobatch"), allow(dead_code))] KnobScope,
);

impl RunnableInterface for Runnable {
    type Tensor = Tensor;
    type State = State;
    type Fact = Fact;

    fn run(&self, inputs: impl IntoInputs<Tensor>) -> Result<Vec<Tensor>> {
        let inputs: TVec<TValue> =
            inputs.into_inputs()?.into_iter().map(|v| v.0.into_tvalue()).collect();
        let outputs = self.0.run(inputs)?;
        Ok(outputs.into_iter().map(|t| Tensor(t.into_arc_tensor())).collect())
    }

    fn spawn_state(&self) -> Result<State> {
        Ok(State(Some(self.0.spawn()?)))
    }

    fn input_count(&self) -> Result<usize> {
        Ok(self.0.input_count())
    }

    fn output_count(&self) -> Result<usize> {
        Ok(self.0.output_count())
    }

    fn input_fact(&self, id: usize) -> Result<Fact> {
        Ok(Fact(self.0.input_fact(id)?.clone()))
    }

    fn output_fact(&self, id: usize) -> Result<Fact> {
        Ok(Fact(self.0.output_fact(id)?.clone()))
    }

    fn property_keys(&self) -> Result<Vec<String>> {
        Ok(self.0.properties().keys().cloned().collect())
    }

    fn property(&self, name: impl AsRef<str>) -> Result<Tensor> {
        let name = name.as_ref();
        self.0
            .properties()
            .get(name)
            .with_context(|| format!("no property for name {name}"))
            .map(|t| Tensor(t.clone()))
    }

    fn cost_json(&self) -> Result<String> {
        let input: Option<Vec<Tensor>> = None;
        self.profile_json(input)
    }

    #[cfg(feature = "profile")]
    fn profile_json<I, IV, IE>(&self, inputs: Option<I>) -> Result<String>
    where
        I: IntoIterator<Item = IV>,
        IV: TryInto<Self::Tensor, Error = IE>,
        IE: Into<anyhow::Error> + Debug,
    {
        let model = self
            .0
            .downcast_ref::<Arc<TypedSimplePlan>>()
            .context("Can only profile TypedModel-based runnables")?
            .model();
        let mut annotations = Annotations::from_model(model)?;
        tract_libcli::profile::extract_costs(&mut annotations, model, &SymbolValues::default())?;
        if let Some(inputs) = inputs {
            let inputs = inputs
                .into_iter()
                .map(|v| Ok(v.try_into().map_err(Into::into)?.0.into_tvalue()))
                .collect::<TractResult<TVec<_>>>()?;

            tract_libcli::profile::profile(
                &self.0,
                &BenchLimits::default(),
                &mut annotations,
                &RunTensors { sources: vec![inputs], streaming_input_len: None },
                None,
                true,
            )?;
        };
        let export = tract_libcli::export::GraphPerfInfo::from(model, &annotations);
        Ok(serde_json::to_string(&export)?)
    }

    #[cfg(not(feature = "profile"))]
    fn profile_json<I, IV, IE>(&self, _inputs: Option<I>) -> Result<String>
    where
        I: IntoIterator<Item = IV>,
        IV: TryInto<Self::Tensor, Error = IE>,
        IE: Into<anyhow::Error> + Debug,
    {
        anyhow::bail!("tract was built without the `profile` feature")
    }
}

/// The error a call fails with when the model is pooled (`TRACT_POOL_WORKERS` in a
/// `deploy` config) and every worker is busy with its queue full: the caller should
/// retry later. Find it with `downcast_ref` on the returned error.
#[cfg(feature = "unstable-autobatch")]
pub use tract_core::pool::Overloaded;

#[cfg(feature = "unstable-autobatch")]
impl Runnable {
    /// Serve up to `max_sessions` concurrent sessions off this one prepared
    /// model, batching the turns which arrive together into one run. Each
    /// `spawn_state` is then one session.
    ///
    /// The model must carry a batch axis: one symbol, on axis 0, on at least
    /// one input and one output. A session feeds one row of it per turn, and how
    /// many rows a run carries is the load's business, not the caller's. A model
    /// which cannot be served that way fails here.
    ///
    /// The knobs the model was prepared with, from [`RunOptions`] or a scope
    /// around preparing it, apply here too (`TRACT_MAX_SEATS`,
    /// `TRACT_TURN_LINGER_US`).
    pub fn autobatch(&self, max_sessions: usize) -> Result<Runnable> {
        let laned = self
            .1
            .enter(|| tract_core::lanes::LanedRunnable::wrap(self.0.clone(), max_sessions))?;
        Ok(Runnable(Arc::new(laned), self.1.clone()))
    }
}

// STATE
pub struct State(Option<Box<dyn tract_nnef::internal::State>>);

impl Debug for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "State")
    }
}

impl Clone for State {
    fn clone(&self) -> Self {
        State(self.0.clone())
    }
}

impl StateInterface for State {
    type Fact = Fact;
    type Tensor = Tensor;

    fn input_count(&self) -> Result<usize> {
        Ok(self.0.as_ref().context("State has been invalidated")?.input_count())
    }

    fn output_count(&self) -> Result<usize> {
        Ok(self.0.as_ref().context("State has been invalidated")?.output_count())
    }

    fn run(&mut self, inputs: impl IntoInputs<Tensor>) -> Result<Vec<Tensor>> {
        let inputs: TVec<TValue> =
            inputs.into_inputs()?.into_iter().map(|v| v.0.into_tvalue()).collect();
        let mut state = self.0.take().context("State has been invalidated")?;
        let outputs = state.run(inputs)?;
        self.0 = Some(state);
        Ok(outputs.into_iter().map(|t| Tensor(t.into_arc_tensor())).collect())
    }
}

// TENSOR
#[derive(Clone, Debug)]
pub struct Tensor(Arc<InternalTensor>);

#[cfg(any(feature = "wgpu", feature = "unstable-metal"))]
impl Tensor {
    /// Whether tensor storage still has a device allocation, without materializing host bytes.
    pub fn is_device_resident(&self) -> bool {
        use tract_gpu::tensor::DeviceTensorExt;
        use tract_gpu::tensor::LazyHostStorage;
        self.0.as_device_tensor().is_some()
            || self.0.storage_as::<LazyHostStorage>().is_some_and(|lazy| lazy.device().is_some())
    }
}

#[cfg(feature = "wgpu")]
impl Tensor {
    #[cfg(target_arch = "wasm32")]
    fn wgpu_storage(&self) -> Result<&tract_gpu::tensor::DeviceTensor> {
        self.0
            .storage_as::<tract_gpu::tensor::DeviceTensor>()
            .or_else(|| {
                self.0
                    .storage_as::<tract_gpu::tensor::LazyHostStorage>()
                    .and_then(|lazy| lazy.device())
            })
            .context("Tensor has no WGPU storage")
    }

    /// Upload tightly packed little-endian RGB565 as GPU RGB NCHW f32 in [0, 1].
    /// Requires positive dimensions and exactly `width * height * 2` bytes.
    /// Pass directly to the WGPU runtime; reading its bytes requires host storage.
    pub fn from_rgb565(width: u32, height: u32, bytes: &[u8]) -> Result<Self> {
        let tensor = tract_wgpu::tensor_from_rgb565(width, height, bytes)?;
        Ok(Self(Arc::new(tensor.into_tensor())))
    }

    /// Upload tightly packed full-range BT.601 NV12 as GPU RGB NCHW f32 in [0, 1].
    /// Requires positive even dimensions, a Y plane then interleaved Cb/Cr,
    /// and exactly `width * height * 3 / 2` bytes. Chroma is replicated per 2x2 block.
    /// Pass directly to the WGPU runtime; reading its bytes requires host storage.
    pub fn from_nv12(width: u32, height: u32, bytes: &[u8]) -> Result<Self> {
        let tensor = tract_wgpu::tensor_from_nv12(width, height, bytes)?;
        Ok(Self(Arc::new(tensor.into_tensor())))
    }
}

impl TensorInterface for Tensor {
    fn datum_type(&self) -> Result<DatumType> {
        from_internal_dt(self.0.datum_type())
    }

    fn from_bytes(dt: DatumType, shape: &[usize], data: &[u8]) -> Result<Self> {
        let dt = to_internal_dt(dt);
        let len = shape
            .iter()
            .try_fold(dt.size_of(), |acc, &d| acc.checked_mul(d))
            .context("Tensor byte size overflows usize")?;
        anyhow::ensure!(len == data.len(), "Expected {len} bytes, got {}", data.len());
        let tensor = if dt.is::<bool>() {
            let bools: Vec<bool> = data.iter().map(|byte| *byte != 0).collect();
            InternalTensor::from_shape(shape, &bools)?
        } else {
            unsafe { InternalTensor::from_raw_dt(dt, shape, data)? }
        };
        Ok(Tensor(tensor.into_arc_tensor()))
    }

    fn as_bytes(&self) -> Result<(DatumType, &[usize], &[u8])> {
        #[cfg(all(target_arch = "wasm32", feature = "wgpu"))]
        {
            use tract_gpu::tensor::DeviceTensorExt;
            anyhow::ensure!(
                self.0.as_device_tensor().is_none(),
                "This tensor lives on the GPU and a browser cannot block to read it back: \
                 download it with `to_host_async().await` (feature `unstable-wgpu-async`)."
            );
        }
        let dt = from_internal_dt(self.0.datum_type())?;
        Ok((dt, self.0.shape(), self.0.try_as_plain_ram()?.as_bytes()))
    }

    /// Metadata only: the default reads it out of `as_bytes`, which brings a
    /// tensor still living on a device all the way back just to be asked its
    /// shape.
    fn shape(&self) -> Result<&[usize]> {
        Ok(self.0.shape())
    }

    fn convert_to(&self, to: DatumType) -> Result<Self> {
        let to = to_internal_dt(to);
        if self.0.datum_type() == to {
            Ok(self.clone())
        } else {
            Ok(Tensor(self.0.cast_to_dt(to)?.into_owned().into_arc_tensor()))
        }
    }
}

impl Tensor {
    /// Slice `[start, end)` along `axis`.
    ///
    /// A device-backed tensor is sliced on the device, without a round-trip
    /// through the host. The result owns its data either way.
    pub fn sliced(&self, axis: usize, start: usize, end: usize) -> Result<Tensor> {
        Ok(Tensor(self.0.slice(axis, start, end)?.into_arc_tensor()))
    }
}

#[cfg(feature = "unstable-wgpu-async")]
impl Tensor {
    /// This tensor with its values in host memory, downloaded if they live on a
    /// device: on wasm32, outputs of the wgpu runtime stay on the GPU, since a
    /// browser cannot block to read them back. Natively, outputs already come
    /// back in host memory, and a device tensor is read back synchronously.
    pub async fn to_host_async(&self) -> Result<Tensor> {
        use tract_gpu::tensor::DeviceTensorExt;
        let Some(device) = self.0.as_device_tensor() else {
            return Ok(self.clone());
        };
        #[cfg(target_arch = "wasm32")]
        let host = tract_wgpu::to_host_async(device).await?.into_arc_tensor();
        #[cfg(not(target_arch = "wasm32"))]
        let host = device.to_host()?;
        Ok(Tensor(host))
    }
}

/// The WebGPU runtime's asynchronous entry points.
///
/// Requires a core WebGPU device. Compatibility mode is unsupported, so a
/// device whose only backend is OpenGL ES 3.1 or Direct3D 11, including an
/// Android phone without a Vulkan 1.1 driver, cannot run it.
#[cfg(feature = "unstable-wgpu-async")]
pub mod wgpu {
    use anyhow::Result;

    #[cfg(not(target_arch = "wasm32"))]
    pub use crate::wgpu_native::{
        AdapterInfo, adapter_info, ensure_coverage, synchronize, upload_tensor,
    };

    /// Brings up the WebGPU device the `wgpu` runtime runs on. In a browser,
    /// where requesting a device is asynchronous, await it once before
    /// preparing a model on that runtime. Natively the device otherwise comes up
    /// on first use, and this only reports early a host with no usable adapter.
    pub async fn init() -> Result<()> {
        tract_wgpu::wgpu_context_async().await?;
        #[cfg(target_arch = "wasm32")]
        crate::wgpu_web::hook_current_device();
        Ok(())
    }

    /// Drop the lost device, request a new one, and reinstall the device-lost hook.
    /// Existing GPU tensors, pipelines and mask textures are invalid;
    /// callers must rebuild runnables and reallocate masks.
    pub async fn rebind() -> Result<()> {
        tract_wgpu::wgpu_context_rebind().await?;
        #[cfg(target_arch = "wasm32")]
        crate::wgpu_web::hook_current_device();
        Ok(())
    }

    /// Compiles the shaders the models run by `run` need, without running them on the GPU, so
    /// that the next run does not wait for them. What `run` computes is left undefined: do not
    /// use its outputs, nor a state it advanced. In a browser the shaders compile concurrently
    /// and the future resolves once they are ready.
    pub async fn compile_pipelines(run: impl FnOnce() -> Result<()>) -> Result<()> {
        tract_wgpu::compile_pipelines(run).await
    }
}

/// Produces the bytes of a weight known by its name, the first time the model needs them.
#[cfg(feature = "unstable-named-weights")]
pub trait WeightSource: Send + Sync + 'static {
    /// The weight of that name, of that datum type and shape.
    fn load(&self, name: &str, datum_type: DatumType, shape: &[usize]) -> Result<Tensor>;

    /// Whether this source has a weight of that name, so that several sources can each take
    /// theirs. All of them, unless told otherwise.
    fn contains(&self, _name: &str) -> bool {
        true
    }
}

/// Reading a safetensors file at an offset, for [`Model::link_safetensors`]: implemented for
/// files, and by whatever else holds the file's bytes, such as a browser's storage.
#[cfg(feature = "unstable-named-weights")]
pub use tract_nnef::safetensors::ReadAt;

#[cfg(feature = "unstable-named-weights")]
struct LinkedSource<S>(S);

#[cfg(feature = "unstable-named-weights")]
impl<S> Debug for LinkedSource<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WeightSource")
    }
}

#[cfg(feature = "unstable-named-weights")]
impl<S: WeightSource> tract_nnef::internal::WeightSource for LinkedSource<S> {
    fn load(
        &self,
        name: &str,
        dt: tract_nnef::prelude::DatumType,
        shape: &[usize],
    ) -> tract_nnef::prelude::TractResult<InternalTensor> {
        Ok((*self.0.load(name, from_internal_dt(dt)?, shape)?.0).clone())
    }

    fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }
}

/// Linking the weights a model knows by their name, as a graph whose bytes live elsewhere loads
/// them: unread until the model needs them, and an error if then nothing provides them.
#[cfg(feature = "unstable-named-weights")]
impl Model {
    /// Reads the weights `source` [contains](WeightSource::contains) from it.
    pub fn link_weights(&mut self, source: impl WeightSource) -> Result<()> {
        self.link(Arc::new(LinkedSource(source)))
    }

    /// Reads the weights of a safetensors file from it, each at its offset when first needed;
    /// only the header is read now.
    pub fn link_safetensors(&mut self, reader: impl ReadAt + 'static) -> Result<()> {
        self.link(Arc::new(tract_nnef::safetensors::SafetensorsSource::new(reader)?))
    }

    /// As [`Model::link_safetensors`], from the file at `path`.
    pub fn link_safetensors_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.link(Arc::new(tract_nnef::safetensors::SafetensorsSource::open(path)?))
    }

    fn link(&mut self, source: Arc<dyn tract_nnef::internal::WeightSource>) -> Result<()> {
        use tract_nnef::tract_core::transform::ModelTransform;
        tract_nnef::tract_core::transform::LinkWeights(source).transform(&mut self.0)
    }
}

#[cfg(feature = "unstable-npyz")]
impl Tensor {
    /// Read a tensor from a numpy `.npy` file.
    ///
    /// Bool, integer and float (f16 to f64) arrays are supported, in either byte or memory
    /// order. The allocation is bounded by the file size, whatever the header claims.
    pub fn load_npy(path: impl AsRef<Path>) -> Result<Tensor> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).with_context(|| format!("Opening {path:?}"))?;
        let len = file.metadata()?.len();
        Ok(Tensor(tract_data::npy::read_npy(file, len)?.into_arc_tensor()))
    }

    /// Read a tensor from the content of a numpy `.npy` file.
    pub fn load_npy_buffer(data: &[u8]) -> Result<Tensor> {
        Ok(Tensor(tract_data::npy::read_npy(data, data.len() as u64)?.into_arc_tensor()))
    }

    /// Write the tensor as a numpy `.npy` file, as `numpy.save` would.
    pub fn save_npy(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = std::fs::File::create(path).with_context(|| format!("Creating {path:?}"))?;
        let mut writer = std::io::BufWriter::new(file);
        tract_data::npy::write_npy(&mut writer, &self.0)?;
        std::io::Write::flush(&mut writer)?;
        Ok(())
    }

    /// Serialize the tensor in numpy `.npy` format.
    pub fn to_npy_buffer(&self) -> Result<Vec<u8>> {
        let mut buffer = vec![];
        tract_data::npy::write_npy(&mut buffer, &self.0)?;
        Ok(buffer)
    }
}

/// Reading and writing numpy `.npz` archives.
///
/// Every function takes the archive as a path or a buffer and reopens it, there is no
/// archive object. Entry names are given without their `.npy` suffix.
#[cfg(feature = "unstable-npyz")]
pub mod npz {
    use super::Tensor;
    use anyhow::{Context, Result};
    use std::io::{Cursor, Read, Seek, Write};
    use std::path::Path;
    use tract_data::npz::{NpzReader, NpzWriter};
    use tract_nnef::prelude::IntoArcTensor;

    fn open(path: &Path) -> Result<NpzReader<std::fs::File>> {
        NpzReader::new(std::fs::File::open(path).with_context(|| format!("Opening {path:?}"))?)
    }

    fn get_from<R: Read + Seek>(mut npz: NpzReader<R>, name: &str) -> Result<Tensor> {
        Ok(Tensor(npz.get(name)?.into_arc_tensor()))
    }

    fn load_from<R: Read + Seek>(mut npz: NpzReader<R>) -> Result<Vec<(String, Tensor)>> {
        npz.names()?
            .into_iter()
            .map(|name| {
                let tensor = Tensor(npz.get(&name)?.into_arc_tensor());
                Ok((name, tensor))
            })
            .collect()
    }

    fn save_to<'a, W: Write + Seek>(
        writer: W,
        tensors: impl IntoIterator<Item = (impl AsRef<str>, &'a Tensor)>,
        compress: bool,
    ) -> Result<W> {
        let mut npz =
            if compress { NpzWriter::new_compressed(writer) } else { NpzWriter::new(writer) };
        for (name, tensor) in tensors {
            npz.add(name.as_ref(), &tensor.0)?;
        }
        npz.finish()
    }

    /// Names of the arrays in a `.npz` file, in archive order.
    pub fn names(path: impl AsRef<Path>) -> Result<Vec<String>> {
        open(path.as_ref())?.names()
    }

    /// Names of the arrays in the content of a `.npz` file, in archive order.
    pub fn names_buffer(data: &[u8]) -> Result<Vec<String>> {
        NpzReader::new(Cursor::new(data))?.names()
    }

    /// Read one array of a `.npz` file. Only this entry is decompressed.
    pub fn get(path: impl AsRef<Path>, name: &str) -> Result<Tensor> {
        get_from(open(path.as_ref())?, name)
    }

    /// Read one array out of the content of a `.npz` file.
    pub fn get_buffer(data: &[u8], name: &str) -> Result<Tensor> {
        get_from(NpzReader::new(Cursor::new(data))?, name)
    }

    /// Read all the arrays of a `.npz` file, in archive order.
    pub fn load(path: impl AsRef<Path>) -> Result<Vec<(String, Tensor)>> {
        load_from(open(path.as_ref())?)
    }

    /// Read all the arrays out of the content of a `.npz` file, in archive order.
    pub fn load_buffer(data: &[u8]) -> Result<Vec<(String, Tensor)>> {
        load_from(NpzReader::new(Cursor::new(data))?)
    }

    /// Write named tensors as a `.npz` file, as `numpy.savez` (or `numpy.savez_compressed`
    /// with `compress`) would.
    pub fn save<'a>(
        path: impl AsRef<Path>,
        tensors: impl IntoIterator<Item = (impl AsRef<str>, &'a Tensor)>,
        compress: bool,
    ) -> Result<()> {
        let path = path.as_ref();
        let file = std::fs::File::create(path).with_context(|| format!("Creating {path:?}"))?;
        save_to(std::io::BufWriter::new(file), tensors, compress)?.flush()?;
        Ok(())
    }

    /// Serialize named tensors in `.npz` format.
    pub fn to_buffer<'a>(
        tensors: impl IntoIterator<Item = (impl AsRef<str>, &'a Tensor)>,
        compress: bool,
    ) -> Result<Vec<u8>> {
        Ok(save_to(Cursor::new(vec![]), tensors, compress)?.into_inner())
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        let Ok((me_dt, me_shape, me_data)) = self.as_bytes() else { return false };
        let Ok((other_dt, other_shape, other_data)) = other.as_bytes() else { return false };
        me_dt == other_dt && me_shape == other_shape && me_data == other_data
    }
}

impl Display for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.dump(false).map_err(|_| std::fmt::Error)?)
    }
}

#[derive(Clone, Debug)]
pub struct Fact(TypedFact);

impl FactInterface for Fact {
    type Dim = Dim;

    fn datum_type(&self) -> Result<DatumType> {
        from_internal_dt(self.0.datum_type)
    }

    fn rank(&self) -> Result<usize> {
        Ok(self.0.rank())
    }

    fn dim(&self, axis: usize) -> Result<Self::Dim> {
        anyhow::ensure!(axis < self.0.rank());
        Ok(Dim(self.0.shape[axis].clone()))
    }
}

impl Fact {
    fn new(model: &Model, spec: impl ToString) -> Result<Fact> {
        Ok(Fact(TypedFact::from_spec(&model.0.symbols, &spec.to_string())?))
    }
}

impl Display for Fact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (i, dim) in self.0.shape.iter().enumerate() {
            if i > 0 {
                write!(f, ",")?;
            }
            write!(f, "{dim}")?;
        }
        let dt = format!("{:?}", self.0.datum_type).to_lowercase();
        if self.0.rank() > 0 {
            write!(f, ",")?;
        }
        write!(f, "{dt}")
    }
}

#[cfg(feature = "onnx")]
#[derive(Default, Clone, Debug)]
pub struct InferenceFact(tract_onnx::prelude::InferenceFact);

#[cfg(feature = "onnx")]
impl InferenceFactInterface for InferenceFact {
    fn empty() -> Result<InferenceFact> {
        Ok(InferenceFact(Default::default()))
    }
}

#[cfg(feature = "onnx")]
impl InferenceFact {
    fn new(model: &InferenceModel, spec: impl ToString) -> Result<InferenceFact> {
        let fact =
            tract_onnx::prelude::InferenceFact::from_spec(&model.0.symbols, &spec.to_string())?;
        Ok(InferenceFact(fact))
    }
}

#[cfg(feature = "onnx")]
impl Display for InferenceFact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = self.0.format_dt_shape();
        // Lowercase the trailing datum type token (e.g. "F32" → "f32")
        // to match the format accepted by the parser.
        if let Some(pos) = s.rfind(',') {
            let (dims, dt) = s.split_at(pos + 1);
            write!(f, "{dims}{}", dt.to_lowercase())
        } else {
            // Scalar or unknown: the entire string is the dtype
            write!(f, "{}", s.to_lowercase())
        }
    }
}

#[cfg(feature = "onnx")]
as_inference_fact_impl!(InferenceModel, InferenceFact);
as_fact_impl!(Model, Fact);

#[derive(Clone, Debug)]
pub struct Dim(TDim);

impl DimInterface for Dim {
    fn eval(&self, values: impl IntoIterator<Item = (impl AsRef<str>, i64)>) -> Result<Dim> {
        if let Some(scope) = self.0.find_scope() {
            let mut table = SymbolValues::default();
            for (k, v) in values {
                table = table.with(&scope.sym(k.as_ref()), v);
            }
            let result = self.0.eval(&table);
            Ok(Dim(result))
        } else {
            Ok(self.clone())
        }
    }

    fn to_int64(&self) -> Result<i64> {
        Ok(self.0.to_i64()?)
    }
}

impl Display for Dim {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/*
#[inline(always)]
fn to_datum_type<T: TractProxyDatumType>() -> Result<tract_nnef::prelude::DatumType> {
macro_rules! dt { ($($t:ty),*) => { $(if TypeId::of::<T>() == TypeId::of::<$t>() { return Ok(<$t>::datum_type()); })* }}
dt!(f32, f16, f64, i64, i32, i16, i8, bool, u64, u32, u16, u8);
anyhow::bail!("Unsupported type {}", std::any::type_name::<T>())
}
*/

fn to_internal_dt(it: DatumType) -> tract_nnef::prelude::DatumType {
    type Api = DatumType;
    type Internal = tract_nnef::prelude::DatumType;
    match it {
        Api::Bool => Internal::Bool,
        Api::U8 => Internal::U8,
        Api::U16 => Internal::U16,
        Api::U32 => Internal::U32,
        Api::U64 => Internal::U64,
        Api::I8 => Internal::I8,
        Api::I16 => Internal::I16,
        Api::I32 => Internal::I32,
        Api::I64 => Internal::I64,
        Api::F16 => Internal::F16,
        Api::F32 => Internal::F32,
        Api::F64 => Internal::F64,
        Api::BF16 => Internal::BF16,
        #[cfg(feature = "complex")]
        Api::ComplexI16 => Internal::ComplexI16,
        #[cfg(feature = "complex")]
        Api::ComplexI32 => Internal::ComplexI32,
        #[cfg(feature = "complex")]
        Api::ComplexI64 => Internal::ComplexI64,
        #[cfg(feature = "complex")]
        Api::ComplexF16 => Internal::ComplexF16,
        #[cfg(feature = "complex")]
        Api::ComplexF32 => Internal::ComplexF32,
        #[cfg(feature = "complex")]
        Api::ComplexF64 => Internal::ComplexF64,
    }
}

fn from_internal_dt(it: tract_nnef::prelude::DatumType) -> Result<DatumType> {
    type Api = DatumType;
    type Internal = tract_nnef::prelude::DatumType;
    Ok(match it {
        Internal::Bool => Api::Bool,
        Internal::U8 => Api::U8,
        Internal::U16 => Api::U16,
        Internal::U32 => Api::U32,
        Internal::U64 => Api::U64,
        Internal::I8 => Api::I8,
        Internal::I16 => Api::I16,
        Internal::I32 => Api::I32,
        Internal::I64 => Api::I64,
        Internal::F16 => Api::F16,
        Internal::F32 => Api::F32,
        Internal::F64 => Api::F64,
        Internal::BF16 => Api::BF16,
        #[cfg(feature = "complex")]
        Internal::ComplexI16 => Api::ComplexI16,
        #[cfg(feature = "complex")]
        Internal::ComplexI32 => Api::ComplexI32,
        #[cfg(feature = "complex")]
        Internal::ComplexI64 => Api::ComplexI64,
        #[cfg(feature = "complex")]
        Internal::ComplexF16 => Api::ComplexF16,
        #[cfg(feature = "complex")]
        Internal::ComplexF32 => Api::ComplexF32,
        #[cfg(feature = "complex")]
        Internal::ComplexF64 => Api::ComplexF64,
        _ => {
            anyhow::bail!("Unsupported DatumType in the public API {:?}", it)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use tract_core::internal::{
        EvalContext, EvalOp, Op, StaticName, TractResult, TypedOp, op_as_typed_op, op_out_of_plan,
        tvec,
    };
    use tract_core::model::SpecialOps;
    use tract_core::ops::math::add;

    /// Panics on a negative input, standing in for a tract bug in an operator.
    #[derive(Debug, Clone, Hash, PartialEq, Eq)]
    struct PanicOnNegative;

    impl Op for PanicOnNegative {
        fn name(&self) -> StaticName {
            "PanicOnNegative".into()
        }

        op_as_typed_op!();
    }

    impl EvalOp for PanicOnNegative {
        op_out_of_plan!();

        fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
            let x = inputs[0].to_plain_array_view::<f32>()?;
            assert!(x.iter().all(|x| *x >= 0.0), "test operator panics on a negative input");
            Ok(inputs)
        }
    }

    impl TypedOp for PanicOnNegative {
        fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
            Ok(tvec!(inputs[0].without_value()))
        }

        tract_core::as_op!();
    }

    fn panicking_model() -> anyhow::Result<Model> {
        let mut model = TypedModel::default();
        let x =
            model.add_source("x", TypedFact::dt_shape(tract_core::prelude::DatumType::F32, [4]))?;
        let checked = model.wire_node("checked", PanicOnNegative, &[x])?;
        let one = model.add_const("one", tract_nnef::prelude::tensor1(&[1f32]))?;
        let y = model.wire_node("y", add(), &[checked[0], one])?;
        model.select_output_outlets(&y)?;
        Ok(Model(model))
    }

    fn input(values: [f32; 4]) -> anyhow::Result<Tensor> {
        Tensor::from_slice(&[4], &values)
    }

    /// The C API catches a panic out of a run and hands the runnable back to the caller: a panic
    /// inside an operator must leave the runnable able to serve the next run.
    #[test]
    fn runnable_serves_after_a_panicking_run() -> anyhow::Result<()> {
        let runnable = panicking_model()?.into_runnable()?;
        for _ in 0..3 {
            let caught =
                catch_unwind(AssertUnwindSafe(|| runnable.run([input([1., -1., 2., 3.])?])));
            assert!(caught.is_err());
            let y = runnable.run([input([1., 2., 3., 4.])?])?;
            assert_eq!(y[0], input([2., 3., 4., 5.])?);
        }
        Ok(())
    }

    /// A state a panicking run was changing is not reusable, and says so with an error.
    #[test]
    fn state_refuses_to_run_after_a_panicking_run() -> anyhow::Result<()> {
        let runnable = panicking_model()?.into_runnable()?;
        let mut state = runnable.spawn_state()?;
        let caught = catch_unwind(AssertUnwindSafe(|| state.run([input([1., -1., 2., 3.])?])));
        assert!(caught.is_err());
        assert!(state.run([input([1., 2., 3., 4.])?]).is_err());
        let y = runnable.spawn_state()?.run([input([1., 2., 3., 4.])?])?;
        assert_eq!(y[0], input([2., 3., 4., 5.])?);
        Ok(())
    }
}
