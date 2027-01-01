use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, RwLock, Weak};
use tract_core::tract_linalg::block_quant::BlockQuantStorage;

#[cfg(not(target_arch = "wasm32"))]
use anyhow::Context;
use anyhow::{anyhow, bail};
use tract_core::internal::*;
use tract_core::tract_linalg::block_quant::BlockQuantFact;
use tract_gpu::device::{DeviceBuffer, DeviceContext};
use tract_gpu::tensor::{DeviceTensor, OwnedDeviceTensor};

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
compile_error!(
    "tract-wgpu cannot be built with wasm atomics. It is mutually exclusive with the \
     wasm-bindgen-rayon tier (+atomics,+bulk-memory,+mutable-globals,+simd128). \
     Build wasm32-unknown-unknown without +atomics; see linalg/MULTITHREAD_BENCHMARKS.md."
);

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, PipelineKey, ShaderDtype,
};
use crate::launch_tape::TapeSlot;
use crate::pipeline::Pipeline;
use crate::tensor::WgpuTensor;

pub const UNIFORM_ALIGN: u64 = 256;
/// Slots in the uniform ring. One dispatch takes one slot, and running out
/// forces a submit-and-wait in the middle of a frame, so the ring holds more
/// than a graph's worth of dispatches.
const UNIFORM_SLOTS: u64 = 256;
const UNIFORM_BYTES: u64 = UNIFORM_ALIGN * UNIFORM_SLOTS;
const WORKGROUP: u32 = 64;

std::thread_local! {
    static DISPATCH_CAPTURE: Cell<bool> = const { Cell::new(false) };
    static DISPATCH_LABELS: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

/// Record kernel labels passed to [`WgpuQueue::dispatch_grid`] on the calling
/// thread. Off by default.
pub fn set_dispatch_capture(on: bool) {
    DISPATCH_CAPTURE.with(|c| c.set(on));
}

/// Labels recorded since the previous take.
pub fn take_dispatch_labels() -> Vec<&'static str> {
    DISPATCH_LABELS.with(|labels| std::mem::take(&mut *labels.borrow_mut()))
}

/// Bind groups kept between frames before the cache is dropped wholesale.
const BIND_GROUP_CACHE_CAP: usize = 8192;

/// Ids of the buffers dropped since the bind-group cache was last trimmed: a
/// cached group keeps every buffer it binds alive, and an id is never reused,
/// so a group naming one of these will not be looked up again.
static RETIRED_BUFFERS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

thread_local! {
    static WGPU_QUEUE: RefCell<Option<WgpuQueue>> = const { RefCell::new(None) };
    static LAST_PIPE_ID: Cell<u32> = const { Cell::new(0) };
    static LAST_BG_ID: Cell<u32> = const { Cell::new(0) };
}

pub(crate) fn last_bind_group_id() -> u32 {
    LAST_BG_ID.with(|cell| cell.get())
}

/// A reused bind group must put its own id back. The packed pass reads whatever
/// id the latest `createBindGroup` stored, and a cache hit creates nothing.
pub(crate) fn remember_bind_group(id: u32) {
    LAST_BG_ID.with(|cell| cell.set(id));
}

pub fn with_wgpu_queue<R>(f: impl FnOnce(&WgpuQueue) -> TractResult<R>) -> TractResult<R> {
    wgpu_context();
    WGPU_QUEUE.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(WgpuQueue::new()?);
        }
        let borrow = cell.borrow();
        f(borrow.as_ref().unwrap())
    })
}

/// Compiles the pipelines `run` dispatches to, without dispatching them, so that a later run
/// does not wait for them. What `run` computes is left undefined: its outputs and any state it
/// advanced are not to be used. In a browser the pipelines compile concurrently and the future
/// resolves once they are ready.
pub async fn compile_pipelines(run: impl FnOnce() -> TractResult<()>) -> TractResult<()> {
    with_wgpu_queue(|q| q.flush())?;
    #[cfg(target_arch = "wasm32")]
    crate::wasm_record::tract_begin_compile();
    with_wgpu_queue(|q| {
        q.compiling.set(true);
        Ok(())
    })?;
    let ran = run();
    let flushed = with_wgpu_queue(|q| {
        let flushed = q.flush();
        q.compiling.set(false);
        flushed
    });
    #[cfg(target_arch = "wasm32")]
    let compiled = wasm_bindgen_futures::JsFuture::from(crate::wasm_record::tract_end_compile())
        .await
        .map_err(|e| anyhow!("Compiling pipelines: {e:?}"));
    ran.and(flushed)?;
    #[cfg(target_arch = "wasm32")]
    compiled?;
    Ok(())
}

/// Cache behaviour, for the ignored probes: bind groups and pooled buffers
/// found versus built.
pub static CACHE_STATS: [std::sync::atomic::AtomicUsize; 5] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

fn bump(i: usize) {
    CACHE_STATS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn context_slot() -> &'static Mutex<Option<WgpuContext>> {
    static INSTANCE: Mutex<Option<WgpuContext>> = Mutex::new(None);
    &INSTANCE
}

/// Whether this process has created its wgpu context (and so holds a live device).
pub fn wgpu_context_created() -> bool {
    context_slot().lock().unwrap().is_some()
}

fn install_context(ctxt: WgpuContext) -> TractResult<WgpuContext> {
    let _ = tract_gpu::device::set_context(Box::new(ctxt.clone()));
    *context_slot().lock().unwrap() = Some(ctxt.clone());
    Ok(ctxt)
}

/// Drop this thread's queue, then the process wgpu context, so
/// [`wgpu_context_async`] can build a new device after a loss. Existing GPU
/// tensors and pipelines are invalid afterward.
pub fn clear_wgpu_context() {
    release_thread_queue();
    *context_slot().lock().unwrap() = None;
    *tract_gpu::device::DEVICE_CONTEXT.lock().unwrap() = None;
}

/// Install a fresh context after [`clear_wgpu_context`], replacing the
/// tract-gpu device slot as well.
pub fn replace_wgpu_context(ctxt: WgpuContext) -> TractResult<WgpuContext> {
    let _ = tract_gpu::device::replace_context(Box::new(ctxt.clone()));
    *context_slot().lock().unwrap() = Some(ctxt.clone());
    Ok(ctxt)
}

/// Drop the queue cached on this thread while the thread is still alive, so
/// its buffers are freed instead of leaked from the TLS destructor.
fn release_thread_queue() {
    WGPU_QUEUE.with(|cell| {
        if let Some(mut queue) = cell.borrow_mut().take() {
            queue.release_gpu_objects();
        }
    });
}

/// Native: creates the adapter synchronously. Wasm: panics unless
/// [`wgpu_context_async`] has already completed — `pollster` cannot block
/// the browser event loop.
pub fn wgpu_context() -> WgpuContext {
    try_wgpu_context().expect("Could not create wgpu context")
}

/// As [`wgpu_context`], reporting a host with no usable adapter instead of
/// panicking, which is what `Runtime::check` needs to answer.
pub fn try_wgpu_context() -> TractResult<WgpuContext> {
    if let Some(ctxt) = context_slot().lock().unwrap().clone() {
        return Ok(ctxt);
    }
    #[cfg(target_arch = "wasm32")]
    bail!(
        "tract-wgpu on wasm32: await wgpu_context_async() once at startup \
         (requestAdapter/requestDevice are async; PollType::Wait is a no-op on web)"
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        // Concurrent first callers would each build a device, and install_context fills
        // the tract-gpu and wgpu slots independently, so they could keep different ones.
        static INIT: Mutex<()> = Mutex::new(());
        let _guard = INIT.lock().unwrap();
        if let Some(ctxt) = context_slot().lock().unwrap().clone() {
            return Ok(ctxt);
        }
        install_context(WgpuContext::new()?)
    }
}

/// One-shot async device init. Safe to call from wasm `wasm_bindgen` async
/// startup; subsequent [`wgpu_context`] calls are free.
pub async fn wgpu_context_async() -> TractResult<WgpuContext> {
    if let Some(ctxt) = context_slot().lock().unwrap().clone() {
        return Ok(ctxt);
    }
    let ctxt = WgpuContext::new_async().await?;
    install_context(ctxt)
}

/// Build a new device and install it after a loss ([`clear_wgpu_context`] first).
/// Tensors, pipelines and the calling thread's queue from the old device are
/// dropped. Other threads still holding a queue must not use it.
pub async fn wgpu_context_rebind() -> TractResult<WgpuContext> {
    clear_wgpu_context();
    let ctxt = WgpuContext::new_async().await?;
    replace_wgpu_context(ctxt)
}

#[derive(Clone)]
pub struct WgpuContext {
    inner: Arc<WgpuContextInner>,
}

struct WgpuContextInner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader_f16: bool,
    subgroup_caps: crate::kernels::subgroup::SubgroupCaps,
    modules: RwLock<HashMap<ModuleKey, wgpu::ShaderModule>>,
    pipelines: RwLock<HashMap<PipelineKey, (Arc<Pipeline>, u32)>>,
    /// Keyed by [`ProgramKey`], the pair of hashes of whatever names a
    /// generated program: a frame looks these up once per dispatch, and
    /// formatting a string for each of them was a measurable share of the
    /// host time under wasm.
    chain_pipelines: RwLock<HashMap<ProgramKey, (Arc<Pipeline>, u32)>>,
    layouts: RwLock<HashMap<LayoutKind, (wgpu::BindGroupLayout, wgpu::PipelineLayout)>>,
    bind_groups: Mutex<HashMap<BindGroupKey, (Arc<wgpu::BindGroup>, u32)>>,
    /// Staging buffers for downloads, each with whether a download still
    /// holds it: a caller that starts the next frame before awaiting the last
    /// frame's map needs a second one.
    staging: Mutex<Vec<(wgpu::Buffer, Arc<std::sync::atomic::AtomicBool>)>>,
    next_gpu_id: std::sync::atomic::AtomicU32,
}

tract_core::declare_knob!(
    prepare TRACT_WGPU_FRAME_BUDGET_MB,
    usize,
    256,
    "Megabytes of buffers a frame may allocate before what it recorded so far is submitted, so \
     later allocations can reuse buffers the frame no longer holds. 0 never submits early. \
     Read when a model is prepared."
);

/// The buffers one pool position has been handed, oldest first.
type Slot = Vec<Arc<WgpuBuffer>>;

/// A buffer for each partition of a planned model's memory.
type PartitionSet = Vec<Arc<Box<dyn OwnedDeviceTensor>>>;

/// The partition sets of one plan, kept until the plan is dropped.
type PlanPartitions = (Weak<u64>, Vec<PartitionSet>);

/// Frees a staging buffer when the download holding it ends, however it ends.
struct QueueSink<'a> {
    queue: &'a wgpu::Queue,
    buffer: &'a wgpu::Buffer,
    piece: Vec<u8>,
    offset: usize,
}

impl WeightSink for QueueSink<'_> {
    fn buffer(&mut self, _remaining: usize) -> TractResult<&mut [u8]> {
        Ok(&mut self.piece)
    }

    fn filled(&mut self, len: usize) -> TractResult<()> {
        ensure!(self.offset.is_multiple_of(4), "Only the last piece of a weight may be unaligned");
        let padded = len.next_multiple_of(4);
        self.piece[len..padded].fill(0);
        self.queue.write_buffer(self.buffer, self.offset as u64, &self.piece[..padded]);
        with_wgpu_queue(|q| q.count_upload(len as u64))?;
        self.offset += len;
        Ok(())
    }
}

struct Release(Arc<std::sync::atomic::AtomicBool>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// What a generated program is keyed on: two independent 64-bit hashes of
/// the values that name it (kernel, dtype, epilogue steps, flags), so the
/// lookup costs a hash rather than a formatted string, and a collision would
/// need both to agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgramKey(u64, u64);

impl ProgramKey {
    pub fn of(key: &impl std::hash::Hash) -> Self {
        use std::hash::Hasher;
        let mut sip = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut sip);
        let mut fnv = Fnv1a(0xcbf2_9ce4_8422_2325);
        key.hash(&mut fnv);
        ProgramKey(sip.finish(), fnv.finish())
    }
}

struct Fnv1a(u64);

impl std::hash::Hasher for Fnv1a {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 ^= *b as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Identity of a bind group. Buffer ids are stable for pooled slots, so a
/// graph that allocates in the same order reuses last frame's groups. The
/// uniform ring is the same buffer for every dispatch on this queue, so it
/// is not part of the key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BindGroupKey {
    layout: LayoutKind,
    n: u8,
    buffers: [u64; 8],
}

impl std::fmt::Debug for WgpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuContext")
            .field("shader_f16", &self.inner.shader_f16)
            .field("subgroups", &self.inner.subgroup_caps)
            .finish()
    }
}

impl WgpuContext {
    async fn request_adapter_device(
        adapter: &wgpu::Adapter,
        limits: wgpu::Limits,
        features: wgpu::Features,
        experimental: wgpu::ExperimentalFeatures,
    ) -> TractResult<(wgpu::Device, wgpu::Queue)> {
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("tract-wgpu"),
                required_features: features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
                experimental_features: experimental,
                default_queue: wgpu::QueueDescriptor { label: None },
            })
            .await
            .map_err(|e| anyhow!("request_device failed: {e}"))
    }

    async fn create_device()
    -> TractResult<(wgpu::Device, wgpu::Queue, bool, crate::kernels::subgroup::SubgroupCaps)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|e| anyhow!("No wgpu adapter: {e}"))?;

        let info = adapter.get_info();
        log::info!(
            "tract-wgpu: adapter {:?} ({:?}) backend={:?}",
            info.name,
            info.device_type,
            info.backend
        );

        let shader_f16 = adapter.features().contains(wgpu::Features::SHADER_F16);
        let mut base = wgpu::Features::empty();
        if shader_f16 {
            base |= wgpu::Features::SHADER_F16;
        }
        if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            base |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let want = !crate::kernels::TRACT_DISABLE_WGPU_SUBGROUPS.get();
        #[cfg(target_arch = "wasm32")]
        crate::kernels::subgroup::prepare_wasm_request(want);

        // The web backend cannot request these bits. Dawn learns them from the
        // JS hook above. Native wgpu can, and the matrix feature is experimental.
        #[cfg(target_arch = "wasm32")]
        let (requested, experimental, with_subgroup, with_matrix) =
            (base, wgpu::ExperimentalFeatures::disabled(), false, false);
        #[cfg(not(target_arch = "wasm32"))]
        let (requested, experimental, with_subgroup, with_matrix) = {
            let mut requested = base;
            let mut experimental = wgpu::ExperimentalFeatures::disabled();
            let mut with_subgroup = false;
            let mut with_matrix = false;
            if want {
                if adapter.features().contains(wgpu::Features::SUBGROUP) {
                    requested |= wgpu::Features::SUBGROUP;
                    with_subgroup = true;
                }
                if adapter.features().contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
                    requested |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
                    // SAFETY: the token only unlocks the cooperative-matrix feature
                    // the adapter already advertised. Kernels use a tile from that
                    // list and fall back when the request itself fails.
                    experimental = unsafe { wgpu::ExperimentalFeatures::enabled() };
                    with_matrix = true;
                }
            }
            (requested, experimental, with_subgroup, with_matrix)
        };

        let limits = adapter.limits();
        let mut attempts = vec![(requested, experimental)];
        if with_matrix {
            let mut slim = requested;
            slim.remove(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
            attempts.push((slim, wgpu::ExperimentalFeatures::disabled()));
        }
        if with_subgroup || with_matrix {
            attempts.push((base, wgpu::ExperimentalFeatures::disabled()));
        }
        let n = attempts.len();
        let mut chosen = None;
        for (i, (features, experimental)) in attempts.into_iter().enumerate() {
            match Self::request_adapter_device(&adapter, limits.clone(), features, experimental)
                .await
            {
                Ok(pair) => {
                    chosen = Some(pair);
                    break;
                }
                Err(e) if i + 1 == n => return Err(e),
                Err(e) => log::warn!(
                    "tract-wgpu: device request with subgroup features failed ({e}); retrying without them"
                ),
            }
        }
        let (device, queue) = chosen.ok_or_else(|| anyhow!("request_device produced no device"))?;
        #[cfg(target_arch = "wasm32")]
        let caps = crate::kernels::subgroup::caps_from_wasm(&device, shader_f16);
        #[cfg(not(target_arch = "wasm32"))]
        let mut caps = crate::kernels::subgroup::caps_from_native(&device, &adapter, shader_f16);
        #[cfg(not(target_arch = "wasm32"))]
        if caps.subgroups
            && caps.fixed_size == 0
            && let Some(size) =
                crate::kernels::subgroup::probe_fixed_size(&device, &queue, caps.max_size).await
            && size >= caps.min_size
            && size <= caps.max_size
        {
            caps.fixed_size = size;
        }
        log::info!("tract-wgpu: subgroup caps {caps:?}");
        Ok((device, queue, shader_f16, caps))
    }

    fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        shader_f16: bool,
        subgroup_caps: crate::kernels::subgroup::SubgroupCaps,
    ) -> TractResult<Self> {
        let ctxt = Self {
            inner: Arc::new(WgpuContextInner {
                device,
                queue,
                shader_f16,
                subgroup_caps,
                modules: RwLock::new(HashMap::new()),
                pipelines: RwLock::new(HashMap::new()),
                chain_pipelines: RwLock::new(HashMap::new()),
                layouts: RwLock::new(HashMap::new()),
                bind_groups: Mutex::new(HashMap::new()),
                staging: Mutex::new(Vec::new()),
                next_gpu_id: std::sync::atomic::AtomicU32::new(1),
            }),
        };
        #[cfg(target_arch = "wasm32")]
        crate::wasm_record::tract_install_record_hooks();
        Ok(ctxt)
    }

    pub fn new() -> TractResult<Self> {
        #[cfg(target_arch = "wasm32")]
        {
            bail!(
                "WgpuContext::new() cannot block on wasm32. Await WgpuContext::new_async() \
                 (or wgpu_context_async()) once at startup."
            )
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (device, queue, shader_f16, caps) = pollster::block_on(Self::create_device())?;
            Self::from_device(device, queue, shader_f16, caps)
        }
    }

    pub async fn new_async() -> TractResult<Self> {
        let (device, queue, shader_f16, caps) = Self::create_device().await?;
        Self::from_device(device, queue, shader_f16, caps)
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.inner.queue
    }

    pub fn shader_f16(&self) -> bool {
        self.inner.shader_f16
    }

    pub fn subgroup_caps(&self) -> &crate::kernels::subgroup::SubgroupCaps {
        &self.inner.subgroup_caps
    }

    pub fn timestamps(&self) -> bool {
        self.inner.device.features().contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    pub fn layout(
        &self,
        kind: LayoutKind,
    ) -> TractResult<(wgpu::BindGroupLayout, wgpu::PipelineLayout)> {
        {
            let cache = self.inner.layouts.read().map_err(|e| anyhow!("{e}"))?;
            if let Some(v) = cache.get(&kind) {
                return Ok(v.clone());
            }
        }
        let mut cache = self.inner.layouts.write().map_err(|e| anyhow!("{e}"))?;
        if let Some(v) = cache.get(&kind) {
            return Ok(v.clone());
        }
        let entries = kind.bind_group_layout_entries();
        let bgl = self.inner.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(kind.label()),
            entries: &entries,
        });
        let pl = self.inner.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(kind.label()),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        cache.insert(kind, (bgl.clone(), pl.clone()));
        Ok((bgl, pl))
    }

    fn module(&self, key: ModuleKey) -> TractResult<wgpu::ShaderModule> {
        {
            let cache = self.inner.modules.read().map_err(|e| anyhow!("{e}"))?;
            if let Some(m) = cache.get(&key) {
                return Ok(m.clone());
            }
        }
        let mut cache = self.inner.modules.write().map_err(|e| anyhow!("{e}"))?;
        if let Some(m) = cache.get(&key) {
            return Ok(m.clone());
        }
        if key.dtype == ShaderDtype::F16 && !self.shader_f16() {
            bail!("f16 requested but adapter lacks shader-f16");
        }
        let src = key.wgsl();
        let module = self.inner.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&key.label()),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        cache.insert(key, module.clone());
        Ok(module)
    }

    fn next_gpu_id(&self) -> u32 {
        self.inner.next_gpu_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Handles come out of the caches behind an `Arc`: on the web backend a
    /// `wgpu` handle clone is two calls into JavaScript, and a frame clones
    /// each dispatch's pipeline and bind group several times over.
    pub fn pipeline(&self, key: PipelineKey) -> TractResult<Arc<Pipeline>> {
        {
            let cache = self.inner.pipelines.read().map_err(|e| anyhow!("{e}"))?;
            if let Some((p, id)) = cache.get(&key) {
                LAST_PIPE_ID.with(|c| c.set(*id));
                return Ok(p.clone());
            }
        }
        let mut cache = self.inner.pipelines.write().map_err(|e| anyhow!("{e}"))?;
        if let Some((p, id)) = cache.get(&key) {
            LAST_PIPE_ID.with(|c| c.set(*id));
            return Ok(p.clone());
        }
        let module = self.module(key.module)?;
        let (_bgl, pl) = self.layout(key.module.layout())?;
        let entry = key.entry.name();
        let id = self.next_gpu_id();
        let label = format!("tp{id}");
        let device = self.inner.device.clone();
        let pipeline = Pipeline::new(move || {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(&entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        });
        LAST_PIPE_ID.with(|c| c.set(id));
        cache.insert(key, (pipeline.clone(), id));
        Ok(pipeline)
    }

    /// Pipeline for a generated program, keyed by the program's own name;
    /// `source` is only called on a miss.
    pub fn chain_pipeline(
        &self,
        key: impl std::hash::Hash,
        layout: LayoutKind,
        entry: EntryPoint,
        source: impl FnOnce() -> String,
    ) -> TractResult<Arc<Pipeline>> {
        let key = ProgramKey::of(&key);
        {
            let cache = self.inner.chain_pipelines.read().map_err(|e| anyhow!("{e}"))?;
            if let Some((p, id)) = cache.get(&key) {
                LAST_PIPE_ID.with(|c| c.set(*id));
                return Ok(p.clone());
            }
        }
        let mut cache = self.inner.chain_pipelines.write().map_err(|e| anyhow!("{e}"))?;
        if let Some((p, id)) = cache.get(&key) {
            LAST_PIPE_ID.with(|c| c.set(*id));
            return Ok(p.clone());
        }
        let source = source();
        let entry = entry.name();
        let (_bgl, pl) = self.layout(layout)?;
        let id = self.next_gpu_id();
        let label = format!("tp{id}");
        let device = self.inner.device.clone();
        let pipeline = Pipeline::new(move || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(layout.label()),
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&label),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(&entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        });
        LAST_PIPE_ID.with(|c| c.set(id));
        cache.insert(key, (pipeline.clone(), id));
        Ok(pipeline)
    }

    pub fn bind_group(
        &self,
        kind: LayoutKind,
        buffers: &[&WgpuBuffer],
        uniform: &wgpu::Buffer,
    ) -> TractResult<Arc<wgpu::BindGroup>> {
        ensure!(
            kind != LayoutKind::Ingest && kind != LayoutKind::IngestExternal,
            "Ingest layouts bind a texture; use bind_group_ingest or bind_group_ingest_external"
        );
        ensure!(buffers.len() <= 8, "bind group has {} buffers, max 8", buffers.len());
        let mut ids = [0u64; 8];
        for (i, b) in buffers.iter().enumerate() {
            ids[i] = b.id;
        }
        let key = BindGroupKey { layout: kind, n: buffers.len() as u8, buffers: ids };
        {
            let cache = self.inner.bind_groups.lock().map_err(|e| anyhow!("{e}"))?;
            if let Some((bg, id)) = cache.get(&key) {
                bump(0);
                LAST_BG_ID.with(|c| c.set(*id));
                return Ok(bg.clone());
            }
        }
        bump(1);
        let (bgl, _) = self.layout(kind)?;
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::with_capacity(buffers.len() + 1);
        for (i, buf) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buf.inner.as_entire_binding(),
            });
        }
        entries.push(uniform_entry(buffers.len() as u32, uniform));
        let id = self.next_gpu_id();
        let label = format!("tb{id}");
        let bg = self.inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout: &bgl,
            entries: &entries,
        });
        LAST_BG_ID.with(|c| c.set(id));
        let mut cache = self.inner.bind_groups.lock().map_err(|e| anyhow!("{e}"))?;
        let bg = Arc::new(bg);
        cache.insert(key, (bg.clone(), id));
        Ok(bg)
    }

    /// One storage buffer read, one storage texture written.
    pub fn bind_group_export(
        &self,
        input: &wgpu::Buffer,
        view: &wgpu::TextureView,
        uniform: &wgpu::Buffer,
    ) -> TractResult<Arc<wgpu::BindGroup>> {
        let (bgl, _) = self.layout(LayoutKind::Export)?;
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
            uniform_entry(2, uniform),
        ];
        let id = self.next_gpu_id();
        let label = format!("tb{id}");
        LAST_BG_ID.with(|c| c.set(id));
        Ok(Arc::new(self.inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout: &bgl,
            entries: &entries,
        })))
    }

    pub fn bind_group_ingest(
        &self,
        view: &wgpu::TextureView,
        output: &wgpu::Buffer,
        uniform: &wgpu::Buffer,
    ) -> TractResult<Arc<wgpu::BindGroup>> {
        let (bgl, _) = self.layout(LayoutKind::Ingest)?;
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            uniform_entry(2, uniform),
        ];
        let id = self.next_gpu_id();
        let label = format!("tb{id}");
        LAST_BG_ID.with(|c| c.set(id));
        Ok(Arc::new(self.inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout: &bgl,
            entries: &entries,
        })))
    }

    /// Bind an imported external texture for one ingest dispatch. Not cached: every
    /// import is a new texture that expires with its source.
    pub fn bind_group_ingest_external(
        &self,
        texture: &wgpu::ExternalTexture,
        output: &wgpu::Buffer,
        uniform: &wgpu::Buffer,
    ) -> TractResult<Arc<wgpu::BindGroup>> {
        let (bgl, _) = self.layout(LayoutKind::IngestExternal)?;
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::ExternalTexture(texture),
            },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            uniform_entry(2, uniform),
        ];
        let id = self.next_gpu_id();
        let label = format!("tb{id}");
        LAST_BG_ID.with(|c| c.set(id));
        Ok(Arc::new(self.inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout: &bgl,
            entries: &entries,
        })))
    }

    /// Bind a one-shot ingest upload without retaining it in the frame cache.
    pub(crate) fn bind_group_ingest_buffer(
        &self,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        uniform: &wgpu::Buffer,
    ) -> TractResult<Arc<wgpu::BindGroup>> {
        let (bgl, _) = self.layout(LayoutKind::Unary)?;
        let entries = [
            wgpu::BindGroupEntry { binding: 0, resource: input.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output.as_entire_binding() },
            uniform_entry(2, uniform),
        ];
        let id = self.next_gpu_id();
        let label = format!("tb{id}");
        LAST_BG_ID.with(|c| c.set(id));
        Ok(Arc::new(self.inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&label),
            layout: &bgl,
            entries: &entries,
        })))
    }

    /// A storage buffer holding `bytes`, zero-padded to a multiple of four. The bytes go through
    /// the queue rather than a buffer mapped at creation, which in the browser would stage a full
    /// copy of a multi-gigabyte weight in the wasm heap.
    pub fn create_storage_buffer(&self, bytes: &[u8]) -> wgpu::Buffer {
        let buffer = self.new_storage_buffer(bytes.len());
        let whole = bytes.len() & !3;
        if whole > 0 {
            self.inner.queue.write_buffer(&buffer, 0, &bytes[..whole]);
        }
        if whole < bytes.len() {
            let mut tail = [0u8; 4];
            tail[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.inner.queue.write_buffer(&buffer, whole as u64, &tail);
        }
        buffer
    }

    fn new_storage_buffer(&self, len: usize) -> wgpu::Buffer {
        self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-storage"),
            size: len.next_multiple_of(4).max(4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// A storage buffer holding a named weight, written through the queue a piece at a time:
    /// the host holds one piece and what the queue stages before its frame budget submits, and
    /// the weight itself stays unloaded.
    fn upload_named(&self, named: &NamedStorage) -> TractResult<wgpu::Buffer> {
        const PIECE: usize = 64 << 20;
        let len = named.byte_len();
        let buffer = self.new_storage_buffer(len);
        let mut sink = QueueSink {
            queue: &self.inner.queue,
            buffer: &buffer,
            piece: vec![0; len.next_multiple_of(4).clamp(4, PIECE)],
            offset: 0,
        };
        named.stream_bytes(&mut sink)?;
        ensure!(sink.offset == len, "Weight {:?} streamed short", named.name());
        Ok(buffer)
    }

    /// Starts a new allocation sequence. Called when the queue flushes, which
    /// is where a graph's intermediates are released.
    /// Bind groups a frame no longer needs. The cache is only trimmed between
    /// frames: sized to hold a graph's working set several times over, it
    /// bounds a pathological model without ever evicting mid-frame what the
    /// frame in flight is still binding. Groups binding a dropped buffer go
    /// first, so the buffer is freed rather than held until the cache fills.
    pub(crate) fn trim_bind_groups(&self) {
        let retired =
            RETIRED_BUFFERS.lock().map(|mut r| std::mem::take(&mut *r)).unwrap_or_default();
        if let Ok(mut cache) = self.inner.bind_groups.lock() {
            if !retired.is_empty() {
                let retired: HashSet<u64> = retired.into_iter().collect();
                cache.retain(|k, _| !k.buffers[..k.n as usize].iter().any(|b| retired.contains(b)));
            }
            if cache.len() > BIND_GROUP_CACHE_CAP {
                cache.clear();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn binds_buffer(&self, id: u64) -> bool {
        self.inner
            .bind_groups
            .lock()
            .unwrap()
            .keys()
            .any(|k| k.buffers[..k.n as usize].contains(&id))
    }

    fn next_buffer_id(&self) -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    pub fn alloc_storage(&self, size: u64) -> Arc<WgpuBuffer> {
        with_wgpu_queue(|q| Ok(q.alloc_storage(size)))
            .expect("wgpu queue unavailable for allocation")
    }

    pub fn wrap_storage(&self, inner: wgpu::Buffer) -> WgpuBuffer {
        self.wrap(inner, false)
    }

    fn wrap_pooled_storage(&self, inner: wgpu::Buffer) -> WgpuBuffer {
        self.wrap(inner, true)
    }

    fn wrap(&self, inner: wgpu::Buffer, pooled: bool) -> WgpuBuffer {
        let id = self.next_buffer_id();
        WgpuBuffer { inner, id, pooled, _retire: Arc::new(Retire(id)) }
    }

    pub fn create_empty_storage(&self, size: u64) -> wgpu::Buffer {
        let size = size.max(4).next_multiple_of(4);
        self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-storage"),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// A free staging buffer of at least `size` bytes, marked busy until the
    /// download that took it releases it. Buffers too small for a request are
    /// replaced; a request while every buffer is busy gets a new one.
    fn staging_at_least(&self, size: u64) -> (wgpu::Buffer, Arc<std::sync::atomic::AtomicBool>) {
        use std::sync::atomic::Ordering;
        let mut slots = self.inner.staging.lock().unwrap();
        slots.retain(|(b, busy)| busy.load(Ordering::Acquire) || b.size() >= size);
        if let Some((b, busy)) = slots.iter().find(|(_, busy)| !busy.load(Ordering::Acquire)) {
            busy.store(true, Ordering::Release);
            return (b.clone(), busy.clone());
        }
        let buffer = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-staging"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(true));
        slots.push((buffer.clone(), busy.clone()));
        (buffer, busy)
    }

    /// Awaitable GPU→CPU copy. On web this is the single yield at the end of
    /// `run()`; do not call it mid-graph. The copy rides the pending work's
    /// own submission, so a frame costs one submit, not two.
    pub async fn download_async(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        len: u64,
    ) -> TractResult<Vec<u8>> {
        if len == 0 {
            with_wgpu_queue(|q| q.flush())?;
            return Ok(vec![]);
        }
        let copy_len = len.next_multiple_of(4);
        let (staging, busy) = self.staging_at_least(copy_len);
        let release = Release(busy);
        with_wgpu_queue(|q| q.flush_after_copy(buffer, offset, &staging, copy_len))?;

        #[cfg(target_arch = "wasm32")]
        {
            let slice = staging.slice(..copy_len);
            let promise = js_sys::Promise::new(&mut |resolve, reject| {
                slice.map_async(wgpu::MapMode::Read, move |r| match r {
                    Ok(()) => {
                        let _ = resolve.call0(&wasm_bindgen::JsValue::UNDEFINED);
                    }
                    Err(e) => {
                        let _ = reject.call1(
                            &wasm_bindgen::JsValue::UNDEFINED,
                            &wasm_bindgen::JsValue::from_str(&format!("{e}")),
                        );
                    }
                });
            });
            wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .map_err(|e| anyhow!("mapAsync: {e:?}"))?;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let slice = staging.slice(..copy_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.poll_wait()?;
            rx.recv().context("staging map channel")??;
        }
        let data = staging.slice(..copy_len).get_mapped_range()?;
        let out = data[..len as usize].to_vec();
        drop(data);
        staging.unmap();
        drop(release);
        Ok(out)
    }

    fn poll_wait(&self) -> TractResult<()> {
        // PollType::Wait is a no-op on web — the browser pumps GPU work.
        // Never rely on it to complete mapAsync there.
        #[cfg(target_arch = "wasm32")]
        {
            let _ = self.inner.device.poll(wgpu::PollType::Poll);
            Ok(())
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .map(|_| ())
                .map_err(|e| anyhow!("wgpu poll: {e}"))
        }
    }
}

/// The uniform slot every layout ends with: one 256-byte window, addressed by
/// the dynamic offset a dispatch passes.
fn uniform_entry(binding: u32, uniform: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform,
            offset: 0,
            size: Some(NonZeroU64::new(UNIFORM_ALIGN).unwrap()),
        }),
    }
}

impl DeviceContext for WgpuContext {
    fn synchronize(&self) -> TractResult<()> {
        with_wgpu_queue(|q| q.flush())
    }

    fn tensor_to_device(&self, tensor: TValue) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        ensure!(
            DeviceTensor::is_supported_dt(tensor.datum_type()),
            "Tensor of {:?} is not copied. No device buffer can be allocated for it.",
            tensor.datum_type(),
        );
        if let Some(bqs) = tensor
            .storage_as::<BlockQuantStorage>()
            .filter(|bqs| crate::kernels::matmul_bq::bq_format(bqs.format()).is_some())
        {
            let shape = tensor.shape();
            let (packed, group) = crate::kernels::matmul_bq::repack_weight(
                bqs.value().as_bytes(),
                bqs.format(),
                shape,
            )?;
            let fact = crate::kernels::matmul_bq::WgpuBqFact {
                inner: BlockQuantFact::new(
                    tract_core::dyn_clone::clone_box(bqs.format()),
                    shape.into(),
                ),
                group,
            };
            let buffer = Arc::new(self.wrap_storage(self.create_storage_buffer(&packed)));
            with_wgpu_queue(|q| q.count_upload(packed.len() as u64))?;
            return Ok(Box::new(WgpuTensor {
                buffer,
                datum_type: tensor.datum_type(),
                shape: shape.into(),
                strides: tensor.strides().into(),
                exotic_fact: Some(Box::new(fact)),
            }));
        }
        let buffer = if let Some(named) = tensor.storage_as::<NamedStorage>() {
            Arc::new(self.wrap_storage(self.upload_named(named)?))
        } else if let Some(winograd) = tensor.storage_as::<crate::rewrite_rules::WinogradWeights>()
        {
            let u = winograd.compute()?;
            let buffer = Arc::new(self.wrap_storage(self.create_storage_buffer(u.as_bytes())));
            with_wgpu_queue(|q| q.count_upload(u.as_bytes().len() as u64))?;
            buffer
        } else {
            let data_bytes = tensor.as_bytes();
            let buffer = Arc::new(self.wrap_storage(self.create_storage_buffer(data_bytes)));
            with_wgpu_queue(|q| q.count_upload(data_bytes.len() as u64))?;
            buffer
        };
        Ok(Box::new(WgpuTensor {
            buffer,
            datum_type: tensor.datum_type(),
            shape: tensor.shape().into(),
            strides: tensor.strides().into(),
            exotic_fact: None,
        }))
    }

    fn uninitialized_device_tensor(
        &self,
        shape: &[usize],
        dt: DatumType,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        let bytes = shape.iter().product::<usize>() * dt.size_of();
        let buffer = self.alloc_storage(bytes as u64);
        Ok(Box::new(WgpuTensor {
            buffer,
            datum_type: dt,
            shape: shape.into(),
            strides: Tensor::natural_strides(shape),
            exotic_fact: None,
        }))
    }

    fn uninitialized_device_exotic_tensor(
        &self,
        exotic_fact: Box<dyn ExoticFact>,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        if let Some(bqf) = exotic_fact.downcast_ref::<BlockQuantFact>() {
            let blocks = bqf.shape().iter().product::<usize>() / bqf.format.block_len();
            let bytes = blocks * bqf.format.block_bytes();
            let buffer = self.alloc_storage(bytes as u64);
            Ok(Box::new(WgpuTensor {
                buffer,
                datum_type: f32::datum_type(),
                shape: tvec!(),
                strides: tvec!(),
                exotic_fact: Some(exotic_fact),
            }))
        } else {
            bail!("Only BlockQuant tensor allocation supported for now")
        }
    }

    fn copy_nd(
        &self,
        input: &DeviceTensor,
        input_offset: usize,
        input_strides: &[isize],
        output: &DeviceTensor,
        output_offset: usize,
        output_shape: &[usize],
        output_strides: &[isize],
    ) -> TractResult<()> {
        crate::kernels::copy::wgpu_copy_nd_dispatch(
            input,
            input_offset,
            input_strides,
            output,
            output_offset,
            output_shape,
            output_strides,
        )
    }
}

#[derive(Clone)]
struct Dispatch {
    label: &'static str,
    pipeline: Arc<Pipeline>,
    bind_group: Arc<wgpu::BindGroup>,
    #[allow(dead_code)]
    pipe_id: u32,
    #[allow(dead_code)]
    bg_id: u32,
    dynamic_offset: u32,
    groups: [u32; 3],
}

/// The launches of one run, in order, each with its uniform block.
pub(crate) struct TapedLaunches {
    launches: Vec<(Dispatch, Vec<u8>)>,
    /// Held so that the pool gives their buffers to nothing else.
    _tensors: Vec<DeviceTensor>,
    uniform: wgpu::Buffer,
}

impl std::fmt::Debug for TapedLaunches {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TapedLaunches").field("launches", &self.launches.len()).finish()
    }
}

/// A tape being recorded. Bytes crossing between host and device spoil it: a replay launches
/// kernels only.
#[derive(Default)]
struct Recording {
    launches: Vec<(Dispatch, Vec<u8>)>,
    tensors: Vec<DeviceTensor>,
    spoiled: bool,
}

/// GPU time attributed to one kernel family over a run.
#[derive(Debug, Clone, Default)]
pub struct KernelTime {
    pub calls: usize,
    pub nanos: f64,
}

/// Camera upload and the bind group that reads it. WebKit releases a texture's
/// memory only once every bind group that referenced it has been collected, and
/// WebGPU objects sit outside the JS heap, so a frame loop never collects them.
/// One texture and one group per size stays flat; the next frame writes into it.
pub(crate) struct IngestSlot {
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub output_id: u64,
    pub bind_group: Arc<wgpu::BindGroup>,
    pub bg_id: u32,
}

/// Mask export group. Same constraint as [`IngestSlot`]: rebuilding it every
/// frame leaves the previous group, and the texture it wrote, alive.
pub(crate) struct ExportSlot {
    pub buffer_id: u64,
    pub texture: wgpu::Texture,
    pub bind_group: Arc<wgpu::BindGroup>,
    pub bg_id: u32,
}

pub struct WgpuQueue {
    context: WgpuContext,
    /// Set once GPU objects have been released or leaked, so [`Drop`] does not
    /// take the uniform buffer a second time.
    released: Cell<bool>,
    encoder: RefCell<Option<wgpu::CommandEncoder>>,
    pending: RefCell<Vec<Dispatch>>,
    uniform_staging: RefCell<Vec<u8>>,
    /// A graph allocates the same sizes in the same order every frame, so a
    /// buffer is keyed by that position rather than by size alone: the Nth
    /// allocation of a given size always gets the same buffer, and the bind
    /// group built for it last frame still matches. Both maps belong to the
    /// thread that owns the frame: a buffer must not be handed to another
    /// thread while a dispatch this one recorded still reads it.
    /// Every buffer a position has ever been handed, oldest first: with a
    /// frame still in flight the position's last buffer is alive, and the one
    /// before it is what keeps the bind groups keyed on it from being rebuilt.
    buffer_slots: RefCell<HashMap<(u64, u32), Slot>>,
    /// The blocked matmul's weights, transposed once. Keyed by everything the
    /// packing depends on, and only ever by an unpooled buffer, whose id no
    /// later tensor can take.
    repacked: RefCell<HashMap<RepackKey, DeviceTensor>>,
    slot_cursor: RefCell<HashMap<u64, u32>>,
    /// The partition buffers of each planned model run on this thread, by plan, grown to the
    /// largest sizes its symbols resolved to. Like the pool, they belong to the thread: its queue
    /// orders a turn's writes after what the turns before it recorded.
    partition_sets: RefCell<HashMap<u64, PlanPartitions>>,
    /// Bytes of pool buffers handed out since the last submission, and the budget past
    /// which [`WgpuQueue::submit_frame`] runs.
    frame_bytes: Cell<u64>,
    /// Whether an upload was written since the last submission.
    upload_pending: Cell<bool>,
    frame_budget: Cell<Option<u64>>,
    /// The frame budget, in bytes, of the plan running on this thread, captured
    /// when it was prepared. Outside a plan the budget comes from the knob.
    plan_frame_budget: Cell<Option<u64>>,
    frames_submitted: Cell<u64>,
    profile: Cell<bool>,
    /// Set by [`compile_pipelines`]: dispatches are dropped instead of recorded.
    compiling: Cell<bool>,
    profiled: RefCell<Vec<(&'static str, u32)>>,
    queries: RefCell<Option<Queries>>,
    uniform: ManuallyDrop<wgpu::Buffer>,
    uniform_cursor: Cell<u64>,
    retained: RefCell<Vec<DeviceTensor>>,
    retained_textures: RefCell<Vec<wgpu::Texture>>,
    retained_tapes: RefCell<Vec<Arc<TapedLaunches>>>,
    recording: RefCell<Option<Recording>>,
    /// What this thread knows of each taped runnable, by the address of its token, which the
    /// weak reference keeps from being reused.
    tapes: RefCell<HashMap<usize, (Weak<()>, TapeSlot)>>,
    staging: RefCell<Option<wgpu::Buffer>>,
    pub(crate) ingest: RefCell<Option<IngestSlot>>,
    pub(crate) export_group: RefCell<Option<ExportSlot>>,
}

/// One timestamp pair per dispatch, plus the buffers to read them back.
struct Queries {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    capacity: u32,
}

/// Timestamps are written per compute pass, so a profiled run puts every
/// dispatch in a pass of its own: the attribution is real GPU time, but the
/// total is not what an unprofiled run costs.
const MAX_QUERIES: u32 = 4096;

impl WgpuQueue {
    /// GPU time per kernel family over `f`. Returns nothing when the adapter has
    /// no timestamp queries.
    pub fn profile<R>(
        &self,
        f: impl FnOnce() -> TractResult<R>,
    ) -> TractResult<(R, Vec<(&'static str, KernelTime)>)> {
        if !self.context.timestamps() {
            return Ok((f()?, vec![]));
        }
        self.flush()?;
        self.ensure_queries()?;
        self.profiled.borrow_mut().clear();
        self.profile.set(true);
        let out = f();
        let _ = self.flush();
        self.profile.set(false);
        Ok((out?, self.read_profile()?))
    }

    /// Ordered dispatch labels and GPU nanoseconds from a scoped native run.
    /// Requires timestamps and fewer than 2048 dispatches. Each dispatch uses a separate pass;
    /// these timings describe attribution, not uninstrumented latency. Restores profiling on unwind.
    pub fn profile_dispatches<R>(
        &self,
        f: impl FnOnce() -> TractResult<R>,
    ) -> TractResult<(R, Vec<(&'static str, f64)>)> {
        ensure!(self.context.timestamps(), "The adapter has no GPU timestamps");
        ensure!(!self.profile.get(), "WGPU profiling is already active");
        ensure!(!self.compiling.get(), "Cannot profile pipeline compilation");
        self.flush()?;
        self.ensure_queries()?;
        self.profiled.borrow_mut().clear();
        self.profile.set(true);
        struct Reset<'a>(&'a Cell<bool>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let _reset = Reset(&self.profile);
        let result = f();
        let flushed = self.flush();
        let value = result?;
        flushed?;
        ensure!(
            self.profiled.borrow().len() < MAX_QUERIES as usize / 2,
            "WGPU profiling exhausted its timestamp budget"
        );
        Ok((value, self.read_dispatch_profile()?))
    }

    /// Number of already encoded and still pending dispatches within an active profile.
    /// Differences around one node's evaluation identify its range in `profile_dispatches`.
    pub fn profile_dispatch_count(&self) -> TractResult<usize> {
        ensure!(self.profile.get(), "WGPU profiling is not active");
        Ok(self.profiled.borrow().len() + self.pending.borrow().len())
    }

    fn ensure_queries(&self) -> TractResult<()> {
        let mut slot = self.queries.borrow_mut();
        if slot.is_some() {
            return Ok(());
        }
        let device = self.context.device();
        let set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("tract-wgpu-timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: MAX_QUERIES,
        });
        let size = MAX_QUERIES as u64 * 8;
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-timestamps-resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-timestamps-read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *slot = Some(Queries { set, resolve, read, capacity: MAX_QUERIES });
        Ok(())
    }

    fn read_dispatch_profile(&self) -> TractResult<Vec<(&'static str, f64)>> {
        let profiled = std::mem::take(&mut *self.profiled.borrow_mut());
        if profiled.is_empty() {
            return Ok(vec![]);
        }
        let slot = self.queries.borrow();
        let queries = slot.as_ref().unwrap();
        let used = profiled.len() as u32 * 2;
        {
            let mut encoder =
                self.context.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("tract-wgpu-resolve"),
                });
            encoder.resolve_query_set(&queries.set, 0..used, &queries.resolve, 0);
            encoder.copy_buffer_to_buffer(&queries.resolve, 0, &queries.read, 0, used as u64 * 8);
            self.context.queue().submit(Some(encoder.finish()));
        }
        let slice = queries.read.slice(..used as u64 * 8);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.context.poll_wait()?;
        rx.recv().context("timestamp map channel")??;
        let period = self.context.queue().get_timestamp_period() as f64;
        let ticks: Vec<u64> = {
            let data = slice.get_mapped_range()?;
            data.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect()
        };
        queries.read.unmap();

        Ok(profiled
            .into_iter()
            .map(|(label, base)| {
                let (start, end) = (ticks[base as usize], ticks[base as usize + 1]);
                (label, end.saturating_sub(start) as f64 * period)
            })
            .collect())
    }

    fn read_profile(&self) -> TractResult<Vec<(&'static str, KernelTime)>> {
        let mut by_label: HashMap<&'static str, KernelTime> = HashMap::new();
        for (label, nanos) in self.read_dispatch_profile()? {
            let e = by_label.entry(label).or_default();
            e.calls += 1;
            e.nanos += nanos;
        }
        let mut out: Vec<_> = by_label.into_iter().collect();
        out.sort_by(|a, b| b.1.nanos.total_cmp(&a.1.nanos));
        Ok(out)
    }
}

impl WgpuQueue {
    fn new() -> TractResult<Self> {
        let context = wgpu_context();
        let uniform = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("tract-wgpu-uniform"),
            size: UNIFORM_BYTES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Self {
            context,
            released: Cell::new(false),
            encoder: RefCell::new(None),
            pending: RefCell::new(vec![]),
            uniform_staging: RefCell::new(vec![]),
            buffer_slots: RefCell::new(HashMap::new()),
            partition_sets: RefCell::new(HashMap::new()),
            repacked: RefCell::new(HashMap::new()),
            slot_cursor: RefCell::new(HashMap::new()),
            frame_bytes: Cell::new(0),
            upload_pending: Cell::new(false),
            frame_budget: Cell::new(None),
            plan_frame_budget: Cell::new(None),
            frames_submitted: Cell::new(0),
            profile: Cell::new(false),
            compiling: Cell::new(false),
            profiled: RefCell::new(vec![]),
            queries: RefCell::new(None),
            uniform: ManuallyDrop::new(uniform),
            uniform_cursor: Cell::new(0),
            retained: RefCell::new(vec![]),
            retained_textures: RefCell::new(vec![]),
            retained_tapes: RefCell::new(vec![]),
            recording: RefCell::new(None),
            tapes: RefCell::new(HashMap::new()),
            staging: RefCell::new(None),
            ingest: RefCell::new(None),
            export_group: RefCell::new(None),
        })
    }

    pub fn context(&self) -> &WgpuContext {
        &self.context
    }

    pub fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }

    /// wgpu-core buffer drop takes a TLS snatch lock. Doing that from this
    /// thread-local's destructor panics (`cannot access a Thread Local Storage
    /// value during or after destruction`). Leak GPU objects on that path.
    /// [`clear_wgpu_context`] releases them first, while the thread is alive.
    fn leak_gpu_objects(&mut self) {
        if self.released.replace(true) {
            return;
        }
        std::mem::forget(self.encoder.replace(None));
        std::mem::forget(self.staging.replace(None));
        std::mem::forget(self.queries.replace(None));
        std::mem::forget(self.ingest.replace(None));
        std::mem::forget(self.export_group.replace(None));
        std::mem::forget(std::mem::take(&mut *self.retained.borrow_mut()));
        std::mem::forget(std::mem::take(&mut *self.retained_textures.borrow_mut()));
        std::mem::forget(std::mem::take(&mut *self.retained_tapes.borrow_mut()));
        std::mem::forget(self.recording.replace(None));
        std::mem::forget(std::mem::take(&mut *self.tapes.borrow_mut()));
        std::mem::forget(std::mem::take(&mut *self.buffer_slots.borrow_mut()));
        std::mem::forget(std::mem::take(&mut *self.partition_sets.borrow_mut()));
        std::mem::forget(std::mem::take(&mut *self.repacked.borrow_mut()));
        unsafe {
            std::mem::forget(ManuallyDrop::take(&mut self.uniform));
        }
    }

    /// Drop GPU objects while this thread is still running. [`Drop`] only
    /// leaks them, because that path also runs during TLS destruction.
    fn release_gpu_objects(&mut self) {
        if self.released.replace(true) {
            return;
        }
        drop(self.encoder.borrow_mut().take());
        self.pending.borrow_mut().clear();
        drop(self.staging.borrow_mut().take());
        drop(self.queries.borrow_mut().take());
        drop(self.ingest.borrow_mut().take());
        drop(self.export_group.borrow_mut().take());
        self.retained.borrow_mut().clear();
        self.retained_textures.borrow_mut().clear();
        self.retained_tapes.borrow_mut().clear();
        drop(self.recording.borrow_mut().take());
        self.tapes.borrow_mut().clear();
        self.buffer_slots.borrow_mut().clear();
        self.partition_sets.borrow_mut().clear();
        self.repacked.borrow_mut().clear();
        unsafe {
            drop(ManuallyDrop::take(&mut self.uniform));
        }
    }

    /// A storage buffer of `size` bytes for this position in the frame's
    /// allocation sequence. Reuses a buffer that position held before, the
    /// oldest one nothing holds any more; a position whose buffers are all
    /// alive — the previous frame not yet submitted — gets one more, and from
    /// then on alternates between them, so every buffer id the position ever
    /// binds is a stable one.
    pub fn alloc_storage(&self, size: u64) -> Arc<WgpuBuffer> {
        let size = size.max(4).next_multiple_of(4);
        let seq = {
            let mut cursor = self.slot_cursor.borrow_mut();
            let n = cursor.entry(size).or_insert(0);
            let seq = *n;
            *n += 1;
            seq
        };
        self.frame_bytes.set(self.frame_bytes.get() + size);
        let mut slots = self.buffer_slots.borrow_mut();
        let held = slots.entry((size, seq)).or_default();
        if let Some(free) = held.iter().find(|b| Arc::strong_count(b) == 1) {
            bump(2);
            return free.clone();
        }
        let fresh =
            Arc::new(self.context.wrap_pooled_storage(self.context.create_empty_storage(size)));
        bump(3);
        held.push(fresh.clone());
        fresh
    }

    /// Buffers for a turn of the plan `plan` names, one per partition of `sizes`: a set its
    /// earlier turns left that nothing holds any more, or a new one. What the frame retains is let
    /// go first, so a turn that follows one not yet submitted takes its set back.
    pub fn partition_buffers(&self, plan: &Arc<u64>, sizes: &[usize]) -> PartitionSet {
        if let Some(set) = self.free_partition_set(plan, sizes) {
            return set;
        }
        if !self.retained.borrow().is_empty() {
            self.submit_frame();
            if let Some(set) = self.free_partition_set(plan, sizes) {
                return set;
            }
        }
        let set: PartitionSet = sizes.iter().map(|&size| self.partition_buffer(size)).collect();
        let mut sets = self.partition_sets.borrow_mut();
        sets.entry(**plan).or_insert_with(|| (Arc::downgrade(plan), vec![])).1.push(set.clone());
        set
    }

    /// A set of the plan's that no turn holds, its buffers grown to `sizes` where they fall short.
    fn free_partition_set(&self, plan: &Arc<u64>, sizes: &[usize]) -> Option<PartitionSet> {
        let mut sets = self.partition_sets.borrow_mut();
        let (_, sets) = sets.get_mut(&**plan)?;
        let set = sets.iter_mut().find(|set| set.iter().all(|b| Arc::strong_count(b) == 1))?;
        for (buffer, &size) in set.iter_mut().zip(sizes) {
            if buffer.len() < size {
                *buffer = self.partition_buffer(size);
            }
        }
        Some(set.clone())
    }

    fn partition_buffer(&self, size: usize) -> Arc<Box<dyn OwnedDeviceTensor>> {
        let buffer = self.context.create_empty_storage(size as u64);
        let len = buffer.size() as usize;
        let tensor = WgpuTensor {
            buffer: Arc::new(self.context.wrap_pooled_storage(buffer)),
            datum_type: DatumType::U8,
            shape: tvec![len],
            strides: tvec![1],
            exotic_fact: None,
        };
        Arc::new(Box::new(tensor))
    }

    #[cfg(test)]
    pub(crate) fn partition_buffers_held(&self) -> usize {
        self.partition_sets
            .borrow()
            .values()
            .map(|(_, sets)| sets.iter().map(Vec::len).sum::<usize>())
            .sum()
    }

    /// Counts an upload of `bytes` against the frame budget. Past it, the frame is submitted and
    /// waited for: wgpu holds the staging copy an upload goes through until the submission that
    /// carries it completes.
    pub fn count_upload(&self, bytes: u64) -> TractResult<()> {
        self.frame_bytes.set(self.frame_bytes.get() + bytes);
        self.upload_pending.set(true);
        self.spoil_recording();
        if self.submit_past_budget() {
            self.context.poll_wait()?;
        }
        Ok(())
    }

    pub fn repacked(&self, key: &RepackKey) -> Option<DeviceTensor> {
        self.repacked.borrow().get(key).cloned()
    }

    /// Whether [`compile_pipelines`] is running a model on this thread.
    pub(crate) fn compiling(&self) -> bool {
        self.compiling.get()
    }

    pub fn store_repacked(&self, key: RepackKey, packed: DeviceTensor) {
        if self.compiling.get() {
            return;
        }
        self.repacked.borrow_mut().insert(key, packed);
    }

    pub fn retain_tensor(&self, t: &DeviceTensor) {
        if let Some(recording) = self.recording.borrow_mut().as_mut() {
            recording.tensors.push(t.clone());
        }
        self.retained.borrow_mut().push(t.clone());
    }

    pub fn retain_texture(&self, t: wgpu::Texture) {
        self.retained_textures.borrow_mut().push(t);
    }

    fn encoder(&self) -> std::cell::RefMut<'_, wgpu::CommandEncoder> {
        let mut slot = self.encoder.borrow_mut();
        if slot.is_none() {
            *slot = Some(self.context.device().create_command_encoder(
                &wgpu::CommandEncoderDescriptor { label: Some("tract-wgpu") },
            ));
        }
        std::cell::RefMut::map(slot, |o| o.as_mut().unwrap())
    }

    /// Stages one dispatch's uniform block. The ring is uploaded once per
    /// frame: a write per dispatch costs an allocation and a queue call each,
    /// and a graph issues them by the hundred. A full ring submits the frame.
    pub fn alloc_uniform(&self, bytes: &[u8]) -> TractResult<u32> {
        ensure!(
            bytes.len() as u64 <= UNIFORM_ALIGN,
            "uniform payload {} > {UNIFORM_ALIGN}",
            bytes.len()
        );
        let mut cursor = self.uniform_cursor.get();
        if cursor + UNIFORM_ALIGN > UNIFORM_BYTES {
            self.submit_frame();
            cursor = 0;
        }
        let mut staging = self.uniform_staging.borrow_mut();
        let at = cursor as usize;
        if staging.len() < at + UNIFORM_ALIGN as usize {
            staging.resize(at + UNIFORM_ALIGN as usize, 0);
        }
        staging[at..at + bytes.len()].copy_from_slice(bytes);
        staging[at + bytes.len()..at + UNIFORM_ALIGN as usize].fill(0);
        self.uniform_cursor.set(cursor + UNIFORM_ALIGN);
        Ok(cursor as u32)
    }

    /// Uploads the slots staged since the last flush, before anything reads
    /// them.
    fn upload_uniforms(&self) {
        let used = self.uniform_cursor.get();
        if used == 0 {
            return;
        }
        let staging = self.uniform_staging.borrow();
        self.context.queue().write_buffer(&self.uniform, 0, &staging[..used as usize]);
    }

    pub fn dispatch(
        &self,
        label: &'static str,
        pipeline: &Arc<Pipeline>,
        bind_group: &Arc<wgpu::BindGroup>,
        dynamic_offset: u32,
        n_elements: u64,
    ) -> TractResult<()> {
        if n_elements == 0 {
            return Ok(());
        }
        let groups = n_elements.div_ceil(WORKGROUP as u64);
        let x = groups.min(GRID_LIMIT as u64) as u32;
        let y = groups.div_ceil(GRID_LIMIT as u64) as u32;
        self.dispatch_grid(label, pipeline, bind_group, dynamic_offset, [x, y, 1])
    }

    /// A kernel whose workgroups tile a 2-D or 3-D iteration space itself.
    pub fn dispatch_grid(
        &self,
        label: &'static str,
        pipeline: &Arc<Pipeline>,
        bind_group: &Arc<wgpu::BindGroup>,
        dynamic_offset: u32,
        groups: [u32; 3],
    ) -> TractResult<()> {
        if groups.contains(&0) {
            return Ok(());
        }
        let dispatch = Dispatch {
            label,
            pipeline: pipeline.clone(),
            bind_group: bind_group.clone(),
            pipe_id: LAST_PIPE_ID.with(|c| c.get()),
            bg_id: LAST_BG_ID.with(|c| c.get()),
            dynamic_offset,
            groups,
        };
        if let Some(recording) = self.recording.borrow_mut().as_mut() {
            let at = dynamic_offset as usize;
            let params = self.uniform_staging.borrow()[at..at + UNIFORM_ALIGN as usize].to_vec();
            recording.launches.push((dispatch.clone(), params));
        }
        self.queue_dispatch(dispatch);
        self.submit_past_budget();
        Ok(())
    }

    fn queue_dispatch(&self, dispatch: Dispatch) {
        if DISPATCH_CAPTURE.with(Cell::get) {
            DISPATCH_LABELS.with(|labels| labels.borrow_mut().push(dispatch.label));
        }
        self.pending.borrow_mut().push(dispatch);
    }

    /// Runs `f` and tapes the launches it queues on this thread, whether or not it submits them.
    /// There is no tape when `f` launches nothing or moves bytes between host and device.
    pub(crate) fn tape_launches<R>(
        &self,
        f: impl FnOnce() -> TractResult<R>,
    ) -> TractResult<(R, Option<TapedLaunches>)> {
        ensure!(self.recording.borrow().is_none(), "A launch tape is already being recorded");
        *self.recording.borrow_mut() = Some(Recording::default());
        let out = f();
        let recording = self.recording.take().context("The launch tape recording was lost")?;
        let out = out?;
        if recording.spoiled || recording.launches.is_empty() {
            return Ok((out, None));
        }
        let taped = TapedLaunches {
            launches: recording.launches,
            _tensors: recording.tensors,
            uniform: self.uniform().clone(),
        };
        Ok((out, Some(taped)))
    }

    fn spoil_recording(&self) {
        if let Some(recording) = self.recording.borrow_mut().as_mut() {
            recording.spoiled = true;
        }
    }

    pub(crate) fn take_tape_slot(&self, token: &Arc<()>) -> Option<TapeSlot> {
        self.tapes.borrow_mut().remove(&Arc::as_ptr(token).addr()).map(|(_, slot)| slot)
    }

    pub(crate) fn set_tape_slot(&self, token: &Arc<()>, slot: TapeSlot) {
        let slot = (Arc::downgrade(token), slot);
        self.tapes.borrow_mut().insert(Arc::as_ptr(token).addr(), slot);
    }

    #[cfg(test)]
    pub(crate) fn tapes_held(&self) -> usize {
        let tapes = self.tapes.borrow();
        tapes.values().filter(|(_, slot)| matches!(slot, TapeSlot::Taped(..))).count()
    }

    /// Queues the launches of `tape` behind the work already pending.
    pub(crate) fn replay_launches(&self, tape: &Arc<TapedLaunches>) -> TractResult<()> {
        ensure!(tape.uniform == *self.uniform(), "Launch tape recorded on another thread");
        for (dispatch, params) in &tape.launches {
            let dynamic_offset = self.alloc_uniform(params)?;
            self.queue_dispatch(Dispatch { dynamic_offset, ..dispatch.clone() });
        }
        self.retained_tapes.borrow_mut().push(tape.clone());
        Ok(())
    }

    /// Submits what the frame recorded once it has allocated or uploaded past its budget, and
    /// says whether it did.
    fn submit_past_budget(&self) -> bool {
        let budget = match self.plan_frame_budget.get().or(self.frame_budget.get()) {
            Some(b) => b,
            None => {
                let b = TRACT_WGPU_FRAME_BUDGET_MB.get() as u64 * (1 << 20);
                self.frame_budget.set(Some(b));
                b
            }
        };
        let over = budget > 0 && self.frame_bytes.get() > budget;
        if over {
            self.submit_frame();
        }
        over
    }

    /// Records everything queued since the last drain as a single compute pass.
    /// WebGPU orders dispatches inside a pass and synchronizes their storage
    /// accesses, so one pass per graph costs far less than one pass per kernel.
    /// Anything that encodes a copy must drain first to keep its place in line.
    fn drain_pending(&self) {
        let pending = std::mem::take(&mut *self.pending.borrow_mut());
        if pending.is_empty() {
            return;
        }
        if self.compiling.get() {
            for d in &pending {
                d.pipeline.get();
            }
            return;
        }
        if self.profile.get() {
            self.drain_profiled(&pending);
            return;
        }
        #[cfg(target_arch = "wasm32")]
        self.drain_pending_wasm(&pending);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut encoder = self.encoder();
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tract-wgpu"),
                timestamp_writes: None,
            });
            for d in &pending {
                pass.set_pipeline(d.pipeline.get());
                pass.set_bind_group(0, &*d.bind_group, &[d.dynamic_offset]);
                pass.dispatch_workgroups(d.groups[0], d.groups[1], d.groups[2]);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn drain_pending_wasm(&self, pending: &[Dispatch]) {
        let mut bytes = vec![0u8; pending.len() * 24];
        for (i, d) in pending.iter().enumerate() {
            let o = i * 24;
            bytes[o..o + 4].copy_from_slice(&d.pipe_id.to_le_bytes());
            bytes[o + 4..o + 8].copy_from_slice(&d.bg_id.to_le_bytes());
            bytes[o + 8..o + 12].copy_from_slice(&d.dynamic_offset.to_le_bytes());
            bytes[o + 12..o + 16].copy_from_slice(&d.groups[0].to_le_bytes());
            bytes[o + 16..o + 20].copy_from_slice(&d.groups[1].to_le_bytes());
            bytes[o + 20..o + 24].copy_from_slice(&d.groups[2].to_le_bytes());
        }
        let mut encoder = self.encoder();
        {
            let _pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("tract-wgpu"),
                timestamp_writes: None,
            });
            crate::wasm_record::tract_record_pass(&bytes);
        }
    }

    /// Submits queued compute without the copy that follows. Dawn completes
    /// `mapAsync` on the mapped buffer's last usage serial, so the copy has to
    /// be its own command buffer or that wait includes the whole model.
    pub fn submit_before_copy(&self) {
        self.submit_frame();
    }

    /// Records `copy_buffer_to_buffer` behind the pending work and flushes the
    /// lot in one submission.
    pub fn flush_after_copy(
        &self,
        src: &wgpu::Buffer,
        offset: u64,
        dst: &wgpu::Buffer,
        copy_len: u64,
    ) -> TractResult<()> {
        self.spoil_recording();
        self.upload_uniforms();
        self.drain_pending();
        self.encoder().copy_buffer_to_buffer(src, offset, dst, 0, copy_len);
        self.flush()
    }

    fn drain_profiled(&self, pending: &[Dispatch]) {
        let slot = self.queries.borrow();
        let Some(queries) = slot.as_ref() else { return };
        let mut profiled = self.profiled.borrow_mut();
        let mut encoder = self.encoder();
        for d in pending {
            let base = profiled.len() as u32 * 2;
            if base + 2 > queries.capacity {
                break;
            }
            profiled.push((d.label, base));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(d.label),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &queries.set,
                    beginning_of_pass_write_index: Some(base),
                    end_of_pass_write_index: Some(base + 1),
                }),
            });
            pass.set_pipeline(d.pipeline.get());
            pass.set_bind_group(0, &*d.bind_group, &[d.dynamic_offset]);
            pass.dispatch_workgroups(d.groups[0], d.groups[1], d.groups[2]);
        }
    }

    /// Submits what was recorded so far without waiting for it, and starts a new frame: the
    /// buffers the frame no longer holds go back to the pool for what comes next. The queue
    /// runs submissions in order, so a buffer reused by a later one is only written once the
    /// earlier ones are done with it, and the uniform writes that follow land after them too.
    /// A frame that recorded nothing still submits the uploads written since the last one.
    fn submit_frame(&self) {
        self.upload_uniforms();
        self.drain_pending();
        if let Some(encoder) = self.encoder.replace(None) {
            self.context.queue().submit(Some(encoder.finish()));
            self.frames_submitted.set(self.frames_submitted.get() + 1);
        } else if self.upload_pending.get() {
            self.context.queue().submit([]);
        }
        self.upload_pending.set(false);
        self.retained.borrow_mut().clear();
        self.retained_textures.borrow_mut().clear();
        self.retained_tapes.borrow_mut().clear();
        self.uniform_cursor.set(0);
        self.slot_cursor.borrow_mut().clear();
        self.frame_bytes.set(0);
        self.frame_budget.set(None);
    }

    pub(crate) fn set_plan_frame_budget(&self, bytes: Option<u64>) {
        self.plan_frame_budget.set(bytes);
    }

    /// Submissions so far, early ones included.
    #[cfg(test)]
    pub(crate) fn frames_submitted(&self) -> u64 {
        self.frames_submitted.get()
    }

    pub fn flush(&self) -> TractResult<()> {
        self.submit_frame();
        self.partition_sets.borrow_mut().retain(|_, (plan, _)| plan.strong_count() > 0);
        self.tapes.borrow_mut().retain(|_, (runnable, _)| runnable.strong_count() > 0);
        self.context.poll_wait()?;
        self.context.trim_bind_groups();
        Ok(())
    }

    fn copy_to_staging(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        copy_len: u64,
    ) -> TractResult<()> {
        self.spoil_recording();
        {
            let mut staging = self.staging.borrow_mut();
            let need_new = staging.as_ref().map(|b| b.size() < copy_len).unwrap_or(true);
            if need_new {
                *staging = Some(self.context.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tract-wgpu-staging"),
                    size: copy_len.max(4),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
        }
        let staging = self.staging.borrow();
        let staging = staging.as_ref().unwrap();
        let mut encoder =
            self.context.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tract-wgpu-download"),
            });
        encoder.copy_buffer_to_buffer(buffer, offset, staging, 0, copy_len);
        self.context.queue().submit(Some(encoder.finish()));
        Ok(())
    }

    fn read_mapped_staging(&self, copy_len: u64, len: u64) -> TractResult<Vec<u8>> {
        let staging = self.staging.borrow();
        let staging = staging.as_ref().unwrap();
        let slice = staging.slice(..copy_len);
        let data = slice.get_mapped_range()?;
        let out = data[..len as usize].to_vec();
        drop(data);
        staging.unmap();
        Ok(out)
    }

    /// Blocking readback. On wasm without JSPI this errors: `PollType::Wait`
    /// is a no-op. With `--features jspi`, [`crate::tensor::WgpuTensor::to_host`]
    /// suspends via JSPI instead of calling this. Use [`Self::download_async`]
    /// from an `async` entry.
    pub fn download(&self, buffer: &wgpu::Buffer, offset: u64, len: u64) -> TractResult<Vec<u8>> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (buffer, offset, len);
            bail!(
                "blocking GPU readback is not possible on web (PollType::Wait is a no-op). \
                 After run(), await download_async / to_host_async once."
            )
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.flush()?;
            if len == 0 {
                return Ok(vec![]);
            }
            let copy_len = len.next_multiple_of(4);
            self.copy_to_staging(buffer, offset, copy_len)?;
            let staging = self.staging.borrow();
            let staging = staging.as_ref().unwrap();
            let slice = staging.slice(..copy_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = staging;
            self.context.poll_wait()?;
            rx.recv().context("staging map channel")??;
            self.read_mapped_staging(copy_len, len)
        }
    }

    /// One await at the end of a run. Native path still blocks inside; web
    /// yields to the browser so `mapAsync` can complete.
    pub async fn download_async(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        len: u64,
    ) -> TractResult<Vec<u8>> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.download(buffer, offset, len)
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.flush()?;
            if len == 0 {
                return Ok(vec![]);
            }
            let copy_len = len.next_multiple_of(4);
            self.copy_to_staging(buffer, offset, copy_len)?;
            let staging = self.staging.borrow().as_ref().unwrap().clone();
            let slice = staging.slice(..copy_len);
            let promise = js_sys::Promise::new(&mut |resolve, reject| {
                slice.map_async(wgpu::MapMode::Read, move |r| match r {
                    Ok(()) => {
                        let _ = resolve.call0(&wasm_bindgen::JsValue::UNDEFINED);
                    }
                    Err(e) => {
                        let _ = reject.call1(
                            &wasm_bindgen::JsValue::UNDEFINED,
                            &wasm_bindgen::JsValue::from_str(&format!("{e}")),
                        );
                    }
                });
            });
            wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .map_err(|e| anyhow!("mapAsync: {e:?}"))?;
            self.read_mapped_staging(copy_len, len)
        }
    }
}

impl Drop for WgpuQueue {
    fn drop(&mut self) {
        // Do not flush or drop wgpu buffers here: this type lives in TLS and
        // wgpu-core buffer drop takes a TLS snatch lock.
        self.leak_gpu_objects();
    }
}

/// Identifies one weight packing: the buffer it was read from,
/// where in that buffer, and the shape it was written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RepackKey {
    pub buffer: u64,
    pub offset: usize,
    pub k: usize,
    pub n: usize,
    pub layout: RepackLayout,
}

/// What a packing writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RepackLayout {
    /// `k x n`, the second matmul operand transposed.
    Transposed,
    /// Convolution weights as contiguous 8x8 blocks, see `kernels::coop_conv`.
    CoopConv { taps: usize },
}

#[derive(Clone)]
/// The identity a bind group is keyed on. It follows the buffer through the
/// pool, so a graph that reuses its buffers reuses its bind groups; keying on
/// the `wgpu::Buffer` itself would keep every buffer alive in the cache and
/// leave the pool nothing to hand out.
pub struct WgpuBuffer {
    pub inner: wgpu::Buffer,
    pub id: u64,
    /// Whether this buffer came from the frame pool, which hands it to the next
    /// tensor that fits once nothing holds it. Its `id` is stable only while it
    /// lives, so a cache must not key on a pooled buffer.
    pub pooled: bool,
    _retire: Arc<Retire>,
}

/// Retires a buffer id when the last clone of its [`WgpuBuffer`] goes.
#[derive(Debug)]
struct Retire(u64);

impl Drop for Retire {
    fn drop(&mut self) {
        if let Ok(mut retired) = RETIRED_BUFFERS.lock() {
            retired.push(self.0);
        }
    }
}

impl std::fmt::Debug for WgpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuBuffer").field("size", &self.inner.size()).finish()
    }
}

impl DeviceBuffer for WgpuBuffer {
    fn ptr(&self) -> *const c_void {
        // Opaque identity of the wgpu buffer handle. WebGPU has no device
        // address; launch functions downcast `WgpuBuffer` instead of using this.
        std::ptr::from_ref(&self.inner) as *const c_void
    }
}
