use cudarc::cublas::CudaBlas;
use cudarc::cublaslt::CudaBlasLT;
use cudarc::cudnn::Cudnn;
use cudarc::nvrtc::Ptx;
use cudarc::runtime::result::device::get_device_prop;
use cudarc::runtime::sys::cudaDeviceProp;
use tract_gpu::device::DeviceContext;
use tract_gpu::tensor::{DeviceTensor, OwnedDeviceTensor};

use std::cell::{Cell, RefCell, RefMut};
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::sync::{OnceLock, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};

use tract_core::internal::*;

use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaModule, CudaSlice, CudaStream,
};

use crate::kernels::{COMMON_H, LibraryName, cubin_dir};
use crate::launch_tape::TapeSlot;
use crate::tensor::{CudaTensor, UploadStaging};

use cudarc::nvrtc::result::{compile_program, destroy_program, get_program_log};
use cudarc::nvrtc::sys::{
    nvrtcCreateProgram, nvrtcGetCUBIN, nvrtcGetCUBINSize, nvrtcProgram, nvrtcResult, nvrtcVersion,
};
use std::ffi::{CStr, CString, c_char, c_int};
use std::hash::BuildHasher;
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};

pub fn cuda_context() -> &'static TractCudaContext {
    static INSTANCE: OnceLock<TractCudaContext> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let ctxt = TractCudaContext::new().expect("Could not create CUDA context");
        tract_gpu::device::set_context(Box::new(ctxt.clone())).expect("Could not set CUDA context");
        ctxt
    })
}

thread_local! {
    static CUDA_STREAM: std::cell::OnceCell<TractCudaStream> = const { std::cell::OnceCell::new() };
}

/// Runs `f` on this thread's stream, creating it on first use. A failed creation
/// is returned as an error and retried on the next call.
pub fn with_cuda_stream<R>(f: impl FnOnce(&TractCudaStream) -> TractResult<R>) -> TractResult<R> {
    CUDA_STREAM.with(|cell| {
        if let Some(stream) = cell.get() {
            return f(stream);
        }
        let stream = TractCudaStream::new()?;
        f(cell.get_or_init(|| stream))
    })
}

/// Held for writing by a thread that captures the launches of its stream. CUDA would capture what
/// another thread frees on that stream, and fails the capture when one destroys a cuBLAS handle:
/// both hold it for reading.
static CAPTURE: RwLock<()> = RwLock::new(());

fn no_capture() -> RwLockReadGuard<'static, ()> {
    CAPTURE.read().unwrap_or_else(PoisonError::into_inner)
}

/// Held while allocating or freeing on `stream`, which may be another thread's, so that it does not
/// capture it.
pub(crate) fn no_capture_on(stream: &Arc<CudaStream>) -> Option<RwLockReadGuard<'static, ()>> {
    let is_free_to = CUDA_STREAM.try_with(|cell| {
        cell.get().is_some_and(|own| own.is_capturing() || Arc::ptr_eq(&own.inner, stream))
    });
    (!is_free_to.unwrap_or(false)).then(no_capture)
}

#[derive(Debug, Clone)]
pub struct TractCudaContext {
    inner: Arc<CudaContext>,
    device_properties: cudaDeviceProp,
    cubin_dir: PathBuf,
    cubin_target: String,
    cached_modules: Arc<RwLock<HashMap<LibraryName, Arc<CudaModule>>>>,
    #[allow(clippy::type_complexity)]
    cached_pipelines: Arc<RwLock<HashMap<(LibraryName, String), Arc<CudaFunction>>>>,
}

impl Deref for TractCudaContext {
    type Target = Arc<CudaContext>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl TractCudaContext {
    pub fn new() -> TractResult<Self> {
        let context =
            CudaContext::new(0).with_context(|| "Could not find system default CUDA device")?;

        // Each thread runs its own stream over thread-local, per-run tensors; shared weights are
        // read-only. cudarc's automatic cross-stream SyncOnDrop event tracking (a CudaEvent per
        // buffer use) is therefore pure overhead — the caller owns synchronization.
        unsafe { context.disable_event_tracking() };

        let prop = get_device_prop(0)?;

        // Log device identity so users diagnosing a bad deploy can tell what their code actually
        // found. cudaDeviceProp::name is a C char array; be defensive about odd bytes.
        let name_bytes: Vec<u8> =
            prop.name.iter().take_while(|c| **c != 0).flat_map(|c| c.to_ne_bytes()).collect();
        let device_name = String::from_utf8_lossy(&name_bytes);
        log::info!(
            "tract-cuda: device 0 = {:?}, compute capability {}.{}, {} MiB global mem",
            device_name,
            prop.major,
            prop.minor,
            prop.totalGlobalMem / (1024 * 1024),
        );

        if let Ok(rt) = cudarc::runtime::result::version::get_runtime_version() {
            let (ma, mi) = (rt / 1000, (rt % 1000) / 10);
            log::info!("tract-cuda: CUDA runtime (cudart) version {ma}.{mi}");
        } else {
            log::warn!("tract-cuda: cudaRuntimeGetVersion failed");
        }

        let (nvrtc_major, nvrtc_minor) = nvrtc_version()?;
        log::info!("tract-cuda: NVRTC version {nvrtc_major}.{nvrtc_minor}");
        let nvrtc = format!("nvrtc-{nvrtc_major}.{nvrtc_minor}");

        let ctxt = Self {
            inner: context,
            cubin_dir: cubin_dir().join(format!("sm_{}{}", prop.major, prop.minor)).join(&nvrtc),
            cubin_target: format!("{} {nvrtc}", nvrtc_target_opts(&prop).join(" ")),
            device_properties: prop,
            cached_modules: Arc::new(RwLock::new(HashMap::new())),
            cached_pipelines: Arc::new(RwLock::new(HashMap::new())),
        };
        ctxt.compile_cubins()?;
        ctxt.preload_pipelines()?;
        Ok(ctxt)
    }

    pub fn properties(&self) -> &cudaDeviceProp {
        &self.device_properties
    }

    fn cubin_path(&self, lib: LibraryName) -> PathBuf {
        lib.cubin_path(&self.cubin_dir, &self.cubin_target)
    }

    pub fn compile_cubins(&self) -> TractResult<()> {
        for lib in LibraryName::EAGER {
            self.compile_cubin(lib)?;
        }
        Ok(())
    }

    fn compile_cubin(&self, lib: LibraryName) -> TractResult<()> {
        if !self.cubin_dir.exists() {
            log::info!("Creating cache folder for CUDA cubins at {}", self.cubin_dir.display());
            std::fs::create_dir_all(&self.cubin_dir)
                .with_context(|| format!("Failed to create {}", self.cubin_dir.display()))?;
        }

        let out_path = self.cubin_path(lib);
        if out_path.exists() {
            return Ok(());
        }

        log::info!("Compiling {:?} to {}…", lib, out_path.display());

        let c_src =
            CString::new(lib.content()).context("Failed to make CString from CUDA source")?;
        let prog = unsafe {
            let mut prog = MaybeUninit::uninit();
            nvrtcCreateProgram(
                prog.as_mut_ptr(),
                c_src.as_ptr(),
                std::ptr::null(),
                1,
                &CString::new(COMMON_H)
                    .context("Failed to make CString from CUDA header")?
                    .as_ptr(),
                &CString::new("common.cuh")
                    .context("Failed to make CString from CUDA header name")?
                    .as_ptr(),
            )
            .result()?;
            prog.assume_init()
        };

        let nvrtc_opts = self.build_nvrtc_opts()?;
        if let Err(_e) = unsafe { compile_program::<String>(prog, &nvrtc_opts) } {
            let log = self.read_nvrtc_log(prog).unwrap_or_else(|_| "<no log>".into());
            let _ = unsafe { destroy_program(prog) };
            return Err(anyhow!("NVRTC compilation failed for {:?}:\n{}", lib, log));
        }

        let cubin = unsafe { self.get_cubin_bytes(prog) }
            .with_context(|| format!("Failed to extract CUBIN for {:?}", lib))?;

        unsafe { destroy_program(prog) }.context("nvrtcDestroyProgram failed")?;

        write_atomically(&out_path, &cubin)
    }

    /// Build NVRTC options: GPU arch + include paths for the CUDA toolkit's host/device
    /// headers and the CCCL (libcudacxx) tree. Both are required because NVRTC in
    /// CUDA 13 does not intercept `<cuda_fp16.h>`, `<math_constants.h>`, or any of
    /// the libcudacxx headers — they have to be reachable on disk via `-I`. On
    /// Debian/Ubuntu the matching packages are `cuda-cccl-<ver>` and
    /// `cuda-cudart-dev-<ver>`.
    fn build_nvrtc_opts(&self) -> TractResult<Vec<String>> {
        let cuda_inc = resolve_toolkit_include_dir()?;
        log::info!("tract-cuda: toolkit include dir {}", cuda_inc.display());

        let cccl_root = find_cccl_root(&cuda_inc)?;
        log::info!("tract-cuda: CCCL root {}", cccl_root.display());

        // `cuda_fp16.h` is already checked as the sentinel in resolve_toolkit_include_dir.
        // Check the other non-CCCL header we rely on for the same fail-fast reason.
        let math_hdr = cuda_inc.join("math_constants.h");
        if !math_hdr.exists() {
            bail!(
                "Required header {} not found. Install cuda-cudart-dev-{}.",
                math_hdr.display(),
                cuda_pkg_suffix(),
            );
        }

        let mut opts = nvrtc_target_opts(&self.device_properties);
        opts.push(format!("-I{}", cuda_inc.display()));
        opts.push(format!("-I{}", cccl_root.display()));
        log::info!("tract-cuda: NVRTC opts = {opts:?}");
        Ok(opts)
    }

    /// Read the NVRTC program log as String.
    fn read_nvrtc_log(&self, prog: nvrtcProgram) -> TractResult<String> {
        let buf: Vec<c_char> =
            unsafe { get_program_log(prog).context("nvrtcGetProgramLog failed") }?;

        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };

        match CStr::from_bytes_until_nul(bytes) {
            Ok(cstr) => Ok(cstr.to_string_lossy().into_owned()),
            Err(_) => Ok(String::from_utf8_lossy(bytes).into_owned()),
        }
    }

    /// Extract CUBIN bytes from an NVRTC program.
    unsafe fn get_cubin_bytes(&self, prog: nvrtcProgram) -> TractResult<Vec<u8>> {
        let mut len: usize = 0;
        let res = unsafe { nvrtcGetCUBINSize(prog, &mut len as *mut usize) };
        if res != nvrtcResult::NVRTC_SUCCESS {
            return Err(anyhow!("nvrtcGetCUBINSize failed ({:?})", res));
        }

        let mut cubin = vec![0u8; len];
        let res = unsafe { nvrtcGetCUBIN(prog, cubin.as_mut_ptr() as *mut c_char) };
        if res != nvrtcResult::NVRTC_SUCCESS {
            return Err(anyhow!("nvrtcGetCUBIN failed ({:?})", res));
        }
        Ok(cubin)
    }

    pub fn preload_pipelines(&self) -> TractResult<()> {
        for ew_func in crate::kernels::element_wise::all_functions() {
            let _ = self.load_pipeline(LibraryName::ElementWise, ew_func);
        }
        for func in crate::kernels::silu_mul::SiluMul::all_functions() {
            let _ = self.load_pipeline(LibraryName::ElementWise, func);
        }

        for bin_func in crate::kernels::binary::all_functions() {
            let _ = self.load_pipeline(LibraryName::Binary, bin_func);
        }

        for arr_func in crate::kernels::array::all_functions() {
            let _ = self.load_pipeline(LibraryName::Array, arr_func);
        }

        for nn_func in crate::kernels::nn::all_functions() {
            let _ = self.load_pipeline(LibraryName::NN, nn_func);
        }

        Ok(())
    }

    pub fn load_library(&self, name: &LibraryName) -> TractResult<Arc<CudaModule>> {
        {
            let cache = self.cached_modules.read().map_err(|e| anyhow!("{:?}", e))?;
            if let Some(module) = cache.get(name) {
                return Ok(module.clone());
            }
        }

        let mut cache = self.cached_modules.write().map_err(|e| anyhow!("{:?}", e))?;
        if let Some(module) = cache.get(name) {
            return Ok(module.clone());
        }
        self.compile_cubin(*name)?;
        let module = self.inner.load_module(Ptx::from_file(self.cubin_path(*name)))?;
        cache.insert(*name, module.clone());

        Ok(module)
    }

    pub fn load_pipeline(
        &self,
        library_name: LibraryName,
        func_name: String,
    ) -> TractResult<Arc<CudaFunction>> {
        self.load_pipeline_with(library_name, func_name, |_| Ok(()))
    }

    /// Like `load_pipeline`, running `prepare` once on the function when it is first loaded,
    /// before any caller can launch it: the place to set per-function driver attributes, which
    /// persist for the process.
    pub fn load_pipeline_with(
        &self,
        library_name: LibraryName,
        func_name: String,
        prepare: impl FnOnce(&CudaFunction) -> TractResult<()>,
    ) -> TractResult<Arc<CudaFunction>> {
        // Check pipeline cache
        let key = (library_name, func_name.to_string());
        {
            let cache = self.cached_pipelines.read().map_err(|e| anyhow!("{:?}", e))?;
            if let Some(f) = cache.get(&key) {
                return Ok(f.clone());
            }
        }

        // Load module + function
        let module = self.load_library(&library_name)?;
        let func =
            module.load_function(&func_name).map_err(|e| anyhow!("{e}")).with_context(|| {
                format!(
                    "Failed to load function `{func_name}` from library `{}`",
                    self.cubin_path(library_name).display()
                )
            })?;

        prepare(&func)?;
        let func = Arc::new(func);

        // Store in cache
        let mut cache = self.cached_pipelines.write().map_err(|e| anyhow!("{:?}", e))?;
        cache.insert(key, func.clone());

        Ok(func)
    }
}

impl DeviceContext for TractCudaContext {
    fn synchronize(&self) -> TractResult<()> {
        with_cuda_stream(|stream| {
            // A stream that captures its launches is only waited for once they are launched.
            if stream.is_capturing() {
                return Ok(());
            }
            stream.drop_dead_tapes();
            Ok(stream.synchronize()?)
        })
    }

    fn tensor_to_device(&self, tensor: TValue) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        ensure!(crate::kernels::is_cuda_dt(tensor.datum_type()));
        Ok(Box::new(CudaTensor::from_tensor(&tensor)?))
    }

    fn uninitialized_device_tensor(
        &self,
        shape: &[usize],
        dt: DatumType,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        Ok(Box::new(CudaTensor::uninitialized_dt(shape, dt)?))
    }

    fn uninitialized_device_exotic_tensor(
        &self,
        exotic_fact: Box<dyn ExoticFact>,
    ) -> TractResult<Box<dyn OwnedDeviceTensor>> {
        Ok(Box::new(CudaTensor::uninitialized_exotic(exotic_fact)?))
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
        crate::kernels::array::cuda_copy_nd_dispatch(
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

/// A recorded GPU kernel timing entry: start/end events tagged with a node_id.
pub struct GpuProfileEntry {
    pub node_id: usize,
    pub start: CudaEvent,
    pub end: CudaEvent,
}

/// The capture of a stream, ended even when what it captures fails or panics.
struct StreamCapture<'a> {
    stream: &'a TractCudaStream,
    _alone: RwLockWriteGuard<'static, ()>,
}

impl<'a> StreamCapture<'a> {
    fn begin(stream: &'a TractCudaStream) -> TractResult<StreamCapture<'a>> {
        ensure!(!stream.capturing.get(), "The stream is already capturing its launches");
        let _alone = CAPTURE.write().unwrap_or_else(PoisonError::into_inner);
        stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        stream.capturing.set(true);
        Ok(StreamCapture { stream, _alone })
    }

    fn end(self) -> TractResult<CudaGraph> {
        self.stop()?.context("Nothing was launched")
    }

    fn stop(&self) -> TractResult<Option<CudaGraph>> {
        self.stream.capturing.set(false);
        // cudarc hands an error met while dropping a buffer to the next call, which it then does
        // not make: this one has to be.
        let dropping = self.stream.context().check_err();
        let graph = self
            .stream
            .end_capture(CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        dropping?;
        Ok(graph?)
    }
}

impl Drop for StreamCapture<'_> {
    fn drop(&mut self) {
        if self.stream.is_capturing() {
            let _ = self.stop();
            let _ = self.stream.context().check_err();
        }
    }
}

pub struct TractCudaStream {
    inner: Arc<CudaStream>,
    /// `None`, as `cudnn`, once the stream is being dropped.
    cublas: Option<CudaBlas>,
    cublas_lt: std::cell::OnceCell<CudaBlasLT>,
    cudnn: Option<Arc<Cudnn>>,
    /// When Some, kernel launches record start/end events here.
    profile_log: RefCell<Option<Vec<GpuProfileEntry>>>,
    /// The node_id currently being evaluated (set by the profiling harness).
    current_node_id: Cell<usize>,
    cudnn_workspace: RefCell<Option<CudaSlice<u8>>>,
    upload_staging: RefCell<Option<UploadStaging>>,
    capturing: Cell<bool>,
    /// What this thread knows of each taped runnable, by the address of its token, which the
    /// weak reference keeps from being reused.
    tapes: RefCell<HashMap<usize, (Weak<()>, TapeSlot)>>,
}

impl Drop for TractCudaStream {
    fn drop(&mut self) {
        self.tapes.take();
        let _no_capture = no_capture();
        self.cublas_lt.take();
        self.cublas.take();
        self.cudnn.take();
    }
}

impl TractCudaStream {
    fn new() -> TractResult<TractCudaStream> {
        let stream =
            cuda_context().new_stream().context("Could not create a per-thread CUDA stream")?;
        let cublas = CudaBlas::new(stream.clone()).context(
            "CudaBlas::new failed: libcublas loaded but the handle could not be created",
        )?;
        let cudnn = Cudnn::new(stream.clone()).context(
            "Cudnn::new failed: libcudnn loaded but the handle could not be created. \
             Version mismatch between libcudnn and the CUDA runtime is the most common cause.",
        )?;

        // Log once per stream — typically one per thread. Debug-level because the first stream's
        // INFO-level summary already captured the versions via info_once below.
        log_library_versions_once();

        Ok(TractCudaStream {
            inner: stream,
            cublas: Some(cublas),
            cublas_lt: std::cell::OnceCell::new(),
            cudnn: Some(cudnn),
            profile_log: RefCell::new(None),
            current_node_id: Cell::new(0),
            cudnn_workspace: RefCell::new(None),
            upload_staging: RefCell::new(None),
            capturing: Cell::new(false),
            tapes: RefCell::new(HashMap::new()),
        })
    }

    /// Runs `f`, with its launches made through a graph that makes them again on this stream when
    /// launched. The graph allocates what `f` allocates at the same addresses, and frees what `f`
    /// freed, then what it returned when launched again. `f` must neither move values between host
    /// and device nor touch device memory that may be freed before the graph is dropped.
    pub(crate) fn capture<R>(
        &self,
        f: impl FnOnce() -> TractResult<R>,
    ) -> TractResult<(R, CudaGraph)> {
        ensure!(self.context().has_async_alloc(), "Allocations cannot be captured");
        let run = || {
            let capture = StreamCapture::begin(self)?;
            let result = f()?;
            let graph = capture.end()?;
            graph.launch()?;
            Ok((result, graph))
        };
        let captured = run();
        if captured.is_err() {
            // What `f` returned was never allocated: dropping it left an error for the next call.
            let _ = self.context().check_err();
        }
        captured
    }

    pub(crate) fn is_capturing(&self) -> bool {
        self.capturing.get()
    }

    pub(crate) fn take_tape_slot(&self, token: &Arc<()>) -> Option<TapeSlot> {
        self.tapes.borrow_mut().remove(&Arc::as_ptr(token).addr()).map(|(_, slot)| slot)
    }

    pub(crate) fn set_tape_slot(&self, token: &Arc<()>, slot: TapeSlot) {
        let slot = (Arc::downgrade(token), slot);
        self.tapes.borrow_mut().insert(Arc::as_ptr(token).addr(), slot);
    }

    /// Drops the tapes whose runnable is gone.
    fn drop_dead_tapes(&self) {
        self.tapes.borrow_mut().retain(|_, (runnable, _)| runnable.strong_count() > 0);
    }

    #[cfg(test)]
    pub(crate) fn tapes_held(&self) -> usize {
        let tapes = self.tapes.borrow();
        tapes.values().filter(|(_, slot)| matches!(slot, TapeSlot::Taped(..))).count()
    }

    /// The pinned buffers weights are uploaded through, allocated on first use and kept until
    /// [`release_upload_staging`](Self::release_upload_staging).
    pub fn upload_staging(&self) -> TractResult<RefMut<'_, UploadStaging>> {
        let mut staging = self.upload_staging.borrow_mut();
        if staging.is_none() {
            *staging = Some(UploadStaging::new(self.inner.context())?);
        }
        Ok(RefMut::map(staging, |s| s.as_mut().unwrap()))
    }

    /// Frees the upload staging once its copies have completed.
    pub fn release_upload_staging(&self) {
        self.upload_staging.borrow_mut().take();
    }

    pub fn cublas(&self) -> &CudaBlas {
        self.cublas.as_ref().expect("a stream keeps its cuBLAS handle until it is dropped")
    }

    /// The stream's cuBLASLt handle, with its workspace, created on first use.
    pub fn cublas_lt(&self) -> TractResult<&CudaBlasLT> {
        if let Some(lt) = self.cublas_lt.get() {
            return Ok(lt);
        }
        ensure!(!self.is_capturing(), "The cuBLASLt workspace cannot be allocated in a capture");
        let lt = CudaBlasLT::new(self.inner.clone()).context("CudaBlasLT::new failed")?;
        Ok(self.cublas_lt.get_or_init(|| lt))
    }

    pub fn cudnn(&self) -> &Arc<Cudnn> {
        self.cudnn.as_ref().expect("a stream keeps its cuDNN handle until it is dropped")
    }

    /// Scratch for cuDNN calls, shared by every op on this stream: stream ordering
    /// serializes its users. Grows to the largest `size` requested and is kept.
    /// `None` when `size` is 0.
    pub fn cudnn_workspace(&self, size: usize) -> TractResult<Option<RefMut<'_, CudaSlice<u8>>>> {
        if size == 0 {
            return Ok(None);
        }
        let mut ws = self.cudnn_workspace.borrow_mut();
        if ws.as_ref().is_none_or(|ws| ws.len() < size) {
            // Free the old buffer first so the peak is not old + new.
            *ws = None;
            *ws = Some(self.inner.alloc_zeros::<u8>(size)?);
        }
        Ok(Some(RefMut::map(ws, |ws| ws.as_mut().unwrap())))
    }

    /// Enable GPU profiling. Kernel launches will record timing events.
    pub fn enable_profiling(&self) {
        *self.profile_log.borrow_mut() = Some(Vec::new());
    }

    /// Set the current node being evaluated (used by the profiling harness).
    pub fn set_current_node(&self, node_id: usize) {
        self.current_node_id.set(node_id);
    }

    /// Returns true if profiling is active.
    pub fn is_profiling(&self) -> bool {
        self.profile_log.borrow().is_some()
    }

    /// Record a start/end event pair around a kernel launch.
    /// Call this from `TractLaunchArgs::launch()` when profiling is active.
    pub fn record_profile_events(&self) -> TractResult<Option<(CudaEvent, CudaEvent)>> {
        rule_if!(self.is_profiling());
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = self.inner.record_event(flags)?;
        Ok(Some((start, self.inner.context().new_event(flags)?)))
    }

    /// Finish recording a profile entry (call after kernel launch).
    pub fn finish_profile_entry(&self, start: CudaEvent, end: CudaEvent) -> TractResult<()> {
        end.record(&self.inner)?;
        let node_id = self.current_node_id.get();
        self.profile_log.borrow_mut().as_mut().unwrap().push(GpuProfileEntry {
            node_id,
            start,
            end,
        });
        Ok(())
    }

    /// Drain all recorded profile entries. Caller should synchronize first.
    pub fn drain_profile(&self) -> Option<Vec<GpuProfileEntry>> {
        self.profile_log.borrow_mut().as_mut().map(std::mem::take)
    }
}

impl Deref for TractCudaStream {
    type Target = Arc<CudaStream>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// Write `bytes` to `path` so that readers, possibly on other machines sharing the
/// filesystem, see either no file or the complete one: the cache trusts any cubin it finds.
fn write_atomically(path: &Path, bytes: &[u8]) -> TractResult<()> {
    let nonce = std::hash::RandomState::new().build_hasher().finish();
    let tmp_path = path.with_extension(format!("{nonce:016x}.tmp"));
    let written = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp_path)
        .and_then(|mut f| f.write_all(bytes).and_then(|_| f.sync_all()))
        .and_then(|_| std::fs::rename(&tmp_path, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    written.with_context(|| format!("Failed to write {}", path.display()))
}

fn nvrtc_version() -> TractResult<(c_int, c_int)> {
    let (mut major, mut minor) = (0, 0);
    unsafe { nvrtcVersion(&mut major, &mut minor) }.result()?;
    Ok((major, minor))
}

/// NVRTC options that shape the generated code, as opposed to where headers are found.
fn nvrtc_target_opts(prop: &cudaDeviceProp) -> Vec<String> {
    vec!["--std=c++17".into(), format!("--gpu-architecture=sm_{}{}", prop.major, prop.minor)]
}

/// Resolve a CUDA toolkit root containing an `include/` directory, if any is available.
/// Returns `None` on runtime-only deploys where the toolkit isn't installed — callers are
/// expected to rely on NVRTC's built-in headers in that case and may still succeed.
fn resolve_cuda_home() -> Option<(&'static str, PathBuf)> {
    if let Some(v) = std::env::var_os("CUDA_HOME") {
        let p = PathBuf::from(v);
        log::debug!("tract-cuda: CUDA_HOME env var set, using {}", p.display());
        return Some(("CUDA_HOME env", p));
    }
    if let Some(v) = std::env::var_os("CUDA_PATH") {
        let p = PathBuf::from(v);
        log::debug!("tract-cuda: CUDA_PATH env var set, using {}", p.display());
        return Some(("CUDA_PATH env", p));
    }
    let default = Path::new("/usr/local/cuda");
    if default.exists() {
        log::debug!("tract-cuda: /usr/local/cuda exists, using that as CUDA_HOME");
        return Some(("default /usr/local/cuda", default.to_path_buf()));
    }
    if let Ok(nvcc) = std::process::Command::new("which").arg("nvcc").output()
        && nvcc.status.success()
    {
        let stdout = String::from_utf8_lossy(&nvcc.stdout);
        let p = Path::new(stdout.trim());
        if let Some(root) = p.parent().and_then(|bin| bin.parent()) {
            log::debug!(
                "tract-cuda: inferred CUDA_HOME {} from nvcc at {}",
                root.display(),
                p.display()
            );
            return Some(("inferred from `which nvcc`", root.to_path_buf()));
        }
    }
    log::debug!(
        "tract-cuda: no CUDA_HOME found (env vars unset, /usr/local/cuda absent, nvcc not in PATH)"
    );
    None
}

/// Resolve the toolkit include dir — the directory that holds `cuda_fp16.h`. CUDA 13
/// ships headers under `<root>/targets/<arch>-<os>/include/` and usually symlinks
/// `<root>/include/` to it, but minimal installs can skip that symlink; probe both.
fn resolve_toolkit_include_dir() -> TractResult<PathBuf> {
    let Some((_, cuda_home)) = resolve_cuda_home() else {
        let ver = cuda_pkg_suffix();
        bail!(
            "No CUDA toolkit root found. Tract's NVRTC kernels need the toolkit's \
             host/device headers (apt: cuda-cudart-dev-{ver}) plus CCCL (apt: \
             cuda-cccl-{ver}). Set CUDA_HOME if the toolkit is installed somewhere \
             other than /usr/local/cuda."
        );
    };

    let sentinel = "cuda_fp16.h";
    let mut candidates = vec![cuda_home.join("include")];
    let targets = cuda_home.join("targets");
    if targets.exists()
        && let Ok(entries) = std::fs::read_dir(&targets)
    {
        for entry in entries.flatten() {
            candidates.push(entry.path().join("include"));
        }
    }

    let mut tried: Vec<PathBuf> = Vec::new();
    for cand in &candidates {
        let probe = cand.join(sentinel);
        let found = probe.exists();
        log::debug!("tract-cuda: toolkit-inc probe {} exists={found}", probe.display());
        tried.push(probe);
        if found {
            return Ok(cand.clone());
        }
    }

    bail!(
        "Could not find a toolkit include dir containing {sentinel}. Tried:\n  - {}\nInstall \
         cuda-cudart-dev-{}.",
        tried.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n  - "),
        cuda_pkg_suffix(),
    )
}

/// Locate the CCCL (libcudacxx) include root that contains `cuda/std/cstdint`. Probes
/// under the given toolkit include dir: `cccl/`, `libcudacxx/include/`, then the dir
/// itself (pre-13 layout).
fn find_cccl_root(cuda_inc: &Path) -> TractResult<PathBuf> {
    let sentinel = Path::new("cuda").join("std").join("cstdint");
    let mut tried: Vec<PathBuf> = Vec::new();

    for cand in
        [cuda_inc.join("cccl"), cuda_inc.join("libcudacxx").join("include"), cuda_inc.to_path_buf()]
    {
        let probe_path = cand.join(&sentinel);
        let found = probe_path.exists();
        log::debug!("tract-cuda: CCCL probe {} exists={found}", probe_path.display());
        tried.push(probe_path);
        if found {
            return Ok(cand);
        }
    }

    bail!(
        "CCCL/libcudacxx headers not found. Tract's NVRTC kernels need <cuda/std/cstdint> and \
         <cuda/std/type_traits>. Tried:\n  - {}\nInstall the CCCL headers (apt: cuda-cccl-{}).",
        tried.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("\n  - "),
        cuda_pkg_suffix(),
    )
}

/// Package suffix used by the NVIDIA apt repo, e.g. `13-0` for cudart 13.0. We prefer the
/// runtime's actual cudart version when it's already loaded (via cudarc) — that aligns with
/// whatever is installed on this host — and fall back to the feature-gated minimum
/// (`REQUIRED_CUDA_API`) otherwise.
fn cuda_pkg_suffix() -> String {
    let v = cudarc::runtime::result::version::get_runtime_version()
        .unwrap_or(crate::utils::REQUIRED_CUDA_API);
    format!("{}-{}", v / 1000, (v % 1000) / 10)
}

/// Log cuBLAS / cuDNN / cudart versions and device property summary at INFO level, exactly once
/// per process. Called from every `TractCudaStream::new`, but the `OnceLock` guard ensures we
/// don't spam the log when user code creates one stream per thread.
fn log_library_versions_once() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let cudnn_v = cudarc::cudnn::result::get_version();
        log::info!(
            "tract-cuda: cuDNN version {}.{}.{} (raw {cudnn_v})",
            cudnn_v / 1000,
            (cudnn_v % 1000) / 100,
            cudnn_v % 100,
        );

        // cuBLAS exposes cublasGetVersion_v2(handle, *int). We don't plumb a handle here, but
        // cublasGetCudartVersion is no-arg and reports the cudart version cuBLAS was built
        // against — which is the interesting diagnostic when debugging a cuBLAS/cudart mismatch.
        let cublas_cudart = unsafe { cudarc::cublas::sys::cublasGetCudartVersion() };
        log::info!(
            "tract-cuda: cuBLAS was built against cudart {}.{}",
            cublas_cudart / 1000,
            (cublas_cudart % 1000) / 10,
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Creating a context compiles this library, so it must compile for these cards too.
    #[test]
    fn flash_attention_compiles_for_turing() -> TractResult<()> {
        let mut context = cuda_context().clone();
        (context.device_properties.major, context.device_properties.minor) = (7, 5);
        context.cubin_dir =
            std::env::temp_dir().join(format!("tract-cuda-sm75-{}", std::process::id()));
        let compiled = context.compile_cubin(LibraryName::FlashAttn);
        let _ = std::fs::remove_dir_all(&context.cubin_dir);
        compiled
    }
}
