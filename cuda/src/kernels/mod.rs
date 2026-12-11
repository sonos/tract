#![allow(unused)]

pub mod array;
pub mod binary;
pub mod causal_conv1d_update;
pub mod conv;
pub mod conv_cudnn;
mod conv_source;
pub mod deconv;
pub mod element_wise;
pub mod fft;
pub mod flash_attn;
pub mod gdn_recurrent;
mod iff;
pub(crate) mod launch_args;
pub mod matmul;
pub mod nn;
pub mod routing;
pub mod silu_mul;
pub(crate) mod utils;

use std::collections::HashMap;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::OnceLock;

use crate::ops::GgmlQuantQ81Fact;
use crate::tensor::{CudaBuffer, CudaTensor};
use anyhow::{bail, ensure};
use cudarc::driver::{CudaView, CudaViewMut};
pub use iff::Iff;
use tract_core::internal::ExoticFact;
use tract_core::prelude::{DatumType, TDim, TractResult};
use tract_core::tract_linalg::block_quant::{BlockQuant, BlockQuantFact, Q4_0, Q8_1};
use tract_gpu::tensor::{DeviceTensor, OwnedDeviceTensor};
use tract_gpu::weight_format::GpuWeightFormat;

const MAX_THREADS: usize = 1024;
const WARP_SIZE: usize = 32;

static CUBIN_FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// The user's cache directory: `%LOCALAPPDATA%` on Windows, `Library/Caches`
/// on Apple targets, `XDG_CACHE_HOME` or `~/.cache` elsewhere.
///
/// Per the XDG spec a relative `XDG_CACHE_HOME` is ignored rather than resolved
/// against the working directory.
fn user_cache_dir() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        return env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
    }
    let home = || env::var_os("HOME").filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(target_vendor = "apple") {
        return home().map(|h| h.join("Library/Caches"));
    }
    env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| home().map(|h| h.join(".cache")))
}

pub fn cubin_dir() -> &'static Path {
    CUBIN_FOLDER
        .get_or_init(|| {
            user_cache_dir()
                .unwrap_or_else(|| ".cache".into())
                .join("tract")
                .join(env!("CARGO_PKG_VERSION"))
                .join("cuda")
                .join(crate::utils::REQUIRED_CUDA_API.to_string())
                .join("cubins")
        })
        .as_path()
}

/// The datum types CUDA device tensors and kernels take: the types shared by every GPU backend
/// plus bf16. Each op still checks the types its kernels instantiate.
pub const CUDA_DT: [DatumType; 12] = [
    DatumType::Bool,
    DatumType::F32,
    DatumType::F16,
    DatumType::BF16,
    DatumType::I8,
    DatumType::U8,
    DatumType::I16,
    DatumType::U16,
    DatumType::I32,
    DatumType::U32,
    DatumType::I64,
    DatumType::U64,
];

pub fn is_cuda_dt(dt: DatumType) -> bool {
    CUDA_DT.contains(&dt)
}

const ELEMENT_WISE_OPS: &str = include_str!("cu/element_wise.cu");
const BINARY_OPS: &str = include_str!("cu/binary.cu");
const ARRAY_OPS: &str = include_str!("cu/array.cu");
const NN_OPS: &str = include_str!("cu/nn.cu");
const GGML_MM_MV: &str = include_str!("cu/mm_mv.cu");
const GGML_MM_MV_Q: &str = include_str!("cu/mm_mv_q.cu");
const GGML_QUANTIZE: &str = include_str!("cu/quantize.cu");
const FLASH_ATTN: &str = include_str!("cu/flash_attn.cu");
const GDN_RECURRENT: &str = include_str!("cu/gdn_recurrent.cu");
const ROUTING: &str = include_str!("cu/routing.cu");
const FFT_OPS: &str = include_str!("cu/fft.cu");
pub const COMMON_H: &str = include_str!("cu/common.cuh");

/// The convolution kernels are rendered rather than read: every instantiation the Cnn
/// library carries, concatenated once.
fn cnn_ops() -> &'static str {
    static CNN_OPS: OnceLock<String> = OnceLock::new();
    CNN_OPS.get_or_init(conv_source::conv_library_source)
}

/// The GGML quantized kernels instantiated for `format`, rendered once per format.
fn ggml_q_ops(format: GpuWeightFormat) -> &'static str {
    static OPS: OnceLock<Mutex<HashMap<GpuWeightFormat, &'static str>>> = OnceLock::new();
    let mut ops = OPS.get_or_init(Default::default).lock().unwrap();
    ops.entry(format).or_insert_with(|| {
        String::leak(format!("{GGML_MM_MV_Q}\nINSTANTIATE_GGML_Q({})\n", format.name()))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibraryName {
    ElementWise,
    Binary,
    Array,
    NN,
    Cnn,
    GdnRecurrent,
    Routing,
    Ggml,
    /// The GGML quantized kernels of one format, named by [`GpuWeightFormat::name`].
    GgmlQ(GpuWeightFormat),
    Quant,
    FlashAttn,
    Fft,
}

fn fnv1a64(parts: &[&str]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const FNV_PRIME: u64 = 0x00000100000001B3;

    let mut hash = FNV_OFFSET_BASIS;
    for b in parts.iter().flat_map(|p| p.as_bytes().iter().chain(&[0])) {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

impl LibraryName {
    // Libraries compiled when a CUDA context is created. Gated DeltaNet, the
    // GGML kernels of formats other than Q4_0 and MoE routing are intentionally
    // omitted: they are model-specific and compiled on first use.
    pub const EAGER: [LibraryName; 10] = [
        Self::FlashAttn,
        Self::ElementWise,
        Self::Binary,
        Self::Array,
        Self::NN,
        Self::Cnn,
        Self::Ggml,
        Self::GgmlQ(GpuWeightFormat::Q40),
        Self::Quant,
        Self::Fft,
    ];

    pub fn content(&self) -> &str {
        match self {
            Self::ElementWise => ELEMENT_WISE_OPS,
            Self::Binary => BINARY_OPS,
            Self::Array => ARRAY_OPS,
            Self::NN => NN_OPS,
            Self::Cnn => cnn_ops(),
            Self::GdnRecurrent => GDN_RECURRENT,
            Self::Routing => ROUTING,
            Self::Ggml => GGML_MM_MV,
            Self::GgmlQ(format) => ggml_q_ops(*format),
            Self::Quant => GGML_QUANTIZE,
            Self::FlashAttn => FLASH_ATTN,
            Self::Fft => FFT_OPS,
        }
    }

    /// The cache file in `dir` for this library compiled for `target`, a key naming everything
    /// besides the sources that shapes the cubin: GPU architecture, compiler and options.
    pub fn cubin_path(&self, dir: &Path, target: &str) -> PathBuf {
        let hash = fnv1a64(&[target, COMMON_H, self.content()]);
        let basename = match self {
            Self::ElementWise => "element_wise",
            Self::Binary => "binary",
            Self::Array => "array",
            Self::NN => "nn",
            Self::Cnn => "cnn",
            Self::GdnRecurrent => "gdn_recurrent",
            Self::Routing => "routing",
            Self::Ggml => "mm_mv",
            Self::GgmlQ(format) => {
                return dir.join(format!("mm_mv_{}_{hash}.cubin", format.name()));
            }
            Self::Quant => "quantize",
            Self::FlashAttn => "flash_attn",
            Self::Fft => "fft",
        };
        dir.join(format!("{basename}_{hash}.cubin"))
    }
}

pub use tract_gpu::utils::BroadcastKind;

fn tensor_size(t: &DeviceTensor) -> usize {
    let exotic_fact: Option<&dyn ExoticFact> = match t {
        DeviceTensor::Owned(ot) => {
            let cuda_tensor =
                ot.downcast_ref::<CudaTensor>().expect("Non Cuda-Tensor in a Cuda Context");
            cuda_tensor.exotic_fact()
        }
        DeviceTensor::View(av) => av.exotic_fact(),
    };

    if let Some(of) = exotic_fact {
        of.buffer_sizes()
            .iter()
            .sum::<TDim>()
            .as_i64()
            .expect("Symbols should be resolved at this point") as usize
    } else {
        t.len() * t.datum_type().size_of()
    }
}

pub fn get_cuda_view(t: &DeviceTensor) -> CudaView<'_, u8> {
    let size = tensor_size(t);
    get_sliced_cuda_view(t, 0, size).unwrap()
}

// NOTE: offset and len are in bytes
pub fn get_sliced_cuda_view(
    t: &DeviceTensor,
    offset: usize,
    len: usize,
) -> TractResult<CudaView<'_, u8>> {
    ensure!(offset + len <= tensor_size(t));
    let buffer = t.device_buffer().downcast_ref::<CudaBuffer>().unwrap();
    let offset = t.buffer_offset::<usize>() + offset;
    Ok(buffer.slice(offset..(offset + len)))
}

pub fn get_cuda_view_mut(t: &DeviceTensor) -> CudaViewMut<'_, u8> {
    let size = t.len() * t.datum_type().size_of();
    get_sliced_cuda_view_mut(t, 0, size).unwrap()
}

// NOTE: offset and len are in bytes
pub fn get_sliced_cuda_view_mut(
    t: &DeviceTensor,
    offset: usize,
    len: usize,
) -> TractResult<CudaViewMut<'_, u8>> {
    ensure!(offset + len <= t.len() * t.datum_type().size_of());
    let buffer: &CudaBuffer = t.device_buffer().downcast_ref::<CudaBuffer>().unwrap();
    let offset = t.buffer_offset::<usize>() + offset;
    let ptr: *const CudaBuffer = buffer;
    let mut_buffer: &mut CudaBuffer = unsafe { (ptr as *mut CudaBuffer).as_mut().unwrap() };
    Ok(mut_buffer.inner.slice_mut(offset..(offset + len)))
}
