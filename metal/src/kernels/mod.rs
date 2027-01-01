#![allow(unused)]

pub mod array;
pub mod bin_ops;
pub mod causal_conv1d_update;
pub mod conv;
pub mod element_wise;
pub mod export;
pub mod fft;
pub mod gdn_recurrent;
pub mod guided_upsample;
pub mod ingest;
pub mod matmul;
pub mod moe;
pub mod nn;
pub mod routing;
mod utils;

use tract_core::internal::*;

#[cfg(target_os = "ios")]
const METAL_FLASH_ATTENTION_LIB: &[u8] =
    include_bytes!("matmul/mfa/libMetalFlashAttention-ios.metallib");

#[cfg(target_os = "macos")]
const METAL_FLASH_ATTENTION_LIB: &[u8] =
    include_bytes!("matmul/mfa/libMetalFlashAttention-macos.metallib");

#[cfg(not(any(target_os = "ios", target_os = "macos")))]
const METAL_FLASH_ATTENTION_LIB: &[u8] = &[];

const MLX_GEMM: &str = include_str!("matmul/mlx_gemm/mlx_gemm.metal");
const MPP_GEMM: &str = include_str!("matmul/mpp/mpp_gemm.metal");
const MLX_GEMV: &str = include_str!("matmul/mlx_gemm/mlx_gemv.metal");
const MLX_SDPA: &str = include_str!("matmul/mlx_sdpa/mlx_sdpa.metal");
const GGML: &str = include_str!("matmul/ggml_gemm/ggml_mm_mv.metal");
const BASIC_MAT_MUL: &str = include_str!("matmul/basic/basic_mat_mul.metal");
const ARRAY_OPS: &str = include_str!("array/array_ops.metal");
const BIN_OPS: &str = include_str!("bin_ops.metal");
const NN_OPS: &str = concat!(include_str!("nn/nn_ops.metal"), include_str!("nn/pool.metal"));
const CONV_OPS: &str = include_str!("conv/direct_conv.metal");
const MLX_CONV: &str = include_str!("conv/mlx_conv.metal");
const MLX_CONV_IMPLICIT: &str = include_str!("conv/mlx_conv_implicit.metal");
const MLX_CONV_DW: &str = include_str!("conv/mlx_conv_dw.metal");
const ELEMENT_WISE_OPS: &str = include_str!("element_wise.metal");
const FFT_OPS: &str = include_str!("fft.metal");
const GDN_RECURRENT: &str = include_str!("gdn_recurrent.metal");
const MOE_OPS: &str = include_str!("moe.metal");
const WINOGRAD: &str = include_str!("conv/winograd.metal");
const RING_MATVEC: &str = include_str!("matmul/ring/ring_matvec.metal");
const GUIDED_UPSAMPLE: &str = include_str!("guided_upsample.metal");

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LibraryContent<'a> {
    Data(&'a [u8]),
    Source(&'a str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LibraryName {
    MlxGemm,
    MlxGemv,
    MppGemm,
    MlxSdpa,
    MfaLib,
    BasicMatMul,
    BinOps,
    ArrayOps,
    ConvOps,
    MlxConv,
    MlxConvImplicit,
    MlxConvDw,
    NNOps,
    ElementWiseOps,
    Ggml,
    Fft,
    GdnRecurrent,
    MoeOps,
    Winograd,
    RingMatVec,
    TextureOps,
    GuidedUpsample,
}

impl LibraryName {
    pub fn content(&self) -> LibraryContent<'static> {
        match self {
            Self::MfaLib => LibraryContent::Data(METAL_FLASH_ATTENTION_LIB),
            Self::BasicMatMul => LibraryContent::Source(BASIC_MAT_MUL),
            Self::ArrayOps => LibraryContent::Source(ARRAY_OPS),
            Self::BinOps => LibraryContent::Source(BIN_OPS),
            Self::ConvOps => LibraryContent::Source(CONV_OPS),
            Self::MlxConv => LibraryContent::Source(MLX_CONV),
            Self::MlxConvImplicit => LibraryContent::Source(MLX_CONV_IMPLICIT),
            Self::MppGemm => LibraryContent::Source(MPP_GEMM),
            Self::MlxConvDw => LibraryContent::Source(MLX_CONV_DW),
            Self::NNOps => LibraryContent::Source(NN_OPS),
            Self::ElementWiseOps => LibraryContent::Source(ELEMENT_WISE_OPS),
            Self::MlxGemm => LibraryContent::Source(MLX_GEMM),
            Self::MlxGemv => LibraryContent::Source(MLX_GEMV),
            Self::MlxSdpa => LibraryContent::Source(MLX_SDPA),
            Self::Ggml => LibraryContent::Source(GGML),
            Self::Fft => LibraryContent::Source(FFT_OPS),
            Self::GdnRecurrent => LibraryContent::Source(GDN_RECURRENT),
            Self::MoeOps => LibraryContent::Source(MOE_OPS),
            Self::Winograd => LibraryContent::Source(WINOGRAD),
            Self::RingMatVec => LibraryContent::Source(RING_MATVEC),
            Self::TextureOps => LibraryContent::Source(include_str!("texture_ops.metal")),
            Self::GuidedUpsample => LibraryContent::Source(GUIDED_UPSAMPLE),
        }
    }
}

pub use tract_gpu::utils::BroadcastKind;

/// Whether `dt` is bf16 and the device compiles the kernels' bf16 instances.
pub fn is_metal_bf16(dt: DatumType) -> bool {
    dt == DatumType::BF16 && crate::metal_supports_bf16()
}
