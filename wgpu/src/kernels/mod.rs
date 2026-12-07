pub mod apply_rope;
pub mod bin_ops;
pub mod cast;
pub mod causal_conv1d_update;
pub mod chain;
pub mod compare_select;
pub mod conv;
pub mod conv_splitk;
pub(crate) mod coop_conv;
pub(crate) mod coop_conv_padded;
pub(crate) mod coop_dialect;
pub(crate) mod coop_gemm;
pub mod copy;
pub mod deconv;
pub mod diag_gather;
pub mod element_wise;
pub mod gather;
pub mod gather_nd;
pub mod gelu_approximate;
pub mod gemv_pair;
pub mod group_norm;
pub mod guided_upsample;
pub mod ingest;
pub mod layer_norm;
pub mod leaky_relu;
pub mod mamba2_recurrent;
pub mod matmul;
pub mod matmul_bq;
pub mod nan_replace;
pub mod pool;
pub mod reduce;
pub mod resize;
pub mod ring_matvec;
pub mod rms_norm;
pub mod routing;
pub mod scaled_masked_softmax;
pub mod sdpa;
pub mod shaders;
pub mod softmax;
pub mod subgroup;
pub mod tiled_gemm;
pub mod topk;

/// Every pipeline this crate's kernels can need. They are built when the
/// context is created so that no frame ever waits on a shader compile.
pub fn all_pipeline_keys(shader_f16: bool) -> Vec<shaders::PipelineKey> {
    let mut keys = vec![];
    keys.extend(bin_ops::all_pipeline_keys(shader_f16));
    keys.extend(cast::all_pipeline_keys(shader_f16));
    keys.extend(conv::all_pipeline_keys(shader_f16));
    keys.extend(copy::all_pipeline_keys(shader_f16));
    keys.extend(deconv::all_pipeline_keys(shader_f16));
    keys.extend(element_wise::all_pipeline_keys(shader_f16));
    keys.extend(ingest::all_pipeline_keys(shader_f16));
    keys.extend(matmul::all_pipeline_keys(shader_f16));
    keys.extend(pool::all_pipeline_keys(shader_f16));
    keys.extend(reduce::all_pipeline_keys(shader_f16));
    keys.extend(resize::all_pipeline_keys(shader_f16));
    keys.extend(softmax::all_pipeline_keys(shader_f16));
    keys
}

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_SUBGROUPS,
    bool,
    false,
    "Skip subgroup GEMV and subgroup-matrix GEMM. Off by default: those paths run when the \
     adapter supports them. Read when the device is created, so a device opened with this set \
     cannot use the feature later, and read again at dispatch. Sizes and tiles come from the \
     adapter: Chrome, Dawn, native wgpu, and WebKit each advertise a different set. f16 matrix \
     tiles that accumulate in f16 also require TRACT_WGPU_ALLOW_F16_ACCUMULATION; a mixed f16 \
     tile that accumulates in f32 does not. Lane-parallel gemv_kc / gemv_small still win over \
     subgroup GEMV when they apply."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_GEMV_N_V4_K,
    bool,
    false,
    "Keep n=1 products with k past the workgroup on scalar gemv_n. By default those products \
     use gemv_n_v4 when the m axis is contiguous and four-aligned."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_COPY_VEC4,
    bool,
    false,
    "Keep multi-D copies on the scalar kernel. By default a contiguous last axis that is a \
     multiple of four is copied four values at a time."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_GLOBAL_MAX_POOL,
    bool,
    false,
    "Keep a global max pool on the serial reduce. By default it is one cooperative workgroup per \
     channel."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_POOL_VEC4,
    bool,
    false,
    "Keep NCHW global pools on scalar loads. By default a spatial size that is a multiple of four \
     is reduced four values at a time."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_CONV_1X1_GEMM,
    bool,
    false,
    "Keep a packed NCHW 1x1 convolution on the implicit-GEMM conv kernel. By default it runs as a \
     matmul, except where the conv would already split K."
);

tract_core::declare_knob!(
    TRACT_DISABLE_WGPU_SOFTMAX_STRIDED,
    bool,
    false,
    "Keep a large strided softmax on one thread per row. By default that case is a cooperative \
     workgroup per row."
);

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_CONV_VEC4,
    bool,
    false,
    "Keep the scalar tiled convolution for 1x1 layers whose reduction is contiguous. \
     Read at dispatch."
);

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_MEAN_F32,
    bool,
    false,
    "Keep an f32 mean over a trailing run of axes on the serial reduce. By default that mean is \
     one cooperative workgroup per output. Read when a model is prepared."
);

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_FLASH,
    bool,
    false,
    "Keep attention on the unfused score-matrix path. By default eligible Sdpa ops use the flash kernel. \
     Read when a model is prepared."
);

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_LN_FUSE,
    bool,
    false,
    "Leave a unary after LayerNorm as its own kernel. By default that unary is fused into the \
     LayerNorm store. Read when a model is prepared."
);

tract_core::declare_knob!(
    scopable TRACT_WGPU_ALLOW_F16_ACCUMULATION,
    bool,
    false,
    "Let f16 convolutions and matrix products accumulate in f16 in the blocked, split-K and \
     direct kernels instead of widening to f32: faster, but sums can lose precision or overflow. \
     Read when a model is prepared."
);

tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_GUIDED_UPSAMPLE,
    bool,
    false,
    "Leave an RVM refiner tail as separate bilinear resizes and elementwise dispatches. Read \
     while the model is prepared."
);
