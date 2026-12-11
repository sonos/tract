pub(crate) mod quant_act_q8_1;

use cudarc::cublas::{self, CudaBlas, Gemm};
use cudarc::cublaslt::{Matmul, MatmulConfig};
use cudarc::driver::sys::CUfunction_attribute;
use cudarc::driver::{CudaView, CudaViewMut, LaunchConfig, PushKernelArg};
use tract_core::tract_linalg::block_quant::{BlockQuant, Q2_0_T, Q4_0, Q8_1};

use num_traits::{Float, One};
use std::fmt;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::{as_quant_fact, get_quant_fact};

use crate::GGML_Q_ROW_PADDING;
use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::matmul::quant_act_q8_1::{QUANTIZE_BLOCK_SIZE, QUANTIZE_BLOCK_SIZE_MMQ};
use crate::kernels::{
    LibraryName, get_cuda_view, get_cuda_view_mut, get_sliced_cuda_view, get_sliced_cuda_view_mut,
};
use crate::utils::{get_ggml_q_fact, get_ggml_q8_1_fact};

use DatumType::{F16, F32};

static N_WARPS: usize = 8;
static WARP_SIZE: usize = 32;

static MMQ_X_MAX: usize = 128;

static QK8_0: usize = 32;
static QI8_0: usize = QK8_0 / (4 * QR8_0);
static QR8_0: usize = 1;

static MMQ_MMA_TILE_X_K_Q8_0: usize = (2 * WARP_SIZE + 2 * WARP_SIZE / QI8_0 + 4);

// Squeeze batch axes and return a shape with a rank of 3.
fn squeeze_batch_axes(s: &[usize]) -> TractResult<TVec<usize>> {
    ensure!(s.len() >= 2);
    let rank = s.len();
    if s.len() == 2 {
        return Ok(tvec![1, s[rank - 2], s[rank - 1]]);
    }
    let rank = s.len();
    Ok(tvec![s[..rank - 2].iter().product(), s[rank - 2], s[rank - 1],])
}

fn mmq_get_nbytes_shared(mmq_weights: usize, mmq_act: usize) -> usize {
    let nb_ids = mmq_weights * size_of::<i32>();
    let mmq_tile_w_l = MMQ_MMA_TILE_X_K_Q8_0;
    let nbs_w = mmq_act * mmq_tile_w_l * size_of::<i32>();
    let nbs_act = mmq_weights * 144;

    let pad = N_WARPS * WARP_SIZE * size_of::<i32>();
    nb_ids + nbs_w + nbs_act.next_multiple_of(pad)
}

pub fn get_concrete_shapes(
    a: &DeviceTensor,
    b: &DeviceTensor,
) -> TractResult<(Vec<usize>, Vec<usize>)> {
    let q8_1_a = get_ggml_q8_1_fact(a);
    ensure!(get_ggml_q_fact(b).is_none() || q8_1_a.is_some());

    let a_shape = match q8_1_a {
        Some(bqf) => {
            let concrete = bqf.concrete_in_shape()?;
            a.shape().iter().copied().chain(concrete.iter().copied()).collect()
        }
        None => a.shape().to_vec(),
    };

    // For block-quant weights the tensor shape already carries the full logical
    // dimensions [batch, n, k].  No need to chain with the fact shape.
    let b_shape = b.shape().to_vec();

    Ok((a_shape, b_shape))
}

fn find_block_size(k: usize) -> usize {
    let mut block_size_best = WARP_SIZE;
    let mut best_niter = k.div_ceil(2 * WARP_SIZE);

    for block_size in (2 * WARP_SIZE..=256).step_by(WARP_SIZE) {
        let niter = k.div_ceil(2 * block_size);
        if niter < best_niter {
            best_niter = niter;
            block_size_best = block_size;
        }
    }

    block_size_best
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub struct GemmParams {
    pub dts: [DatumType; 3],
    pub w_batch: usize,
    pub act_batch: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub w_strides: TVec<isize>,
    pub act_strides: TVec<isize>,
    pub out_strides: TVec<isize>,
}

impl GemmParams {
    pub fn compute_gemm_params(
        dts: [DatumType; 3],
        w_shape: &[usize],
        act_shape: &[usize],
        out_shape: &[usize],
    ) -> TractResult<GemmParams> {
        let rank = out_shape.len();
        let squeezed_w_shape = squeeze_batch_axes(w_shape)?;
        let squeezed_act_shape = squeeze_batch_axes(act_shape)?;
        let squeezed_out_shape = squeeze_batch_axes(out_shape)?;

        let w_batch = squeezed_w_shape[0];
        let act_batch = squeezed_act_shape[0];

        ensure!(squeezed_out_shape[0] == act_batch || squeezed_out_shape[0] == w_batch);

        let m = out_shape[rank - 2];
        let n = out_shape[rank - 1];
        let k = act_shape[act_shape.len() - 1];

        ensure!((act_batch % w_batch == 0) || (act_batch == 1));
        let w_strides = natural_strides(&[w_batch, n, k]);
        let act_strides = natural_strides(&[act_batch, m, k]);
        let out_strides = natural_strides(&[act_batch.max(w_batch), m, n]);

        Ok(GemmParams { dts, act_batch, w_batch, m, n, k, act_strides, w_strides, out_strides })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct GgmlGemm;

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub struct CublasDispatchParams {
    pub w_batch: usize,
    pub act_batch: usize,
    pub m: usize,
    pub act_offset: usize,
    pub w_offset: usize,
    pub c_offset: usize,
}

impl CublasDispatchParams {
    pub fn compute_dispatch_params(params: &GemmParams) -> TractResult<Vec<CublasDispatchParams>> {
        match (params.act_batch, params.w_batch) {
            (act_batch, 1) if act_batch != 1 => Ok(vec![CublasDispatchParams {
                w_batch: 1,
                act_batch: 1,
                m: params.m * params.act_batch,
                act_offset: 0,
                w_offset: 0,
                c_offset: 0,
            }]),
            (1, w_batch) if w_batch != 1 => Ok((0..w_batch)
                .map(|w_batch_idx| CublasDispatchParams {
                    w_batch: 1,
                    act_batch: 1,
                    m: params.m,
                    act_offset: 0,
                    w_offset: w_batch_idx * params.dts[1].size_of() * params.w_strides[0] as usize,
                    c_offset: w_batch_idx * params.m * params.n * params.dts[2].size_of(),
                })
                .collect()),
            (act_batch, w_batch) => {
                ensure!(
                    act_batch == w_batch,
                    "Only support equal batches or either batch == 1 for Cublas MM"
                );
                Ok(vec![CublasDispatchParams {
                    w_batch: params.w_batch,
                    act_batch: params.act_batch,
                    m: params.m,
                    act_offset: 0,
                    w_offset: 0,
                    c_offset: 0,
                }])
            }
        }
    }
}

/// Which axis of a weights ring the kernel turns as it reads: the rows of the
/// window, or the axis the GEMM contracts. The window's own axis is one or the
/// other once the layout the ring is held in has been applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RingAxis {
    Rows,
    Contracted,
}

fn kernel_name_mat_vec(dt: DatumType, n_cols: usize, block_size: usize) -> TractResult<String> {
    Ok(format!("ggml_matvec_{}_ncols_{}_bs_{}", DeviceTensor::tname(dt)?, n_cols, block_size))
}

fn dispatch_ggml_matvec(
    stream: &TractCudaStream,
    weights: &DeviceTensor,
    activs: &DeviceTensor,
    output: &DeviceTensor,
    params: GemmParams,
    w_ring: Option<(&DeviceTensor, RingAxis)>,
) -> TractResult<()> {
    ensure!(params.act_batch % params.w_batch == 0);

    let w_view = get_cuda_view(weights);
    let act_view = get_cuda_view(activs);
    let output_view = get_cuda_view(output);

    let k_div_2 = params.k / 2;
    let ncols_act_div_2 = params.act_strides[1] / 2;
    ensure!(k_div_2 == ncols_act_div_2 as usize);
    let block_size = find_block_size(params.k);

    let batch_ratio = params.act_batch / params.w_batch;

    let kernel_name = kernel_name_mat_vec(params.dts[0], params.m, block_size)?;
    let mut func = cuda_context().load_pipeline(LibraryName::Ggml, kernel_name)?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(&w_view);
    launch_args.push_view(&act_view);
    launch_args.push_view(&output_view);
    launch_args.push_i32(k_div_2);
    launch_args.push_i32(params.act_batch);
    launch_args.push_i32(params.w_strides[1]);
    launch_args.push_i32(ncols_act_div_2);
    launch_args.push_i32(params.out_strides[1]);
    launch_args.push_i32(batch_ratio);
    launch_args.push_i32(params.w_strides[0]);
    launch_args.push_i32(params.act_strides[0]);
    launch_args.push_i32(params.out_strides[0]);
    let ring_view = w_ring.map(|(table, _)| get_cuda_view(table));
    match ring_view.as_ref() {
        Some(view) => launch_args.push_view(view),
        None => launch_args.push_null_ptr(),
    }
    launch_args.push_i32(matches!(w_ring, Some((_, RingAxis::Contracted))) as i32);

    let cfg = LaunchConfig {
        grid_dim: (params.n as _, params.act_batch as _, 1),
        block_dim: (block_size as _, 1, 1),
        shared_mem_bytes: (WARP_SIZE * size_of::<f32>()) as u32,
    };

    launch_args.launch(cfg)?;
    Ok(())
}

/// f32 GEMM for 9 to 16 activation rows, where cuBLAS's skinny kernels leave most of the
/// memory bandwidth unused: each block reads two weight rows against all activation rows.
fn dispatch_ggml_skinny_f32(
    stream: &TractCudaStream,
    weights: &DeviceTensor,
    activs: &DeviceTensor,
    output: &DeviceTensor,
    params: GemmParams,
) -> TractResult<()> {
    ensure!(params.act_batch.is_multiple_of(params.w_batch) && params.k.is_multiple_of(2));
    let rows_per_block = 2;
    let w_view = get_cuda_view(weights);
    let act_view = get_cuda_view(activs);
    let output_view = get_cuda_view(output);
    let kernel_name = format!("ggml_skinny_f32_ncols_{}_rows_{rows_per_block}", params.m);
    let func = cuda_context().load_pipeline(LibraryName::Ggml, kernel_name)?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(&w_view);
    launch_args.push_view(&act_view);
    launch_args.push_view(&output_view);
    launch_args.push_i32(params.k / 2);
    launch_args.push_i32(params.n);
    launch_args.push_i32(params.w_strides[1]);
    launch_args.push_i32(params.act_strides[1] / 2);
    launch_args.push_i32(params.out_strides[1]);
    launch_args.push_i32(params.act_batch / params.w_batch);
    launch_args.push_i32(params.w_strides[0]);
    launch_args.push_i32(params.act_strides[0]);
    launch_args.push_i32(params.out_strides[0]);
    let cfg = LaunchConfig {
        grid_dim: (params.n.div_ceil(rows_per_block) as _, params.act_batch as _, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    launch_args.launch(cfg)?;
    Ok(())
}

fn dispatch_cublas_gemm<F: Datum + Float>(
    stream: &TractCudaStream,
    weights: &DeviceTensor,
    activs: &DeviceTensor,
    c: &DeviceTensor,
    params: GemmParams,
) -> TractResult<()>
where
    CudaBlas: Gemm<F>,
{
    let events = stream.record_profile_events()?;
    let dispatch_params = CublasDispatchParams::compute_dispatch_params(&params)?;
    for d in dispatch_params {
        let act_len = params.act_strides[0] as usize * d.act_batch * params.dts[0].size_of();
        let w_len = params.w_strides[0] as usize * d.w_batch * params.dts[1].size_of();
        let act_view = get_sliced_cuda_view(activs, d.act_offset, act_len)?;
        let w_view = get_sliced_cuda_view(weights, d.w_offset, w_len)?;
        let mut c_view = get_sliced_cuda_view_mut(
            c,
            d.c_offset,
            params.out_strides[0] as usize * d.act_batch.max(d.w_batch) * params.dts[2].size_of(),
        )?;

        let cublas_gemm_cfg = cublas::GemmConfig {
            transa: cublas::sys::cublasOperation_t::CUBLAS_OP_T,
            transb: cublas::sys::cublasOperation_t::CUBLAS_OP_N,
            m: params.n as i32,
            n: d.m as i32,
            k: params.k as i32,
            alpha: F::from(1.0f32).unwrap(),
            lda: params.k as i32,
            ldb: params.k as i32,
            beta: F::from(0.0f32).unwrap(),
            ldc: params.n as i32,
        };

        let gemm_batched_strided_cfg = cublas::StridedBatchedConfig {
            gemm: cublas_gemm_cfg,
            batch_size: d.act_batch as i32,
            stride_a: params.w_strides[0] as _,
            stride_b: params.act_strides[0] as _,
            stride_c: params.out_strides[0] as _,
        };

        unsafe {
            stream.cublas().gemm_strided_batched(
                gemm_batched_strided_cfg,
                &w_view.transmute::<F>(w_view.len() / size_of::<F>()).unwrap(),
                &act_view.transmute::<F>(act_view.len() / size_of::<F>()).unwrap(),
                &mut c_view.transmute_mut::<F>(c_view.len() / size_of::<F>()).unwrap(),
            )
        }?;
    }

    if let Some((start, end)) = events {
        stream.finish_profile_entry(start, end)?;
    }
    Ok(())
}

/// f16 or bf16 GEMM with the per-output-feature `bias` (length `n`) added by cuBLASLt's bias
/// epilogue, in the F32 accumulator before the output is rounded. `F` is the type of the
/// activations, weights, bias and output.
fn dispatch_cublaslt_gemm_bias<F: Datum>(
    stream: &TractCudaStream,
    weights: &DeviceTensor,
    activs: &DeviceTensor,
    c: &DeviceTensor,
    bias: &DeviceTensor,
    params: GemmParams,
) -> TractResult<()>
where
    cudarc::cublaslt::CudaBlasLT: Matmul<F>,
{
    ensure!(params.dts == [F::datum_type(); 3] && bias.datum_type() == F::datum_type());
    ensure!(bias.len() == params.n);
    let events = stream.record_profile_events()?;
    let lt = stream.cublas_lt()?;
    let bias_view = get_cuda_view(bias);
    for d in CublasDispatchParams::compute_dispatch_params(&params)? {
        let act_len = params.act_strides[0] as usize * d.act_batch * params.dts[0].size_of();
        let w_len = params.w_strides[0] as usize * d.w_batch * params.dts[1].size_of();
        let act_view = get_sliced_cuda_view(activs, d.act_offset, act_len)?;
        let w_view = get_sliced_cuda_view(weights, d.w_offset, w_len)?;
        let mut c_view = get_sliced_cuda_view_mut(
            c,
            d.c_offset,
            params.out_strides[0] as usize * d.act_batch.max(d.w_batch) * params.dts[2].size_of(),
        )?;
        let batched = d.act_batch > 1;
        let cfg = MatmulConfig {
            transa: true,
            transb: false,
            transc: false,
            m: params.n as u64,
            n: d.m as u64,
            k: params.k as u64,
            alpha: 1.0,
            lda: params.k as i64,
            ldb: params.k as i64,
            beta: 0.0,
            ldc: params.n as i64,
            stride_a: batched.then_some(params.w_strides[0] as i64),
            stride_b: batched.then_some(params.act_strides[0] as i64),
            stride_c: batched.then_some(params.out_strides[0] as i64),
            stride_bias: batched.then_some(0),
            batch_size: batched.then_some(d.act_batch as i32),
        };
        unsafe {
            lt.matmul(
                cfg,
                &w_view.transmute::<F>(w_view.len() / size_of::<F>()).unwrap(),
                &act_view.transmute::<F>(act_view.len() / size_of::<F>()).unwrap(),
                &mut c_view.transmute_mut::<F>(c_view.len() / size_of::<F>()).unwrap(),
                Some(&bias_view.transmute::<F>(params.n).unwrap()),
                None,
            )
        }?;
    }
    if let Some((start, end)) = events {
        stream.finish_profile_entry(start, end)?;
    }
    Ok(())
}

fn kernel_name_ggml_q(
    format: &dyn BlockQuant,
    params: &GemmParams,
    mmq_w: usize,
    mmq_act: usize,
    fixup: bool,
) -> TractResult<(LibraryName, String)> {
    let need_check = !params.n.is_multiple_of(mmq_act);
    let fixup_str = if fixup { "stream_k_fixup_" } else { "" };
    let format = crate::utils::ggml_quant(format)
        .with_context(|| format!("No GGML quantized kernel for {format:?}"))?;
    let name = format.name();
    Ok((LibraryName::GgmlQ(format), format!("mul_mat_{name}_{fixup_str}{mmq_w}_8_{need_check}")))
}

fn find_best_mmq_w(smbpo: usize, m: usize) -> usize {
    let mut mmq_w_best = 0;
    let mut ntiles_w_best = usize::MAX;

    let mut mmq_w = 0;
    while mmq_w <= MMQ_X_MAX && ntiles_w_best > 1 {
        mmq_w += 8;
        let granularity = if mmq_w >= 48 { 16 } else { 8 };
        if (mmq_w % granularity != 0 || mmq_get_nbytes_shared(mmq_w, MMQ_X_MAX) > smbpo) {
            continue;
        }
        let ntiles_w = m.div_ceil(mmq_w);
        if (ntiles_w < ntiles_w_best) {
            mmq_w_best = mmq_w;
            ntiles_w_best = ntiles_w;
        }
    }
    mmq_w_best
}

#[allow(clippy::too_many_arguments)]
fn launch_matmul_ggml_q(
    format: &dyn BlockQuant,
    stream: &TractCudaStream,
    weights: &CudaView<'_, u8>,
    quant_activ: &CudaView<'_, u8>,
    output: &CudaView<'_, u8>,
    fixup_tens: &CudaView<'_, u8>,
    params: &GemmParams,
    act_batch_stride: usize,
    w_batch_stride: usize,
    batch_ratio: usize,
    mmq_w_best: usize,
    nbytes_shared: usize,
) -> TractResult<()> {
    let n_blocks = w_batch_stride / params.n;
    let (library, kernel_name) = kernel_name_ggml_q(format, params, mmq_w_best, MMQ_X_MAX, false)?;

    let context = cuda_context();
    let props = context.properties();
    let func = context.load_pipeline_with(library, kernel_name, |func| {
        func.set_attribute(
            CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            nbytes_shared as i32,
        )?;
        Ok(())
    })?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(weights);
    launch_args.push_view(quant_activ);
    launch_args.push_view(output);
    launch_args.push_view(fixup_tens);
    launch_args.push_i32(params.k);
    launch_args.push_i32(params.n);
    launch_args.push_i32(params.m);
    launch_args.push_i32(n_blocks);
    launch_args.push_i32(params.m);
    launch_args.push_i32(params.n);
    launch_args.push_i32(batch_ratio);
    launch_args.push_i32(params.act_batch);
    launch_args.push_i32(w_batch_stride);
    launch_args.push_i32(act_batch_stride);
    launch_args.push_i32(params.out_strides[0]);

    let cfg = LaunchConfig {
        grid_dim: (props.multiProcessorCount as usize as _, 1, 1),
        block_dim: (WARP_SIZE as _, N_WARPS as _, 1),
        shared_mem_bytes: nbytes_shared as _,
    };

    launch_args.launch(cfg)?;
    Ok(())
}

fn launch_fixup_ggml_q(
    format: &dyn BlockQuant,
    stream: &TractCudaStream,
    output: &CudaView<'_, u8>,
    fixup_tens: &CudaView<'_, u8>,
    params: &GemmParams,
    mmq_w_best: usize,
) -> TractResult<()> {
    let (library, kernel_name) = kernel_name_ggml_q(format, params, mmq_w_best, MMQ_X_MAX, true)?;

    let context = cuda_context();
    let props = context.properties();
    let func = context.load_pipeline(library, kernel_name)?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(output);
    launch_args.push_view(fixup_tens);
    launch_args.push_i32(params.k);
    launch_args.push_i32(params.n);
    launch_args.push_i32(params.m);
    launch_args.push_i32(params.n);
    launch_args.push_i32(params.act_batch);
    launch_args.push_i32(params.out_strides[0]);

    let cfg = LaunchConfig {
        grid_dim: (props.multiProcessorCount as usize as _, 1, 1),
        block_dim: (WARP_SIZE as _, N_WARPS as _, 1),
        shared_mem_bytes: 0,
    };

    launch_args.launch(cfg)?;
    Ok(())
}

fn dispatch_ggml_matmul_q(
    format: &dyn BlockQuant,
    stream: &TractCudaStream,
    weights: &CudaView<'_, u8>,
    activs: &CudaView<'_, u8>,
    output: &CudaView<'_, u8>,
    params: GemmParams,
) -> TractResult<()> {
    ensure!(params.act_batch % params.w_batch == 0);

    let context = cuda_context();
    let props = context.properties();

    let null_ptr = stream.null()?;

    let padded_k = params.k.next_multiple_of(GGML_Q_ROW_PADDING);
    let n_blocks = padded_k / format.block_len();

    let n_mmq_blocks = padded_k / (Q8_1.block_len() * 4);
    let act_batch_stride = n_mmq_blocks * params.m * Q8_1.block_bytes();
    let w_batch_stride = n_blocks * params.n;
    let batch_ratio = params.act_batch / params.w_batch;

    let mmq_w_best = find_best_mmq_w(props.sharedMemPerBlockOptin, params.m);
    let nbytes_shared = mmq_get_nbytes_shared(mmq_w_best, MMQ_X_MAX);

    let ntx = params.m.div_ceil(mmq_w_best);
    let nty = params.n.div_ceil(MMQ_X_MAX);

    let fixup_tensor = {
        let needs_fixup =
            !(ntx * nty * params.act_batch).is_multiple_of(props.multiProcessorCount as usize);

        needs_fixup
            .then(|| {
                let fixup_shape = props.multiProcessorCount as usize * mmq_w_best * MMQ_X_MAX;
                unsafe { DeviceTensor::uninitialized_dt(DatumType::F32, &[fixup_shape]) }
            })
            .transpose()?
    };

    let fixup_view = fixup_tensor.as_ref().map(|t| get_cuda_view(t)).unwrap_or(null_ptr.as_view());

    launch_matmul_ggml_q(
        format,
        stream,
        weights,
        activs,
        output,
        &fixup_view,
        &params,
        act_batch_stride,
        w_batch_stride,
        batch_ratio,
        mmq_w_best,
        nbytes_shared,
    )?;

    if let Some(ref fixup) = fixup_tensor {
        launch_fixup_ggml_q(format, stream, output, &fixup_view, &params, mmq_w_best)?;
    }

    Ok(())
}

fn dispatch_ggml_matvec_q(
    format: &dyn BlockQuant,
    stream: &TractCudaStream,
    weights: &CudaView<'_, u8>,
    activs: &CudaView<'_, u8>,
    output: &CudaView<'_, u8>,
    params: GemmParams,
) -> TractResult<()> {
    ensure!(params.act_batch % params.w_batch == 0);

    let context = cuda_context();
    let null_ptr = stream.null::<u8>()?;

    let padded_k = params.k.next_multiple_of(GGML_Q_ROW_PADDING);

    let n_blocks = padded_k / format.block_len();
    let stride_col_act = padded_k / Q8_1.block_len();
    let stride_col_out = params.n;
    let stride_channel_w = n_blocks * params.n;
    let stride_channel_act = stride_col_act * params.m;
    let stride_channel_out = params.m * params.n;

    let batch_ratio = params.act_batch / params.w_batch;

    let format = crate::utils::ggml_quant(format)
        .with_context(|| format!("No GGML quantized kernel for {format:?}"))?;
    let library = LibraryName::GgmlQ(format);
    let func =
        context.load_pipeline(library, format!("mul_vec_{}_m_{}", format.name(), params.m))?;
    let mut launch_args = TractLaunchArgs::new(stream, &func);
    launch_args.push_view(weights);
    launch_args.push_view(activs);
    launch_args.push_view(output);
    launch_args.push_i32(params.k);
    launch_args.push_i32(params.act_batch);
    launch_args.push_i32(n_blocks);
    launch_args.push_i32(stride_col_act);
    launch_args.push_i32(stride_col_out);
    launch_args.push_i32(batch_ratio);
    launch_args.push_i32(stride_channel_w);
    launch_args.push_i32(stride_channel_act);
    launch_args.push_i32(stride_channel_out);

    let rows_per_block = if params.m == 1 { 1 } else { 2 };
    let n_warps = if params.m <= 4 { 4 } else { 2 };
    let cfg = LaunchConfig {
        grid_dim: (params.n.div_ceil(rows_per_block) as _, params.act_batch as _, 1 as _),
        block_dim: (WARP_SIZE as _, n_warps, 1),
        shared_mem_bytes: 0,
    };

    launch_args.launch(cfg)
}

impl GgmlGemm {
    fn output_dt(&self, activ_dt: DatumType, weight_dt: DatumType) -> TractResult<DatumType> {
        ensure!(weight_dt == activ_dt);
        Ok(activ_dt)
    }

    pub fn output_shape<D: DimLike + One>(&self, a: &[D], b: &[D]) -> TVec<D> {
        // A: [b, n, k] B: [b, m, k]
        let rank = a.len();
        let mut output: TVec<D> = (0..rank - 2)
            .map(|ix| if a[ix].is_one() { b[ix].clone() } else { a[ix].clone() })
            .collect();
        output.push(a[rank - 2].clone());
        output.push(b[rank - 2].clone());
        output
    }

    pub fn output_facts(
        &self,
        shape: &[TDim],
        a_dt: DatumType,
        b_dt: DatumType,
    ) -> TractResult<TVec<TypedFact>> {
        let out_dt = self.output_dt(a_dt, b_dt)?;
        ensure!([DatumType::F16, DatumType::BF16, DatumType::F32].contains(&out_dt));
        Ok(tvec!(out_dt.fact(shape)))
    }

    pub fn eval(
        &self,
        stream: &TractCudaStream,
        activs: &DeviceTensor,
        weights: &DeviceTensor,
    ) -> TractResult<DeviceTensor> {
        let (act_shape, w_shape) = get_concrete_shapes(activs, weights)?;

        let c_dt = self.output_dt(activs.datum_type(), weights.datum_type())?;
        let c_shape = self.output_shape(&act_shape, &w_shape);
        let c = unsafe { DeviceTensor::uninitialized_dt(c_dt, &c_shape)? };

        self.dispatch_eval(stream, activs, weights, None, &c)?;
        stream.synchronize()?;
        Ok(c)
    }

    /// The weights held as a ring, `w_shape` describing the window one
    /// activation batch reads: `ring` carries one rotated window per lane, and
    /// `ring_table` two i32 per activation channel -- the row that channel's
    /// window starts at within its lane, and the row its lane starts at -- so
    /// the kernel addresses the weights through the table rather than through
    /// `w_shape`'s channel stride. Matvec shapes only.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_matvec_ring(
        &self,
        stream: &TractCudaStream,
        activs: &DeviceTensor,
        ring: &DeviceTensor,
        out: &DeviceTensor,
        w_shape: &[usize],
        ring_table: &DeviceTensor,
        ring_axis: RingAxis,
    ) -> TractResult<()> {
        let (act_shape, _) = get_concrete_shapes(activs, ring)?;
        ensure!(out.shape() == self.output_shape(&act_shape, w_shape).as_slice());
        let params = GemmParams::compute_gemm_params(
            [activs.datum_type(), ring.datum_type(), out.datum_type()],
            w_shape,
            &act_shape,
            out.shape(),
        )?;
        ensure!(
            params.k % 2 == 0 && params.m <= 8,
            "A weights ring needs the matvec kernel, which {w_shape:?}x{act_shape:?} does not reach"
        );
        ensure!(params.act_batch == params.w_batch, "A weights ring is addressed per channel");
        dispatch_ggml_matvec(stream, ring, activs, out, params, Some((ring_table, ring_axis)))
    }

    /// `bias`, when given, is a per-output-feature f16 vector added to every output row; it
    /// takes the cuBLASLt path whatever the shape.
    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        activs: &DeviceTensor,
        weights: &DeviceTensor,
        bias: Option<&DeviceTensor>,
        out: &DeviceTensor,
    ) -> TractResult<()> {
        // Note: All the following MM/MV kernels transpose the output.
        // We name 'm' and 'n' according to the output
        // This means Weights: [n, k] x Activ: [m, k] => C: [m, n]

        let (act_shape, w_shape) = get_concrete_shapes(activs, weights)?;

        ensure!(out.shape() == self.output_shape(&act_shape, &w_shape).as_slice());

        if out.shape().iter().product::<usize>() == 0 {
            return Ok(());
        }

        let params = GemmParams::compute_gemm_params(
            [activs.datum_type(), weights.datum_type(), out.datum_type()],
            &w_shape,
            &act_shape,
            out.shape(),
        )?;

        if params.k == 0 {
            ensure!(bias.is_none(), "GEMM with an empty contraction and a bias");
            let len = out.len() * out.datum_type().size_of();
            stream.memset_zeros(&mut get_sliced_cuda_view_mut(out, 0, len)?)?;
            return Ok(());
        }

        if let Some(bias) = bias {
            ensure!(get_ggml_q_fact(weights).is_none());
            if bias.datum_type() == DatumType::BF16 {
                dispatch_cublaslt_gemm_bias::<bf16>(stream, weights, activs, out, bias, params)?;
            } else {
                dispatch_cublaslt_gemm_bias::<f16>(stream, weights, activs, out, bias, params)?;
            }
        } else if let Some(bqf) = get_ggml_q_fact(weights) {
            let act_view = get_cuda_view(activs);
            let w_view = get_cuda_view(weights);
            let out_view = get_cuda_view(out);
            if params.m <= 8 {
                dispatch_ggml_matvec_q(
                    &*bqf.format,
                    stream,
                    &w_view,
                    &act_view,
                    &out_view,
                    params,
                )?;
            } else {
                dispatch_ggml_matmul_q(
                    &*bqf.format,
                    stream,
                    &w_view,
                    &act_view,
                    &out_view,
                    params,
                )?;
            }
        } else if (params.k % 2 == 0) && params.m <= 8 {
            dispatch_ggml_matvec(stream, weights, activs, out, params, None)?;
        } else if activs.datum_type() == DatumType::F32
            && params.k.is_multiple_of(2)
            && params.m <= 16
            && params.act_batch.is_multiple_of(params.w_batch)
        {
            dispatch_ggml_skinny_f32(stream, weights, activs, out, params)?;
        } else if activs.datum_type() == DatumType::F32 {
            dispatch_cublas_gemm::<f32>(stream, weights, activs, out, params)?;
        } else if activs.datum_type() == DatumType::BF16 {
            dispatch_cublas_gemm::<bf16>(stream, weights, activs, out, params)?;
        } else {
            ensure!(activs.datum_type() == F16);
            dispatch_cublas_gemm::<f16>(stream, weights, activs, out, params)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kernels::matmul::quant_act_q8_1::GgmlQuantQ81;
    use crate::ops::GgmlQuantQ81Fact;
    use crate::utils::pad_ggml_q;
    use num_traits::AsPrimitive;
    use num_traits::Float;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use tract_core::ops::einsum::prefix_matmul::PrefixMatMul;
    use tract_core::tract_data::itertools::Itertools;
    use tract_core::tract_linalg::block_quant::{
        BlockQuant, BlockQuantStorage, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0,
    };
    use tract_gpu::tensor::IntoDevice;

    pub(crate) fn run_mmm_test_case(
        (act_batch, w_batch, m, k, n): (usize, usize, usize, usize, usize),
        transpose_a: bool,
        transpose_b: bool,
        act_dt: DatumType,
        w_dt: DatumType,
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let act_shape = if !transpose_a { [act_batch, m, k] } else { [act_batch, k, m] };
            let w_shape = if !transpose_b { [w_batch, k, n] } else { [w_batch, n, k] };
            let mut activs = if act_dt == DatumType::F16 {
                Tensor::from_shape(
                    &act_shape,
                    &(0..act_batch * m * k)
                        .map(|f| f16::from_f32(f as f32 / (act_batch * m * k) as f32))
                        .collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_shape(
                    &act_shape,
                    &(0..act_batch * m * k)
                        .map(|f| f as f32 / (act_batch * m * k) as f32)
                        .collect::<Vec<_>>(),
                )?
            };

            let mut weights = if w_dt == DatumType::F16 {
                Tensor::from_shape(
                    &w_shape,
                    &(0..w_batch * k * n)
                        .map(|f| f16::from_f32(f as f32 / (w_batch * n * k) as f32))
                        .collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_shape(
                    &w_shape,
                    &(0..w_batch * k * n)
                        .map(|f| f as f32 / (w_batch * m * k) as f32)
                        .collect::<Vec<_>>(),
                )?
            };

            if act_dt == DatumType::BF16 {
                activs = activs.cast_to_dt(DatumType::BF16)?.into_owned();
            }
            if w_dt == DatumType::BF16 {
                weights = weights.cast_to_dt(DatumType::BF16)?.into_owned();
            }

            let cuda_output = GgmlGemm.eval(
                stream,
                &activs.clone().into_device()?,
                &weights.clone().into_device()?,
            )?;

            let matmul = PrefixMatMul {
                transpose_a,
                transpose_b,
                transpose_c: false,
                compute_dt: Some(act_dt),
            };

            // Compare to full precision
            if act_dt == DatumType::F16 && !(w_dt == DatumType::F16) {
                activs = activs.clone().cast_to_dt(DatumType::F32).unwrap().into_owned();
            }
            if w_dt == DatumType::F16 && !(act_dt == DatumType::F16) {
                weights = weights.clone().cast_to_dt(DatumType::F32).unwrap().into_owned();
            }

            let output = args_1!(matmul.eval(
                &EvalContext::out_of_plan(),
                tvec![activs.into_tvalue(), weights.into_tvalue()]
            )?);
            cuda_output.to_host()?.close_enough(&output, Approximation::VeryApproximate)?;
            Ok(())
        })
    }

    #[test]
    fn test_mat_vec() -> TractResult<()> {
        // f32_f32
        run_mmm_test_case((2, 1, 1, 2, 1), false, true, F32, F32)?;
        run_mmm_test_case((2, 1, 3, 60, 2), false, true, F32, F32)?;
        run_mmm_test_case((2, 2, 2, 128, 7), false, true, F32, F32)?;
        run_mmm_test_case((4, 1, 7, 2, 1), false, true, F32, F32)?;

        //// f16_f16
        run_mmm_test_case((1, 1, 5, 2, 1), false, true, F16, F16)?;
        run_mmm_test_case((2, 1, 8, 62, 2), false, true, F16, F16)?;
        run_mmm_test_case((2, 2, 2, 128, 9), false, true, F16, F16)?;
        run_mmm_test_case((4, 1, 1, 128, 9), false, true, F16, F16)?;

        run_mmm_test_case((1, 1, 1, 2, 1), false, true, DatumType::BF16, DatumType::BF16)?;
        run_mmm_test_case((2, 1, 8, 62, 2), false, true, DatumType::BF16, DatumType::BF16)?;
        run_mmm_test_case((2, 2, 3, 128, 9), false, true, DatumType::BF16, DatumType::BF16)?;
        run_mmm_test_case((4, 1, 1, 4096, 33), false, true, DatumType::BF16, DatumType::BF16)?;
        Ok(())
    }

    /// The ring dispatch against the plain one: the ring holds `lanes` rotated
    /// copies of the same window, so whatever rotation and lane a channel is
    /// given, the result has to be the unrotated window's.
    fn run_ring_test_case(
        (seats, per_seat, lanes, m, k, slots, slot_rows): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let (channels, n) = (seats * per_seat, slots * slot_rows);
            let act = Tensor::from_shape(
                &[channels, m, k],
                &(0..channels * m * k).map(|f| f as f32 / (channels * m * k) as f32).collect_vec(),
            )?;
            let window = Tensor::from_shape(
                &[channels, n, k],
                &(0..channels * n * k).map(|f| f as f32 / (channels * n * k) as f32).collect_vec(),
            )?;
            let expected = GgmlGemm.eval(
                stream,
                &act.clone().into_device()?,
                &window.clone().into_device()?,
            )?;

            // Lane `l` holds channel `c`'s window rotated by `rot = l + 1`: ring
            // slot `rot + s` holds window slot `s`, which is what the table's
            // rotation means, and the table sends channel `c` to that lane.
            let window = window.as_plain_ram().unwrap().as_slice::<f32>()?.to_vec();
            let mut ring = Tensor::zero::<f32>(&[lanes * channels, n, k])?;
            let mut ring_plain = ring.as_plain_ram_mut().unwrap();
            let ring_slice = ring_plain.as_slice_mut::<f32>()?;
            let mut table: Vec<i32> = vec![0; 2 * channels];
            for c in 0..channels {
                let lane = c % lanes;
                let rot = lane + 1;
                for slot in 0..slots {
                    for row in 0..slot_rows {
                        let from = slot * slot_rows + row;
                        let to = ((slot + rot) % slots) * slot_rows + row;
                        let from = (c * n + from) * k;
                        let to = ((lane * channels + c) * n + to) * k;
                        ring_slice[to..to + k].copy_from_slice(&window[from..from + k]);
                    }
                }
                table[2 * c] = (rot * slot_rows) as i32;
                table[2 * c + 1] = ((lane * channels + c) * n) as i32;
            }

            let out = unsafe { DeviceTensor::uninitialized_dt(F32, expected.shape())? };
            GgmlGemm.dispatch_matvec_ring(
                stream,
                &act.into_device()?,
                &ring.clone().into_device()?,
                &out,
                &[channels, n, k],
                &tensor1(&table).into_device()?,
                RingAxis::Rows,
            )?;
            stream.synchronize()?;
            out.to_host()?.close_enough(&expected.to_host()?.into_tensor(), true)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ring_k_test_case(
        (seats, per_seat, lanes, m, n, slots, slot_cols): (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let (channels, k) = (seats * per_seat, slots * slot_cols);
            let act = Tensor::from_shape(
                &[channels, m, k],
                &(0..channels * m * k).map(|f| f as f32 / (channels * m * k) as f32).collect_vec(),
            )?;
            let window = Tensor::from_shape(
                &[channels, n, k],
                &(0..channels * n * k).map(|f| f as f32 / (channels * n * k) as f32).collect_vec(),
            )?;
            let expected = GgmlGemm.eval(
                stream,
                &act.clone().into_device()?,
                &window.clone().into_device()?,
            )?;

            // The ring turns on the contracted axis: lane `l` holds channel
            // `c`'s window with every row's columns rotated by `rot = l + 1`
            // whole slots of them, which is what the table's rotation means.
            let window = window.as_plain_ram().unwrap().as_slice::<f32>()?.to_vec();
            let mut ring = Tensor::zero::<f32>(&[lanes * channels, n, k])?;
            let mut ring_plain = ring.as_plain_ram_mut().unwrap();
            let ring_slice = ring_plain.as_slice_mut::<f32>()?;
            let mut table: Vec<i32> = vec![0; 2 * channels];
            for c in 0..channels {
                let lane = c % lanes;
                let rot = lane + 1;
                for row in 0..n {
                    for slot in 0..slots {
                        let from = (c * n + row) * k + slot * slot_cols;
                        let to = ((lane * channels + c) * n + row) * k
                            + ((slot + rot) % slots) * slot_cols;
                        ring_slice[to..to + slot_cols]
                            .copy_from_slice(&window[from..from + slot_cols]);
                    }
                }
                table[2 * c] = (rot * slot_cols / 2) as i32;
                table[2 * c + 1] = ((lane * channels + c) * n) as i32;
            }

            let out = unsafe { DeviceTensor::uninitialized_dt(F32, expected.shape())? };
            GgmlGemm.dispatch_matvec_ring(
                stream,
                &act.into_device()?,
                &ring.clone().into_device()?,
                &out,
                &[channels, n, k],
                &tensor1(&table).into_device()?,
                RingAxis::Contracted,
            )?;
            stream.synchronize()?;
            out.to_host()?.close_enough(&expected.to_host()?.into_tensor(), true)
        })
    }

    #[test]
    fn test_mat_vec_ring() -> TractResult<()> {
        run_ring_test_case((1, 1, 1, 1, 2, 2, 1))?;
        run_ring_test_case((1, 8, 1, 4, 128, 15, 4))?;
        run_ring_test_case((3, 8, 5, 4, 128, 15, 4))?;
        run_ring_test_case((2, 2, 3, 8, 64, 7, 1))?;
        Ok(())
    }

    #[test]
    fn test_mat_vec_ring_on_contracted_axis() -> TractResult<()> {
        run_ring_k_test_case((1, 1, 1, 1, 1, 2, 2))?;
        run_ring_k_test_case((43, 8, 1, 4, 128, 15, 4))?;
        run_ring_k_test_case((43, 8, 5, 4, 128, 15, 4))?;
        run_ring_k_test_case((2, 2, 3, 8, 7, 7, 2))?;
        Ok(())
    }

    #[test]
    fn test_mat_mul() -> TractResult<()> {
        // f32_f32
        run_mmm_test_case((1, 1, 9, 4, 2), false, true, F32, F32)?;
        run_mmm_test_case((1, 1, 11, 2, 3), false, true, F32, F32)?;
        run_mmm_test_case((2, 2, 15, 1, 2), false, true, F32, F32)?;
        run_mmm_test_case((2, 1, 10, 32, 2), false, true, F32, F32)?;
        run_mmm_test_case((1, 2, 12, 1, 2), false, true, F32, F32)?;
        run_mmm_test_case((1, 1, 13, 1024, 77), false, true, F32, F32)?;
        run_mmm_test_case((3, 1, 16, 130, 5), false, true, F32, F32)?;
        run_mmm_test_case((2, 2, 9, 4096, 3), false, true, F32, F32)?;
        run_mmm_test_case((1, 2, 14, 64, 33), false, true, F32, F32)?;

        // f16_f16
        run_mmm_test_case((1, 1, 12, 7, 2), false, true, F16, F16)?;
        run_mmm_test_case((1, 1, 9, 61, 2), false, true, F16, F16)?;
        run_mmm_test_case((2, 1, 10, 127, 9), false, true, F16, F16)?;
        run_mmm_test_case((1, 2, 16, 127, 9), false, true, F16, F16)?;
        Ok(())
    }

    #[test]
    fn test_squeeze_batch_axes() -> TractResult<()> {
        assert_eq!(squeeze_batch_axes(&[1, 2, 3, 4])?, tvec![2, 3, 4]);
        assert_eq!(squeeze_batch_axes(&[3, 2, 3, 4])?, tvec![6, 3, 4]);
        assert_eq!(squeeze_batch_axes(&[3, 1, 2, 3, 4])?, tvec![6, 3, 4]);
        assert!(squeeze_batch_axes(&[1]).is_err());
        assert_eq!(squeeze_batch_axes(&[1, 1, 3, 4])?, tvec![1, 3, 4]);
        Ok(())
    }

    proptest::proptest! {
        #[test]
        fn mmm_ggml_prop_f32(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: None,
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_f16(pb in <MmmProblem<f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: None,
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4_k(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q5_k(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q5_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q6_k(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q6_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q8_0(pb in <MmmProblem<f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q8_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }
    }

    /// Tiles over 64 rows need more shared memory than a kernel is granted by default.
    #[test]
    fn mmm_ggml_q4_tall_tile() -> TractResult<()> {
        let formats: [(&'static dyn BlockQuant, usize); 5] =
            [(&Q4_0, 64), (&Q8_0, 64), (&Q4_K, 768), (&Q5_K, 768), (&Q6_K, 768)];
        for (format, k) in formats {
            let (b, m, n) = (1, 128, 128);
            let data = |len: usize| (0..len).map(|i| (i % 7) as f32 / 7.0).collect();
            let pb = MmmProblem::<f32> {
                b,
                m,
                k,
                n,
                lhs: data(b * m * k),
                transpose_lhs: false,
                rhs: data(b * n * k),
                transpose_rhs: true,
                weights_format: Some(format),
            };
            pb.run()?
                .close_enough(&pb.reference()?, Approximation::VeryApproximate)
                .with_context(|| format!("{format}"))?;
        }
        Ok(())
    }

    #[derive(Default, Debug, Clone)]
    pub struct MmmProblemParams {
        pub force_k_as_inner_axis: bool,
        pub weights_format: Option<&'static dyn BlockQuant>,
    }

    #[derive(Debug)]
    pub struct MmmProblem<F: Datum + Float>
    where
        F: Datum + Float,
        f32: AsPrimitive<F>,
    {
        pub b: usize,
        pub m: usize,
        pub k: usize,
        pub n: usize,
        pub lhs: Vec<F>,
        pub transpose_lhs: bool,
        pub rhs: Vec<F>,
        pub transpose_rhs: bool,
        pub weights_format: Option<&'static dyn BlockQuant>,
    }

    impl<F> Arbitrary for MmmProblem<F>
    where
        F: Datum + Float,
        f32: AsPrimitive<F>,
    {
        type Parameters = MmmProblemParams;
        type Strategy = BoxedStrategy<Self>;

        fn arbitrary_with(params: MmmProblemParams) -> Self::Strategy {
            (1usize..4, 1usize..16, 1usize..128, 1usize..16)
                .prop_flat_map(move |(b, m, mut k, n)| {
                    if let Some(format) = params.weights_format {
                        k = k.next_multiple_of(format.block_len())
                    };

                    let lhs_len = b * m * k;
                    let rhs_len = b * n * k;
                    let datum = (0f32..1f32).prop_map(|x| x.as_());
                    (
                        Just(b),
                        Just(m),
                        Just(k),
                        Just(n),
                        vec(datum.clone(), lhs_len..=lhs_len),
                        proptest::bool::ANY,
                        vec(datum, rhs_len..=rhs_len),
                        proptest::bool::ANY,
                    )
                })
                .prop_map(move |(b, m, k, n, lhs, mut transpose_lhs, rhs, mut transpose_rhs)| {
                    if params.force_k_as_inner_axis {
                        (transpose_lhs, transpose_rhs) = (false, true);
                    }
                    Self {
                        b,
                        m,
                        k,
                        n,
                        lhs,
                        transpose_lhs,
                        rhs,
                        transpose_rhs,
                        weights_format: params.weights_format,
                    }
                })
                .boxed()
        }
    }

    impl<F> MmmProblem<F>
    where
        F: Datum + Float + std::ops::AddAssign,
        f32: AsPrimitive<F>,
    {
        pub fn reference(&self) -> TractResult<Tensor> {
            let matmul = PrefixMatMul {
                transpose_a: self.transpose_lhs,
                transpose_b: self.transpose_rhs,
                transpose_c: false,
                compute_dt: Some(F::datum_type()),
            };

            let lhs_tensor = if self.transpose_lhs {
                Tensor::from_shape(&[self.b, self.k, self.m], &self.lhs)?
            } else {
                Tensor::from_shape(&[self.b, self.m, self.k], &self.lhs)?
            };
            let mut rhs_tensor = if self.transpose_rhs {
                Tensor::from_shape(&[self.b, self.n, self.k], &self.rhs)?
            } else {
                Tensor::from_shape(&[self.b, self.k, self.n], &self.rhs)?
            };

            if let Some(format) = self.weights_format {
                rhs_tensor = format.simulate_precision_loss(rhs_tensor, 2)?
            };
            let output = matmul.eval(
                &EvalContext::out_of_plan(),
                tvec![lhs_tensor.into_tvalue(), rhs_tensor.into_tvalue()],
            )?;

            Ok(output[0].clone().into_tensor())
        }

        pub fn run(&self) -> TractResult<Tensor> {
            crate::with_cuda_stream(|stream| {
                let lhs = if self.transpose_lhs {
                    Tensor::from_shape(&[self.b, self.k, self.m], &self.lhs)?.into_device()?
                } else {
                    let mut lhs =
                        Tensor::from_shape(&[self.b, self.m, self.k], &self.lhs)?.into_device()?;
                    if self.weights_format.is_some() {
                        let act_shape_tdim: ShapeFact = tvec![
                            TDim::Val(self.b as i64),
                            TDim::Val(self.m as i64),
                            TDim::Val(self.k as i64)
                        ]
                        .into();

                        let io_facts = GgmlQuantQ81Fact {
                            in_fact: act_shape_tdim.clone(),
                            out_fact: GgmlQuantQ81::output_shape_fact(&act_shape_tdim)?,
                        };

                        lhs = GgmlQuantQ81.eval(stream, &lhs, io_facts)?;
                    }
                    lhs
                };
                let rhs = if self.transpose_rhs {
                    if let Some(format) = self.weights_format {
                        let w_quant = format.quant_f32(
                            &self
                                .rhs
                                .clone()
                                .into_iter()
                                .map(|x| x.to_f32().unwrap())
                                .collect_vec(),
                        )?;
                        let bqs = BlockQuantStorage::new(
                            tract_core::dyn_clone::clone_box(format),
                            self.b * self.n,
                            self.k,
                            Arc::new(w_quant),
                        )?;
                        let padded = pad_ggml_q(&bqs, self.b * self.n, self.k)?;
                        let padded_k = self.k.next_multiple_of(crate::GGML_Q_ROW_PADDING);
                        padded
                            .into_tensor_with_shape(f32::datum_type(), &[self.b, self.n, padded_k])
                    } else {
                        Tensor::from_shape(&[self.b, self.n, self.k], &self.rhs)?
                    }
                } else {
                    Tensor::from_shape(&[self.b, self.k, self.n], &self.rhs)?
                }
                .into_device()?;

                let c = GgmlGemm.eval(stream, &lhs, &rhs)?;
                Ok(c.to_host()?.into_tensor())
            })
        }
    }
}
