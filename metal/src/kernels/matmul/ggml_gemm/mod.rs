use crate::encoder::EncoderExt;
use crate::kernels::matmul::{GemmDispatchParams, GemmKernel, ggml_quant_of_fact};
use crate::mtl::{Buffer, MTLSize, NSUInteger};
use crate::utils::get_metal_buffer;
use crate::{LibraryName, MetalStream};
use DatumType::{F16, F32};
use anyhow::ensure;
use std::fmt;
use tract_core::internal::*;
use tract_core::tract_linalg::WeightType;
use tract_core::tract_linalg::block_quant::{BlockQuant, Q2_0_T, Q4_0};
use tract_gpu::ops::routing::RoutedStrategy;
use tract_gpu::ops::routing::RoutedTuning;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::{as_quant_fact, get_quant_fact};
use tract_gpu::weight_format::GpuWeightFormat;

#[derive(Debug)]
#[repr(C)]
struct GgmlGemmParams {
    ne00: i32,
    ne02: i32,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne12: i32,
    nb10: u64,
    nb11: u64,
    nb12: u64,
    nb13: u64,
    ne0: i32,
    ne1: i32,
    r2: i16,
    r3: i16,
}

impl From<GemmDispatchParams> for GgmlGemmParams {
    fn from(params: GemmDispatchParams) -> Self {
        assert!(params.a_strides.len() == 3 && params.b_strides.len() == 3);
        let a_el_size = params.dts[0].size_of();

        let quant_b = params.quant_b.and_then(GpuWeightFormat::block_quant);
        let b_el_size = quant_b.map(|f| f.block_bytes()).unwrap_or(params.dts[1].size_of());
        let mut b_strides = params.b_strides;
        if let Some(format) = quant_b {
            b_strides[0] /= format.block_len() as isize;
            b_strides[1] /= format.block_len() as isize;
        };

        // Kernel produced transposed output so we swap the inputs
        GgmlGemmParams {
            ne00: params.k as i32,
            ne02: params.b_batch as i32,
            nb01: (b_strides[1] as usize * b_el_size) as u64,
            nb02: (b_strides[0] as usize * b_el_size) as u64,
            nb03: (b_strides[0] as usize * params.b_batch * b_el_size) as u64,
            ne12: params.a_batch as i32,
            nb10: (params.a_strides[2] as usize * a_el_size) as u64,
            nb11: (params.a_strides[1] as usize * a_el_size) as u64,
            nb12: (params.a_strides[0] as usize * a_el_size) as u64,
            nb13: (params.a_strides[0] as usize * params.a_batch * a_el_size) as u64,
            ne0: params.n as i32,
            ne1: params.m as i32,
            r2: (params.a_batch / params.b_batch) as i16,
            r3: 1,
        }
    }
}

#[derive(Debug)]
#[repr(C)]
struct GgmlGemvParams {
    ne00: i32,
    ne01: i32,
    ne02: i32,
    nb00: u64,
    nb01: u64,
    nb02: u64,
    nb03: u64,
    ne10: i32,
    ne11: i32,
    ne12: i32,
    nb10: u64,
    nb11: u64,
    nb12: u64,
    nb13: u64,
    ne0: i32,
    ne1: i32,
    r2: i16,
    r3: i16,
    out_f16: i16,
}

#[derive(Debug)]
#[repr(C)]
struct RoutedF32Params {
    k: i32,
    n: i32,
    route_count: i32,
    input_mode: i32,
    weight_expert_stride: u64,
    weight_row_stride: u64,
    input_row_stride: u64,
    output_route_stride: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoutedInputMode {
    TokenRows,
    RouteRows,
}

/// Activation epilogue of the fused routed w1/w3 swiglu (must match
/// routed_swiglu_args in ggml_mm_mv.metal).
#[derive(Debug)]
#[repr(C)]
struct RoutedSwigluParams {
    act_mode: i32,
    has_bias: i32,
    alpha: f32,
    limit: f32,
}

/// Activation of the fused routed w1/w3 pair: plain swiglu silu(g)*u or the
/// clamped gpt-oss variant ((clamp(u)+1) * min(g,limit)*sigmoid(alpha*g)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoutedSwigluAct {
    Plain,
    Clamped { alpha: f32, limit: f32 },
}

impl RoutedSwigluAct {
    fn params(&self, has_bias: bool) -> RoutedSwigluParams {
        match self {
            RoutedSwigluAct::Plain => {
                RoutedSwigluParams { act_mode: 0, has_bias: has_bias as i32, alpha: 0., limit: 0. }
            }
            RoutedSwigluAct::Clamped { alpha, limit } => RoutedSwigluParams {
                act_mode: 1,
                has_bias: has_bias as i32,
                alpha: *alpha,
                limit: *limit,
            },
        }
    }
}

impl From<GemmDispatchParams> for GgmlGemvParams {
    fn from(params: GemmDispatchParams) -> Self {
        assert!(params.a_strides.len() == 3 && params.b_strides.len() == 3);
        let a_el_size = params.dts[0].size_of();

        let quant_b = params.quant_b.and_then(GpuWeightFormat::block_quant);
        let b_el_size = quant_b.map(|f| f.block_bytes()).unwrap_or(params.dts[1].size_of());
        let mut b_strides = params.b_strides;
        if let Some(format) = quant_b {
            b_strides[0] /= format.block_len() as isize;
            b_strides[1] /= format.block_len() as isize;
        };

        // Kernel produced transposed output so we swap the inputs
        GgmlGemvParams {
            ne00: params.k as i32,
            ne01: params.n as i32,
            ne02: params.b_batch as i32,
            nb00: (b_strides[2] as usize * b_el_size) as u64,
            nb01: (b_strides[1] as usize * b_el_size) as u64,
            nb02: (b_strides[0] as usize * b_el_size) as u64,
            nb03: (b_strides[0] as usize * params.b_batch * b_el_size) as u64,
            ne10: params.k as i32,
            ne11: params.m as i32,
            ne12: params.a_batch as i32,
            nb10: (params.a_strides[2] as usize * a_el_size) as u64,
            nb11: (params.a_strides[1] as usize * a_el_size) as u64,
            nb12: (params.a_strides[0] as usize * a_el_size) as u64,
            nb13: (params.a_strides[0] as usize * params.a_batch * a_el_size) as u64,
            ne0: params.n as i32,
            ne1: params.m as i32,
            r2: (params.a_batch / params.b_batch) as i16,
            r3: 1,
            out_f16: (params.dts[0] == F16) as i16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GgmlGemm;

impl fmt::Display for GgmlGemm {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "GgmlGemm")
    }
}

impl GemmKernel for GgmlGemm {
    fn name() -> &'static str {
        "ggml"
    }

    fn supports_broadcast() -> bool {
        true
    }

    fn is_supported_dts(&self, facts: &[TypedFact]) -> bool {
        assert!(facts.len() == 2, "Ggml: Expected 2 inputs for Matmul");

        let regular_types_support = facts.iter().all(|f| f.is_plain())
            && matches!(
                (facts[0].datum_type, facts[1].datum_type),
                (F32, F32) | (F16, F16) | (F32, F16)
            );

        regular_types_support
            || (ggml_quant_of_fact(&facts[1]).is_some()
                && facts[0].is_plain()
                && matches!(facts[0].datum_type, F16 | F32))
    }

    fn output_dt(&self, a_dt: DatumType, _b_dt: DatumType) -> TractResult<DatumType> {
        // Output dtype follows the activation (input[0]).
        Ok(a_dt)
    }

    fn dispatch_eval(
        &self,
        stream: &MetalStream,
        params: GemmDispatchParams,
        a_buffer: &Buffer,
        b_buffer: &Buffer,
        c_buffer: &Buffer,
    ) -> TractResult<()> {
        let (mut a_buffer, mut b_buffer) = (a_buffer, b_buffer);
        // A gemv-shaped problem can reach us in weight-first orientation:
        // A = weights [m rows, k], B = a single activation row [n=1, k]
        // (e.g. qwen3.5 linear-attention in-projections at decode, exported
        // as W @ x). The tiled GEMM kernel wastes 63/64 of each 32x64 tile
        // on it. C [m,1] and C^T [1,m] are byte-identical, so swap the
        // operands and let the bandwidth-bound mat-vec kernel handle it.
        let params = if params.n == 1
            && params.m > 4
            && params.a_batch == 1
            && params.b_batch == 1
            && !params.transpose_a
            && params.transpose_b
            && params.quant_b.is_none()
            && params.dts[0] == params.dts[1]
        {
            std::mem::swap(&mut a_buffer, &mut b_buffer);
            GemmDispatchParams {
                dts: params.dts,
                a_batch: 1,
                b_batch: 1,
                m: 1,
                n: params.m,
                k: params.k,
                transpose_a: false,
                a_offset: params.b_offset,
                transpose_b: true,
                b_offset: params.a_offset,
                quant_b: None,
                c_offset: params.c_offset,
                a_strides: natural_strides(&[1, 1, params.k]),
                b_strides: natural_strides(&[1, params.m, params.k]),
            }
        } else {
            params
        };

        let GemmDispatchParams {
            dts,
            a_batch,
            m,
            k,
            transpose_a,
            a_offset,
            transpose_b,
            b_offset,
            c_offset,
            quant_b,
            ..
        } = params;

        ensure!(!transpose_a && transpose_b);

        // The quantized matrix-vector kernels stay bandwidth-bound (one weight read)
        // for several activation rows, so they beat the tiled GEMM until ~8 rows;
        // the f16/f32 mat-vec kernels are tuned for 4.
        let gemv_max_rows = if quant_b.is_some() { 8 } else { 4 };
        if matches!(dts[0], F32 | F16)
            && (k.is_multiple_of(32))
            && (k >= 64)
            && ((m > gemv_max_rows) || (quant_b.is_some() && a_batch > 1))
        {
            dispatch_metal_ggml_gemm(
                stream, params, a_offset, a_buffer, b_offset, b_buffer, c_buffer, c_offset,
            )?;
        } else {
            dispatch_metal_ggml_gemv(
                stream, params, a_offset, a_buffer, b_offset, b_buffer, c_buffer, c_offset,
            )?;
        }

        Ok(())
    }
}

fn mv_kernel_name_and_dispatch_params(
    params: &GemmDispatchParams,
) -> TractResult<(String, (u64, u64, u64))> {
    if let Some(quant) = params.quant_b {
        ensure!(matches!(params.dts[0], F32 | F16));
        // Activation/output dtype is carried at runtime by GgmlGemvParams::out_f16.
        let (simdgroups, rows) = match quant {
            GpuWeightFormat::Q80 => (4, 2),
            GpuWeightFormat::Q4K => (2, 4),
            GpuWeightFormat::Q6K => (2, 4),
            GpuWeightFormat::Q5K => (2, 2),
            _ => (2, 8),
        };
        Ok((format!("kernel_mul_mv_{}", quant.name()), (32, simdgroups, rows)))
    } else if params.dts[1] == F32 {
        if params.dts[0] == F16 {
            // f32 weights, f16 activations, full-precision f32 output (the
            // MoE router score path; bit-identical to upcasting first).
            ensure!(params.dts[2] == F32);
            Ok(("kernel_mul_mv_f32_f16_of32".to_string(), (32, 1, 4)))
        } else {
            ensure!(params.dts[0] == F32);
            Ok(("kernel_mul_mv_f32_f32".to_string(), (32, 1, 4)))
        }
    } else if params.dts[1] == F16 {
        if params.dts[0] == F32 {
            if (params.m * params.a_batch) < 4 {
                Ok(("kernel_mul_mv_f16_f32_1row".to_string(), (32, 1, 1)))
            } else if (params.k >= 128) && params.k.is_multiple_of(4) && (params.n >= 8) {
                Ok(("kernel_mul_mv_f16_f32_l4".to_string(), (32, 1, params.m as u64)))
            } else {
                Ok(("kernel_mul_mv_f16_f32".to_string(), (32, 1, 4)))
            }
        } else {
            // Never used in practice since we upcast input[0] to f32
            ensure!(params.dts[0] == F16);
            Ok(("kernel_mul_mv_f16_f16".to_string(), (32, 1, 4)))
        }
    } else {
        bail!("Unsupported dtype combination for GGML gemv: dts={:?}", params.dts);
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_metal_ggml_gemv(
    stream: &MetalStream,
    params: GemmDispatchParams,
    a_offset: usize,
    a_buffer: &Buffer,
    b_offset: usize,
    b_buffer: &Buffer,
    output: &Buffer,
    output_offset: usize,
) -> TractResult<()> {
    let (name, (nth0, nth1, nrows)) = mv_kernel_name_and_dispatch_params(&params)?;
    let pipeline = stream.load_pipeline(LibraryName::Ggml, &name)?;

    let ggml_params: GgmlGemvParams = params.clone().into();
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_bytes(
            0,
            std::mem::size_of::<GgmlGemvParams>() as u64,
            &ggml_params as *const _ as *const _,
        );

        // Kernel produced transposed output so we swap the inputs
        encoder.set_buffer(1, Some(b_buffer), b_offset as NSUInteger);
        encoder.set_buffer(2, Some(a_buffer), a_offset as NSUInteger);
        encoder.set_buffer(3, Some(output), output_offset as NSUInteger);

        let grid_size = if params.quant_b.is_none() {
            MTLSize {
                width: params.n as u64,
                height: (params.m as u64).div_ceil(nrows),
                depth: /* batch_size_out */ params.a_batch as u64,
            }
        } else {
            MTLSize {
                width: (params.n as u64).div_ceil(nrows),
                height: params.m as u64,
                depth: /* batch_size_out */ params.a_batch as u64,
            }
        };
        let group_size = MTLSize { width: nth0, height: nth1, depth: 1 };

        encoder.dispatch_thread_groups(grid_size, group_size);
    });

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_metal_ggml_gemm(
    stream: &MetalStream,
    params: GemmDispatchParams,
    a_offset: usize,
    a_buffer: &Buffer,
    b_offset: usize,
    b_buffer: &Buffer,
    output: &Buffer,
    output_offset: usize,
) -> TractResult<()> {
    let GemmDispatchParams { dts, quant_b, .. } = params;

    ensure!((matches!(dts[1], F32 | F16) || quant_b.is_some()) && matches!(dts[0], F32 | F16));

    // The GEMM is templated on both weight (i1) and activation/output (i2)
    // dtype: a single fat runtime-branched kernel regressed prefill and PSO
    // load on apple-m1-max (the dead f16-output path inflates the f32 kernel's
    // footprint), so each combination gets its own specialized kernel.
    let i1_tname =
        if let Some(quant) = quant_b { quant.name() } else { DeviceTensor::tname(dts[1])? };
    let i2_tname = DeviceTensor::tname(dts[0])?;

    let name = format!("kernel_mul_mm_{i1_tname}_{i2_tname}");
    let pipeline = stream.load_pipeline(LibraryName::Ggml, &name)?;

    let ggml_params: GgmlGemmParams = params.clone().into();
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_bytes(
            0,
            std::mem::size_of::<GgmlGemmParams>() as u64,
            &ggml_params as *const _ as *const _,
        );

        // Kernel produced transposed output so we swap the inputs
        encoder.set_buffer(1, Some(b_buffer), b_offset as NSUInteger);
        encoder.set_buffer(2, Some(a_buffer), a_offset as NSUInteger);
        encoder.set_buffer(3, Some(output), output_offset as NSUInteger);

        let grid_size = MTLSize {
            width: (params.m as u64).div_ceil(32),
            height: (params.n as u64).div_ceil(64),
            depth: /* batch_size_out */ params.a_batch as u64,
        };
        let group_size = MTLSize { width: 128, height: 1, depth: 1 };

        let weight_tile_bytes = if half_weight_tiles(quant_b, dts[0]) { 4096 } else { 8192 };
        encoder.set_threadgroup_memory_length(0, weight_tile_bytes + 4096);
        encoder.dispatch_thread_groups(grid_size, group_size);
    });

    Ok(())
}

/// Whether the GEMM stages the weights in f16 tiles: always with f16 activations, and with
/// f32 activations for the plain formats and Q4_0 / Q2_0_T (precision policy L1).
fn half_weight_tiles(quant: Option<GpuWeightFormat>, activations: DatumType) -> bool {
    activations == F16
        || matches!(
            quant,
            None | Some(
                GpuWeightFormat::Q40
                    | GpuWeightFormat::Q20T
                    | GpuWeightFormat::F16
                    | GpuWeightFormat::BF16
                    | GpuWeightFormat::F32
            )
        )
}

/// Computes router scores with f32 products and accumulation for every token count.
/// Inputs are dense rank-2 f16/f32 activations and f32 weights; output is f32.
pub(crate) fn dispatch_router_scores(
    stream: &MetalStream,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    ensure!(input.rank() == 2 && weights.rank() == 2 && output.rank() == 2);
    ensure!(matches!(input.datum_type(), F16 | F32));
    ensure!(weights.datum_type() == F32 && output.datum_type() == F32);
    ensure!(input.shape()[1] == weights.shape()[1]);
    ensure!(output.shape() == [input.shape()[0], weights.shape()[0]]);
    if output.len() == 0 {
        return Ok(());
    }
    let _retained = stream.retain_for_dispatch(&[input, weights, output]);
    let dispatches = GemmDispatchParams::compute_dispatches_params::<GgmlGemm>(
        [input.datum_type(), weights.datum_type(), output.datum_type()],
        input.buffer_offset(),
        input.shape(),
        false,
        weights.buffer_offset(),
        weights.shape(),
        true,
        None,
        output.buffer_offset(),
        output.shape(),
    )?;
    for params in dispatches {
        dispatch_metal_ggml_gemv(
            stream,
            params.clone(),
            params.a_offset,
            get_metal_buffer(input),
            params.b_offset,
            get_metal_buffer(weights),
            get_metal_buffer(output),
            params.c_offset,
        )?;
    }
    Ok(())
}

/// Metal's routed strategies: the expert-grouped tiled matmul, from 3 routes per expert for
/// Q4_0, 2 for Q2_0_T and 1 for the plain formats, whose GEMV is slowest; no grouped GEMV.
const METAL_ROUTED_TUNING: RoutedTuning = RoutedTuning {
    tiled_min_per_expert: |format| {
        Some(match format {
            GpuWeightFormat::Q40 => 3,
            GpuWeightFormat::Q20T => 2,
            GpuWeightFormat::F16 | GpuWeightFormat::BF16 | GpuWeightFormat::F32 => 1,
            GpuWeightFormat::Q80
            | GpuWeightFormat::Q4K
            | GpuWeightFormat::Q5K
            | GpuWeightFormat::Q6K => unreachable!("no Metal routed kernels for {format:?}"),
        })
    },
    tiled_chunk: 32,
    grouped_min_per_expert: |_| None,
    grouped_chunk: 0,
    sorted_max_experts: 256,
    sorted_k_multiple: 32,
};

/// How the routed kernels read one expert weight format.
struct RoutedWeights {
    format: GpuWeightFormat,
    /// Suffix of the format's routed kernels.
    name: &'static str,
    /// Bytes of one `[k]` weight row.
    row_bytes: usize,
    /// Block-quantized, read by the per-format block GEMVs, fused pair included.
    block: bool,
    /// Threadgroup memory of the grouped matmul: the weight tile, f32 for f32
    /// weights and f16 otherwise, then the f32 activation tile.
    mm_shared_bytes: u64,
}

/// How the routed kernels read `format` with `k` weights per row; plain weights need `k` a
/// multiple of 4.
/// The routed GEMM stages f32 and bf16 weights in f32 tiles: half tiles would overflow bf16.
fn float_tiles(format: GpuWeightFormat) -> bool {
    matches!(format, GpuWeightFormat::F32 | GpuWeightFormat::BF16)
}

fn routed_weights_of(format: GpuWeightFormat, k: usize) -> Option<RoutedWeights> {
    match format {
        GpuWeightFormat::Q40
        | GpuWeightFormat::Q20T
        | GpuWeightFormat::F16
        | GpuWeightFormat::F32 => {}
        GpuWeightFormat::BF16 if crate::metal_supports_bf16() => {}
        GpuWeightFormat::BF16 => return None,
        GpuWeightFormat::Q80
        | GpuWeightFormat::Q4K
        | GpuWeightFormat::Q5K
        | GpuWeightFormat::Q6K => return None,
    }
    let row_bytes = match format.block_quant() {
        Some(bq) => k / bq.block_len() * bq.block_bytes(),
        None if !k.is_multiple_of(4) => return None,
        None => k * if format == GpuWeightFormat::F32 { 4 } else { 2 },
    };
    Some(RoutedWeights {
        format,
        name: format.name(),
        row_bytes,
        block: format.block_quant().is_some(),
        mm_shared_bytes: if float_tiles(format) { 12288 } else { 8192 },
    })
}

fn routed_weights(weights: &DeviceTensor) -> TractResult<RoutedWeights> {
    ensure!(
        weights.rank() == 3,
        "routed weights must be [experts, n, k], got {:?}",
        weights.shape()
    );
    let k = weights.shape()[2];
    let block =
        [&Q4_0 as &dyn BlockQuant, &Q2_0_T].into_iter().find_map(|f| get_quant_fact(weights, f));
    let format = match block {
        Some(fact) => GpuWeightFormat::of_block_quant_fact(&fact),
        None => GpuWeightFormat::of(&WeightType::Plain(weights.datum_type())),
    };
    format
        .and_then(|format| routed_weights_of(format, k))
        .with_context(|| format!("no routed kernel for weights {weights:?}"))
}

/// Whether the routed kernels read expert weights of this fact, `[E, N, K]`: any
/// [`GpuWeightFormat`], with K a multiple of 4 for plain weights.
pub fn routed_weights_supported(fact: &TypedFact) -> bool {
    let Some(k) = fact.shape.as_concrete().filter(|s| s.len() == 3).map(|s| s[2]) else {
        return false;
    };
    GpuWeightFormat::of_fact(fact).is_some_and(|format| routed_weights_of(format, k).is_some())
}

/// Whether the routed fused pair kernel reads expert weights of this fact.
pub fn routed_pair_supported(weights: &DeviceTensor) -> bool {
    routed_weights(weights).is_ok_and(|w| w.block)
}

pub fn eval_routed_f32(
    stream: &MetalStream,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    route_token_ids: &DeviceTensor,
    route_expert_ids: &DeviceTensor,
    input_mode: RoutedInputMode,
) -> TractResult<DeviceTensor> {
    ensure!(route_token_ids.rank() == 1);
    let routes = route_token_ids.shape()[0];
    ensure!(weights.rank() == 3);
    let n = weights.shape()[1];
    let output = DeviceTensor::uninitialized_dt(F32, &[routes, n])?;
    dispatch_routed_f32(
        stream,
        input,
        weights,
        route_token_ids,
        route_expert_ids,
        input_mode,
        &output,
    )?;
    stream.wait_until_completed()?;
    Ok(output)
}

/// Routed projection: `output[r] = weights[expert_ids[r]] · input[row of r]`, f32 activations
/// and output, weights in any format [`routed_weights_supported`] takes.
pub fn dispatch_routed_f32(
    stream: &MetalStream,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    route_token_ids: &DeviceTensor,
    route_expert_ids: &DeviceTensor,
    input_mode: RoutedInputMode,
    output: &DeviceTensor,
) -> TractResult<()> {
    let _retained =
        stream.retain_for_dispatch(&[input, weights, route_token_ids, route_expert_ids, output]);

    ensure!(input.rank() == 2, "routed input must be [rows,k], got {:?}", input.shape());
    ensure!(input.datum_type() == F32, "routed input must be f32");
    ensure!(
        route_token_ids.rank() == 1 && route_expert_ids.rank() == 1,
        "routed route ids must be rank-1"
    );
    ensure!(
        route_token_ids.datum_type() == i64::datum_type()
            && route_expert_ids.datum_type() == i64::datum_type(),
        "routed route ids must be i64"
    );
    ensure!(route_token_ids.shape() == route_expert_ids.shape());
    let format = routed_weights(weights)?;
    ensure!(output.rank() == 2 && output.datum_type() == F32);

    let route_count = route_token_ids.shape()[0];
    let n = weights.shape()[1];
    let k = weights.shape()[2];
    ensure!(input.shape()[1] == k, "input k {} != weight k {k}", input.shape()[1]);
    ensure!(output.shape() == [route_count, n]);
    if input_mode == RoutedInputMode::RouteRows {
        ensure!(
            input.shape()[0] == route_count,
            "route-row input has {} rows but route metadata has {route_count}",
            input.shape()[0]
        );
    }
    if route_count == 0 || n == 0 {
        return Ok(());
    }

    let weight_row_stride = format.row_bytes;
    let weight_expert_stride = n * weight_row_stride;
    let input_row_stride = input.strides()[0] as usize * input.datum_type().size_of();
    let output_route_stride = output.strides()[0] as usize * output.datum_type().size_of();

    let params = RoutedF32Params {
        k: k as i32,
        n: n as i32,
        route_count: route_count as i32,
        input_mode: match input_mode {
            RoutedInputMode::TokenRows => 0,
            RoutedInputMode::RouteRows => 1,
        },
        weight_expert_stride: weight_expert_stride as u64,
        weight_row_stride: weight_row_stride as u64,
        input_row_stride: input_row_stride as u64,
        output_route_stride: output_route_stride as u64,
    };

    let n_experts = weights.shape()[0];
    if METAL_ROUTED_TUNING.strategy(route_count, n_experts, k, format.format)
        != RoutedStrategy::PerRoute
    {
        // Worst case every expert has a ragged tail chunk.
        let max_chunks = route_count.div_ceil(32) + n_experts;
        let offsets = DeviceTensor::uninitialized_dt(u32::datum_type(), &[n_experts + 1])?;
        let sorted = DeviceTensor::uninitialized_dt(u32::datum_type(), &[route_count])?;
        let chunks = DeviceTensor::uninitialized_dt(u32::datum_type(), &[3 * max_chunks])?;
        let _routes_retained = stream.retain_for_dispatch(&[&offsets, &sorted, &chunks]);
        let sort = stream.load_pipeline(LibraryName::Ggml, "route_sort_by_expert")?;
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            encoder.set_compute_pipeline_state(&sort);
            encoder.set_metal_tensor(0, route_expert_ids, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(1, &offsets, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(2, &sorted, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(3, &chunks, crate::mtl::MTLResourceUsage::Write);
            encoder.set_slice(4, &[route_count as u32]);
            encoder.set_slice(5, &[n_experts as u32]);
            encoder.set_slice(6, &[max_chunks as u32]);
            let grid = MTLSize { width: 1, height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        // Gather activations into expert-sorted order, run the
        // simdgroup-matrix tiled mm per 32-route chunk, scatter results back
        // to route order. Two f32 staging buffers, trivial next to the
        // matmul itself.
        let a_sorted = DeviceTensor::uninitialized_dt(f32::datum_type(), &[route_count, k])?;
        let c_sorted = DeviceTensor::uninitialized_dt(f32::datum_type(), &[route_count, n])?;
        let _staging_retained = stream.retain_for_dispatch(&[&a_sorted, &c_sorted]);
        let gather = stream.load_pipeline(LibraryName::Ggml, "routed_gather_rows_f32")?;
        let scatter = stream.load_pipeline(LibraryName::Ggml, "routed_scatter_rows_f32")?;
        let mm = stream
            .load_pipeline(LibraryName::Ggml, &format!("kernel_routed_mm_{}", format.name))?;
        let set_args = |encoder: &crate::mtl::ComputeCommandEncoderRef| {
            encoder.set_bytes(
                0,
                std::mem::size_of::<RoutedF32Params>() as u64,
                &params as *const _ as *const _,
            );
        };
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            set_args(encoder);
            encoder.set_compute_pipeline_state(&gather);
            encoder.set_buffer(1, Some(get_metal_buffer(input)), input.buffer_offset::<u64>());
            encoder.set_metal_tensor(2, &a_sorted, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(3, &sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_buffer(
                4,
                Some(get_metal_buffer(route_token_ids)),
                route_token_ids.buffer_offset::<u64>(),
            );
            // one thread per 4 elements (vectorized gather)
            let total = (route_count * k.div_ceil(4)) as u64;
            let grid = MTLSize { width: total.div_ceil(256), height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        command_buffer.encode(|encoder| {
            set_args(encoder);
            encoder.set_compute_pipeline_state(&mm);
            encoder.set_buffer(1, Some(get_metal_buffer(weights)), weights.buffer_offset::<u64>());
            encoder.set_metal_tensor(2, &a_sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(3, &chunks, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(4, &c_sorted, crate::mtl::MTLResourceUsage::Write);
            encoder.set_threadgroup_memory_length(0, format.mm_shared_bytes);
            let grid =
                MTLSize { width: max_chunks as u64, height: (n as u64).div_ceil(64), depth: 1 };
            let group = MTLSize { width: 128, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        command_buffer.encode(|encoder| {
            set_args(encoder);
            encoder.set_compute_pipeline_state(&scatter);
            encoder.set_metal_tensor(1, &c_sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_buffer(2, Some(get_metal_buffer(output)), output.buffer_offset::<u64>());
            encoder.set_metal_tensor(3, &sorted, crate::mtl::MTLResourceUsage::Read);
            // one thread per 4 elements (vectorized scatter)
            let total = (route_count * n.div_ceil(4)) as u64;
            let grid = MTLSize { width: total.div_ceil(256), height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        return Ok(());
    }

    let pipeline =
        stream.load_pipeline(LibraryName::Ggml, &format!("kernel_routed_mv_{}", format.name))?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_bytes(
            0,
            std::mem::size_of::<RoutedF32Params>() as u64,
            &params as *const _ as *const _,
        );
        encoder.set_buffer(1, Some(get_metal_buffer(weights)), weights.buffer_offset::<u64>());
        encoder.set_buffer(2, Some(get_metal_buffer(input)), input.buffer_offset::<u64>());
        encoder.set_buffer(
            3,
            Some(get_metal_buffer(route_token_ids)),
            route_token_ids.buffer_offset::<u64>(),
        );
        encoder.set_buffer(
            4,
            Some(get_metal_buffer(route_expert_ids)),
            route_expert_ids.buffer_offset::<u64>(),
        );
        encoder.set_buffer(5, Some(get_metal_buffer(output)), output.buffer_offset::<u64>());

        let grid_size =
            MTLSize { width: (n as u64).div_ceil(8), height: route_count as u64, depth: 1 };
        let group_size = MTLSize { width: 8, height: 8, depth: 1 };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}

/// Fused routed expert up-projection: one pass computes g = w1 x (+bias1),
/// u = w3 x (+bias3) and writes act(g, u). Decode-sized route lists run a
/// single gemv-pair dispatch; prefill-sized lists share ONE expert sort and
/// ONE activation gather between the two tiled matmuls, and the scatter
/// applies bias + activation on the way out (replacing 2x(sort, gather,
/// scatter) + bias adds + activation dispatches of the unfused lowering).
#[allow(clippy::too_many_arguments)]
pub fn dispatch_routed_swiglu_f32(
    stream: &MetalStream,
    input: &DeviceTensor,
    w1: &DeviceTensor,
    w3: &DeviceTensor,
    biases: Option<(&DeviceTensor, &DeviceTensor)>,
    route_token_ids: &DeviceTensor,
    route_expert_ids: &DeviceTensor,
    input_mode: RoutedInputMode,
    act: RoutedSwigluAct,
    output: &DeviceTensor,
) -> TractResult<()> {
    let _retained =
        stream.retain_for_dispatch(&[input, w1, w3, route_token_ids, route_expert_ids, output]);
    let _biases_retained = biases.map(|(b1, b3)| stream.retain_for_dispatch(&[b1, b3]));

    ensure!(input.rank() == 2, "routed swiglu input must be [rows,k], got {:?}", input.shape());
    ensure!(matches!(input.datum_type(), F32 | F16), "routed swiglu input must be f32 or f16");
    ensure!(
        route_token_ids.rank() == 1
            && route_expert_ids.rank() == 1
            && route_token_ids.datum_type() == i64::datum_type()
            && route_expert_ids.datum_type() == i64::datum_type()
            && route_token_ids.shape() == route_expert_ids.shape()
    );
    let format = routed_weights(w1)?;
    ensure!(format.block, "routed swiglu pair takes block-quantized weights");
    ensure!(routed_weights(w3)?.name == format.name, "w1/w3 must share their format");
    ensure!(w1.shape() == w3.shape(), "w1/w3 must share [experts,n,k]");
    ensure!(output.rank() == 2 && output.datum_type() == F32);

    let route_count = route_token_ids.shape()[0];
    let n_experts = w1.shape()[0];
    let n = w1.shape()[1];
    let k = w1.shape()[2];
    ensure!(input.shape()[1] == k);
    ensure!(output.shape() == [route_count, n]);
    if let Some((b1, b3)) = biases {
        for b in [b1, b3] {
            ensure!(
                b.datum_type() == F32 && b.shape() == [n_experts, n],
                "routed swiglu bias must be f32 [experts,n], got {:?}",
                b.shape()
            );
        }
    }
    if input_mode == RoutedInputMode::RouteRows {
        ensure!(input.shape()[0] == route_count);
    }
    if route_count == 0 || n == 0 {
        return Ok(());
    }

    let weight_row_stride = format.row_bytes;
    let params = RoutedF32Params {
        k: k as i32,
        n: n as i32,
        route_count: route_count as i32,
        input_mode: match input_mode {
            RoutedInputMode::TokenRows => 0,
            RoutedInputMode::RouteRows => 1,
        },
        weight_expert_stride: (n * weight_row_stride) as u64,
        weight_row_stride: weight_row_stride as u64,
        input_row_stride: (input.strides()[0] as usize * input.datum_type().size_of()) as u64,
        output_route_stride: (output.strides()[0] as usize * output.datum_type().size_of()) as u64,
    };
    let sparams = act.params(biases.is_some());
    // Unused bias bind points fall back to w1 (the kernel never reads them
    // when has_bias == 0).
    let (b1_buf, b1_off, b3_buf, b3_off) = match biases {
        Some((b1, b3)) => (
            get_metal_buffer(b1),
            b1.buffer_offset::<u64>(),
            get_metal_buffer(b3),
            b3.buffer_offset::<u64>(),
        ),
        None => (
            get_metal_buffer(w1),
            w1.buffer_offset::<u64>(),
            get_metal_buffer(w1),
            w1.buffer_offset::<u64>(),
        ),
    };

    if METAL_ROUTED_TUNING.strategy(route_count, n_experts, k, format.format)
        != RoutedStrategy::PerRoute
    {
        // Same grouped machinery as dispatch_routed_f32, with the sort
        // and gather shared between the two matmuls.
        let max_chunks = route_count.div_ceil(32) + n_experts;
        let offsets = DeviceTensor::uninitialized_dt(u32::datum_type(), &[n_experts + 1])?;
        let sorted = DeviceTensor::uninitialized_dt(u32::datum_type(), &[route_count])?;
        let chunks = DeviceTensor::uninitialized_dt(u32::datum_type(), &[3 * max_chunks])?;
        let a_sorted = DeviceTensor::uninitialized_dt(f32::datum_type(), &[route_count, k])?;
        let c1_sorted = DeviceTensor::uninitialized_dt(f32::datum_type(), &[route_count, n])?;
        let c3_sorted = DeviceTensor::uninitialized_dt(f32::datum_type(), &[route_count, n])?;
        let _staging_retained = stream
            .retain_for_dispatch(&[&offsets, &sorted, &chunks, &a_sorted, &c1_sorted, &c3_sorted]);
        let sort = stream.load_pipeline(LibraryName::Ggml, "route_sort_by_expert")?;
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            encoder.set_compute_pipeline_state(&sort);
            encoder.set_metal_tensor(0, route_expert_ids, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(1, &offsets, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(2, &sorted, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(3, &chunks, crate::mtl::MTLResourceUsage::Write);
            encoder.set_slice(4, &[route_count as u32]);
            encoder.set_slice(5, &[n_experts as u32]);
            encoder.set_slice(6, &[max_chunks as u32]);
            let grid = MTLSize { width: 1, height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        let set_args = |encoder: &crate::mtl::ComputeCommandEncoderRef| {
            encoder.set_bytes(
                0,
                std::mem::size_of::<RoutedF32Params>() as u64,
                &params as *const _ as *const _,
            );
        };
        // The gather stages activations as f32 whatever the input dtype (the
        // f16 variant converts exactly), so both mms and the scatter below
        // are dtype-blind.
        let gather_name = if input.datum_type() == F16 {
            "routed_gather_rows_f16x"
        } else {
            "routed_gather_rows_f32"
        };
        let gather = stream.load_pipeline(LibraryName::Ggml, gather_name)?;
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            set_args(encoder);
            encoder.set_compute_pipeline_state(&gather);
            encoder.set_buffer(1, Some(get_metal_buffer(input)), input.buffer_offset::<u64>());
            encoder.set_metal_tensor(2, &a_sorted, crate::mtl::MTLResourceUsage::Write);
            encoder.set_metal_tensor(3, &sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_buffer(
                4,
                Some(get_metal_buffer(route_token_ids)),
                route_token_ids.buffer_offset::<u64>(),
            );
            // one thread per 4 elements (vectorized gather)
            let total = (route_count * k.div_ceil(4)) as u64;
            let grid = MTLSize { width: total.div_ceil(256), height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        let mm = stream
            .load_pipeline(LibraryName::Ggml, &format!("kernel_routed_mm_{}", format.name))?;
        for (w, c_sorted) in [(w1, &c1_sorted), (w3, &c3_sorted)] {
            let command_buffer = stream.command_buffer();
            command_buffer.encode(|encoder| {
                set_args(encoder);
                encoder.set_compute_pipeline_state(&mm);
                encoder.set_buffer(1, Some(get_metal_buffer(w)), w.buffer_offset::<u64>());
                encoder.set_metal_tensor(2, &a_sorted, crate::mtl::MTLResourceUsage::Read);
                encoder.set_metal_tensor(3, &chunks, crate::mtl::MTLResourceUsage::Read);
                encoder.set_metal_tensor(4, c_sorted, crate::mtl::MTLResourceUsage::Write);
                encoder.set_threadgroup_memory_length(0, format.mm_shared_bytes);
                let grid =
                    MTLSize { width: max_chunks as u64, height: (n as u64).div_ceil(64), depth: 1 };
                let group = MTLSize { width: 128, height: 1, depth: 1 };
                encoder.dispatch_thread_groups(grid, group);
            });
        }
        let scatter = stream.load_pipeline(LibraryName::Ggml, "routed_swiglu_scatter_f32")?;
        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            set_args(encoder);
            encoder.set_bytes(
                1,
                std::mem::size_of::<RoutedSwigluParams>() as u64,
                &sparams as *const _ as *const _,
            );
            encoder.set_compute_pipeline_state(&scatter);
            encoder.set_metal_tensor(2, &c1_sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(3, &c3_sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(4, &sorted, crate::mtl::MTLResourceUsage::Read);
            encoder.set_buffer(
                5,
                Some(get_metal_buffer(route_expert_ids)),
                route_expert_ids.buffer_offset::<u64>(),
            );
            encoder.set_buffer(6, Some(b1_buf), b1_off as NSUInteger);
            encoder.set_buffer(7, Some(b3_buf), b3_off as NSUInteger);
            encoder.set_buffer(8, Some(get_metal_buffer(output)), output.buffer_offset::<u64>());
            // one thread per 4 elements (vectorized swiglu scatter)
            let total = (route_count * n.div_ceil(4)) as u64;
            let grid = MTLSize { width: total.div_ceil(256), height: 1, depth: 1 };
            let group = MTLSize { width: 256, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid, group);
        });
        return Ok(());
    }

    let input_name = if input.datum_type() == F16 { "f16x_f32" } else { "f32" };
    let gemv_name = format!("kernel_routed_swiglu_{}_{input_name}", format.name);
    let pipeline = stream.load_pipeline(LibraryName::Ggml, &gemv_name)?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_bytes(
            0,
            std::mem::size_of::<RoutedF32Params>() as u64,
            &params as *const _ as *const _,
        );
        encoder.set_bytes(
            1,
            std::mem::size_of::<RoutedSwigluParams>() as u64,
            &sparams as *const _ as *const _,
        );
        encoder.set_buffer(2, Some(get_metal_buffer(w1)), w1.buffer_offset::<u64>());
        encoder.set_buffer(3, Some(get_metal_buffer(w3)), w3.buffer_offset::<u64>());
        encoder.set_buffer(4, Some(get_metal_buffer(input)), input.buffer_offset::<u64>());
        encoder.set_buffer(
            5,
            Some(get_metal_buffer(route_token_ids)),
            route_token_ids.buffer_offset::<u64>(),
        );
        encoder.set_buffer(
            6,
            Some(get_metal_buffer(route_expert_ids)),
            route_expert_ids.buffer_offset::<u64>(),
        );
        encoder.set_buffer(7, Some(b1_buf), b1_off as NSUInteger);
        encoder.set_buffer(8, Some(b3_buf), b3_off as NSUInteger);
        encoder.set_buffer(9, Some(get_metal_buffer(output)), output.buffer_offset::<u64>());

        let grid_size =
            MTLSize { width: (n as u64).div_ceil(8), height: route_count as u64, depth: 1 };
        let group_size = MTLSize { width: 8, height: 8, depth: 1 };
        encoder.dispatch_thread_groups(grid_size, group_size);
    });
    Ok(())
}
#[cfg(test)]
mod tests {
    use crate::utils::with_borrowed_metal_stream;

    use std::any::TypeId;

    use num_traits::Float;
    use tract_core::ops::array::MultiBroadcastTo;
    use tract_core::ops::cast::Cast;
    use tract_core::ops::einsum::prefix_matmul::PrefixMatMul;
    use tract_linalg::block_quant::{BlockQuant, BlockQuantStorage, Q4_0};

    use super::*;
    use crate::kernels::matmul::GemmImpl;
    use crate::kernels::matmul::tests::run_mmm_test_case;
    use tract_gpu::tensor::IntoDevice;
    use tract_ndarray::{Ix2, Ix3};

    #[test]
    fn test_ggml_compilation() -> TractResult<()> {
        crate::utils::with_borrowed_metal_stream(|stream| stream.load_library(LibraryName::Ggml))?;
        Ok(())
    }

    #[test]
    fn test_mat_mul() -> TractResult<()> {
        run_mmm_test_case::<GgmlGemm>((1, 5, 64, 2), false, true, F32, F32)?;
        run_mmm_test_case::<GgmlGemm>((2, 8, 64, 2), false, true, F32, F32)?;
        run_mmm_test_case::<GgmlGemm>((1, 5, 64, 2), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((3, 8, 64, 200), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((10, 25, 512, 320), false, true, F32, F16)?;
        Ok(())
    }

    #[test]
    fn test_mat_vec() -> TractResult<()> {
        // f32_f32
        run_mmm_test_case::<GgmlGemm>((1, 8, 32, 3), false, true, F32, F32)?;
        run_mmm_test_case::<GgmlGemm>((1, 4, 61, 2), false, true, F32, F32)?;
        run_mmm_test_case::<GgmlGemm>((2, 4, 128, 8), false, true, F32, F32)?;

        // f16_f32_1row
        run_mmm_test_case::<GgmlGemm>((1, 1, 32, 2), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((1, 3, 62, 2), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((1, 3, 2, 9), false, true, F32, F16)?;

        // f16_f32_L4
        run_mmm_test_case::<GgmlGemm>((2, 2, 128, 8), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((4, 4, 156, 30), false, true, F32, F16)?;

        // f16_f32
        run_mmm_test_case::<GgmlGemm>((1, 4, 32, 2), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((1, 4, 61, 2), false, true, F32, F16)?;
        run_mmm_test_case::<GgmlGemm>((4, 4, 128, 7), false, true, F32, F16)?;

        // f16_f16
        run_mmm_test_case::<GgmlGemm>((1, 1, 2, 1), false, true, F16, F16)?;
        run_mmm_test_case::<GgmlGemm>((1, 4, 61, 2), false, true, F16, F16)?;
        run_mmm_test_case::<GgmlGemm>((2, 16, 128, 9), false, true, F16, F16)?;
        Ok(())
    }

    fn reference(a: Tensor, b: Tensor) -> TractResult<Tensor> {
        let batch = b.shape()[0];
        let batch_ratio = a.shape()[0] / batch;
        let matmul = PrefixMatMul {
            transpose_a: false,
            transpose_b: true,
            transpose_c: false,
            compute_dt: Some(DatumType::F32),
        };

        let mut model = TypedModel::default();

        let lhs = model.add_source("lhs", TypedFact::shape_and_dt_of(&a))?;
        let mut rhs = model.add_source("rhs", TypedFact::shape_and_dt_of(&b))?;

        if b.datum_type() == DatumType::F16 {
            rhs = model.wire_node("cast", Cast { to: DatumType::F32 }, &[rhs])?[0];
        }
        if batch_ratio > 1 {
            let add_axis_out = model.wire_node("add_axis", AxisOp::Add(1), &[rhs])?[0];
            let mut broadcast_shape = b.shape().to_vec();

            broadcast_shape.insert(1, batch_ratio);
            let broadcast_out = model.wire_node(
                "broadcast",
                MultiBroadcastTo { shape: ShapeFact::from_dims(broadcast_shape) },
                &[add_axis_out],
            )?[0];
            rhs = model.wire_node(
                "reshape",
                AxisOp::Reshape(
                    0,
                    tvec![batch.into(), batch_ratio.into()],
                    tvec![(batch * batch_ratio).into()],
                ),
                &[broadcast_out],
            )?[0]
        }
        let output = model.wire_node("matmul", matmul, &[lhs, rhs])?;

        model.select_output_outlets(&output)?;
        model = model.into_decluttered()?;
        let mut output =
            DefaultRuntime.prepare(model)?.run(tvec!(a.into_tvalue(), b.into_tvalue()))?;
        Ok(output.remove(0).into_tensor())
    }

    fn run_ggml_mat_mul_test<F: Datum + Float>(
        batch: usize,
        broadcast_ratio: usize,
        m: usize,
        k: usize,
        n: usize,
        q4_0: bool,
    ) -> TractResult<()>
    where
        f32: From<F>,
    {
        with_borrowed_metal_stream(|stream| {
            let a_shape = [batch * broadcast_ratio, m, k];
            let b_shape = [batch, n, k];

            let a_data = (0..batch * broadcast_ratio * k * m)
                .map(|f| f as f32 / (batch * broadcast_ratio * m * k) as f32)
                .collect::<Vec<_>>();

            let a = Tensor::from_shape(&a_shape, &a_data)?;

            let b_data = (0..batch * n * k)
                .map(|f| F::from(f).unwrap() / F::from(batch * n * k).unwrap())
                .collect::<Vec<_>>();

            let (ref_b, metal_b) = if q4_0 {
                ensure!(TypeId::of::<F>() == TypeId::of::<f32>());
                let b_data: Vec<f32> = b_data.into_iter().map(|x| x.into()).collect();
                let b_tensor =
                    Q4_0.simulate_precision_loss(Tensor::from_shape(&b_shape, &b_data)?, 2)?;

                ensure!(k.is_multiple_of(32));
                let b_q4_0_tensor = BlockQuantStorage::new(
                    Box::new(Q4_0),
                    batch * n,
                    k,
                    Arc::new(Q4_0.quant_f32(&b_data)?),
                )?
                .into_tensor_with_shape(f32::datum_type(), &[batch, n, k]);
                (b_tensor, b_q4_0_tensor)
            } else {
                let b_tensor = Tensor::from_shape(&b_shape, &b_data)?;
                (b_tensor.clone(), b_tensor)
            };

            let metal_output = GemmImpl::<GgmlGemm>::new(false, true).eval(
                stream,
                &a.clone().into_device()?,
                &metal_b.clone().into_device()?,
            )?;
            let output = reference(a, ref_b)?;
            metal_output.to_host()?.close_enough(&output, Approximation::Approximate)?;
            Ok(())
        })
    }

    fn q4_0_weights_tensor(shape: &[usize], data: &[f32]) -> TractResult<Tensor> {
        let k = *shape.last().context("Q4_0 tensor has no last axis")?;
        ensure!(k.is_multiple_of(Q4_0.block_len()));
        let rows = shape[..shape.len() - 1].iter().product::<usize>();
        Ok(BlockQuantStorage::new(Box::new(Q4_0), rows, k, Arc::new(Q4_0.quant_f32(data)?))?
            .into_tensor_with_shape(f32::datum_type(), shape))
    }

    fn routed_q4_0_reference(
        input: &Tensor,
        weights: &Tensor,
        route_token_ids: &[i64],
        route_expert_ids: &[i64],
        input_mode: RoutedInputMode,
    ) -> TractResult<Tensor> {
        let input = input.to_plain_array_view::<f32>()?.into_dimensionality::<Ix2>()?;
        let weights = weights.to_plain_array_view::<f32>()?.into_dimensionality::<Ix3>()?;
        let routes = route_token_ids.len();
        let n = weights.shape()[1];
        let k = weights.shape()[2];
        let mut output = tract_ndarray::Array2::<f32>::zeros((routes, n));
        for route in 0..routes {
            let input_row = match input_mode {
                RoutedInputMode::TokenRows => route_token_ids[route] as usize,
                RoutedInputMode::RouteRows => route,
            };
            let expert = route_expert_ids[route] as usize;
            for out in 0..n {
                let mut sum = 0.0f32;
                for kk in 0..k {
                    sum += input[[input_row, kk]] * weights[[expert, out, kk]];
                }
                output[[route, out]] = sum;
            }
        }
        Ok(output.into_tensor())
    }

    fn run_routed_q4_0_case(input_mode: RoutedInputMode) -> TractResult<()> {
        with_borrowed_metal_stream(|stream| {
            let experts = 3;
            let tokens = 5;
            let routes = 6;
            let n = 17;
            let k = 64;
            let input_rows = match input_mode {
                RoutedInputMode::TokenRows => tokens,
                RoutedInputMode::RouteRows => routes,
            };
            let input_data = (0..input_rows * k)
                .map(|i| ((i * 13 % 97) as f32 - 48.0) / 64.0)
                .collect::<Vec<_>>();
            let weight_data = (0..experts * n * k)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) / 80.0)
                .collect::<Vec<_>>();
            let route_token_ids = match input_mode {
                RoutedInputMode::TokenRows => vec![3, 0, 4, 1, 3, 2],
                RoutedInputMode::RouteRows => (0..routes as i64).collect(),
            };
            let route_expert_ids = vec![1, 0, 2, 1, 2, 0];

            let input = Tensor::from_shape(&[input_rows, k], &input_data)?;
            let weights_plain = Tensor::from_shape(&[experts, n, k], &weight_data)?;
            let weights_dequant = Q4_0.simulate_precision_loss(weights_plain, 2)?;
            let weights = q4_0_weights_tensor(&[experts, n, k], &weight_data)?;
            let token_ids = Tensor::from_shape(&[routes], &route_token_ids)?;
            let expert_ids = Tensor::from_shape(&[routes], &route_expert_ids)?;

            let expected = routed_q4_0_reference(
                &input,
                &weights_dequant,
                &route_token_ids,
                &route_expert_ids,
                input_mode,
            )?;
            let actual = eval_routed_f32(
                stream,
                &input.into_device()?,
                &weights.into_device()?,
                &token_ids.into_device()?,
                &expert_ids.into_device()?,
                input_mode,
            )?;
            actual.to_host()?.close_enough(&expected, Approximation::Approximate)
        })
    }

    #[test]
    fn test_routed_q4_0_token_rows() -> TractResult<()> {
        run_routed_q4_0_case(RoutedInputMode::TokenRows)
    }

    /// Prefill-sized route lists take the expert-grouped path (counting sort +
    /// 32-routes-per-threadgroup matmul).
    fn run_routed_q4_0_grouped_case(input_mode: RoutedInputMode) -> TractResult<()> {
        with_borrowed_metal_stream(|stream| {
            let experts = 8;
            let tokens = 40;
            let per_token = 4;
            let routes = tokens * per_token;
            let n = 48;
            let k = 64;
            let input_rows = match input_mode {
                RoutedInputMode::TokenRows => tokens,
                RoutedInputMode::RouteRows => routes,
            };
            let input_data = (0..input_rows * k)
                .map(|i| ((i * 13 % 97) as f32 - 48.0) / 64.0)
                .collect::<Vec<_>>();
            let weight_data = (0..experts * n * k)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) / 80.0)
                .collect::<Vec<_>>();
            let route_token_ids: Vec<i64> = match input_mode {
                RoutedInputMode::TokenRows => {
                    (0..routes as i64).map(|r| r / per_token as i64).collect()
                }
                RoutedInputMode::RouteRows => (0..routes as i64).collect(),
            };
            let route_expert_ids: Vec<i64> =
                (0..routes as i64).map(|r| (r * 5 + r / 7) % experts as i64).collect();

            let input = Tensor::from_shape(&[input_rows, k], &input_data)?;
            let weights_plain = Tensor::from_shape(&[experts, n, k], &weight_data)?;
            let weights_dequant = Q4_0.simulate_precision_loss(weights_plain, 2)?;
            let weights = q4_0_weights_tensor(&[experts, n, k], &weight_data)?;
            let token_ids = Tensor::from_shape(&[routes], &route_token_ids)?;
            let expert_ids = Tensor::from_shape(&[routes], &route_expert_ids)?;

            let expected = routed_q4_0_reference(
                &input,
                &weights_dequant,
                &route_token_ids,
                &route_expert_ids,
                input_mode,
            )?;
            let actual = eval_routed_f32(
                stream,
                &input.into_device()?,
                &weights.into_device()?,
                &token_ids.into_device()?,
                &expert_ids.into_device()?,
                input_mode,
            )?;
            // The grouped path dequantizes q4_0 through f16 inside the
            // simdgroup-matrix pipeline, exactly like the dense Q4_0 matmuls;
            // the reference dequantizes in f32, hence the looser gate.
            actual.to_host()?.close_enough(&expected, Approximation::VeryApproximate)
        })
    }

    #[test]
    fn test_routed_q4_0_grouped_token_rows() -> TractResult<()> {
        run_routed_q4_0_grouped_case(RoutedInputMode::TokenRows)
    }

    #[test]
    fn test_routed_q4_0_grouped_route_rows() -> TractResult<()> {
        run_routed_q4_0_grouped_case(RoutedInputMode::RouteRows)
    }

    #[test]
    fn test_routed_q4_0_route_rows() -> TractResult<()> {
        run_routed_q4_0_case(RoutedInputMode::RouteRows)
    }

    /// The f16-activation variants must be BIT-IDENTICAL to upcasting the
    /// activations to f32 first: same kernels, same accumulation order, the
    /// half->float element conversion is exact. Covers the per-route gemv
    /// (few routes) and the expert-grouped gather+mm path (many routes), and
    /// the router score gemv through dispatch_route_topk_f32.
    #[test]
    fn test_routed_swiglu_and_router_f16_input_bit_exact() -> TractResult<()> {
        use tract_num_traits::AsPrimitive;
        for tokens in [3usize, 40] {
            with_borrowed_metal_stream(|stream| {
                let experts = 8;
                let per_token = 4;
                let routes = tokens * per_token;
                let n = 48;
                let k = 64;
                let input_f16 = Tensor::from_shape(
                    &[tokens, k],
                    &(0..tokens * k)
                        .map(|i| {
                            let v: f32 = ((i * 13 % 97) as f32 - 48.0) / 64.0;
                            let h: f16 = v.as_();
                            h
                        })
                        .collect::<Vec<_>>(),
                )?;
                let input_f32 = input_f16.cast_to::<f32>()?.into_owned();
                let weight_data = (0..experts * n * k)
                    .map(|i| ((i * 17 % 101) as f32 - 50.0) / 80.0)
                    .collect::<Vec<_>>();
                let w1 = q4_0_weights_tensor(&[experts, n, k], &weight_data)?.into_device()?;
                let w3 = q4_0_weights_tensor(&[experts, n, k], &weight_data)?.into_device()?;
                let route_token_ids: Vec<i64> =
                    (0..routes as i64).map(|r| r / per_token as i64).collect();
                let route_expert_ids: Vec<i64> =
                    (0..routes as i64).map(|r| (r * 5 + r / 7) % experts as i64).collect();
                let token_ids = Tensor::from_shape(&[routes], &route_token_ids)?.into_device()?;
                let expert_ids = Tensor::from_shape(&[routes], &route_expert_ids)?.into_device()?;

                let x16 = input_f16.clone().into_device()?;
                let x32 = input_f32.clone().into_device()?;
                let mut outs: Vec<Tensor> = vec![];
                for x in [&x32, &x16] {
                    let output = DeviceTensor::uninitialized_dt(F32, &[routes, n])?;
                    dispatch_routed_swiglu_f32(
                        stream,
                        x,
                        &w1,
                        &w3,
                        None,
                        &token_ids,
                        &expert_ids,
                        RoutedInputMode::TokenRows,
                        RoutedSwigluAct::Plain,
                        &output,
                    )?;
                    stream.wait_until_completed()?;
                    outs.push(output.to_host()?.into_tensor());
                }
                ensure!(outs[0] == outs[1], "swiglu f16 input diverged from upcast-first");

                // Router scores + topk: same exactness contract.
                let wg = Tensor::from_shape(
                    &[experts, k],
                    &(0..experts * k)
                        .map(|i| ((i * 7 % 89) as f32 - 44.0) / 60.0)
                        .collect::<Vec<_>>(),
                )?
                .into_device()?;
                let kk = 4usize;
                let mut routed: Vec<(Tensor, Tensor, Tensor)> = vec![];
                for x in [&x32, &x16] {
                    let tid = DeviceTensor::uninitialized_dt(DatumType::I64, &[tokens * kk])?;
                    let eid = DeviceTensor::uninitialized_dt(DatumType::I64, &[tokens * kk])?;
                    let wts = DeviceTensor::uninitialized_dt(F32, &[tokens * kk])?;
                    crate::kernels::moe::dispatch_route_topk_f32(
                        stream,
                        x,
                        &wg,
                        None,
                        kk,
                        &tract_transformers::ops::moe_ffn::GateMode::SoftmaxTopk,
                        &tid,
                        &eid,
                        &wts,
                    )?;
                    stream.wait_until_completed()?;
                    routed.push((
                        tid.to_host()?.into_tensor(),
                        eid.to_host()?.into_tensor(),
                        wts.to_host()?.into_tensor(),
                    ));
                }
                ensure!(routed[0].0 == routed[1].0, "router token ids diverged");
                ensure!(routed[0].1 == routed[1].1, "router expert ids diverged");
                ensure!(routed[0].2 == routed[1].2, "router weights diverged");
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn bench_granite_shape_routed_q4_0_metal() -> TractResult<()> {
        use std::time::Instant;

        with_borrowed_metal_stream(|stream| {
            let experts = 8;
            let tokens = 16;
            let routes = 8;
            let n = 1024;
            let k = 2048;
            let input_data =
                (0..tokens * k).map(|i| ((i * 13 % 97) as f32 - 48.0) / 64.0).collect::<Vec<_>>();
            let weight_data = (0..experts * n * k)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) / 80.0)
                .collect::<Vec<_>>();
            let route_token_ids = vec![0i64, 1, 2, 3, 4, 5, 6, 7];
            let route_expert_ids = vec![0i64, 1, 2, 3, 4, 5, 6, 7];

            let input = Tensor::from_shape(&[tokens, k], &input_data)?.into_device()?;
            let input_batched =
                Tensor::from_shape(&[experts, 1, k], &input_data[..experts * k])?.into_device()?;
            let weights = q4_0_weights_tensor(&[experts, n, k], &weight_data)?.into_device()?;
            let token_ids = Tensor::from_shape(&[routes], &route_token_ids)?.into_device()?;
            let expert_ids = Tensor::from_shape(&[routes], &route_expert_ids)?.into_device()?;
            let output = DeviceTensor::uninitialized_dt(F32, &[routes, n])?;
            let batched_output = DeviceTensor::uninitialized_dt(F32, &[experts, 1, n])?;
            let batched = GemmImpl::<GgmlGemm>::new(false, true);

            for _ in 0..10 {
                dispatch_routed_f32(
                    stream,
                    &input,
                    &weights,
                    &token_ids,
                    &expert_ids,
                    RoutedInputMode::TokenRows,
                    &output,
                )?;
                stream.wait_until_completed()?;
                batched.dispatch_eval(stream, &input_batched, &weights, &batched_output)?;
                stream.wait_until_completed()?;
            }

            let mut best = f64::INFINITY;
            for _ in 0..7 {
                let start = Instant::now();
                for _ in 0..50 {
                    dispatch_routed_f32(
                        stream,
                        &input,
                        &weights,
                        &token_ids,
                        &expert_ids,
                        RoutedInputMode::TokenRows,
                        &output,
                    )?;
                    stream.wait_until_completed()?;
                }
                best = best.min(start.elapsed().as_secs_f64() / 50.0);
            }
            let mut batched_best = f64::INFINITY;
            for _ in 0..7 {
                let start = Instant::now();
                for _ in 0..50 {
                    batched.dispatch_eval(stream, &input_batched, &weights, &batched_output)?;
                    stream.wait_until_completed()?;
                }
                batched_best = batched_best.min(start.elapsed().as_secs_f64() / 50.0);
            }
            eprintln!(
                "metal routed q4_0 token rows: experts={experts} routes={routes} n={n} k={k} routed={:.3}us ggml_batched={:.3}us routed_vs_batched={:.3}x",
                best * 1e6,
                batched_best * 1e6,
                batched_best / best,
            );
            Ok(())
        })
    }

    #[test]
    fn test_broadcast() -> TractResult<()> {
        run_ggml_mat_mul_test::<f32>(2, 2, 1, 8, 4, false)?;
        run_ggml_mat_mul_test::<f32>(6, 3, 26, 22, 1, false)?;
        run_ggml_mat_mul_test::<f16>(1, 2, 1, 64, 10, false)?;
        run_ggml_mat_mul_test::<f16>(2, 2, 1, 128, 8, false)?;
        run_ggml_mat_mul_test::<f16>(4, 4, 6, 64, 10, false)?;
        Ok(())
    }

    #[test]
    fn test_q4() -> TractResult<()> {
        run_ggml_mat_mul_test::<f32>(32, 1, 1, 32, 32, true)?;
        run_ggml_mat_mul_test::<f32>(1, 1, 320, 2048, 1, true)?;
        run_ggml_mat_mul_test::<f32>(4, 1, 1, 2048, 320, true)?;
        run_ggml_mat_mul_test::<f32>(1, 1, 1, 32, 32, true)?;
        run_ggml_mat_mul_test::<f32>(1, 1, 1, 64, 4, true)?;
        run_ggml_mat_mul_test::<f32>(3, 1, 1, 4096, 512, true)?;
        run_ggml_mat_mul_test::<f32>(1, 1, 1, 32, 32, true)?;
        run_ggml_mat_mul_test::<f32>(1, 1, 1, 64, 4, true)?;
        run_ggml_mat_mul_test::<f32>(3, 1, 1, 2048, 128, true)?;
        run_ggml_mat_mul_test::<f32>(1, 3, 1, 32, 32, true)?;
        run_ggml_mat_mul_test::<f32>(4, 2, 1, 64, 4, true)?;
        run_ggml_mat_mul_test::<f32>(3, 2, 1, 512, 256, true)?;
        Ok(())
    }
}
