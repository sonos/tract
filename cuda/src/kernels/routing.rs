use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_core::ops::nn::ClampedSwiGlu;
use tract_core::tract_linalg::WeightType;
use tract_core::tract_linalg::block_quant::BlockQuantFact;
use tract_gpu::ops::clamped_swiglu::GpuClampedSwiGlu;
use tract_gpu::ops::routing::FusePairPolicy;
use tract_gpu::ops::routing::GpuRouteSelect;
use tract_gpu::ops::routing::GpuRoutedCombine;
use tract_gpu::ops::routing::GpuRoutedLinear;
use tract_gpu::ops::routing::RoutedLinearKernels;
use tract_gpu::ops::routing::RoutedStrategy;
use tract_gpu::ops::routing::RoutedTuning;
use tract_gpu::ops::routing::RoutingKernels;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::weight_format::GpuWeightFormat;
use tract_transformers::ops::moe_ffn::MoeFfn;
use tract_transformers::ops::moe_ffn::RouteSelect;
use tract_transformers::ops::moe_ffn::RoutedCombine;
use tract_transformers::ops::moe_ffn::RoutedLinear;

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view};

#[allow(clippy::too_many_arguments)]
fn select(
    stream: &TractCudaStream,
    scores: &DeviceTensor,
    bias: Option<&DeviceTensor>,
    k: usize,
    gate: u32,
    token_ids: &DeviceTensor,
    expert_ids: &DeviceTensor,
    weights: &DeviceTensor,
) -> TractResult<()> {
    let (tokens, experts) = (scores.shape()[0], scores.shape()[1]);
    let func = cuda_context().load_pipeline(LibraryName::Routing, "route_select_f32".into())?;
    let scores = get_cuda_view(scores);
    let bias = bias.map(get_cuda_view);
    let views = [token_ids, expert_ids, weights].map(get_cuda_view);
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&scores);
    match &bias {
        Some(bias) => args.push_view(bias),
        None => args.push_null_ptr(),
    }
    for view in &views {
        args.push_view(view);
    }
    args.push_i32(tokens);
    args.push_i32(experts);
    args.push_i32(k);
    args.push_i32(gate);
    args.push_i32(bias.is_some() as usize);
    args.launch(LaunchConfig {
        grid_dim: (tokens as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn combine(
    stream: &TractCudaStream,
    values: &DeviceTensor,
    weights: &DeviceTensor,
    k: usize,
    out: &DeviceTensor,
) -> TractResult<()> {
    let d = *out.shape().last().context("combine output has no feature axis")?;
    let tokens = out.len() / d;
    let name = format!("routed_combine_{}", DeviceTensor::tname(out.datum_type())?);
    let func = cuda_context().load_pipeline(LibraryName::Routing, name)?;
    let views = [values, weights, out].map(get_cuda_view);
    let mut args = TractLaunchArgs::new(stream, &func);
    for view in &views {
        args.push_view(view);
    }
    args.push_i32(tokens);
    args.push_i32(d);
    args.push_i32(k);
    args.launch(LaunchConfig {
        grid_dim: (out.len().div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

const CUDA_ROUTING_KERNELS: RoutingKernels = RoutingKernels {
    select: |scores, bias, k, gate, token_ids, expert_ids, weights| {
        crate::with_cuda_stream(|s| {
            select(s, scores, bias, k, gate, token_ids, expert_ids, weights)
        })
    },
    combine: |values, weights, k, out| {
        crate::with_cuda_stream(|s| combine(s, values, weights, k, out))
    },
    combine_bf16: || true,
};

crate::register_cuda_op!(RouteSelect, |source, node, op| {
    Ok(GpuRouteSelect::from_tract_core(source, node, op, "Cuda", CUDA_ROUTING_KERNELS)?
        .map(|op| Box::new(op) as _))
});

crate::register_cuda_op!(RoutedCombine, |source, node, op| {
    Ok(GpuRoutedCombine::from_tract_core(source, node, op, "Cuda", CUDA_ROUTING_KERNELS)?
        .map(|op| Box::new(op) as _))
});

fn clamped_swiglu(
    stream: &TractCudaStream,
    gate: &DeviceTensor,
    up: &DeviceTensor,
    alpha: f32,
    limit: f32,
    out: &DeviceTensor,
) -> TractResult<()> {
    ensure!(up.datum_type() == gate.datum_type() && up.shape() == gate.shape());
    ensure!(out.datum_type() == DatumType::F32 && out.shape() == gate.shape());
    let name = format!("clamped_swiglu_{}", DeviceTensor::tname(gate.datum_type())?);
    let func = cuda_context().load_pipeline(LibraryName::Routing, name)?;
    let views = [gate, up, out].map(get_cuda_view);
    let mut args = TractLaunchArgs::new(stream, &func);
    for view in &views {
        args.push_view(view);
    }
    args.push::<f32>(alpha);
    args.push::<f32>(limit);
    args.push::<i64>(out.len() as i64);
    args.launch(LaunchConfig {
        grid_dim: (out.len().div_ceil(256).max(1) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

crate::register_cuda_op!(ClampedSwiGlu, |source, node, op| {
    let facts = source.node_input_facts(node.id)?;
    Ok(GpuClampedSwiGlu::from_tract_core(
        op,
        &facts,
        "Cuda",
        |gate, up, alpha, limit, out| {
            crate::with_cuda_stream(|s| clamped_swiglu(s, gate, up, alpha, limit, out))
        },
        |dt| matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16),
    )
    .map(|op| Box::new(op) as _))
});

const ROUTED_WARPS: u32 = 4;
const ROUTED_ROWS: usize = 4;

/// The expert weights the routed kernels read: `[E, N, K]` in a format [`has_routed_kernels`].
fn supports(weights: &TypedFact) -> bool {
    weights.rank() == 3 && GpuWeightFormat::of_fact(weights).is_some_and(has_routed_kernels)
}

/// Whether `routing.cu` has kernels for `format`, named by [`GpuWeightFormat::name`].
fn has_routed_kernels(format: GpuWeightFormat) -> bool {
    match format {
        GpuWeightFormat::Q40
        | GpuWeightFormat::Q20T
        | GpuWeightFormat::F16
        | GpuWeightFormat::BF16
        | GpuWeightFormat::F32 => true,
        GpuWeightFormat::Q80
        | GpuWeightFormat::Q4K
        | GpuWeightFormat::Q5K
        | GpuWeightFormat::Q6K => false,
    }
}

/// The format of these weights.
fn weights_format(weights: &DeviceTensor) -> TractResult<GpuWeightFormat> {
    let exotic = match weights {
        DeviceTensor::Owned(t) => t.exotic_fact(),
        DeviceTensor::View(v) => v.exotic_fact(),
    };
    match exotic {
        Some(exotic) => {
            exotic.downcast_ref::<BlockQuantFact>().and_then(GpuWeightFormat::of_block_quant_fact)
        }
        None => GpuWeightFormat::of(&WeightType::Plain(weights.datum_type())),
    }
    .with_context(|| format!("No CUDA routed kernel for {weights:?}"))
}

/// CUDA's routed strategies: the tiled matmul from 14 routes per expert for block-quantized
/// weights and 20 for plain ones, the grouped GEMV from 3 for plain ones.
const CUDA_ROUTED_TUNING: RoutedTuning = RoutedTuning {
    tiled_min_per_expert: |format| Some(if format.block_quant().is_some() { 14 } else { 20 }),
    tiled_chunk: RMM_M,
    grouped_min_per_expert: |format| format.block_quant().is_none().then_some(3),
    grouped_chunk: RMV_ROUTES,
    sorted_max_experts: RMM_MAX_EXPERTS,
    sorted_k_multiple: RMM_K,
};

/// Both projections of a pair and their postamble in one pass when the routes take the
/// per-route GEMV; false, having done nothing, otherwise.
#[allow(clippy::too_many_arguments)]
fn fused_pair(
    stream: &TractCudaStream,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    weights_up: &DeviceTensor,
    biases: Option<(&DeviceTensor, &DeviceTensor)>,
    rows: Option<&DeviceTensor>,
    expert_ids: &DeviceTensor,
    (activation, alpha, limit): (u32, f32, f32),
    out: &DeviceTensor,
) -> TractResult<bool> {
    let (routes, n, k) = (expert_ids.shape()[0], weights.shape()[1], input.shape()[1]);
    let format = weights_format(weights)?;
    let block_quant = format.block_quant().is_some();
    if CUDA_ROUTED_TUNING.strategy(routes, weights.shape()[0], k, format)
        != RoutedStrategy::PerRoute
        || weights_format(weights_up)? != format
        || weights_up.shape() != weights.shape()
    {
        return Ok(false);
    }
    ensure!(routes <= 65535, "CUDA RoutedLinear takes up to 65535 routes");
    let rows_per_warp = if block_quant { ROUTED_ROWS } else { 1 };
    ensure!(
        rows_per_warp == 1 || input.buffer_offset::<usize>().is_multiple_of(16),
        "the block-quant routed GEMV reads its input as float4"
    );
    let func = cuda_context()
        .load_pipeline(LibraryName::Routing, format!("routed_mul_vec_pair_{}", format.name()))?;
    let w = get_cuda_view(weights);
    let w_up = get_cuda_view(weights_up);
    let x = get_cuda_view(input);
    let o = get_cuda_view(out);
    let rows = rows.map(get_cuda_view);
    let ids = get_cuda_view(expert_ids);
    let biases = biases.map(|(b, b_up)| (get_cuda_view(b), get_cuda_view(b_up)));
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&w);
    args.push_view(&w_up);
    args.push_view(&x);
    args.push_view(&o);
    match &rows {
        Some(rows) => args.push_view(rows),
        None => args.push_null_ptr(),
    }
    args.push_view(&ids);
    match &biases {
        Some((b, b_up)) => {
            args.push_view(b);
            args.push_view(b_up);
        }
        None => {
            args.push_null_ptr();
            args.push_null_ptr();
        }
    }
    args.push_i32(k);
    args.push_i32(n);
    args.push_i32(activation);
    args.push::<f32>(alpha);
    args.push::<f32>(limit);
    args.launch(LaunchConfig {
        grid_dim: (n.div_ceil(ROUTED_WARPS as usize * rows_per_warp) as u32, routes as u32, 1),
        block_dim: (32, ROUTED_WARPS, 1),
        shared_mem_bytes: 0,
    })?;
    Ok(true)
}

fn project(
    stream: &TractCudaStream,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    rows: Option<&DeviceTensor>,
    expert_ids: &DeviceTensor,
    out: &DeviceTensor,
) -> TractResult<()> {
    let (routes, n, k) = (expert_ids.shape()[0], weights.shape()[1], input.shape()[1]);
    let format = weights_format(weights)?;
    let (name, block_quant) = (format.name(), format.block_quant().is_some());
    match CUDA_ROUTED_TUNING.strategy(routes, weights.shape()[0], k, format) {
        RoutedStrategy::Tiled { chunk } | RoutedStrategy::Grouped { chunk } => {
            return project_sorted(stream, name, chunk, input, weights, rows, expert_ids, out);
        }
        RoutedStrategy::PerRoute => (),
    }
    ensure!(routes <= 65535, "CUDA RoutedLinear takes up to 65535 routes");
    let rows_per_warp = if block_quant { ROUTED_ROWS } else { 1 };
    ensure!(
        rows_per_warp == 1 || input.buffer_offset::<usize>().is_multiple_of(16),
        "the block-quant routed GEMV reads its input as float4"
    );
    let func =
        cuda_context().load_pipeline(LibraryName::Routing, format!("routed_mul_vec_{name}"))?;
    let w = get_cuda_view(weights);
    let x = get_cuda_view(input);
    let o = get_cuda_view(out);
    let rows = rows.map(get_cuda_view);
    let ids = get_cuda_view(expert_ids);
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&w);
    args.push_view(&x);
    args.push_view(&o);
    match &rows {
        Some(rows) => args.push_view(rows),
        None => args.push_null_ptr(),
    }
    args.push_view(&ids);
    args.push_i32(k);
    args.push_i32(n);
    args.launch(LaunchConfig {
        grid_dim: (n.div_ceil(ROUTED_WARPS as usize * rows_per_warp) as u32, routes as u32, 1),
        block_dim: (32, ROUTED_WARPS, 1),
        shared_mem_bytes: 0,
    })
}

const RMM_M: usize = 64;
const RMM_N: usize = 64;
const RMV_ROUTES: usize = 8;
const RMM_K: usize = 32;
const RMM_MAX_EXPERTS: usize = 256;

/// The routes sorted by expert in chunks of `chunk`, then the grouped GEMV (chunks of
/// [`RMV_ROUTES`]) or the tiled matmul over every chunk.
#[allow(clippy::too_many_arguments)]
fn project_sorted(
    stream: &TractCudaStream,
    name: &str,
    chunk: usize,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    rows: Option<&DeviceTensor>,
    expert_ids: &DeviceTensor,
    out: &DeviceTensor,
) -> TractResult<()> {
    let (routes, experts) = (expert_ids.shape()[0], weights.shape()[0]);
    let (n, k) = (weights.shape()[1], input.shape()[1]);
    ensure!(
        chunk != RMV_ROUTES || input.buffer_offset::<usize>().is_multiple_of(16),
        "the grouped routed GEMV reads its input as float4"
    );
    let max_chunks = routes.div_ceil(chunk) + experts;
    ensure!(max_chunks <= 65535, "CUDA RoutedLinear takes up to {} routes", 65535 * chunk);
    let sorted = DeviceTensor::uninitialized_dt(i32::datum_type(), &[routes])?;
    let chunks = DeviceTensor::uninitialized_dt(i32::datum_type(), &[max_chunks * 3])?;
    let ids = get_cuda_view(expert_ids);
    let (sorted_view, chunks_view) = (get_cuda_view(&sorted), get_cuda_view(&chunks));
    let plan = cuda_context().load_pipeline(LibraryName::Routing, "route_plan".into())?;
    let mut args = TractLaunchArgs::new(stream, &plan);
    args.push_view(&ids);
    args.push_i32(routes);
    args.push_i32(experts);
    args.push_view(&sorted_view);
    args.push_view(&chunks_view);
    args.push_i32(max_chunks);
    args.push_i32(chunk);
    args.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

    let grouped = chunk == RMV_ROUTES;
    let kernel =
        if grouped { format!("routed_mv_grouped_{name}") } else { format!("routed_mm_{name}") };
    let func = cuda_context().load_pipeline(LibraryName::Routing, kernel)?;
    let (w, x, o) = (get_cuda_view(weights), get_cuda_view(input), get_cuda_view(out));
    let rows = rows.map(get_cuda_view);
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&w);
    args.push_view(&x);
    args.push_view(&o);
    match &rows {
        Some(rows) => args.push_view(rows),
        None => args.push_null_ptr(),
    }
    args.push_view(&sorted_view);
    args.push_view(&chunks_view);
    args.push_i32(k);
    args.push_i32(n);
    let cfg = if grouped {
        LaunchConfig {
            grid_dim: (
                n.div_ceil(ROUTED_WARPS as usize * ROUTED_ROWS) as u32,
                max_chunks as u32,
                1,
            ),
            block_dim: (32, ROUTED_WARPS, 1),
            shared_mem_bytes: 0,
        }
    } else {
        LaunchConfig {
            grid_dim: (n.div_ceil(RMM_N) as u32, max_chunks as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    };
    args.launch(cfg)
}

#[allow(clippy::too_many_arguments)]
fn postamble(
    stream: &TractCudaStream,
    gate: &DeviceTensor,
    up: Option<&DeviceTensor>,
    bias: Option<&DeviceTensor>,
    bias_up: Option<&DeviceTensor>,
    expert_ids: &DeviceTensor,
    (activation, alpha, limit): (u32, f32, f32),
    out: &DeviceTensor,
) -> TractResult<()> {
    let (routes, n) = (gate.shape()[0], gate.shape()[1]);
    let func = cuda_context().load_pipeline(LibraryName::Routing, "routed_postamble".into())?;
    let optional = [up, bias, bias_up].map(|t| t.map(get_cuda_view));
    let (g, ids, o) = (get_cuda_view(gate), get_cuda_view(expert_ids), get_cuda_view(out));
    let mut args = TractLaunchArgs::new(stream, &func);
    args.push_view(&g);
    for view in &optional {
        match view {
            Some(view) => args.push_view(view),
            None => args.push_null_ptr(),
        }
    }
    args.push_view(&ids);
    args.push_view(&o);
    args.push_i32(routes);
    args.push_i32(n);
    args.push_i32(activation);
    args.push::<f32>(alpha);
    args.push::<f32>(limit);
    args.launch(LaunchConfig {
        grid_dim: ((routes * n).div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

const CUDA_ROUTED_LINEAR_KERNELS: RoutedLinearKernels = RoutedLinearKernels {
    supports,
    project: |input, weights, rows, expert_ids, out| {
        crate::with_cuda_stream(|s| project(s, input, weights, rows, expert_ids, out))
    },
    postamble: |gate, up, bias, bias_up, expert_ids, activation, out| {
        crate::with_cuda_stream(|s| {
            postamble(s, gate, up, bias, bias_up, expert_ids, activation, out)
        })
    },
    fused_pair: Some((
        FusePairPolicy::SingleRow,
        |input, weights, weights_up, biases, rows, expert_ids, activation, out| {
            crate::with_cuda_stream(|s| {
                fused_pair(s, input, weights, weights_up, biases, rows, expert_ids, activation, out)
            })
        },
    )),
};

crate::register_cuda_op!(RoutedLinear, |source, node, op| {
    Ok(GpuRoutedLinear::from_tract_core(source, node, op, "Cuda", CUDA_ROUTED_LINEAR_KERNELS)?
        .map(|op| Box::new(op) as _))
});

/// [`tract_gpu::ops::routing::lower_moe_ffn`] for the weights CUDA projects.
pub fn lower_moe_ffn(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &MoeFfn,
) -> TractResult<Option<TypedModelPatch>> {
    tract_gpu::ops::routing::lower_moe_ffn(model, node, op, supports)
}
