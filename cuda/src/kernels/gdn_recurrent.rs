use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view};

/// Kernels exist for query, key, value and beta in f32, f16 or bf16 (`T`), with
/// log_decay and state each in `T` or f32. Inputs in the op's order.
fn is_supported_dts(dts: &[DatumType]) -> bool {
    let t = dts[0];
    matches!(t, DatumType::F32 | DatumType::F16 | DatumType::BF16)
        && [dts[1], dts[2], dts[4]].iter().all(|dt| *dt == t)
        && [dts[3], dts[5]].iter().all(|dt| *dt == t || *dt == DatumType::F32)
}

/// Up to 32 lanes per state column, each holding up to 32 rows in registers.
const MAX_WIDTH: usize = 1024;
const BLOCK: usize = 128;

/// `[batch, steps, k_heads, heads, width]` of a GDN call, checked against the op's layout.
fn gdn_dims(
    query: &DeviceTensor,
    key: &DeviceTensor,
    value: &DeviceTensor,
    log_decay: &DeviceTensor,
    beta: &DeviceTensor,
    initial_state: &DeviceTensor,
) -> TractResult<[usize; 5]> {
    let dts = [query, key, value, log_decay, beta, initial_state].map(|t| t.datum_type());
    ensure!(is_supported_dts(&dts), "unsupported GDN dtype combination: {dts:?}");
    ensure!(query.rank() == 4 && key.shape() == query.shape() && value.rank() == 4);
    let &[batch, steps, k_heads, width] = query.shape() else { unreachable!() };
    let heads = value.shape()[2];
    ensure!(
        value.shape() == [batch, steps, heads, width] && heads.is_multiple_of(k_heads),
        "GDN value must be [b, S, G*hk, w], got {:?} for query {:?}",
        value.shape(),
        query.shape()
    );
    ensure!(width <= MAX_WIDTH, "GDN width {width} over {MAX_WIDTH}");
    ensure!(log_decay.len() == batch * steps * heads && beta.len() == batch * steps * heads);
    ensure!(initial_state.shape() == [batch, heads, width, width]);
    Ok([batch, steps, k_heads, heads, width])
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_gdn_recurrent(
    stream: &TractCudaStream,
    query: &DeviceTensor,
    key: &DeviceTensor,
    value: &DeviceTensor,
    log_decay: &DeviceTensor,
    beta: &DeviceTensor,
    initial_state: &DeviceTensor,
    output: &DeviceTensor,
    final_state: &DeviceTensor,
    sigmoid_beta: bool,
) -> TractResult<()> {
    let [batch, steps, k_heads, heads, width] =
        gdn_dims(query, key, value, log_decay, beta, initial_state)?;
    let (dt, log_decay_dt, state_dt) =
        (query.datum_type(), log_decay.datum_type(), initial_state.datum_type());
    ensure!(output.shape() == value.shape() && output.datum_type() == dt);
    ensure!(final_state.shape() == initial_state.shape() && final_state.datum_type() == state_dt);
    let kernel_name = format!(
        "tract_gdn_recurrent_{}_{}_{}",
        DeviceTensor::tname(dt)?,
        DeviceTensor::tname(log_decay_dt)?,
        DeviceTensor::tname(state_dt)?
    );
    let function = cuda_context().load_pipeline(LibraryName::GdnRecurrent, kernel_name)?;
    let views =
        [query, key, value, log_decay, beta, initial_state, output, final_state].map(get_cuda_view);
    let mut args = TractLaunchArgs::new(stream, &function);
    for view in &views {
        args.push_view(view);
    }
    args.push_i32(steps);
    args.push_i32(k_heads);
    args.push_i32(heads);
    args.push_i32(width);
    let lanes = width.div_ceil(32).next_power_of_two();
    args.push_i32(lanes);
    args.push_i32(sigmoid_beta as i32);
    let columns_per_block = BLOCK / lanes;
    args.launch(LaunchConfig {
        grid_dim: (width.div_ceil(columns_per_block) as u32, heads as u32, batch as u32),
        block_dim: (BLOCK as u32, 1, 1),
        shared_mem_bytes: ((2 * width + 32) * size_of::<f32>()) as u32,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_gdn_recurrent_launch(
    query: &DeviceTensor,
    key: &DeviceTensor,
    value: &DeviceTensor,
    log_decay: &DeviceTensor,
    beta: &DeviceTensor,
    initial_state: &DeviceTensor,
    output: &DeviceTensor,
    final_state: &DeviceTensor,
    sigmoid_beta: bool,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| {
        dispatch_gdn_recurrent(
            stream,
            query,
            key,
            value,
            log_decay,
            beta,
            initial_state,
            output,
            final_state,
            sigmoid_beta,
        )
    })
}

crate::register_cuda_op!(
    tract_transformers::ops::gdn_recurrent::GatedDeltaNetRecurrent,
    |source, node, op| {
        let facts = source.node_input_facts(node.id)?;
        let dts: Vec<DatumType> = facts.iter().map(|f| f.datum_type).collect();
        rule_if!(is_supported_dts(&dts));
        rule_if!(facts[0].rank() == 4 && facts[2].rank() == 4);
        rule_if_some!(width = facts[0].shape[3].as_i64());
        rule_if!(width as usize <= MAX_WIDTH);
        Ok(Some(Box::new(tract_gpu::ops::gdn_recurrent::GpuGatedDeltaNetRecurrent {
            backend_name: "Cuda",
            dispatch: cuda_gdn_recurrent_launch,
            sigmoid_beta: op.sigmoid_beta,
        })))
    }
);
