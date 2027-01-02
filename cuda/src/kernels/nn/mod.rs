mod apply_rope;
mod gelu_approximate;
mod group_norm;
mod layer_norm;
mod leaky_relu;
mod mamba2_recurrent;
mod nan_replace;
mod pool;
mod reduce;
mod rms_norm;
mod scaled_masked_softmax;
mod softmax;

pub use apply_rope::{ApplyRope, cuda_apply_rope_dispatch};
pub use gelu_approximate::GeluApproximate;
pub use gelu_approximate::cuda_gelu_approximate_dispatch;
pub use group_norm::{
    cuda_group_norm_apply_dispatch, cuda_group_norm_stats_dispatch,
    is_supported_dt as is_group_norm_supported_dt,
};
pub use leaky_relu::LeakyRelu;
pub use leaky_relu::cuda_leaky_relu_dispatch;
pub use mamba2_recurrent::cuda_mamba2_recurrent_dispatch;
pub use nan_replace::{cuda_nan_replace_dispatch, nan_replace_fill};
pub use pool::cuda_pool_dispatch;
pub use reduce::{Reducer, cuda_reduce_launch};
pub use rms_norm::RmsNorm;
pub use rms_norm::cuda_rms_norm_dispatch;
pub use scaled_masked_softmax::{ScaledMaskedSoftmax, cuda_scaled_masked_softmax_dispatch};
pub use softmax::Softmax;
pub use softmax::cuda_softmax_dispatch;

use crate::kernels::{BroadcastKind, MAX_THREADS};
use tract_core::ops::nn::SoftmaxKind;
use tract_core::prelude::DatumType;
use tract_gpu::ops::pool::PoolKind;

fn sms_block_sizes() -> Vec<i32> {
    let mut range = vec![0i32];

    for i in 5..=15 {
        range.push(2i32.pow(i));
    }

    range
}

pub fn all_functions() -> Vec<String> {
    use std::collections::HashSet;
    let mut functions = HashSet::<String>::new();

    functions.extend(
        Reducer::ALL
            .into_iter()
            .chain(Reducer::ARG)
            .flat_map(|op| crate::kernels::CUDA_DT.into_iter().map(move |dt| (op, dt)))
            .flat_map(|(op, dt)| [0, MAX_THREADS].into_iter().map(move |n_cols| (op, dt, n_cols)))
            .flat_map(|(op, dt, n_cols)| reduce::kernel_name(&op, dt, n_cols).into_iter()),
    );
    functions.extend(
        crate::kernels::CUDA_DT
            .into_iter()
            .flat_map(|dt| [0, MAX_THREADS].into_iter().map(move |n_cols| (dt, n_cols)))
            .flat_map(|(dt, n_cols)| {
                [SoftmaxKind::Softmax, SoftmaxKind::LogSoftmax]
                    .into_iter()
                    .flat_map(move |kind| Softmax.kernel_name(dt, n_cols, kind).into_iter())
            }),
    );
    functions.extend(
        crate::kernels::CUDA_DT
            .into_iter()
            .flat_map(|dt| Softmax::split_kernel_names(dt).into_iter().flatten()),
    );

    functions.extend(crate::kernels::CUDA_DT.into_iter().flat_map(|dt| {
        let block_sizes = sms_block_sizes().into_iter().map(|size| size.to_string());
        block_sizes.chain(["by_rows".to_string()]).flat_map(move |variant| {
            [false, true]
                .into_iter()
                .flat_map(move |mb| ScaledMaskedSoftmax.kernel_name(dt, mb, &variant))
        })
    }));

    functions.extend(
        crate::kernels::CUDA_DT
            .into_iter()
            .flat_map(|in_dt| {
                crate::kernels::CUDA_DT.into_iter().map(move |out_dt| (in_dt, out_dt))
            })
            .flat_map(|(in_dt, out_dt)| {
                [0, MAX_THREADS].into_iter().map(move |n_cols| (in_dt, out_dt, n_cols))
            })
            .flat_map(|(in_dt, out_dt, n_cols)| {
                [false, true].into_iter().flat_map(move |scaled| {
                    [false, true]
                        .into_iter()
                        .map(move |with_residual| (in_dt, out_dt, n_cols, scaled, with_residual))
                })
            })
            .flat_map(|(in_dt, out_dt, n_cols, scaled, with_residual)| {
                [None, Some(DatumType::F16), Some(DatumType::BF16)]
                    .into_iter()
                    .map(move |round| (in_dt, out_dt, n_cols, scaled, with_residual, round))
            })
            .flat_map(|(in_dt, out_dt, n_cols, scaled, with_residual, round)| {
                RmsNorm.kernel_name(in_dt, out_dt, n_cols, scaled, with_residual, round).into_iter()
            }),
    );

    functions.extend(
        BroadcastKind::ALL
            .into_iter()
            .flat_map(|brdcast| crate::kernels::CUDA_DT.into_iter().map(move |dt| (dt, brdcast)))
            .flat_map(|(dt, brdcast)| {
                [dt, DatumType::F32].into_iter().map(move |cos_dt| (dt, cos_dt, brdcast))
            })
            .flat_map(|(dt, cos_dt, brdcast)| {
                ApplyRope.kernel_name(dt, cos_dt, brdcast).into_iter()
            }),
    );

    functions.extend(
        crate::kernels::CUDA_DT
            .into_iter()
            .flat_map(|dt| [true, false].into_iter().map(move |fast_impl| (dt, fast_impl)))
            .flat_map(|(dt, fast_impl)| GeluApproximate { fast_impl }.kernel_name(dt).into_iter()),
    );

    functions.extend(
        crate::kernels::CUDA_DT.into_iter().flat_map(|dt| LeakyRelu.kernel_name(dt).into_iter()),
    );
    functions.extend(
        crate::kernels::CUDA_DT.into_iter().flat_map(|dt| nan_replace::kernel_name(dt).into_iter()),
    );

    functions.extend(group_norm::kernel_names());
    functions.extend(layer_norm::kernel_names());

    functions.extend(
        [DatumType::F32, DatumType::F16]
            .into_iter()
            .flat_map(|dt| {
                [PoolKind::Max, PoolKind::Sum { count_include_pad: false, normalize: false }]
                    .into_iter()
                    .map(move |kind| (kind, dt))
            })
            .flat_map(|(kind, dt)| pool::kernel_name(kind, dt).into_iter()),
    );

    functions.extend(mamba2_recurrent::kernel_names());

    functions.into_iter().collect()
}
