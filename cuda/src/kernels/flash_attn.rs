use cudarc::driver::{CudaFunction, LaunchArgs, LaunchConfig, PushKernelArg};
use num_traits::One;
use std::fmt;
use tract_core::internal::*;
use tract_core::tract_data::itertools::Itertools;
use tract_gpu::tensor::{DeviceTensor, IntoDevice};

use crate::context::{TractCudaStream, cuda_context};
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::utils::compute_broadcast_strides;
use crate::kernels::{LibraryName, WARP_SIZE, get_cuda_view, launch_args};

#[derive(Debug, Clone)]
pub struct CudaFlashAttn;

impl fmt::Display for CudaFlashAttn {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl CudaFlashAttn {
    /// Shared-memory row width the kernel uses for head dim `d` (zero-padded), or `None` when
    /// there is no kernel for `d`. Head dims 40 and 160 only have an unmasked, non-causal kernel.
    pub fn padded_head_dim(d: usize, masked_or_causal: bool) -> Option<usize> {
        match (d, masked_or_causal) {
            (32, _) => Some(32),
            (64, _) => Some(64),
            (80 | 128, _) => Some(128),
            (256, _) => Some(256),
            (40, false) => Some(64),
            (160, false) => Some(256),
            _ => None,
        }
    }

    /// Element types the kernels take: f16, and bf16 on sm_80 and later (bf16 tensor cores).
    /// Q, K, V, the mask and the output share it; scores and accumulators are f32.
    pub fn is_supported_dt(dt: DatumType) -> bool {
        dt == DatumType::F16 || (dt == DatumType::BF16 && cuda_context().properties().major >= 8)
    }

    pub fn name(&self) -> Cow<'_, str> {
        format!("{self}").into()
    }

    pub fn output_shape<D: DimLike + One>(
        &self,
        q: &[D],
        k: &[D],
        v: &[D],
    ) -> TractResult<TVec<D>> {
        ensure!(q.len() == 4, "Q rank must be 4 (got {})", q.len());
        ensure!(
            k.len() == q.len() && v.len() == q.len(),
            "K and V must have the same rank as Q (Q={}, K={}, V={})",
            q.len(),
            k.len(),
            v.len()
        );

        match (q, k, v) {
            ([b, qh, s, _], [_, kh, _, _], [_, vh, _, d]) => {
                let (qh_i, kh_i, vh_i) = (qh.to_i64()?, kh.to_i64()?, vh.to_i64()?);
                ensure!(kh_i == vh_i, "K and V heads mismatch (K={}, V={})", kh_i, vh_i);
                ensure!(kh_i > 0, "K/V heads must be > 0 (got {kh_i})");
                ensure!(
                    qh_i % kh_i == 0,
                    "Q heads ({qh_i}) must be a multiple of K/V heads ({kh_i})"
                );
                Ok(tvec![b.clone(), qh.clone(), s.clone(), d.clone()])
            }
            _ => bail!("Inconsistent shapes: expected [B,H,S,D] for Q/K/V."),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval(
        &self,
        stream: &TractCudaStream,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        mask: Option<&DeviceTensor>,
        scale: f32,
        is_causal: bool,
    ) -> TractResult<DeviceTensor> {
        let output = unsafe {
            DeviceTensor::uninitialized_dt(
                q.datum_type(),
                &self.output_shape(q.shape(), k.shape(), v.shape())?,
            )?
        };

        self.dispatch_eval(stream, q, k, v, mask, scale, &output, is_causal)?;
        stream.synchronize()?;
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_eval(
        &self,
        stream: &TractCudaStream,
        q: &DeviceTensor,
        k: &DeviceTensor,
        v: &DeviceTensor,
        mask: Option<&DeviceTensor>,
        scale: f32,
        out: &DeviceTensor,
        is_causal: bool,
    ) -> TractResult<()> {
        let dt = q.datum_type();
        ensure!(Self::is_supported_dt(dt));
        ensure!([k, v, out].iter().all(|t| t.datum_type() == dt));
        ensure!(out.shape() == self.output_shape(q.shape(), k.shape(), v.shape())?.as_slice());
        ensure!(!is_causal || mask.is_none());
        ensure!(mask.is_none_or(|m| m.datum_type() == dt));

        let ctxt = cuda_context();
        let q_shape = q.shape();

        let b = q_shape[0];
        let n_qh = q_shape[1];
        let len_q = q_shape[2];
        let len_kv = k.shape()[2];
        let d = q_shape[3];

        ensure!(n_qh % k.shape()[1] == 0);
        ensure!(k.shape()[0] == b);

        let head_ratio = n_qh / k.shape()[1];
        let block_q = 64;
        let block_kv = 32;

        let n_warps = 4;

        let num_full_q_blocks = len_q / block_q;
        let tb_size = n_warps * WARP_SIZE;
        let padded_d = Self::padded_head_dim(d, is_causal || mask.is_some())
            .with_context(|| format!("No CUDA flash attention kernel for head dim {d}"))?;
        let smem_size = block_q.max(block_kv * 3) * padded_d * dt.size_of();

        let mask_mode = if is_causal {
            "causal"
        } else if mask.is_some() {
            "mask"
        } else {
            "nomask"
        };

        let null_ptr = stream.null()?;

        let q_view = get_cuda_view(q);
        let k_view = get_cuda_view(k);
        let v_view = get_cuda_view(v);
        let m_view = mask.map(get_cuda_view).unwrap_or_else(|| null_ptr.as_view());
        let o_view = get_cuda_view(out);

        let qkv_strides = |t: &DeviceTensor, what: &str| -> TractResult<[i64; 3]> {
            let strides = t.strides();
            let segment = 16 / dt.size_of() as isize;
            ensure!(
                strides[3] == 1
                    && strides[..3].iter().all(|s| *s >= 0 && s % segment == 0)
                    && t.buffer_offset::<usize>().is_multiple_of(16),
                "CUDA flash attention expects {what} with a contiguous, 16-byte aligned head dim, got shape {:?} strides {strides:?}",
                t.shape()
            );
            Ok([strides[0] as i64, strides[1] as i64, strides[2] as i64])
        };
        let strides = [qkv_strides(q, "Q")?, qkv_strides(k, "K")?, qkv_strides(v, "V")?];

        let mask_strides = if let Some(m) = mask {
            let strides = compute_broadcast_strides(m.shape(), m.strides())?;
            (strides[0], strides[1], strides[2])
        } else {
            (0, 0, 0)
        };

        let kernel_launcher = |suffix: &str, num_q_blocks: usize| -> TractResult<()> {
            let func = ctxt.load_pipeline(
                LibraryName::FlashAttn,
                format!(
                    "attention_{}_{suffix}{block_q}_{block_kv}_{d}_{mask_mode}",
                    DeviceTensor::tname(dt)?
                ),
            )?;

            let mut launch_args = TractLaunchArgs::new(stream, &func);
            launch_args.push_view(&q_view);
            launch_args.push_view(&k_view);
            launch_args.push_view(&v_view);
            launch_args.push_view(&m_view);
            launch_args.push_view(&o_view);
            launch_args.push_i32(b);
            launch_args.push_i32(n_qh);
            launch_args.push_i32(head_ratio);
            launch_args.push_i32(len_q);
            launch_args.push_i32(k.shape()[2]);
            for stride in strides.iter().flatten() {
                launch_args.push::<i64>(*stride);
            }
            launch_args.push_i32(mask_strides.0);
            launch_args.push_i32(mask_strides.1);
            launch_args.push_i32(mask_strides.2);
            launch_args.push::<f32>(scale);

            let cfg = LaunchConfig {
                grid_dim: (num_q_blocks as _, n_qh as _, b as _),
                block_dim: (tb_size as _, 1, 1),
                shared_mem_bytes: smem_size as _,
            };

            launch_args.launch(cfg)
        };

        if num_full_q_blocks > 0 {
            kernel_launcher("fullq_", num_full_q_blocks)?;
        }

        if !len_q.is_multiple_of(block_q) {
            kernel_launcher("tailq_", 1)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use num_traits::Float;
    use tract_gpu::tensor::IntoDevice;
    use tract_transformers::ops::sdpa::Sdpa;

    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn run_test_case(
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        past_seq_len: usize,
        seq_len: usize,
        out_dim: usize,
        scale: f32,
        is_causal: bool,
        create_mask: bool,
    ) -> TractResult<()> {
        ensure!(!(create_mask && is_causal));
        for dt in [DatumType::F16, DatumType::BF16] {
            if !CudaFlashAttn::is_supported_dt(dt) {
                continue;
            }
            run_test_case_dt(
                dt,
                batch,
                q_heads,
                kv_heads,
                past_seq_len,
                seq_len,
                out_dim,
                scale,
                is_causal,
                create_mask,
            )
            .with_context(|| format!("{dt:?}"))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_test_case_dt(
        dt: DatumType,
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        past_seq_len: usize,
        seq_len: usize,
        out_dim: usize,
        scale: f32,
        is_causal: bool,
        create_mask: bool,
    ) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let ramp = |shape: &[usize]| -> TractResult<Tensor> {
                let n = shape.iter().product::<usize>();
                let values = (0..n).map(|f| f as f32 / n as f32).collect::<Vec<_>>();
                Tensor::from_shape(shape, &values)?.cast_to_dt(dt).map(|t| t.into_owned())
            };
            let q_shape = [batch, q_heads, seq_len, out_dim];
            let kv_shape = [batch, kv_heads, past_seq_len + seq_len, out_dim];
            let m_shape = [1, 1, seq_len, past_seq_len + seq_len];

            let q = ramp(&q_shape)?;
            let k = ramp(&kv_shape)?;
            let v = ramp(&kv_shape)?;

            let m = if create_mask {
                Tensor::from_shape(&m_shape, &vec![1f32; m_shape.iter().product()])?
                    .cast_to_dt(dt)?
                    .into_owned()
            } else {
                tensor0(0.0f32) // Unused 
            };

            let cuda_m = m.clone().into_device()?;
            let cuda_output = CudaFlashAttn.eval(
                stream,
                &q.clone().into_device()?,
                &k.clone().into_device()?,
                &v.clone().into_device()?,
                if create_mask { Some(&cuda_m) } else { None },
                scale,
                is_causal,
            )?;

            let mut ref_inputs = tvec!(q.into(), k.into(), v.into());

            if create_mask {
                ref_inputs.push(m.into())
            };
            let ref_output = Sdpa {
                scale: Some(scale.into()),
                out_dt: dt,
                compute_dt: Some(DatumType::F32),
                is_causal,
            }
            .eval(&EvalContext::out_of_plan(), ref_inputs)?;

            cuda_output.to_host()?.close_enough(&ref_output[0], Approximation::Approximate)?;
            Ok(())
        })
    }

    /// K and V as the live prefix of a buffer with spare capacity: what a KV
    /// cache growing in place offers. The answer must not change, and the
    /// garbage filling the tail must not reach it.
    /// Q, K and V handed over as [B, H, L, D] views of [B, L, H, D] buffers, as a head
    /// split fused into the attention leaves them, give the same result as packed inputs.
    #[test]
    fn attention_over_sequence_major_heads() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            for (d, is_causal) in [(128, false), (128, true), (80, false)] {
                let (b, qh, kvh, ql, kl) = (2, 4, 2, 70, 100);
                let f16s = |n: usize, off: usize| {
                    (0..n)
                        .map(|i| f16::from_f32((((i * 7 + off) % 23) as f32 - 11.0) / 8.0))
                        .collect::<Vec<_>>()
                };
                let q = Tensor::from_shape(&[b, qh, ql, d], &f16s(b * qh * ql * d, 0))?;
                let k = Tensor::from_shape(&[b, kvh, kl, d], &f16s(b * kvh * kl * d, 1))?;
                let v = Tensor::from_shape(&[b, kvh, kl, d], &f16s(b * kvh * kl * d, 2))?;

                let sequence_major = |t: &Tensor| -> TractResult<DeviceTensor> {
                    let bshd = t.clone().move_axis(1, 2)?.into_device()?;
                    let mut strides: TVec<isize> = bshd.strides().into();
                    strides.swap(1, 2);
                    bshd.reshaped(t.shape().into())?.restrided(strides)
                };
                let views = [sequence_major(&q)?, sequence_major(&k)?, sequence_major(&v)?];
                assert_ne!(views[0].strides(), q.strides());

                let packed = CudaFlashAttn.eval(
                    stream,
                    &q.into_device()?,
                    &k.into_device()?,
                    &v.into_device()?,
                    None,
                    0.125,
                    is_causal,
                )?;
                let strided = CudaFlashAttn
                    .eval(stream, &views[0], &views[1], &views[2], None, 0.125, is_causal)?;
                strided.to_host()?.close_enough(&*packed.to_host()?, Approximation::Exact)?;
            }
            Ok(())
        })
    }

    #[test]
    fn attention_over_a_kv_cache_with_spare_capacity() -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
            let (b, qh, kvh, ql, kl, d, capacity) = (2, 4, 2, 1, 70, 64, 128);
            let f16s = |n: usize, off: usize| {
                (0..n).map(|i| f16::from_f32((i + off) as f32 / n as f32)).collect::<Vec<_>>()
            };
            let q = Tensor::from_shape(&[b, qh, ql, d], &f16s(b * qh * ql * d, 0))?;
            let kv_shape = [b, kvh, kl, d];
            let k = Tensor::from_shape(&kv_shape, &f16s(b * kvh * kl * d, 1))?;
            let v = Tensor::from_shape(&kv_shape, &f16s(b * kvh * kl * d, 2))?;

            // The same K and V, sitting in a buffer whose tail is deliberately
            // not what the answer should depend on.
            let mut buffers = vec![];
            for t in [&k, &v] {
                let mut padded = Tensor::from_shape(
                    &[b, kvh, capacity, d],
                    &vec![f16::from_f32(-7.0); b * kvh * capacity * d],
                )?;
                padded.assign_slice(0..kl, t, 0..kl, 2)?;
                buffers.push(padded.into_device()?);
            }
            let windowed: Vec<DeviceTensor> =
                buffers.iter().map(|t| t.prefix_window(2, kl)).collect::<TractResult<Vec<_>>>()?;
            assert!(matches!(windowed[0], DeviceTensor::View(_)));
            assert_ne!(windowed[0].strides(), Tensor::natural_strides(&kv_shape).as_slice());

            let q = q.into_device()?;
            let packed = CudaFlashAttn.eval(
                stream,
                &q,
                &k.into_device()?,
                &v.into_device()?,
                None,
                1.0,
                false,
            )?;
            let over_capacity =
                CudaFlashAttn.eval(stream, &q, &windowed[0], &windowed[1], None, 1.0, false)?;
            let (packed, over_capacity) = (packed.to_host()?, over_capacity.to_host()?);
            over_capacity.close_enough(&packed, Approximation::Exact)
        })
    }

    #[test]
    fn test_nernst_fattn() -> TractResult<()> {
        run_test_case(1, 1, 1, 64, 1, 128, 1.0f32, false, false)?;
        run_test_case(1, 2, 1, 64, 1, 128, 1.0f32, false, true)?;
        run_test_case(1, 2, 2, 0, 1, 64, 1.0f32, false, false)?;
        run_test_case(2, 4, 2, 123, 1, 64, 1.0f32, false, false)?;
        run_test_case(1, 2, 2, 0, 1, 64, 1.0f32, true, false)?;
        run_test_case(1, 1, 1, 64, 64, 128, 1.0f32, false, false)?;
        run_test_case(2, 32, 4, 64, 64, 128, 1.0f32, false, false)?;
        run_test_case(1, 1, 1, 64, 64, 128, 1.0f32, false, true)?;
        run_test_case(1, 1, 1, 64, 64, 128, 1.0f32, true, false)?;
        Ok(())
    }

    #[test]
    fn padded_head_dims() -> TractResult<()> {
        for d in [32, 40, 80, 160, 256] {
            run_test_case(2, 4, 4, 0, 100, d, 0.125, false, false)?;
            run_test_case(1, 2, 1, 37, 64, d, 0.125, false, false)?;
        }
        run_test_case(1, 2, 2, 0, 100, 32, 0.125, true, false)?;
        run_test_case(1, 2, 2, 5, 70, 32, 0.125, false, true)?;
        run_test_case(1, 2, 2, 0, 100, 80, 0.125, true, false)?;
        run_test_case(1, 2, 2, 5, 70, 80, 0.125, false, true)?;
        run_test_case(1, 2, 2, 0, 100, 256, 0.0625, true, false)?;
        run_test_case(1, 2, 2, 5, 70, 256, 0.0625, false, true)?;
        Ok(())
    }
}
