mod basic;
mod ggml_gemm;
pub mod mfa;
mod mlx_gemm;
pub mod mlx_sdpa;
mod mpp;
pub mod ring;

pub use basic::BasicMatMul;
pub(crate) use ggml_gemm::dispatch_router_scores;
pub use ggml_gemm::{
    GgmlGemm, RoutedInputMode, RoutedSwigluAct, dispatch_routed_f32, dispatch_routed_swiglu_f32,
    eval_routed_f32, routed_pair_supported, routed_weights_supported,
};
pub use mfa::MfaGemm;
pub use mlx_gemm::MlxGemm;
pub use mpp::MppGemm;
use tract_core::tract_linalg::block_quant::{BlockQuant, BlockQuantFact, Q2_0_T, Q4_0};

use crate::MetalStream;
use crate::utils::get_metal_buffer;
use metal::Buffer;
use num_traits::One;
use std::fmt;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::get_quant_fact;
use tract_gpu::weight_format::GpuWeightFormat;

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy, Default)]
pub enum MetalGemmImplKind {
    Mlx,
    Mfa,
    #[default]
    Ggml,
    Mpp,
}

/// The weight format of block-quantized weights the GGML kernels take on B: an exhaustive
/// list of the [`GpuWeightFormat`]s they have kernels for.
pub fn ggml_quant(format: &dyn BlockQuant) -> Option<GpuWeightFormat> {
    match GpuWeightFormat::of_block_quant(format)? {
        format @ (GpuWeightFormat::Q40
        | GpuWeightFormat::Q20T
        | GpuWeightFormat::Q80
        | GpuWeightFormat::Q4K
        | GpuWeightFormat::Q6K
        | GpuWeightFormat::Q5K) => Some(format),
        GpuWeightFormat::F16 | GpuWeightFormat::BF16 | GpuWeightFormat::F32 => None,
    }
}

/// [`ggml_quant`] of a fact's [`BlockQuantFact`].
pub fn ggml_quant_of_fact(fact: &TypedFact) -> Option<GpuWeightFormat> {
    fact.exotic_fact
        .as_ref()
        .and_then(|of| of.downcast_ref::<BlockQuantFact>())
        .and_then(|bqf| ggml_quant(&*bqf.format))
}

#[derive(Debug, PartialEq, Eq, Hash, Clone)]
pub struct GemmDispatchParams {
    pub dts: [DatumType; 3],
    pub a_batch: usize,
    pub b_batch: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub transpose_a: bool,
    pub a_offset: usize,
    pub transpose_b: bool,
    pub b_offset: usize,
    pub quant_b: Option<GpuWeightFormat>,
    pub c_offset: usize,
    pub a_strides: TVec<isize>,
    pub b_strides: TVec<isize>,
}

impl GemmDispatchParams {
    #[allow(clippy::too_many_arguments)]
    pub fn compute_dispatches_params<M: GemmKernel>(
        dts: [DatumType; 3],
        a_offset: usize,
        a_shape: &[usize],
        transpose_a: bool,
        b_offset: usize,
        b_shape: &[usize],
        transpose_b: bool,
        quant_b: Option<GpuWeightFormat>,
        c_offset: usize,
        c_shape: &[usize],
    ) -> TractResult<Vec<GemmDispatchParams>> {
        let rank = c_shape.len();
        let squeezed_a_shape = squeeze_batch_axes(a_shape)?;
        let squeezed_b_shape = squeeze_batch_axes(b_shape)?;
        let squeezed_c_shape = squeeze_batch_axes(c_shape)?;

        let a_batch = squeezed_a_shape[0];
        let b_batch = squeezed_b_shape[0];

        ensure!(squeezed_c_shape[0] == a_batch || squeezed_c_shape[0] == b_batch);

        let m = c_shape[rank - 2];
        let n = c_shape[rank - 1];
        let k = a_shape[a_shape.len() - 2 + !transpose_a as usize];

        ensure!((a_batch % b_batch == 0) || (a_batch == 1));
        let a_strides = if transpose_a {
            natural_strides(&[a_batch, k, m])
        } else {
            natural_strides(&[a_batch, m, k])
        };
        let b_strides = if transpose_b {
            natural_strides(&[b_batch, n, k])
        } else {
            natural_strides(&[b_batch, k, n])
        };

        let b_batch_stride = if let Some(format) = quant_b.and_then(GpuWeightFormat::block_quant) {
            ensure!(k % format.block_len() == 0);
            n * (k / format.block_len()) * format.block_bytes()
        } else {
            n * k * dts[1].size_of()
        };

        match (a_batch, b_batch) {
            // bmk, 1kn -> bmn
            // bmk, 1nk -> bmn
            (a_batch, 1) if a_batch != 1 && !transpose_a => Ok(vec![GemmDispatchParams {
                dts,
                a_batch: 1,
                b_batch: 1,
                m: m * a_batch,
                n,
                k,
                transpose_a,
                a_offset,
                transpose_b,
                b_offset,
                quant_b,
                c_offset,
                a_strides,
                b_strides,
            }]),
            // bkm, 1kn -> bmn
            // bkm, 1nk -> bmn
            // As many dispatches as batch dimension.
            (a_batch, 1) if a_batch != 1 => Ok((0..a_batch)
                .map(|a_batch_idx| GemmDispatchParams {
                    dts,
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a,
                    a_offset: a_offset + a_batch_idx * m * k * dts[0].size_of(),
                    transpose_b,
                    b_offset,
                    quant_b,
                    c_offset: c_offset + a_batch_idx * m * n * dts[2].size_of(),
                    a_strides: a_strides.clone(),
                    b_strides: b_strides.clone(),
                })
                .collect()),
            // 1mk, bkn -> bmn
            // 1km, bkn -> bmn
            // 1mk, bnk -> bmn
            // 1km, bnk -> bmn
            // As many dispatch as batch dimension.
            (1, b_batch) if b_batch != 1 => Ok((0..b_batch)
                .map(|b_batch_idx| GemmDispatchParams {
                    dts,
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a,
                    a_offset,
                    transpose_b,
                    b_offset: b_offset + b_batch_idx * b_batch_stride,
                    quant_b,
                    c_offset: c_offset + b_batch_idx * m * n * dts[2].size_of(),
                    a_strides: a_strides.clone(),
                    b_strides: b_strides.clone(),
                })
                .collect()),
            (a_batch, b_batch) => {
                if M::supports_broadcast() {
                    Ok(vec![GemmDispatchParams {
                        dts,
                        a_batch,
                        b_batch,
                        m,
                        n,
                        k,
                        transpose_a,
                        a_offset,
                        transpose_b,
                        b_offset,
                        quant_b,
                        c_offset,
                        a_strides,
                        b_strides,
                    }])
                } else {
                    ensure!(a_batch == b_batch);
                    // bmk, bkn -> bmn
                    // bkm, bkn -> bmn
                    // bmk, bnk -> bmn
                    // bkm, bnk -> bmn
                    Ok(vec![GemmDispatchParams {
                        dts,
                        a_batch,
                        b_batch,
                        m,
                        n,
                        k,
                        transpose_a,
                        a_offset,
                        transpose_b,
                        b_offset,
                        quant_b,
                        c_offset,
                        a_strides,
                        b_strides,
                    }])
                }
            }
        }
    }
}

pub trait GemmKernel:
    fmt::Display + fmt::Debug + Clone + Default + Send + Sync + PartialEq + Eq + Hash
{
    fn name() -> &'static str;

    fn supports_broadcast() -> bool {
        false
    }

    fn is_supported_dts(&self, facts: &[TypedFact]) -> bool {
        assert!(facts.len() == 2, "Expected 2 inputs for matmul");
        facts.iter().all(|f| f.is_plain())
            && matches!(facts[0].datum_type, DatumType::F32 | DatumType::F16)
            && facts[0].datum_type == facts[1].datum_type
    }

    fn output_dt(&self, a_dt: DatumType, b_dt: DatumType) -> TractResult<DatumType> {
        ensure!([DatumType::F16, DatumType::F32, DatumType::BF16].contains(&a_dt));
        ensure!(a_dt == b_dt);
        Ok(a_dt)
    }

    /// Datum type the kernel accumulates in for the given operand dtype. The
    /// default (f32) keeps the proptest reference accurate; a kernel that
    /// accumulates in operand precision must override, else the reference is
    /// unfairly more accurate than the kernel and flags spurious mismatches.
    fn accumulator_dt(_operand: DatumType) -> DatumType {
        DatumType::F32
    }

    fn dispatch_eval(
        &self,
        stream: &MetalStream,
        params: GemmDispatchParams,
        a_buffer: &Buffer,
        b_buffer: &Buffer,
        c_buffer: &Buffer,
    ) -> TractResult<()>;
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct GemmImpl<M: GemmKernel> {
    pub transpose_a: bool,
    pub transpose_b: bool,
    pub matmul: M,
}

impl<M: GemmKernel> fmt::Display for GemmImpl<M> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.matmul)
    }
}

impl<M: GemmKernel> GemmImpl<M> {
    pub fn new(transpose_a: bool, transpose_b: bool) -> Self {
        Self { transpose_a, transpose_b, matmul: M::default() }
    }

    pub fn output_shape<D: DimLike + One>(&self, a: &[D], b: &[D]) -> TVec<D> {
        let rank = a.len();
        let mut output: TVec<D> = (0..rank - 2)
            .map(|ix| if a[ix].is_one() { b[ix].clone() } else { a[ix].clone() })
            .collect();
        output.push(a[rank - 2 + self.transpose_a as usize].clone());
        output.push(b[rank - 2 + !self.transpose_b as usize].clone());
        output
    }

    pub fn output_facts(
        &self,
        shape: &[TDim],
        a_dt: DatumType,
        b_dt: DatumType,
    ) -> TractResult<TVec<TypedFact>> {
        let out_dt = self.matmul.output_dt(a_dt, b_dt)?;
        ensure!([DatumType::F16, DatumType::F32, DatumType::BF16].contains(&out_dt));
        Ok(tvec!(out_dt.fact(shape)))
    }

    pub fn eval(
        &self,
        stream: &MetalStream,
        a: &DeviceTensor,
        b: &DeviceTensor,
    ) -> TractResult<DeviceTensor> {
        // For block-quant weights the tensor shape already carries the full logical
        // dimensions [batch, n, k].  No need to chain with the fact shape.
        let b_shape = b.shape().to_vec();

        let c_dt = self.matmul.output_dt(a.datum_type(), b.datum_type())?;
        let c_shape = self.output_shape(a.shape(), &b_shape);
        let c = unsafe { DeviceTensor::uninitialized_dt(c_dt, &c_shape)? };

        self.dispatch_eval(stream, a, b, &c)?;
        stream.wait_until_completed()?;
        Ok(c)
    }

    pub fn dispatch_eval(
        &self,
        stream: &MetalStream,
        a: &DeviceTensor,
        b: &DeviceTensor,
        c: &DeviceTensor,
    ) -> TractResult<()> {
        let _retained = stream.retain_for_dispatch(&[a, b, c]);

        let exotic = match b {
            DeviceTensor::Owned(t) => t.exotic_fact(),
            DeviceTensor::View(t) => t.exotic_fact(),
        };
        let quant_b = exotic
            .and_then(|of| of.downcast_ref::<BlockQuantFact>())
            .and_then(|bqf| ggml_quant(&*bqf.format));
        // For block-quant weights the tensor shape already carries the full logical
        // dimensions [batch, n, k].  No need to chain with the fact shape.
        let b_shape = b.shape().to_vec();

        ensure!(c.shape() == self.output_shape(a.shape(), &b_shape).as_slice());

        if c.shape().iter().product::<usize>() == 0 {
            return Ok(());
        }

        let dispatches = GemmDispatchParams::compute_dispatches_params::<M>(
            [a.datum_type(), b.datum_type(), c.datum_type()],
            a.buffer_offset(),
            a.shape(),
            self.transpose_a,
            b.buffer_offset(),
            &b_shape,
            self.transpose_b,
            quant_b,
            c.buffer_offset(),
            c.shape(),
        )?;

        let a_buff = get_metal_buffer(a);
        let b_buff = get_metal_buffer(b);
        let c_buff = get_metal_buffer(c);

        for d in dispatches {
            self.matmul
                .dispatch_eval(
                    stream,
                    d.clone(),
                    a_buff,
                    b_buff,
                    c_buff,
                )
                .with_context(|| {
                    format!(
                    "Error while performing MatMul with {:?} (a: {:?}), (b: {:?}) = (c: {:?}) for dispatch: {:?}",
                    self.matmul,
                    a.shape(),
                    b.shape(),
                    c.shape(),
                    d,
                )
            })?;
        }

        Ok(())
    }
}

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

#[cfg(test)]
mod tests {
    use crate::utils::with_borrowed_metal_stream;

    use super::*;
    use crate::kernels::matmul::GemmImpl;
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

    pub(crate) fn run_mmm_test_case<K: GemmKernel>(
        (batch, m, k, n): (usize, usize, usize, usize),
        transpose_a: bool,
        transpose_b: bool,
        a_dt: DatumType,
        b_dt: DatumType,
    ) -> TractResult<()> {
        with_borrowed_metal_stream(|stream| {
            let a_shape = if !transpose_a { [batch, m, k] } else { [batch, k, m] };
            let b_shape = if !transpose_b { [batch, k, n] } else { [batch, n, k] };
            let mut a = if a_dt == DatumType::F16 {
                Tensor::from_shape(
                    &a_shape,
                    &(0..batch * m * k)
                        .map(|f| f16::from_f32(f as f32 / (batch * m * k) as f32))
                        .collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_shape(
                    &a_shape,
                    &(0..batch * m * k)
                        .map(|f| f as f32 / (batch * m * k) as f32)
                        .collect::<Vec<_>>(),
                )?
            };

            let mut b = if b_dt == DatumType::F16 {
                Tensor::from_shape(
                    &b_shape,
                    &(0..batch * k * n)
                        .map(|f| f16::from_f32(f as f32 / (batch * n * k) as f32))
                        .collect::<Vec<_>>(),
                )?
            } else {
                Tensor::from_shape(
                    &b_shape,
                    &(0..batch * k * n)
                        .map(|f| f as f32 / (batch * m * k) as f32)
                        .collect::<Vec<_>>(),
                )?
            };

            if a_dt == DatumType::BF16 {
                a = a.cast_to_dt(DatumType::BF16)?.into_owned();
            }
            if b_dt == DatumType::BF16 {
                b = b.cast_to_dt(DatumType::BF16)?.into_owned();
            }

            let metal_output = GemmImpl::<K>::new(transpose_a, transpose_b).eval(
                stream,
                &a.clone().into_device()?,
                &b.clone().into_device()?,
            )?;

            let matmul = PrefixMatMul {
                transpose_a,
                transpose_b,
                transpose_c: false,
                compute_dt: Some(DatumType::F32),
            };

            // Compare to full precision
            if a_dt == DatumType::F16 && !(b_dt == DatumType::F16) {
                a = a.clone().cast_to_dt(DatumType::F32).unwrap().into_owned();
            }
            if b_dt == DatumType::F16 && !(a_dt == DatumType::F16) {
                b = b.clone().cast_to_dt(DatumType::F32).unwrap().into_owned();
            }

            let output = args_1!(
                matmul
                    .eval(&EvalContext::out_of_plan(), tvec![a.into_tvalue(), b.into_tvalue()])?
            );
            metal_output.to_host()?.close_enough(&output, Approximation::SuperApproximate)?;
            Ok(())
        })
    }

    // Skinny-M bake-off: which GEMM kernel wins for the shapes a decode step
    // produces (M small, N large). The winner is device-dependent, so this
    // prints a table rather than asserting.
    //   cargo test -p tract-metal bench_skinny_gemm -- --ignored --nocapture
    #[test]
    #[ignore]
    // The objc msg_send!/sel! macros expand to a cargo-clippy cfg check.
    #[allow(unexpected_cfgs)]
    fn bench_skinny_gemm() -> TractResult<()> {
        use std::time::Instant;
        with_borrowed_metal_stream(|stream| {
            let device = metal::Device::system_default().unwrap();
            let arch: String = unsafe {
                use metal::foreign_types::ForeignTypeRef;
                use objc::runtime::Object;
                use objc::{msg_send, sel, sel_impl};
                let dev: *mut Object = device.as_ref().as_ptr() as *mut Object;
                let a: *mut Object = msg_send![dev, architecture];
                let n: *mut Object = msg_send![a, name];
                let c: *const std::os::raw::c_char = msg_send![n, UTF8String];
                std::ffi::CStr::from_ptr(c).to_string_lossy().into_owned()
            };
            println!("  device: {} arch: {arch}", device.name());
            for dt in [DatumType::F16, DatumType::F32] {
                for (k, n) in [(2048usize, 2048usize), (2048, 32000)] {
                    println!("\n  {dt:?} K={k} N={n} (x @ w.T)");
                    println!("    M  |    Mlx ms |   Ggml ms | Ggml/Mlx | gemv_wide ms");
                    for m in [1usize, 2, 4, 8, 16] {
                        let a = Tensor::zero_dt(dt, &[1, m, k])?.into_device()?;
                        // transposed weights: [n, k], the layout a Linear keeps
                        let b = Tensor::zero_dt(dt, &[1, n, k])?.into_device()?;
                        let c = unsafe { DeviceTensor::uninitialized_dt(dt, &[1, m, n])? };
                        let time = |run: &dyn Fn() -> TractResult<()>| -> TractResult<f64> {
                            for _ in 0..3 {
                                run()?;
                                stream.wait_until_completed()?;
                            }
                            let mut best = f64::MAX;
                            for _ in 0..5 {
                                let t = Instant::now();
                                for _ in 0..20 {
                                    run()?;
                                }
                                stream.wait_until_completed()?;
                                best = best.min(t.elapsed().as_secs_f64() / 20.0);
                            }
                            Ok(best)
                        };
                        let mlx = time(&|| {
                            GemmImpl::<MlxGemm>::new(false, true).dispatch_eval(stream, &a, &b, &c)
                        })?;
                        let ggml = time(&|| {
                            GemmImpl::<GgmlGemm>::new(false, true).dispatch_eval(stream, &a, &b, &c)
                        })?;
                        // forced past mlx's own arch gate, to get a number here
                        let wide = mlx_gemm::gemv_wide_config(m, n, k, Some(15))
                            .map(|cfg| {
                                time(&|| {
                                    mlx_gemm::dispatch_metal_mlx_gemv_wide(
                                        stream,
                                        dt,
                                        (m, n, k),
                                        &cfg,
                                        get_metal_buffer(&a),
                                        a.buffer_offset(),
                                        get_metal_buffer(&b),
                                        b.buffer_offset(),
                                        get_metal_buffer(&c),
                                        c.buffer_offset(),
                                    )
                                })
                            })
                            .transpose()?;
                        println!(
                            "    {m:<2} | {:9.4} | {:9.4} | {:8.2}x | {}",
                            mlx * 1e3,
                            ggml * 1e3,
                            ggml / mlx,
                            match wide {
                                Some(w) => format!("{:9.4} ({:.2}x vs Mlx)", w * 1e3, mlx / w),
                                None => "        - ".to_string(),
                            }
                        );
                    }
                }
            }
            Ok(())
        })
    }

    // Expected offsets keep their `1 *` batch-index factor so each one reads as
    // `batch * stride`, matching the batch being dispatched.
    #[allow(clippy::identity_op)]
    #[test]
    fn test_gemm_dispatches_params() -> TractResult<()> {
        let dt = DatumType::F32;
        let (m, k, n) = (2, 3, 4);
        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[1, m, k],
                false,
                0,
                &[1, k, n],
                false,
                None,
                0,
                &[1, m, n],
            )?,
            vec![GemmDispatchParams {
                dts: [dt; 3],
                a_batch: 1,
                b_batch: 1,
                m,
                n,
                k,
                transpose_a: false,
                a_offset: 0,
                transpose_b: false,
                b_offset: 0,
                quant_b: None,
                c_offset: 0,
                a_strides: natural_strides(&[1, m, k]),
                b_strides: natural_strides(&[1, k, n])
            }]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[10, m, k],
                false,
                0,
                &[10, k, n],
                false,
                None,
                0,
                &[10, m, n],
            )?,
            vec![GemmDispatchParams {
                dts: [dt; 3],
                a_batch: 10,
                b_batch: 10,
                m,
                n,
                k,
                transpose_a: false,
                a_offset: 0,
                transpose_b: false,
                b_offset: 0,
                quant_b: None,
                c_offset: 0,
                a_strides: natural_strides(&[10, m, k]),
                b_strides: natural_strides(&[10, k, n])
            }]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[1, m, k],
                false,
                0,
                &[2, k, n],
                false,
                None,
                10,
                &[2, m, n],
            )?,
            vec![
                GemmDispatchParams {
                    dts: [dt; 3],
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a: false,
                    a_offset: 0,
                    transpose_b: false,
                    b_offset: 0,
                    quant_b: None,
                    c_offset: 10,
                    a_strides: natural_strides(&[1, m, k]),
                    b_strides: natural_strides(&[2, k, n])
                },
                GemmDispatchParams {
                    dts: [dt; 3],
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a: false,
                    a_offset: 0,
                    transpose_b: false,
                    b_offset: 1 * n * k * dt.size_of(),
                    quant_b: None,
                    c_offset: 10 + m * n * dt.size_of(),
                    a_strides: natural_strides(&[1, m, k]),
                    b_strides: natural_strides(&[2, k, n])
                }
            ]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[2, k, m],
                true,
                0,
                &[2, k, n],
                false,
                None,
                100,
                &[2, m, n],
            )?,
            vec![GemmDispatchParams {
                dts: [dt; 3],
                a_batch: 2,
                b_batch: 2,
                m,
                n,
                k,
                transpose_a: true,
                a_offset: 0,
                transpose_b: false,
                b_offset: 0,
                quant_b: None,
                c_offset: 100,
                a_strides: natural_strides(&[2, k, m]),
                b_strides: natural_strides(&[2, k, n])
            }]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[2, k, m],
                true,
                0,
                &[1, k, n],
                false,
                None,
                100,
                &[2, m, n],
            )?,
            vec![
                GemmDispatchParams {
                    dts: [dt; 3],
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a: true,
                    a_offset: 0,
                    transpose_b: false,
                    b_offset: 0,
                    quant_b: None,
                    c_offset: 100,
                    a_strides: natural_strides(&[2, k, m]),
                    b_strides: natural_strides(&[1, k, n])
                },
                GemmDispatchParams {
                    dts: [dt; 3],
                    a_batch: 1,
                    b_batch: 1,
                    m,
                    n,
                    k,
                    transpose_a: true,
                    a_offset: 1 * m * k * dt.size_of(),
                    transpose_b: false,
                    b_offset: 0,
                    quant_b: None,
                    c_offset: 100 + 1 * m * n * dt.size_of(),
                    a_strides: natural_strides(&[2, k, m]),
                    b_strides: natural_strides(&[1, k, n])
                }
            ]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<MlxGemm>(
                [dt; 3],
                0,
                &[10, m, k],
                false,
                10,
                &[1, k, n],
                false,
                None,
                0,
                &[10, m, n],
            )?,
            vec![GemmDispatchParams {
                dts: [dt; 3],
                a_batch: 1,
                b_batch: 1,
                m: 10 * m,
                n,
                k,
                transpose_a: false,
                a_offset: 0,
                transpose_b: false,
                b_offset: 10,
                quant_b: None,
                c_offset: 0,
                a_strides: natural_strides(&[10, m, k]),
                b_strides: natural_strides(&[1, k, n])
            }]
        );

        assert_eq!(
            GemmDispatchParams::compute_dispatches_params::<GgmlGemm>(
                [dt; 3],
                0,
                &[4, m, k],
                false,
                0,
                &[2, k, n],
                false,
                None,
                0,
                &[4, m, n],
            )?,
            vec![GemmDispatchParams {
                dts: [dt; 3],
                a_batch: 4,
                b_batch: 2,
                m,
                n,
                k,
                transpose_a: false,
                a_offset: 0,
                transpose_b: false,
                b_offset: 0,
                quant_b: None,
                c_offset: 0,
                a_strides: natural_strides(&[4, m, k]),
                b_strides: natural_strides(&[2, k, n])
            },]
        );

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
        fn mmm_mfa_prop_f32(pb in any::<MmmProblem<MfaGemm, f32>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Close).is_ok())
        }

        #[test]
        fn mmm_mfa_prop_f16(pb in any::<MmmProblem<MfaGemm, f16>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_mlx_prop_f32(pb in any::<MmmProblem<MlxGemm, f32>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_mlx_prop_f16(pb in any::<MmmProblem<MlxGemm, f16>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_mpp_prop_f32(pb in any::<MmmProblem<MppGemm, f32>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_mpp_prop_f16(pb in any::<MmmProblem<MppGemm, f16>>()) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_mlx_prop_bf16(pb in any::<MmmProblem<MlxGemm, bf16>>()) {
            if crate::metal_supports_bf16() {
                let output = pb.run().unwrap();
                prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
            }
        }

        #[test]
        fn mmm_mpp_prop_bf16(pb in any::<MmmProblem<MppGemm, bf16>>()) {
            if crate::metal_supports_bf16() && MppGemm::is_available() {
                let output = pb.run().unwrap();
                prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
            }
        }

        #[test]
        fn mmm_ggml_prop_f32(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: None,
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: None,
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q8_0(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q8_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q8_0_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q8_0),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4_k(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q4_k_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q4_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q6_k(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q6_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q6_k_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q6_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q5_k(pb in <MmmProblem<GgmlGemm, f32>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q5_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::Approximate).is_ok())
        }

        #[test]
        fn mmm_ggml_prop_q5_k_f16(pb in <MmmProblem<GgmlGemm, f16>>::arbitrary_with(
            MmmProblemParams {
                force_k_as_inner_axis: true,
                weights_format: Some(&Q5_K),
            }
        )) {
            let output = pb.run().unwrap();
            prop_assert!(output.close_enough(&pb.reference().unwrap(), Approximation::VeryApproximate).is_ok())
        }
    }

    /// Block-quantized GEMVs (n = 1), GEMMs (n > 8) and a tile taller than 64 rows, over
    /// several batches.
    #[test]
    fn mmm_ggml_block_quant_edges() -> TractResult<()> {
        let formats: [&'static dyn BlockQuant; 5] = [&Q4_0, &Q8_0, &Q4_K, &Q6_K, &Q5_K];
        for format in formats {
            let k = format.block_len() * 3;
            for (b, m, n) in [(1, 1, 1), (2, 1, 37), (1, 9, 37), (1, 130, 128), (3, 17, 5)] {
                let data = |len: usize| (0..len).map(|i| (i % 7) as f32 / 7.0).collect_vec();
                let pb = MmmProblem::<GgmlGemm, f32> {
                    b,
                    m,
                    k,
                    n,
                    lhs: data(b * m * k),
                    transpose_lhs: false,
                    rhs: data(b * n * k),
                    transpose_rhs: true,
                    weights_format: Some(format),
                    _phantom: std::marker::PhantomData,
                };
                pb.run()?
                    .close_enough(&pb.reference()?, Approximation::Approximate)
                    .with_context(|| format!("{format:?} b={b} m={m} k={k} n={n}"))?;
            }
        }
        Ok(())
    }

    #[derive(Default, Debug, Clone)]
    pub struct MmmProblemParams {
        pub force_k_as_inner_axis: bool,
        pub weights_format: Option<&'static dyn BlockQuant>,
    }

    #[derive(Debug)]
    pub struct MmmProblem<K: GemmKernel, F: Datum + Float>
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
        pub _phantom: std::marker::PhantomData<K>,
    }

    impl<K, F> Arbitrary for MmmProblem<K, F>
    where
        K: GemmKernel,
        F: Datum + Float,
        f32: AsPrimitive<F>,
    {
        type Parameters = MmmProblemParams;
        type Strategy = BoxedStrategy<Self>;

        fn arbitrary_with(params: MmmProblemParams) -> Self::Strategy {
            (1usize..4, 1usize..128, 1usize..256, 1usize..128)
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
                        _phantom: std::marker::PhantomData,
                    }
                })
                .boxed()
        }
    }

    /// Batched `lhs · rhs`, each dot product summed sequentially in f16: the golden of a kernel
    /// that accumulates in f16. `PrefixMatMul::eval` accumulates f16 in f32.
    fn f16_summed_matmul(
        lhs: &Tensor,
        rhs: &Tensor,
        transpose_lhs: bool,
        transpose_rhs: bool,
    ) -> TractResult<Tensor> {
        let lhs = lhs.cast_to::<f16>()?;
        let rhs = rhs.cast_to::<f16>()?;
        let lhs = lhs.to_plain_array_view::<f16>()?.into_dimensionality::<tract_ndarray::Ix3>()?;
        let rhs = rhs.to_plain_array_view::<f16>()?.into_dimensionality::<tract_ndarray::Ix3>()?;
        let products = lhs
            .outer_iter()
            .zip(rhs.outer_iter())
            .map(|(a, b)| {
                let a = if transpose_lhs { a.reversed_axes() } else { a };
                let b = if transpose_rhs { b.reversed_axes() } else { b };
                a.dot(&b)
            })
            .collect::<Vec<_>>();
        let views = products.iter().map(|p| p.view()).collect::<Vec<_>>();
        Ok(tract_ndarray::stack(tract_ndarray::Axis(0), &views)?.into_tensor())
    }

    impl<K, F> MmmProblem<K, F>
    where
        K: GemmKernel,
        F: Datum + Float + std::ops::AddAssign,
        f32: AsPrimitive<F>,
    {
        pub fn reference(&self) -> TractResult<Tensor> {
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
            // The golden accumulates in each kernel's own precision: GGML and MLX accumulate in
            // f32, MFA's GEMM in the operand type.
            let acc_dt = K::accumulator_dt(F::datum_type());
            if acc_dt == DatumType::F16 {
                return f16_summed_matmul(
                    &lhs_tensor,
                    &rhs_tensor,
                    self.transpose_lhs,
                    self.transpose_rhs,
                );
            }
            let matmul = PrefixMatMul {
                transpose_a: self.transpose_lhs,
                transpose_b: self.transpose_rhs,
                transpose_c: false,
                compute_dt: Some(acc_dt),
            };
            let output = matmul.eval(
                &EvalContext::out_of_plan(),
                tvec![lhs_tensor.into_tvalue(), rhs_tensor.into_tvalue()],
            )?;

            Ok(output[0].clone().into_tensor())
        }

        pub fn run(&self) -> TractResult<Tensor> {
            with_borrowed_metal_stream(|stream| {
                let lhs = if self.transpose_lhs {
                    Tensor::from_shape(&[self.b, self.k, self.m], &self.lhs)?.into_device()?
                } else {
                    Tensor::from_shape(&[self.b, self.m, self.k], &self.lhs)?.into_device()?
                };
                let rhs = if self.transpose_rhs {
                    if let Some(format) = self.weights_format {
                        let b_quant = format.quant_f32(
                            &self
                                .rhs
                                .clone()
                                .into_iter()
                                .map(|x| x.to_f32().unwrap())
                                .collect_vec(),
                        )?;

                        BlockQuantStorage::new(
                            tract_core::dyn_clone::clone_box(format),
                            self.b * self.n,
                            self.k,
                            Arc::new(b_quant),
                        )?
                        .into_tensor_with_shape(f32::datum_type(), &[self.b, self.n, self.k])
                    } else {
                        Tensor::from_shape(&[self.b, self.n, self.k], &self.rhs)?
                    }
                } else {
                    Tensor::from_shape(&[self.b, self.k, self.n], &self.rhs)?
                }
                .into_device()?;

                let matmul = GemmImpl::<K>::new(self.transpose_lhs, self.transpose_rhs);

                let c = matmul.eval(stream, &lhs, &rhs)?;
                Ok(c.to_host()?.into_tensor())
            })
        }
    }
}
