mod act_f16;
mod add_run;
mod by_scalar;
mod conv_w4;
mod depthwise;
mod exp;
mod gelu;
mod gelu_fused;
mod hardswish;
mod leaky_relu;
mod ln;
mod max;
mod max_pool;
mod min;
mod nearest_upsample;
mod panel_extract;
mod panel_sum;
pub mod quantize;
mod rms_norm;
mod silu;
mod silu_fused;
mod softmax_rows;
mod sum;
mod unicast;

#[cfg(target_arch = "aarch64")]
pub use act_f16::arm64simd_sigmoid_f16_4n;
#[cfg(target_arch = "aarch64")]
pub use act_f16::arm64simd_silu_f16_4n;
#[cfg(target_arch = "aarch64")]
pub use act_f16::arm64simd_silu_f16_lut_8n;
#[cfg(target_arch = "aarch64")]
pub use act_f16::arm64simd_sum_f16_f32;
#[cfg(target_arch = "aarch64")]
pub use act_f16::arm64simd_tanh_f16_4n;
#[cfg(target_arch = "aarch64")]
pub(crate) use act_f16::cvt_f16_to_f32;
#[cfg(target_arch = "aarch64")]
pub(crate) use act_f16::cvt_f32_to_f16;
#[cfg(target_arch = "aarch64")]
pub use by_scalar::*;
#[cfg(target_arch = "aarch64")]
pub use depthwise::depthwise_c_f32 as arm64simd_depthwise_c_f32;
#[cfg(target_arch = "aarch64")]
pub use depthwise::depthwise_rows_f32 as arm64simd_depthwise_rows_f32;
#[cfg(target_arch = "aarch64")]
pub use depthwise::depthwise_w_f32 as arm64simd_depthwise_w_f32;
#[cfg(target_arch = "aarch64")]
pub use exp::arm64simd_exp_f32_16n;
#[cfg(target_arch = "aarch64")]
pub use gelu::arm64simd_gelu_f32_4n;
#[cfg(target_arch = "aarch64")]
pub use gelu_fused::arm64simd_gelu_f32_4n_fused;
#[cfg(target_arch = "aarch64")]
pub use hardswish::arm64simd_hardswish_f32_8n;
#[cfg(target_arch = "aarch64")]
pub use leaky_relu::arm64simd_leaky_relu_f32_8n;
#[cfg(target_arch = "aarch64")]
pub use ln::arm64simd_ln_f32_16n;
#[cfg(target_arch = "aarch64")]
pub use max::arm64simd_max_f32_16n;
#[cfg(target_arch = "aarch64")]
pub use max_pool::max_pool_2x2_planes_f16 as arm64simd_max_pool_2x2_planes_f16;
#[cfg(target_arch = "aarch64")]
pub use max_pool::max_pool_2x2_valid_f32 as arm64simd_max_pool_2x2_valid_f32;
#[cfg(target_arch = "aarch64")]
pub use min::arm64simd_min_f32_16n;
#[cfg(target_arch = "aarch64")]
pub use nearest_upsample::arm64simd_nearest_upsample_w2_f16;
#[cfg(target_arch = "aarch64")]
pub use nearest_upsample::arm64simd_nearest_upsample_w2_f32;
#[cfg(target_arch = "aarch64")]
pub use panel_sum::arm64simd_panel_sum_i8;
#[cfg(target_arch = "aarch64")]
pub use panel_sum::arm64simd_panel_sum_u8;
#[cfg(target_arch = "aarch64")]
pub use rms_norm::rms_norm_f32 as arm64simd_rms_norm_f32;
#[cfg(target_arch = "aarch64")]
pub use silu::arm64simd_silu_f32_4n;
#[cfg(target_arch = "aarch64")]
pub use silu_fused::arm64simd_silu_f32_4n_fused;
#[cfg(target_arch = "aarch64")]
pub use sum::arm64simd_sum_f32_16n;
#[cfg(target_arch = "aarch64")]
pub use unicast::*;

use crate::block_quant::{PackedBlockQuantFormat, Q2_0_T, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::pack::PackedFormat;

use super::Kind;

fn a55() -> isize {
    if *super::KIND == Kind::CortexA55 { 1 } else { -1 }
}

fn a53() -> isize {
    if *super::KIND == Kind::CortexA53 { 1 } else { -1 }
}

MMMExternKernel!(aarch64; arm64simd_mmm_f32_8x8_a55 <f32>(8,  8)@(16, 16) boost(a55));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_12x8_a55<f32>(12, 8)@(16, 16) boost(a55));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_16x4_a55<f32>(16, 4)@(16, 16) boost(a55));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_24x4_a55<f32>(24, 4)@(16, 16) boost(a55));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_64x1_a55<f32>(64, 1)@(16, 16) boost(a55));

MMMExternKernel!(aarch64; arm64simd_mmm_f32_16x4_a53<f32>(16, 4)@(16, 16) boost(a53));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_24x4_a53<f32>(24, 4)@(16, 16) boost(a53));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_8x8_a53 <f32>(8,  8)@(16, 16) boost(a53));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_12x8_a53<f32>(12, 8)@(16, 16) boost(a53));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_64x1_a53<f32>(64, 1)@(16, 16) boost(a53));

MMMExternKernel!(aarch64; arm64simd_mmm_f32_16x4_gen<f32>(16, 4)@(16, 16));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_24x4_gen<f32>(24, 4)@(16, 16));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_8x8_gen <f32>(8,  8)@(16, 16));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_12x8_gen<f32>(12, 8)@(16, 16));
MMMExternKernel!(aarch64; arm64simd_mmm_f32_64x1_gen<f32>(64, 1)@(16, 16));

fn q40p32z16se() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q4_0, 32, 16, true)
}

fn q4kp32z16() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q4_K, 32, 16, false)
}

fn q5kp32z16() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q5_K, 32, 16, false)
}

fn q6kp32z16() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q6_K, 32, 16, false)
}

fn q80p32() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q8_0, 32, 1, false)
}

fn q20tp32() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::new(&Q2_0_T, 32, 0, false)
}

MMMExternKernel!(aarch64; arm64simd_mmm_f32_32x1_gen<f32>(32, 1)@(16, 16)
    packing[1] = q40f16 => |k| k.with_packing(q40p32z16se(), f16::packing(1));
    packing[2] = q40f32 => |k| k.with_packing(q40p32z16se(), f32::packing(1));
    packing[3] = f16f16 => |k| k.with_packing(f16::packing(32), f16::packing(1));
    packing[4] = f32f16 => |k| k.with_packing(f32::packing(32), f16::packing(1));
    packing[5] = f16f32 => |k| k.with_packing(f16::packing(32), f32::packing(1));
    packing[6] = q4kf16 => |k| k.with_packing(q4kp32z16(), f16::packing(1));
    packing[7] = q4kf32 => |k| k.with_packing(q4kp32z16(), f32::packing(1));
    packing[8] = q6kf16 => |k| k.with_packing(q6kp32z16(), f16::packing(1));
    packing[9] = q6kf32 => |k| k.with_packing(q6kp32z16(), f32::packing(1));
    packing[10] = q80f16 => |k| k.with_packing(q80p32(), f16::packing(1));
    packing[11] = q80f32 => |k| k.with_packing(q80p32(), f32::packing(1));
    packing[12] = q5kf16 => |k| k.with_packing(q5kp32z16(), f16::packing(1));
    packing[13] = q5kf32 => |k| k.with_packing(q5kp32z16(), f32::packing(1));
    packing[14] = q20tf16 => |k| k.with_packing(q20tp32(), f16::packing(1));
    packing[15] = q20tf32 => |k| k.with_packing(q20tp32(), f32::packing(1));

    store(f16)
);

MMMExternKernel!(aarch64; arm64simd_mmm_f32_32x3_gen<f32>(32, 3)@(16, 16)
    packing[1] = f32f16 => |k| k.with_packing(f32::packing(32), f16::packing(3));
    packing[2] = f16f32 => |k| k.with_packing(f16::packing(32), f32::packing(3));
    packing[3] = f16f16 => |k| k.with_packing(f16::packing(32), f16::packing(3));

    store(f16)
);

MMMExternKernel!(aarch64; arm64simd_mmm_i32_8x8<i32>(8, 8)@(16, 16)
   packing[1] = i8i8 => |k| k.with_packing(PackedFormat::new(DatumType::I8, 8, 16), PackedFormat::new(DatumType::I8, 8, 16));

   store(i8)
);

// SDOT (FEAT_DotProd) variant: 4-K reduction per instruction (~4x the SMLAL
// 8x8 above). Uses the K=4-inner PackedI8K4 packing; identical v16..v31 tile
// layout, so it reuses all the i32 fuse/store/q_scale machinery.
//
// Gated on `tract_arm64_dotprod` (set by build.rs when the assembler can encode
// `sdot`; binutils < 2.30 cannot). On old toolchains the kernel is omitted and
// dispatch falls back to the SMLAL 8x8 i32 kernel.
// bf16 x bf16 into f32 accumulators with BFDOT, both operands packed by K pairs. BFDOT treats
// bf16 subnormals as zero and rounds its products to odd before the accumulation: that is the
// platform's native bf16 behaviour. Packing 0 is the plain f32 loop of the generic kernel of the
// same shape, never preferred over it: these kernels only win the bf16 queries.
#[cfg(tract_arm64_bf16)]
MMMExternKernel! { aarch64; arm64bf16_mmm_f32_8x8<f32>(8, 8)@(16, 16) isa(Aarch64Bf16)
    packing[1] = bf16bf16 => |k| k.with_packing(crate::pack::PackedHalfPairs::bf16(8), crate::pack::PackedHalfPairs::bf16(8));
    boost(|| crate::isa::NEVER_PREFERRED)
    store(bf16)
}
#[cfg(tract_arm64_bf16)]
MMMExternKernel! { aarch64; arm64bf16_mmm_f32_64x1<f32>(64, 1)@(16, 16) isa(Aarch64Bf16)
    packing[1] = bf16bf16 => |k| k.with_packing(crate::pack::PackedHalfPairs::bf16(64), crate::pack::PackedHalfPairs::bf16(1));
    boost(|| crate::isa::NEVER_PREFERRED)
    store(bf16)
}

#[cfg(tract_arm64_dotprod)]
MMMExternKernel!(aarch64; arm64simd_mmm_i32_8x8_dot<i32>(8, 8)@(16, 16)
   isa(Aarch64DotProd)
   packing[1] = i8i8 => |k| k.with_packing(crate::pack::PackedI8K4::new(8), crate::pack::PackedI8K4::new(8));

   store(i8)
);

// SMMLA (FEAT_I8MM) variant of the SDOT kernel, twice the products per instruction. Only the A side,
// the weights of a convolution or of a dense layer, has a packing of its own.
#[cfg(tract_arm64_i8mm)]
MMMExternKernel!(aarch64; arm64simd_mmm_i32_8x8_mmla<i32>(8, 8)@(16, 16)
   isa(Aarch64I8mm)
   packing[1] = i8i8 => |k| k.with_packing(crate::pack::PackedI8K8::new(8), crate::pack::PackedI8K4::new(8));
   boost(|| 1)
   store(i8)
);

MMMExternKernel!(aarch64; arm64simd_mmm_i32_64x1<i32>(64, 1)@(16, 1)
   packing[1] = i8i8 => |k| k.with_packing(PackedFormat::new(DatumType::I8, 64,16), PackedFormat::new(DatumType::I8, 1, 1));

   store(i8)
);

// SDOT variant of the n=1 int8 kernel. Same 64x1 tile as the SMLAL kernel,
// with the K=4-inner PackedI8K4 layout the 8x8 SDOT kernel already uses.
#[cfg(tract_arm64_dotprod)]
MMMExternKernel!(aarch64; arm64simd_mmm_i32_64x1_dot<i32>(64, 1)@(16, 1)
   isa(Aarch64DotProd)
   packing[1] = i8i8 => |k| k.with_packing(crate::pack::PackedI8K4::new(64), crate::pack::PackedI8K4::new(1));

   store(i8)
);

routine_ew_extern!(aarch64; Tanh, f32, arm64simd_tanh_f32_4n, 4, 4);
routine_ew_extern!(aarch64; Sigmoid, f32, arm64simd_sigmoid_f32_4n, 4, 4);

#[cfg(all(test, tract_arm64_bf16))]
mod tests {
    use super::*;
    use crate::frame::mmm::{AsInputValue, FusedSpec};
    use crate::isa::Isa;
    use crate::mmm::Query;
    use tract_data::internal::*;

    /// bf16 weights and activations run on the BFDOT kernels where the arm64bf16 tier applies
    /// (only the GEMV on SME and AMX hosts), with an odd K, and f32 matmuls never pick them.
    #[test]
    fn bf16_activations_run_on_bfdot() -> TractResult<()> {
        let isa = crate::isa::native();
        let matrix_unit = isa.has(Isa::Aarch64Sme) || isa.has(Isa::Aarch64AppleAmx);
        #[cfg(tract_sve_bf16)]
        if isa.has(Isa::Aarch64Sve2) && !crate::arm64::sve::is_neon_sized() {
            return Ok(());
        }
        if !isa.has(Isa::Aarch64Bf16) {
            return Ok(());
        }
        let dispatch = crate::MmmDispatch::native();
        let (m, k) = (150usize, 45usize);
        for (n, expected) in [
            (1usize, arm64bf16_mmm_f32_64x1.name.as_str()),
            (8, arm64bf16_mmm_f32_8x8.name.as_str()),
            (13, arm64bf16_mmm_f32_8x8.name.as_str()),
        ] {
            if matrix_unit && n > 1 {
                continue;
            }
            let query = |weight: DatumType, activation| Query {
                weight: weight.into(),
                activation,
                accumulators: tvec!(DatumType::F32),
                store: Some(DatumType::F32),
                allow_extractor: true,
                m: Some(m),
                k: Some(k),
                n: Some(n),
            };
            let f32_pick = dispatch.pick(&query(DatumType::F32, DatumType::F32)).unwrap();
            assert!(!f32_pick.0.name().starts_with("arm64bf16"), "f32 got {}", f32_pick.0.name());
            let (mmm, packing, pe) = dispatch
                .pick(&query(DatumType::BF16, DatumType::BF16))
                .context("no kernel for bf16 x bf16")?;
            assert_eq!(mmm.name(), expected);
            assert!(pe.is_none());
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 23) as f32 - 11.0) / 8.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0).collect();
            let a = tract_ndarray::Array2::from_shape_vec((m, k), a)?.into_tensor();
            let b = tract_ndarray::Array2::from_shape_vec((k, n), b)?.into_tensor();
            let (pack_a, pack_b) = &mmm.packings()[packing];
            let pa = pack_a.prepare_one(&*a.cast_to_dt(DatumType::BF16)?, 1, 0)?;
            let pb = pack_b.prepare_one(&*b.cast_to_dt(DatumType::BF16)?, 0, 1)?;
            let mut c = Tensor::zero::<f32>(&[m, n])?;
            unsafe {
                let store = mmm.c_view(Some(0), Some(1)).wrap(&mut c.view_mut());
                mmm.run(
                    m,
                    n,
                    &[
                        FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(&*pa),
                            b: AsInputValue::Borrowed(&*pb),
                            packing,
                        },
                        FusedSpec::Store(store),
                    ],
                )?;
            }
            let expected = a
                .to_plain_array_view::<f32>()?
                .into_dimensionality::<tract_ndarray::Ix2>()?
                .dot(&b.to_plain_array_view::<f32>()?.into_dimensionality::<tract_ndarray::Ix2>()?)
                .into_tensor();
            c.close_enough(&expected, Approximation::Close)
                .with_context(|| format!("n={n} {}", mmm.name()))?;
        }
        Ok(())
    }
}

#[cfg(all(test, tract_arm64_dotprod))]
mod sdot_n1_tests {
    use super::*;
    use crate::frame::mmm::kernel::MatMatMulKer;
    use crate::frame::mmm::tests::packed_packed::PackedPackedProblem;
    use crate::isa::Isa;
    use tract_data::internal::*;

    fn values(len: usize, salt: usize) -> Vec<f32> {
        (0..len).map(|i| ((i * 7 + salt) % 17) as f32 - 8.0).collect()
    }

    /// The frame passes the unpadded K, and a partial row panel still has to match the reference.
    #[test]
    fn sdot_64x1_frame_matches_reference() -> TractResult<()> {
        if !arm64simd_mmm_i32_64x1_dot.runnable() {
            return Ok(());
        }
        for (m, k) in [(64usize, 64usize), (64, 1), (64, 5), (65, 7), (1, 3), (128, 16), (70, 13)] {
            let a = values(m * k, 1);
            let b = values(k, 3);
            PackedPackedProblem::frame(&*arm64simd_mmm_i32_64x1_dot, 1, m, 1, a, b)
                .check()
                .with_context(|| format!("i32 m={m} k={k}"))?;
        }
        // k=1 keeps the accumulator inside i8, so the byte store can be checked directly.
        let a = values(65, 1);
        let b = values(1, 3);
        PackedPackedProblem::frame(&*arm64simd_mmm_i32_64x1_dot, 1, 65, 1, a, b)
            .with_output_type(DatumType::I8)
            .check()?;
        Ok(())
    }

    /// The NEON tier picks the SDOT 64x1 when FEAT_DotProd is present. SVE2 names its own 64x1
    /// at a higher precedence, and a host with vectors longer than the NEON ones keeps it.
    #[test]
    fn n1_int8_prefers_sdot_64x1() {
        let isa = crate::isa::native();
        if !isa.has(Isa::Aarch64DotProd) || !arm64simd_mmm_i32_64x1_dot.runnable() {
            return;
        }
        let picked = crate::MmmDispatch::native()
            .preferred_kernel(DatumType::I32, Some(64), Some(64), Some(1))
            .expect("n=1 int8 kernel");
        assert_eq!(picked.name(), n1_i32_kernel(&isa));
    }

    fn n1_i32_kernel(isa: &crate::isa::IsaSet) -> &'static str {
        #[cfg(tract_sve)]
        if isa.has(Isa::Aarch64Sve2) && !crate::arm64::sve::is_neon_sized() {
            return super::super::sve::sve_mmm_i32_64x1.name.as_str();
        }
        let _ = isa;
        arm64simd_mmm_i32_64x1_dot.name.as_str()
    }
}
