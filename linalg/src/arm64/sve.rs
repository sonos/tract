// `tract_sve` is set by build.rs only on aarch64-linux when the C compiler
// supports SVE intrinsics. The kernel registration + extern live behind it so
// non-SVE builds never reference the (absent) C symbol.
#[cfg(tract_sve)]
#[cfg(tract_sve)]
use crate::mmm::*;
#[cfg(tract_sve)]
use crate::pack::PackedFormat;
// Explicit import so `f16` is tract's half::f16 (LADatum), not rustc's builtin
// primitive f16 — a glob import would not shadow the primitive.
#[cfg(tract_sve_fp16)]
use tract_data::prelude::f16;

// f32 SVE kernel can't do LeakyRelu or the i32 quantization ops (matches the
// arm64simd / SME f32 CAN_FUSE).
#[cfg(tract_sve)]
const CAN_FUSE: fn(&FusedSpec) -> bool = |f| {
    !matches!(
        f,
        FusedSpec::LeakyRelu(_)
            | FusedSpec::QScale(_, _, _)
            | FusedSpec::RoundingShiftRight(_, _)
            | FusedSpec::ShiftLeft(_)
    )
};

// The i32 quantized kernel keeps the quantization fuse ops (QScale /
// RoundingShiftRight / ShiftLeft) — they are the whole point of a quantized
// kernel — and excludes only LeakyRelu (matches arm64simd's i32 surface; i32
// LeakyRelu has no practical use and the C kernel does not implement it).
#[cfg(tract_sve)]
const CAN_FUSE_I32: fn(&FusedSpec) -> bool = |f| !matches!(f, FusedSpec::LeakyRelu(_));

// The VLA SVE f32 GEMM kernel, implemented in C (arm64/sve/sve_mmm_f32.c) since
// Rust has no stable SVE intrinsics. Broadcast-A rank-1 update, N-tile walked in
// svcntw() chunks → correct and full-width at any VL.
#[cfg(tract_sve)]
mod sve_sys {
    use crate::frame::mmm::FusedKerSpec;
    #[cfg(tract_sve_fp16)]
    use tract_data::prelude::f16;
    unsafe extern "C" {
        pub fn sve_mmm_f32_kernel(ops: *const FusedKerSpec<f32>) -> isize;
        pub fn sve_mmv_f32_64x1_kernel(ops: *const FusedKerSpec<f32>) -> isize;
        pub fn sve_mmm_i32_kernel(ops: *const FusedKerSpec<i32>) -> isize;
        pub fn sve_mmm_i32_64x1_kernel(ops: *const FusedKerSpec<i32>) -> isize;
        #[cfg(tract_sve_fp16)]
        pub fn sve_mmm_f16_kernel(ops: *const FusedKerSpec<f16>) -> isize;
        #[cfg(tract_sve_fp16)]
        pub fn sve_mmv_f16_64x1_kernel(ops: *const FusedKerSpec<f16>) -> isize;
        // VLA SVE2 fused row-wise RmsNorm (arm64/sve/sve_rms_norm.c). Plugged
        // the RmsNorm routine when FEAT_SVE2 is present, outranking the
        // NEON 4-lane kernel with wider lanes (vl-dependent) and a predicated
        // tail (no scalar epilogue).
        pub fn sve_rms_norm_f32_kernel(buf: *mut f32, n: i64, eps: f32);
        #[cfg(tract_sve_bf16)]
        pub fn sve_mmm_f32_bf16_kernel(ops: *const FusedKerSpec<f32>) -> isize;
        #[cfg(tract_sve_bf16)]
        pub fn sve_mmv_f32_bf16_64x1_kernel(ops: *const FusedKerSpec<f32>) -> isize;
    }
}

/// Whether the host has SVE vectors no longer than the NEON ones, `TRACT_SVE_DISABLE` or not. The
/// kernels here have at most eight accumulators in flight, the NEON ones sixteen and more: only
/// longer vectors make up for it.
#[cfg(tract_sve)]
pub(super) fn is_neon_sized() -> bool {
    std::arch::is_aarch64_feature_detected!("sve") && rdvl_bytes() <= 16
}

#[cfg(tract_sve)]
fn boost() -> isize {
    if is_neon_sized() { crate::isa::NEVER_PREFERRED } else { 0 }
}

/// The bf16 kernels are never preferred for their plain f32 packing. With vectors no longer than
/// the NEON ones they also rank below the bf16 kernels of NEON.
#[cfg(tract_sve_bf16)]
fn bf16_boost() -> isize {
    use crate::isa::{Isa, NEVER_PREFERRED, peer_of};
    NEVER_PREFERRED
        + if is_neon_sized() { peer_of(Isa::Aarch64Sve2, Isa::Aarch64Bf16) - 1 } else { 0 }
}

/// Public Rust wrapper for the VLA SVE2 RmsNorm kernel, in the shape the RmsNorm routine
/// declares.
///
/// # Safety
/// The host CPU must support SVE2.
#[cfg(tract_sve)]
pub unsafe fn sve_rms_norm_f32(buf: &mut [f32], eps: f32) {
    if buf.is_empty() {
        return;
    }
    unsafe { sve_sys::sve_rms_norm_f32_kernel(buf.as_mut_ptr(), buf.len() as i64, eps) }
}

#[cfg(tract_sve)]
MMMRustKernel!(aarch64; sve_sys::sve_mmm_f32_kernel => sve_mmm_f32_8x8<f32>(8, 8)
    isa(Aarch64Sve2)
    can_fuse(CAN_FUSE)
    boost(boost)
);

// The VLA SVE f32 GEMV kernel (arm64/sve/sve_mmv_f32_64x1.c), MR=64 NR=1,
// dispatched when N == 1 (matrix x f32 column vector).
#[cfg(tract_sve)]
MMMRustKernel!(aarch64; sve_sys::sve_mmv_f32_64x1_kernel => sve_mmv_f32_64x1<f32>(64, 1)
    isa(Aarch64Sve2)
    can_fuse(CAN_FUSE)
    boost(boost)
);

// The SVE f32 kernels built with +bf16: packing 1 is bf16 x bf16 by K pairs into f32 with
// svbfdot, packing 0 the plain f32 loop, never preferred over the +sve build of it.
#[cfg(tract_sve_bf16)]
MMMRustKernel!(aarch64; sve_sys::sve_mmm_f32_bf16_kernel => sve_bf16_mmm_f32_8x8<f32>(8, 8)
    isa(Aarch64Sve2, Aarch64Bf16)
    can_fuse(CAN_FUSE)
    packing[1] = bf16bf16 => |k| k.with_packing(crate::pack::PackedHalfPairs::bf16(8), crate::pack::PackedHalfPairs::bf16(8));
    boost(bf16_boost)
    store(bf16)
);

#[cfg(tract_sve_bf16)]
MMMRustKernel!(aarch64; sve_sys::sve_mmv_f32_bf16_64x1_kernel => sve_bf16_mmv_f32_64x1<f32>(64, 1)
    isa(Aarch64Sve2, Aarch64Bf16)
    can_fuse(CAN_FUSE)
    packing[1] = bf16bf16 => |k| k.with_packing(crate::pack::PackedHalfPairs::bf16(64), crate::pack::PackedHalfPairs::bf16(1));
    boost(bf16_boost)
    store(bf16)
);

// The VLA SVE int8 -> int32 GEMM kernel (arm64/sve/sve_mmm_i32.c). Consumes
// tract's native i8i8 K-major packing via the widening rank-1 update (svld1sb +
// svmla), and supports the i32 quantization fuse ops.
#[cfg(tract_sve)]
MMMRustKernel!(aarch64; sve_sys::sve_mmm_i32_kernel => sve_mmm_i32_8x8<i32>(8, 8)
    isa(Aarch64Sve2)
    can_fuse(CAN_FUSE_I32)
    packing[1] = i8i8 => |k| k.with_packing(
        PackedFormat::new(DatumType::I8, 8, 16),
        PackedFormat::new(DatumType::I8, 8, 16),
    );
    boost(boost)
    store(i8)
);

// The VLA SVE int8 -> int32 GEMV kernel (arm64/sve/sve_mmm_i32_64x1.c), MR=64
// NR=1, dispatched when N == 1. Same widening update vectorized over M. Wired to
// ops.qmmv_i32.
#[cfg(tract_sve)]
MMMRustKernel!(aarch64; sve_sys::sve_mmm_i32_64x1_kernel => sve_mmm_i32_64x1<i32>(64, 1)
    isa(Aarch64Sve2)
    can_fuse(CAN_FUSE_I32)
    packing[1] = i8i8 => |k| k.with_packing(
        PackedFormat::new(DatumType::I8, 64, 16),
        PackedFormat::new(DatumType::I8, 1, 1),
    );
    boost(boost)
    store(i8)
);

// The VLA SVE f16 GEMM kernel (arm64/sve/sve_mmm_f16.c), native f16 FMA, gated on
// SVE2 + FP16, which its declared instruction set asks for.
#[cfg(tract_sve_fp16)]
MMMRustKernel!(aarch64; sve_sys::sve_mmm_f16_kernel => sve_mmm_f16_8x8<f16>(8, 8)
    isa(Aarch64Sve2, Aarch64Fp16)
    can_fuse(CAN_FUSE)
    boost(boost)
);

// The VLA SVE f16 GEMV kernel (arm64/sve/sve_mmv_f16_64x1.c), MR=64 NR=1,
// dispatched when N == 1.
#[cfg(tract_sve_fp16)]
MMMRustKernel!(aarch64; sve_sys::sve_mmv_f16_64x1_kernel => sve_mmv_f16_64x1<f16>(64, 1)
    isa(Aarch64Sve2, Aarch64Fp16)
    can_fuse(CAN_FUSE)
    boost(boost)
);

// SVE / SVE2 backend.
//
// Unlike SME (Apple M4) and AMX (Apple), SVE/SVE2 is NOT present on any Apple
// silicon — it lives on ARMv9 server/mobile cores (Neoverse V1+/N2+, Cortex-X2+
// / A510+, Graviton 3/4). So detection is Linux-only in practice; macOS always
// returns false.
//
// The kernels are vector-length-agnostic (VLA): they read the vector width at
// runtime via `whilelt` predication and `svcntw()`, so a single kernel is
// correct at every VL (128..2048-bit). That means — unlike the SME kernels,
// which hardcoded SVL=512 and needed an RDSVL gate — the SVE kernels need NO
// vector-length gate for correctness. `rdvl_bytes()` is provided only for
// optional VL-matched dispatch (selecting a wider-tiled variant when the
// hardware VL is large), not for correctness.

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn has_sve() -> bool {
    if crate::knobs::TRACT_SVE_DISABLE.get() {
        return false;
    }
    // HWCAP_SVE = 1 << 22 on aarch64 (kernel ABI).
    const HWCAP_SVE: u64 = 1 << 22;
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP: u64 = 16;
    unsafe { (getauxval(AT_HWCAP) & HWCAP_SVE) != 0 }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub fn has_sve() -> bool {
    // No Apple silicon implements SVE; no SVE on non-Linux targets we support.
    false
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub fn has_sve2() -> bool {
    if crate::knobs::TRACT_SVE_DISABLE.get() {
        return false;
    }
    // HWCAP2_SVE2 = 1 << 1 on aarch64 (kernel ABI).
    const HWCAP2_SVE2: u64 = 1 << 1;
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP2: u64 = 26;
    unsafe { (getauxval(AT_HWCAP2) & HWCAP2_SVE2) != 0 }
}

#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
pub fn has_sve2() -> bool {
    false
}

/// SVE vector length in bytes, via `RDVL x0, #1` (encoding 0x04bf5020).
/// Legal whenever FEAT_SVE is implemented; callers MUST confirm `has_sve()`
/// first (RDVL is UNDEFINED without SVE and would SIGILL). Used only for
/// optional VL-matched kernel selection — VLA kernels do not need it.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
#[allow(dead_code)]
pub fn rdvl_bytes() -> u64 {
    let vl: u64;
    unsafe {
        std::arch::asm!(
            ".inst 0x04bf5020", // rdvl x0, #1
            out("x0") vl,
            options(nomem, nostack, preserves_flags),
        );
    }
    vl
}

/// The SVE kernels for f32 mmm and i32 quantized mmm, mirroring the SME backend.
/// TRACT_SVE_DISABLE=1 turns the whole thing off via has_sve2(), which the tier's `applies`
/// reads through the instruction set.
/// The SVE kernels on SVE2 hosts: f32, i32, and bf16 weights against bf16 activations where
/// FEAT_BF16 is there too.
#[cfg(tract_sve)]
fn sve2_preferred(
    #[allow(unused_variables)] isa: &crate::isa::IsaSet,
    dt: crate::DatumType,
    query: &crate::mmm::Query,
    _suitable: &[crate::mmm::Suitable],
) -> Option<&'static str> {
    #[cfg(tract_sve_bf16)]
    if dt == crate::DatumType::F32
        && isa.has(crate::isa::Isa::Aarch64Bf16)
        && query.weight == crate::WeightType::Plain(crate::DatumType::BF16)
        && query.activation == crate::DatumType::BF16
    {
        return Some(if query.n == Some(1) {
            sve_bf16_mmv_f32_64x1.name.as_str()
        } else {
            sve_bf16_mmm_f32_8x8.name.as_str()
        });
    }
    match (dt, query.n) {
        (crate::DatumType::F32, Some(1)) => Some(sve_mmv_f32_64x1.name.as_str()),
        (crate::DatumType::F32, _) => Some(sve_mmm_f32_8x8.name.as_str()),
        (crate::DatumType::I32, Some(1)) => Some(sve_mmm_i32_64x1.name.as_str()),
        (crate::DatumType::I32, _) => Some(sve_mmm_i32_8x8.name.as_str()),
        _ => None,
    }
}

#[cfg(tract_sve)]
inventory::submit! {
    crate::mmm_tiers::MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 6,
        name: "sve2",
        applies: |isa| isa.has(crate::isa::Isa::Aarch64Sve2) && !is_neon_sized(),
        preferred: sve2_preferred,
    }
}

/// The f16 SVE kernels additionally require FEAT_FP16, and are only compiled when build.rs found
/// an accepted +fp16/+fullfp16 -march spelling (tract_sve_fp16).
#[cfg(tract_sve_fp16)]
fn sve2_fp16_preferred(
    _isa: &crate::isa::IsaSet,
    dt: crate::DatumType,
    query: &crate::mmm::Query,
    _suitable: &[crate::mmm::Suitable],
) -> Option<&'static str> {
    match (dt, query.n) {
        (crate::DatumType::F16, Some(1)) => Some(sve_mmv_f16_64x1.name.as_str()),
        (crate::DatumType::F16, _) => Some(sve_mmm_f16_8x8.name.as_str()),
        _ => None,
    }
}

#[cfg(tract_sve_fp16)]
inventory::submit! {
    crate::mmm_tiers::MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 7,
        name: "sve2-fp16",
        applies: |isa| {
            isa.has(crate::isa::Isa::Aarch64Sve2)
                && isa.has(crate::isa::Isa::Aarch64Fp16)
                && !is_neon_sized()
        },
        preferred: sve2_fp16_preferred,
    }
}

#[cfg(tract_sve)]
submit_routine!(aarch64; RmsNormF32, RmsNorm, "sve_rms_norm_f32", sve_rms_norm_f32, isa(Aarch64Sve2));

#[cfg(all(test, tract_sve))]
mod rms_norm_tests {
    use super::*;

    fn scalar_ref(buf: &mut [f32], eps: f32) {
        let n = buf.len() as f32;
        let s: f32 = buf.iter().map(|x| x * x).sum();
        let inv_std = (s / n + eps).sqrt().recip();
        for x in buf.iter_mut() {
            *x *= inv_std;
        }
    }

    fn close_enough(got: &[f32], want: &[f32], n: usize) {
        // Tolerance scaled by sqrt(n) for FMA-reorder error in the sum_sq
        // reduction (different lane groupings vs scalar sequential add).
        let rel = 1e-5 + (n as f32).sqrt() * 1e-7;
        let abs = 1e-5;
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = (rel * w.abs().max(1.0)).max(abs);
            let diff = (g - w).abs();
            assert!(diff <= tol, "idx {i}: got {g} want {w} diff {diff} tol {tol}");
        }
    }

    fn check(n: usize, f: impl Fn(usize) -> f32) {
        if !has_sve2() {
            eprintln!("SVE2 not present, skipping (n={n})");
            return;
        }
        let mut sve_buf: Vec<f32> = (0..n).map(&f).collect();
        let mut ref_buf = sve_buf.clone();
        // SAFETY: the test returns early on hosts without SVE2.
        unsafe {
            sve_rms_norm_f32(&mut sve_buf, 1e-5);
        }
        scalar_ref(&mut ref_buf, 1e-5);
        close_enough(&sve_buf, &ref_buf, n);
    }

    #[test]
    fn empty_is_noop() {
        let mut x: Vec<f32> = vec![];
        // SAFETY: the test returns early on hosts without SVE2.
        unsafe {
            sve_rms_norm_f32(&mut x, 1e-5);
        }
        assert!(x.is_empty());
    }

    #[test]
    fn short_below_step() {
        // n < 4*vl on any vl (vl >= 4 lanes always) — exercise the predicated
        // tail entirely.
        for n in [1usize, 3, 7, 8, 15, 16, 17, 31, 32, 33] {
            check(n, |i| ((i as f32 * 0.13).sin() * 5.0) - 0.5);
        }
    }

    #[test]
    fn matches_reference_1024_with_tail() {
        check(1024 + 7, |i| (i as f32 * 0.07).cos() * 3.0);
    }

    #[test]
    fn matches_reference_4096() {
        check(4096, |i| ((i as f32 * 0.001).sin() * 4.0) + ((i as f32 * 0.013).cos() * 0.5));
    }

    #[test]
    fn all_zero() {
        // inv_std = 1/sqrt(eps), output = 0. Goes through check() for the
        // has_sve2() gate: calling the kernel directly SIGILLs on non-SVE2
        // hardware (e.g. the cortex-a53 qemu CI runner).
        check(256, |_| 0.0);
    }

    #[test]
    fn matches_neon_bit_close() {
        // Cross-check: SVE kernel ≈ NEON kernel (both should match scalar).
        // Reductions in different SIMD widths reorder differently, so not
        // bit-exact; close-enough tolerance.
        if !has_sve2() {
            eprintln!("SVE2 not present, skipping");
            return;
        }
        for n in [16usize, 64, 1024, 1024 + 7, 4096, 8192] {
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).sin() * 2.5).collect();
            let mut sve_out = x.clone();
            let mut neon_out = x.clone();
            // SAFETY: the test returns early on hosts without SVE2.
            unsafe {
                sve_rms_norm_f32(&mut sve_out, 1e-5);
            }
            crate::arm64::arm64simd_rms_norm_f32(&mut neon_out, 1e-5);
            close_enough(&sve_out, &neon_out, n);
        }
    }
}

#[cfg(all(test, tract_sve_bf16))]
mod tests {
    use super::*;
    use crate::isa::Isa;
    use tract_data::internal::*;

    /// bf16 weights against bf16 activations go to the bf16 builds of the SVE kernels on SVE2
    /// hosts with FEAT_BF16 and vectors longer than the NEON ones, on their K-pair packing.
    #[test]
    fn sve2_bf16_dispatch() -> TractResult<()> {
        let isa = crate::isa::native();
        if !isa.has(Isa::Aarch64Sve2) || !isa.has(Isa::Aarch64Bf16) || is_neon_sized() {
            return Ok(());
        }
        let dispatch = crate::MmmDispatch::native();
        for (n, expected) in
            [(1usize, sve_bf16_mmv_f32_64x1.name.as_str()), (8, sve_bf16_mmm_f32_8x8.name.as_str())]
        {
            let query = Query {
                weight: DatumType::BF16.into(),
                activation: DatumType::BF16,
                accumulators: tvec!(DatumType::F32),
                store: Some(DatumType::F32),
                allow_extractor: true,
                m: Some(150),
                k: Some(45),
                n: Some(n),
            };
            let (mmm, packing, pe) = dispatch.pick(&query).context("no bf16 kernel")?;
            assert_eq!((mmm.name(), packing), (expected, 1));
            assert!(pe.is_none());
        }
        Ok(())
    }
}

#[cfg(all(test, tract_sve))]
mod dispatch_tests {
    use super::*;
    use tract_data::internal::*;

    /// With vectors no longer than the NEON ones, no product goes to an SVE kernel, whether the
    /// number of columns is known or not.
    #[test]
    fn neon_sized_vectors_leave_the_products_to_neon() {
        if !is_neon_sized() {
            return;
        }
        let isa = crate::isa::native();
        let dispatch = crate::MmmDispatch::native();
        for (accumulator, item, has_neon_kernels) in [
            (DatumType::F32, DatumType::F32, true),
            (DatumType::F32, DatumType::BF16, isa.has(crate::isa::Isa::Aarch64Bf16)),
            (DatumType::F16, DatumType::F16, !cfg!(feature = "no_fp16")),
            (DatumType::I32, DatumType::I8, true),
        ] {
            if !has_neon_kernels {
                continue;
            }
            for n in [Some(1), Some(4), Some(8), None] {
                let mut query = Query::plain(accumulator, Some(150), Some(45), n);
                query.weight = item.into();
                query.activation = item;
                let mut chosen = dispatch.suitable(&query);
                retain_best(&mut chosen);
                chosen.extend(dispatch.pick(&query));
                assert!(!chosen.is_empty(), "{item:?} n={n:?}: no kernel");
                for (mmm, _, _) in chosen {
                    assert!(!mmm.name().starts_with("sve_"), "{item:?} n={n:?}: {mmm:?}");
                }
            }
        }
    }
}
