use crate::DatumType;
use crate::isa::IsaSet;
use crate::mmm::*;
use crate::mmm_tiers::MmmTier;

// CAN_FUSE: everything except LeakyRelu / QScale / RoundingShiftRight /
// ShiftLeft. LoadTile, AddUnicast, AddRowColProducts, per-row/col/scalar
// arithmetic, Clear, Store, AddMatMul are all in. (Matches AMX
// `apple_amx.rs` CAN_FUSE, minus the i32-only quantization ops.)
const CAN_FUSE: fn(&FusedSpec) -> bool = |f| {
    !matches!(
        f,
        FusedSpec::LeakyRelu(_)
            | FusedSpec::QScale(_, _, _)
            | FusedSpec::RoundingShiftRight(_, _)
            | FusedSpec::ShiftLeft(_)
    )
};

// The SMOPA i32 kernel implements the quant fuse ops (QScale / RoundingShiftRight
// / ShiftLeft) bit-exactly; only LeakyRelu is unsupported (kernel returns 1).
const CAN_FUSE_I32: fn(&FusedSpec) -> bool = |f| !matches!(f, FusedSpec::LeakyRelu(_));

#[cfg(tract_sme_f16f16)]
mod f16f16;
#[cfg(tract_sme_f16f16)]
pub use f16f16::has_sme_f16f16;

MMMExternKernel!(aarch64; sme_qmmm_i32_32x32<i32>(32,32)@(128,128) isa(Aarch64Sme2) can_fuse(CAN_FUSE_I32)
    packing[1] = i8i8 => |k| k.with_packing(crate::pack::PackedI8K4::new(32), crate::pack::PackedI8K4::new(32));
    store(i8));

// Streaming vector length in bytes, read via `RDSVL x0, #1` (encoding
// 0x04bf5820). RDSVL is legal in non-streaming mode, but is UNDEFINED
// unless FEAT_SME is implemented — callers MUST confirm FEAT_SME first
// (sysctl on macOS, HWCAP2 on Linux) or this SIGILLs.
#[cfg(any(target_os = "macos", target_os = "linux"))]
unsafe fn streaming_vector_bytes() -> u64 {
    let svl: u64;
    unsafe {
        std::arch::asm!(
            ".inst 0x04bf5820", // rdsvl x0, #1
            out("x0") svl,
            options(nomem, nostack, preserves_flags),
        );
    }
    svl
}

// Our SME kernels hardcode a 512-bit streaming vector length (16 f32 lanes
// per ZA.S slice — the 32x32 and 64x1 tile geometries depend on it). A host
// that advertises FEAT_SME with a different SVL would run the kernels with
// mismatched geometry and produce silently-wrong results. The prime offender
// is qemu-aarch64 user-mode emulation, which sets HWCAP2_SME / HWCAP2_SME2
// but uses a non-512 SVL — that is exactly what makes the cross-compiled
// aarch64 CI jobs (run under QEMU) fail. Reject any non-512 SVL here so we
// fall back to the portable path. MUST only be called once FEAT_SME is known
// present.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(super) fn sme_geometry_supported() -> bool {
    // SVL = 512 bits = 64 bytes.
    unsafe { streaming_vector_bytes() == 64 }
}

MMMExternKernel!(aarch64;
    sme_mmm_f32_32x32<f32>(32, 32)@(128, 128)
    isa(Aarch64Sme)
    can_fuse(CAN_FUSE)
    // Packing 1: A is a K-strided NCHW row. B stays the aligned packed panel,
    // the same format packing 0 uses, so a const kernel packed from packing 0
    // still matches this kernel.
    packing[1] = strided_a => |k| k.with_packing(crate::strided_panel::StridedKMajor::new(32), f32::packing(32).align(128));
    // Packing 2: bf16 x bf16 by K pairs, accumulated in f32 with BFMOPA.
    packing[2] = bf16bf16 => |k| k.with_packing(crate::pack::PackedHalfPairs::bf16(32), crate::pack::PackedHalfPairs::bf16(32));
    // Packing 3: f16 x f16 by K pairs, accumulated in f32 with the widening FMOPA.
    packing[3] = f16f16 => |k| k.with_packing(crate::pack::PackedHalfPairs::f16(32), crate::pack::PackedHalfPairs::f16(32));
    store(f16, bf16)
    row_major_store(true)
);

MMMExternKernel!(aarch64;
    sme_mmv_f32_64x1<f32>(64, 1)@(128, 128)
    isa(Aarch64Sme2)
    can_fuse(CAN_FUSE)

);

// The GEMV that reads `sme_mmm_f32_32x32`'s A panels, so a matmul with a symbolic `n` can pack
// its weights once for the 32x32 tile and still run the `n == 1` calls as a GEMV.
MMMExternKernel!(aarch64;
    sme_mmv_f32_32x1<f32>(32, 1)@(128, 128)
    isa(Aarch64Sme2)
    can_fuse(CAN_FUSE)
);

#[cfg(target_os = "macos")]
pub fn has_sme() -> bool {
    // TRACT_SME_DISABLE=1 forces the SME path off so callers can A/B
    // against the AMX path on the same binary.
    if crate::knobs::TRACT_SME_DISABLE.get() {
        return false;
    }
    // hw.optional.arm.FEAT_SME is an INTEGER sysctl, not a string. The
    // generic apple_get_syscall reads bytes-as-C-string which fails here
    // (`\x01\x00\x00\x00` would compare against the ASCII "1"), so we
    // read it as a u64 directly.
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::ptr::null_mut;
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let Ok(name) = CString::new("hw.optional.arm.FEAT_SME") else {
        return false;
    };
    let mut value: u64 = 0;
    let mut len: usize = std::mem::size_of::<u64>();
    unsafe {
        if sysctlbyname(name.as_ptr(), &mut value as *mut _ as *mut c_void, &mut len, null_mut(), 0)
            != 0
        {
            return false;
        }
    }
    // FEAT_SME present AND the streaming vector length matches our kernels'
    // hardcoded 512-bit geometry.
    value != 0 && sme_geometry_supported()
}

#[cfg(target_os = "linux")]
pub fn has_sme() -> bool {
    // HWCAP2_SME = 1 << 23 on aarch64 (kernel ABI).
    const HWCAP2_SME: u64 = 1 << 23;
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP2: u64 = 26;
    let feat = unsafe { (getauxval(AT_HWCAP2) & HWCAP2_SME) != 0 };
    // FEAT_SME present AND the streaming vector length matches our kernels'
    // hardcoded 512-bit geometry (rejects qemu-user, which advertises SME
    // with a non-512 SVL — the cause of the cross-compiled CI failures).
    feat && sme_geometry_supported()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn has_sme() -> bool {
    false
}

#[cfg(target_os = "macos")]
pub fn has_sme2() -> bool {
    // TRACT_SME_DISABLE=1 disables both SME and SME2 dispatch on the same
    // binary so end users can A/B the entire SME backend.
    if crate::knobs::TRACT_SME_DISABLE.get() {
        return false;
    }
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::ptr::null_mut;
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let Ok(name) = CString::new("hw.optional.arm.FEAT_SME2") else {
        return false;
    };
    let mut value: u64 = 0;
    let mut len: usize = std::mem::size_of::<u64>();
    unsafe {
        if sysctlbyname(name.as_ptr(), &mut value as *mut _ as *mut c_void, &mut len, null_mut(), 0)
            != 0
        {
            return false;
        }
    }
    // FEAT_SME2 present AND the streaming vector length matches our kernels'
    // hardcoded 512-bit geometry.
    value != 0 && sme_geometry_supported()
}

#[cfg(target_os = "linux")]
pub fn has_sme2() -> bool {
    // HWCAP2_SME2 = 1 << 37 on aarch64 (kernel ABI).
    const HWCAP2_SME2: u64 = 1 << 37;
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    const AT_HWCAP2: u64 = 26;
    let feat = unsafe { (getauxval(AT_HWCAP2) & HWCAP2_SME2) != 0 };
    // FEAT_SME2 present AND the streaming vector length matches our kernels'
    // hardcoded 512-bit geometry (rejects qemu-user, which advertises SME2
    // with a non-512 SVL — the cause of the cross-compiled CI failures).
    feat && sme_geometry_supported()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn has_sme2() -> bool {
    false
}

/// The SME tile for every f32 matmul but a GEMV. For f16, which it reaches through its widening
/// packing only where the query accepts an f32 accumulator, it takes matmuls from 32 columns,
/// and narrower ones from 8 columns once K pays for the column padding. Where Apple AMX is present, its f16
/// tiles stay ahead on 32 rows, on a K from 2048, and below 32 columns unless M is under 128
/// and K long. An f16 matmul with K under 32 and fewer than 128 rows is too small to pay for the
/// tile either.
fn sme_preferred(
    isa: &IsaSet,
    dt: DatumType,
    query: &Query,
    _suitable: &[Suitable],
) -> Option<&'static str> {
    let tile = Some(sme_mmm_f32_32x32.name.as_str());
    match (dt, query.n) {
        (DatumType::F32 | DatumType::F16, Some(1)) => None,
        (DatumType::F32, _) => tile,
        (DatumType::F16, n) => {
            let amx = isa.has(crate::isa::Isa::Aarch64AppleAmx);
            let (m, k) = (query.m, query.k);
            let sme = match n {
                Some(n) if n < 32 => {
                    let (Some(m), Some(k)) = (m, k) else { return None };
                    if amx {
                        n >= 12 && (32..128).contains(&m) && k >= 1024
                    } else if n >= 12 {
                        (m >= 64 && k >= 512) || (m >= 32 && k >= 1024)
                    } else {
                        n >= 8 && ((m >= 256 && k >= 1024) || (m >= 128 && k >= 2048))
                    }
                }
                _ => {
                    let short = k.is_some_and(|k| k < 32) && m.is_some_and(|m| m < 128);
                    !short && (!amx || (m.is_none_or(|m| m >= 64) && k.is_none_or(|k| k < 2048)))
                }
            };
            if sme { tile } else { None }
        }
        _ => None,
    }
}

/// The int8 SME2 tile computes 32x32 outputs whatever is left of them, and pays its streaming mode
/// entry on each call. Below a full tile in either direction, the NEON kernels stay ahead unless K
/// is long enough to make up for it: the narrower the output, the longer, with a step at the 8
/// columns that fit one NEON tile. A dimension the caller could not pin counts as a large one.
fn i32_neon_ahead(query: &Query) -> bool {
    let (m, n) = (query.m.unwrap_or(usize::MAX), query.n.unwrap_or(usize::MAX));
    let (narrow, wide) = (m.min(n), m.max(n));
    let min_k = match (narrow, wide) {
        (32.., _) => 0,
        (9.., 64..) => 1792usize.div_ceil(narrow),
        (4.., 64..) => 960,
        (17.., 32..) => 4000usize.div_ceil(narrow),
        _ => return true,
    };
    query.k.is_some_and(|k| k < min_k)
}

fn sme2_preferred(
    _isa: &IsaSet,
    dt: DatumType,
    query: &Query,
    _suitable: &[Suitable],
) -> Option<&'static str> {
    match (dt, query.n) {
        (DatumType::F32, Some(1)) => Some(sme_mmv_f32_64x1.name.as_str()),
        (DatumType::I32, _) if i32_neon_ahead(query) => None,
        (DatumType::I32, _) => Some(sme_qmmm_i32_32x32.name.as_str()),
        _ => None,
    }
}

inventory::submit! {
    MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 4,
        name: "sme",
        applies: |isa| isa.has(crate::isa::Isa::Aarch64Sme),
        preferred: sme_preferred,
    }
}

inventory::submit! {
    MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 5,
        name: "sme2",
        applies: |isa| isa.has(crate::isa::Isa::Aarch64Sme2),
        preferred: sme2_preferred,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Scaler;
    use crate::frame::mmm::tests::packed_packed::PackedPackedProblem;
    use tract_data::internal::Approximation;
    use tract_data::internal::TractResult;

    fn f16_pick(isa: IsaSet, m: usize, k: usize, n: usize) -> Option<&'static str> {
        sme_preferred(
            &isa,
            DatumType::F16,
            &Query::plain(DatumType::F16, Some(m), Some(k), Some(n)),
            &[],
        )
    }

    #[test]
    fn f16_sme_hands_off_to_amx_and_neon() {
        let sme = IsaSet::of_arch(crate::isa::Arch::Aarch64).with(crate::isa::Isa::Aarch64Sme);
        let amx = sme.with(crate::isa::Isa::Aarch64AppleAmx);
        let tile = Some(sme_mmm_f32_32x32.name.as_str());
        assert_eq!(f16_pick(sme, 32, 256, 64), tile);
        assert_eq!(f16_pick(sme, 1024, 4096, 64), tile);
        assert_eq!(f16_pick(amx, 512, 512, 512), tile);
        assert_eq!(f16_pick(amx, 1024, 1024, 1024), tile);
        assert_eq!(f16_pick(amx, 4096, 4096, 64), None);
        assert_eq!(f16_pick(amx, 32, 512, 32), None);
        assert_eq!(f16_pick(amx, 64, 2048, 24), tile);
        assert_eq!(f16_pick(amx, 1024, 2048, 24), None);
        assert_eq!(f16_pick(sme, 1024, 2048, 24), tile);
        assert_eq!(f16_pick(sme, 64, 256, 8), None);
        assert_eq!(f16_pick(sme, 256, 1024, 8), tile);
        assert_eq!(f16_pick(sme, 768, 2304, 4), None);
    }

    // Phase 1A correctness: AddMatMul + Clear + Store + Done on a few
    // shapes. Bypasses auto-tests (SME_OFF) by calling run/reference
    // directly. Skipped if hardware lacks SME.
    fn check_shape(m_tile: usize, k: usize, n_tile: usize) {
        const MR: usize = 32;
        const NR: usize = 32;
        let m = m_tile * MR;
        let n = n_tile * NR;
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013) - 1.5).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.017) + 0.25).collect();
        let pb = PackedPackedProblem::kernel(&*sme_mmm_f32_32x32, 0, a, b);
        let expected = pb.reference().expect("scalar reference");
        let found = pb.run().expect("SME kernel run");
        found
            .close_enough(&expected, Approximation::Approximate)
            .unwrap_or_else(|e| panic!("SME mmm mismatch at k={k}: {e}"));
    }

    /// bf16 weights and activations: n > 1 picks the BFMOPA packing of the SME tile, m=10 runs
    /// the live-M shortcut, and the tile matches the f32 product of the bf16 inputs, n=1 included.
    #[test]
    fn sme_mmm_bf16_bfmopa() -> TractResult<()> {
        use crate::frame::mmm::{AsInputValue, FusedSpec};
        use crate::mmm::Query;
        use tract_data::internal::*;
        if !crate::isa::native().has(crate::isa::Isa::Aarch64Sme) {
            return Ok(());
        }
        let dispatch = crate::MmmDispatch::native();
        let k = 45;
        for (m, n) in [(150usize, 8usize), (150, 45), (10, 8), (150, 1)] {
            let query = Query {
                weight: DatumType::BF16.into(),
                activation: DatumType::BF16,
                accumulators: tvec!(DatumType::F32),
                store: Some(DatumType::F32),
                allow_extractor: true,
                m: Some(m),
                k: Some(k),
                n: Some(n),
            };
            if n > 1 {
                let (mmm, packing, pe) = dispatch.pick(&query).context("no bf16 x bf16 kernel")?;
                assert_eq!((mmm.name(), packing), (sme_mmm_f32_32x32.name.as_str(), 2));
                assert!(pe.is_none());
            }
            let (mmm, packing): (&dyn MatMatMul, usize) = (&*sme_mmm_f32_32x32, 2);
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
                .with_context(|| format!("m={m} n={n} {}", mmm.name()))?;
        }
        Ok(())
    }

    /// f16 matmuls from 32 columns run on the f16 packing of the SME tile, narrower ones stay off
    /// it, down to 12 columns where there is no Apple AMX to take them.
    #[test]
    fn sme_f16_from_32_columns() -> TractResult<()> {
        use crate::mmm::Query;
        use tract_data::internal::*;
        if !crate::isa::native().has(crate::isa::Isa::Aarch64Sme) {
            return Ok(());
        }
        let dispatch = crate::MmmDispatch::native();
        let from = if crate::isa::native().has(crate::isa::Isa::Aarch64AppleAmx) { 32 } else { 12 };
        for n in [1usize, 8, 11, 12, 31, 32, 512] {
            let query = Query {
                weight: DatumType::F16.into(),
                activation: DatumType::F16,
                accumulators: tvec!(DatumType::F16, DatumType::F32),
                store: Some(DatumType::F16),
                allow_extractor: true,
                m: Some(4096),
                k: Some(512),
                n: Some(n),
            };
            let (mmm, packing, _) = dispatch.pick(&query).context("no f16 kernel")?;
            let on_sme = (mmm.name(), packing) == (sme_mmm_f32_32x32.name.as_str(), 3);
            assert_eq!(on_sme, n >= from, "n={n} picked {}", mmm.name());
        }
        Ok(())
    }

    #[test]
    fn sme_f16_unicast_f32_accumulator() -> TractResult<()> {
        use crate::frame::mmm::tests::frame::f16_unicast_f32_accumulator;
        let ker = &*sme_mmm_f32_32x32;
        // The PP-OCRv5 recognizer's first failing fused matmul (issue #3699).
        f16_unicast_f32_accumulator(ker, 3, 128, 240, 120)?;
        f16_unicast_f32_accumulator(ker, 3, 35, 5, 37)
    }

    #[test]
    fn f16_short_k_stays_off_sme() {
        let isa = IsaSet::of_arch(crate::isa::Arch::Aarch64).with(crate::isa::Isa::Aarch64Sme);
        let on_sme = |m: usize, k: usize, n: usize| {
            let query = Query::plain(DatumType::F16, Some(m), Some(k), Some(n));
            sme_preferred(&isa, DatumType::F16, &query, &[]).is_some()
        };
        assert!(!on_sme(32, 27, 3136));
        assert!(!on_sme(96, 31, 64));
        assert!(on_sme(96, 32, 64));
        assert!(on_sme(128, 27, 64));
    }

    #[test]
    fn sme_mmm_f32_32x32_k1() {
        if !has_sme() {
            eprintln!("SME not present, skipping");
            return;
        }
        check_shape(1, 1, 1);
    }

    #[test]
    fn sme_mmm_f32_32x32_k8() {
        if !has_sme() {
            return;
        }
        check_shape(1, 8, 1);
    }

    #[test]
    fn sme_mmm_f32_32x32_k128() {
        if !has_sme() {
            return;
        }
        check_shape(1, 128, 1);
    }

    #[test]
    fn sme_mmm_f32_32x32_multi_tile() {
        if !has_sme() {
            return;
        }
        // 64x64 output (2x2 tiles), K=64 — exercises the framework
        // iterating across multiple kernel calls.
        check_shape(2, 64, 2);
    }

    #[test]
    fn sme_qmmm_i8_output() -> TractResult<()> {
        if !has_sme2() {
            return Ok(());
        }
        let a = vec![7.0; 32 * 8];
        let b = vec![5.0; 8 * 32];
        PackedPackedProblem::kernel(&*sme_qmmm_i32_32x32, 1, a, b)
            .with_output_type(DatumType::I8)
            .check()
    }

    #[test]
    fn sme_qmmm_i8_output_partial_tiles() -> TractResult<()> {
        if !has_sme2() {
            return Ok(());
        }
        let a: Vec<f32> = (0..35 * 8).map(|i| (i % 5) as f32 - 2.0).collect();
        let b: Vec<f32> = (0..8 * 37).map(|i| (i % 7) as f32 - 3.0).collect();
        PackedPackedProblem::frame(&*sme_qmmm_i32_32x32, 1, 35, 37, a, b)
            .with_output_type(DatumType::I8)
            .check()
    }

    // Output laid out [n, m], so M is contiguous and N is strided. That is the
    // recognition matmul layout, and it has to match a row-major reference.
    #[test]
    fn sme_matmul_stores_along_m() {
        if !has_sme() {
            return;
        }
        use crate::mmm::{AsInputValue, FusedSpec};
        for (m, k, n) in [(32usize, 8usize, 32usize), (40, 8, 40), (48, 4, 96), (12, 8, 32)] {
            let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013) - 1.5).collect();
            let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.017) + 0.25).collect();
            let problem = PackedPackedProblem::frame(&*sme_mmm_f32_32x32, 0, m, n, a, b);
            let expected = problem.reference().unwrap();
            let (packed_a, packed_b) = problem.padded_inputs().unwrap();
            let (pack_a, pack_b) =
                &crate::frame::mmm::kernel::MatMatMulKer::packings(&*sme_mmm_f32_32x32)[0];
            let pa = pack_a.prepare_one(&packed_a, 1, 0).unwrap();
            let pb = pack_b.prepare_one(&packed_b, 0, 1).unwrap();
            let mut found = tract_data::internal::Tensor::zero::<f32>(&[n, m]).unwrap();
            unsafe {
                let c = sme_mmm_f32_32x32.c_view(Some(1), Some(0)).wrap(&mut found.view_mut());
                sme_mmm_f32_32x32
                    .run(
                        m,
                        n,
                        &[
                            FusedSpec::AddMatMul {
                                a: AsInputValue::Borrowed(&*pa),
                                b: AsInputValue::Borrowed(&*pb),
                                packing: 0,
                            },
                            FusedSpec::Store(c),
                        ],
                    )
                    .unwrap();
            }
            let exp = expected.to_plain_array_view::<f32>().unwrap();
            let got = found.to_plain_array_view::<f32>().unwrap();
            for mi in 0..m {
                for ni in 0..n {
                    let g = got[[ni, mi]];
                    let e = exp[[mi, ni]];
                    assert!((g - e).abs() < 1e-3, "{m}x{k}x{n} ({mi},{ni}) got {g} expected {e}");
                }
            }
        }
    }

    // LoadTile writes a known pattern. Row-major hits the contiguous-N store,
    // column-major hits the vertical-slice store, arbitrary strides stay on
    // the scalar path.
    #[test]
    fn sme_store_layouts() {
        if !has_sme() {
            return;
        }
        use crate::frame::mmm::tests::store::{StoreLayout, store_pattern};
        for layout in [StoreLayout::RowMajor, StoreLayout::ColMajor, StoreLayout::Arbitrary] {
            store_pattern::<_, f32, f32>(&*sme_mmm_f32_32x32, layout);
        }
    }

    // m <= 16 on a full N panel stores those rows directly. m > 16, a short
    // N panel, a full 32-row panel, and strided A stay on the old tile walk.
    // Guard rows past m must stay untouched, including with the fused
    // row-add + scalar-max that Relu.1.low runs.
    fn check_live_rows(packing: usize, m: usize, k: usize, n: usize, fuse: bool) {
        use crate::BinOp;
        use crate::mmm::{AsInputValue, FusedSpec};
        let a_data: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.013) - 1.5).collect();
        let b_data: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.017) + 0.25).collect();
        let bias: Vec<f32> = (0..m).map(|i| (i as f32) * 0.1 - 0.3).collect();
        let cap = 0.25f32;
        let problem = PackedPackedProblem::frame(
            &*sme_mmm_f32_32x32,
            packing,
            m,
            n,
            a_data.clone(),
            b_data.clone(),
        );
        let (packed_a, packed_b) = problem.padded_inputs().unwrap();
        let (pack_a, pack_b) =
            &crate::frame::mmm::kernel::MatMatMulKer::packings(&*sme_mmm_f32_32x32)[packing];
        let pa = pack_a.prepare_one(&packed_a, 1, 0).unwrap();
        let pb = pack_b.prepare_one(&packed_b, 0, 1).unwrap();
        let rows = m + 32;
        let storage = vec![7.5f32; rows * n];
        let mut found = tract_data::internal::Tensor::from_shape(&[rows, n], &storage).unwrap();
        let bias_t = tract_data::internal::Tensor::from_shape(&[m], &bias).unwrap();
        let cap_t = tract_data::internal::tensor0(cap);
        unsafe {
            let c = sme_mmm_f32_32x32.c_view(Some(0), Some(1)).wrap(&mut found.view_mut());
            let mut ops = vec![FusedSpec::AddMatMul {
                a: AsInputValue::Borrowed(&*pa),
                b: AsInputValue::Borrowed(&*pb),
                packing,
            }];
            if fuse {
                ops.push(FusedSpec::BinPerRow(bias_t.view(), BinOp::Add));
                ops.push(FusedSpec::BinScalar(&cap_t, BinOp::Max));
            }
            ops.push(FusedSpec::Store(c));
            sme_mmm_f32_32x32.run(m, n, &ops).unwrap();
        }
        let got = found.to_plain_array_view::<f32>().unwrap();
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0f32;
                for ki in 0..k {
                    acc += a_data[ki + k * mi] * b_data[ni + n * ki];
                }
                if fuse {
                    acc = (acc + bias[mi]).max(cap);
                }
                let g = got[[mi, ni]];
                let tol = 1e-4 * acc.abs().max(1.0);
                assert!(
                    (g - acc).abs() <= tol,
                    "pack {packing} fuse {fuse} {m}x{k}x{n} ({mi},{ni}) got {g} expected {acc}"
                );
            }
        }
        for mi in m..rows {
            for ni in 0..n {
                let g = got[[mi, ni]];
                assert_eq!(g, 7.5, "wrote past live m at ({mi},{ni}): {g}");
            }
        }
    }

    #[test]
    fn sme_partial_m_rows() {
        if !has_sme() {
            return;
        }
        for fuse in [false, true] {
            for (m, k, n) in [
                (1usize, 4usize, 32usize),
                (12, 96, 64),
                (12, 96, 40),
                (16, 8, 32),
                (16, 3, 96),
                (12, 0, 32),
            ] {
                check_live_rows(0, m, k, n, fuse);
            }
        }
        for (m, k, n) in [
            (17usize, 8usize, 32usize),
            (17, 0, 32),
            (40, 0, 64),
            (24, 8, 64),
            (32, 8, 32),
            (40, 8, 64),
            (48, 4, 32),
            (64, 4, 64),
        ] {
            check_live_rows(0, m, k, n, true);
        }
    }

    mmm_strided_tests!(&*sme_mmm_f32_32x32, strided_a: 1);

    // Strided store path: hand-built Clear + Store chain with non-contig C.
    #[test]
    fn sme_store_non_contiguous() {
        if !has_sme() {
            return;
        }
        use crate::frame::mmm::{FusedKerSpec, OutputStoreKer};
        const MR: usize = 32;
        const NR: usize = 32;
        let mut v: Vec<f32> = vec![f32::MAX; MR * 5 * NR * 3];
        let c = OutputStoreKer {
            ptr: v.as_mut_ptr() as _,
            row_byte_stride: (4 * 3 * NR * 5) as isize,
            col_byte_stride: 4 * 3,
            item_size: 4,
        };
        let non_linear = [FusedKerSpec::<f32>::Clear, FusedKerSpec::Store(c), FusedKerSpec::Done];
        let err = unsafe { (sme_mmm_f32_32x32.kernel)(&non_linear) };
        assert_eq!(err, 0, "kernel returned non-zero error code");
        let mut expected = vec![f32::MAX; v.len()];
        for col in 0..NR {
            for row in 0..MR {
                expected[col * 3 + row * 3 * 5 * NR] = 0.0;
            }
        }
        for (i, (got, exp)) in v.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got, exp, "mismatch at idx {i}: got {got} expected {exp}");
        }
    }

    #[test]
    fn sme2_int8_tile_leaves_narrow_outputs_to_neon() {
        if !crate::isa::native().has(crate::isa::Isa::Aarch64Sme2) {
            return;
        }
        let dispatch = crate::MmmDispatch::native();
        let on_sme = |m, k, n| {
            let kernel = dispatch.preferred_kernel(DatumType::I32, m, k, n).unwrap();
            kernel.name() == sme_qmmm_i32_32x32.name
        };
        for (m, k, n, expected) in [
            (256, 2048, 1, false),
            (1, 9, 3136, false),
            (3, 2048, 256, false),
            (320, 959, 7, false),
            (320, 960, 7, true),
            (8, 1024, 256, true),
            (63, 1024, 8, false),
            (256, 199, 9, false),
            (256, 200, 9, true),
            (256, 128, 14, true),
            (14, 256, 256, true),
            (128, 64, 28, true),
            (32, 142, 28, false),
            (32, 143, 28, true),
            (32, 1024, 16, false),
            (32, 8, 32, true),
            (512, 512, 512, true),
        ] {
            assert_eq!(on_sme(Some(m), Some(k), Some(n)), expected, "{m}x{k}x{n}");
        }
        assert!(on_sme(Some(256), Some(64), None));
        assert!(on_sme(None, None, None));
        assert!(on_sme(None, None, Some(16)));
        assert!(!on_sme(None, Some(512), Some(8)));
    }

    /// Requantization of `values`, the accumulators of one tile, to a row-major or column-major
    /// i8 output, against [`Scaler`] for the products that reach the one-pass path and for those
    /// that do not.
    fn check_requant(values: &[i32], scaler: Scaler, by_rows: bool) -> TractResult<()> {
        use crate::BinOp;
        use crate::frame::mmm::{AsInputValue, FusedSpec};
        use tract_data::internal::*;
        let mmm: &dyn MatMatMul = &*sme_qmmm_i32_32x32;
        let (a, b) = &mmm.packings()[1];
        let zeros = Tensor::zero::<i8>(&[32, 4])?;
        let a = a.prepare_one(&zeros, 1, 0)?;
        let b = b.prepare_one(&zeros, 1, 0)?;
        let values = tensor1(values).into_shape(&[32, 32])?;
        let (zero_point, hi, lo) = (tensor0(3i32), tensor0(127i32), tensor0(-128i32));
        let mut output = Tensor::zero::<i8>(&[32, 32])?;
        let (m_axis, n_axis) = if by_rows { (0, 1) } else { (1, 0) };
        unsafe {
            mmm.run(
                32,
                32,
                &[
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*a),
                        b: AsInputValue::Borrowed(&*b),
                        packing: 1,
                    },
                    FusedSpec::AddUnicast(
                        mmm.c_view(Some(m_axis), Some(n_axis)).wrap(&mut values.clone().view_mut()),
                    ),
                    scaler.as_fused_spec(),
                    FusedSpec::BinScalar(&zero_point, BinOp::Add),
                    FusedSpec::BinScalar(&hi, BinOp::Min),
                    FusedSpec::BinScalar(&lo, BinOp::Max),
                    FusedSpec::Store(
                        mmm.c_view(Some(m_axis), Some(n_axis)).wrap(&mut output.view_mut()),
                    ),
                ],
            )?;
        }
        let expected: Vec<i8> = values
            .try_as_plain_ram()?
            .as_slice::<i32>()?
            .iter()
            .map(|v| (scaler * *v).wrapping_add(3).clamp(-128, 127) as i8)
            .collect();
        ensure!(
            output.try_as_plain_ram()?.as_slice::<i8>()? == expected,
            "{scaler:?} by_rows:{by_rows}"
        );
        Ok(())
    }

    #[test]
    fn sme_qmmm_requantizes_like_scaler() -> TractResult<()> {
        if !crate::isa::native().has(crate::isa::Isa::Aarch64Sme2) {
            return Ok(());
        }
        // A multiplier of 1 << 30 makes every multiple of half a step a tie.
        for mult in [1 << 30, 3 << 29, 1_431_655_765, i32::MAX, -(1 << 30), -1_431_655_765] {
            for shift in [-3, 0, 1, 2, 3, 7, 12, 20, 30, 32] {
                let scaler = Scaler::from_fuse_params(shift, RoundingPolicy::Even, mult);
                let half_step = 1i64 << shift.clamp(0, 30);
                let around: Vec<i32> =
                    (-512..512i64).map(|i| (i / 4 * half_step + i % 4 - 1) as i32).collect();
                let mut wide: Vec<i32> =
                    (0..1024).map(|i: i32| i.wrapping_mul(0x9E37_79B1u32 as i32)).collect();
                wide[..4].copy_from_slice(&[i32::MIN, i32::MAX, 0, -1]);
                for values in [&around, &wide] {
                    for by_rows in [true, false] {
                        check_requant(values, scaler, by_rows)?;
                    }
                }
            }
        }
        Ok(())
    }
}
