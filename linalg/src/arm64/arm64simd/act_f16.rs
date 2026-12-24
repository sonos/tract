//! ARMv8.0 f32-roundtrip f16 activations.
//!
//! FEAT_FP16 adds half-precision *arithmetic*; the f16<->f32 conversions
//! (FCVTL / FCVTN) are baseline ASIMD and always available. A core without
//! FEAT_FP16 can therefore still reach NEON-f32 throughput on f16 activations
//! by converting into an f32 scratch, running the existing f32 kernel, and
//! converting back — rather than dropping to the generic scalar path.

use tract_data::internal::f16;

/// f32 scratch length for the f16 round-trip, in elements. Kept small so the
/// scratch stays cache-hot across the three passes over each chunk (convert in,
/// run the f32 kernel in place, convert out) instead of being sized to fill a
/// cache level. The conversions handle any length, so nothing else constrains it.
const CHUNK: usize = 256;

/// Convert `src` (f16) into `dst` (f32) via FCVTL/FCVTL2 for any length: a
/// 32-lane unrolled main loop, an 8-lane fallback loop, then a scalar-step
/// FCVT loop for the final <8 elements — all in asm, no Rust tail. NEON and
/// scalar FCVT are baseline on aarch64, so no target-feature gate is needed.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn cvt_f16_to_f32(src: &[f16], dst: &mut [f32]) {
    let n = src.len();
    debug_assert!(dst.len() >= n);
    unsafe {
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        let c32 = n / 32;
        let c8 = (n % 32) / 8;
        let c1 = n % 8;
        std::arch::asm!("
                cbz    {c32}, 3f
            2:
                ld1    {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{s}], #64
                fcvtl  v4.4s,  v0.4h
                fcvtl2 v5.4s,  v0.8h
                fcvtl  v6.4s,  v1.4h
                fcvtl2 v7.4s,  v1.8h
                fcvtl  v16.4s, v2.4h
                fcvtl2 v17.4s, v2.8h
                fcvtl  v18.4s, v3.4h
                fcvtl2 v19.4s, v3.8h
                st1    {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{d}], #64
                st1    {{v16.4s, v17.4s, v18.4s, v19.4s}}, [{d}], #64
                subs   {c32}, {c32}, #1
                bne    2b
            3:
                cbz    {c8}, 5f
            4:
                ld1    {{v0.8h}}, [{s}], #16
                fcvtl  v4.4s,  v0.4h
                fcvtl2 v5.4s,  v0.8h
                st1    {{v4.4s, v5.4s}}, [{d}], #32
                subs   {c8}, {c8}, #1
                bne    4b
            5:
                cbz    {c1}, 7f
            6:
                ldr    h0, [{s}], #2
                fcvt   s0, h0
                str    s0, [{d}], #4
                subs   {c1}, {c1}, #1
                bne    6b
            7:
        ",
        s = inout(reg) s => _,
        d = inout(reg) d => _,
        c32 = inout(reg) c32 => _,
        c8 = inout(reg) c8 => _,
        c1 = inout(reg) c1 => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack),
        );
    }
}

bail_stub!(aarch64; unsafe fn cvt_f16_to_f32(&[f16], &mut [f32]));

/// Convert `src` (f32) into `dst` (f16) via FCVTN/FCVTN2 for any length: a
/// 32-lane unrolled main loop, an 8-lane fallback loop, then a scalar-step
/// FCVT loop for the final <8 elements — all in asm, no Rust tail. FCVTN and
/// scalar FCVT round to nearest-even under the default FPCR, matching
/// `f16::from_f32`.
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) unsafe fn cvt_f32_to_f16(src: &[f32], dst: &mut [f16]) {
    let n = src.len();
    debug_assert!(dst.len() >= n);
    unsafe {
        let s = src.as_ptr();
        let d = dst.as_mut_ptr();
        let c32 = n / 32;
        let c8 = (n % 32) / 8;
        let c1 = n % 8;
        std::arch::asm!("
                cbz    {c32}, 3f
            2:
                ld1    {{v4.4s, v5.4s, v6.4s, v7.4s}}, [{s}], #64
                ld1    {{v16.4s, v17.4s, v18.4s, v19.4s}}, [{s}], #64
                fcvtn  v0.4h, v4.4s
                fcvtn2 v0.8h, v5.4s
                fcvtn  v1.4h, v6.4s
                fcvtn2 v1.8h, v7.4s
                fcvtn  v2.4h, v16.4s
                fcvtn2 v2.8h, v17.4s
                fcvtn  v3.4h, v18.4s
                fcvtn2 v3.8h, v19.4s
                st1    {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{d}], #64
                subs   {c32}, {c32}, #1
                bne    2b
            3:
                cbz    {c8}, 5f
            4:
                ld1    {{v4.4s, v5.4s}}, [{s}], #32
                fcvtn  v0.4h, v4.4s
                fcvtn2 v0.8h, v5.4s
                st1    {{v0.8h}}, [{d}], #16
                subs   {c8}, {c8}, #1
                bne    4b
            5:
                cbz    {c1}, 7f
            6:
                ldr    s0, [{s}], #4
                fcvt   h0, s0
                str    h0, [{d}], #2
                subs   {c1}, {c1}, #1
                bne    6b
            7:
        ",
        s = inout(reg) s => _,
        d = inout(reg) d => _,
        c32 = inout(reg) c32 => _,
        c8 = inout(reg) c8 => _,
        c1 = inout(reg) c1 => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack),
        );
    }
}

bail_stub!(aarch64; unsafe fn cvt_f32_to_f16(&[f32], &mut [f16]));

/// Sums `src` into an f32 total: sixteen halves per step, widened into four f32 accumulators.
/// FCVTL and FCVT are baseline ASIMD, so no FP16 extension is needed.
#[cfg(target_arch = "aarch64")]
pub fn arm64simd_sum_f16_f32(src: &[f16]) -> f32 {
    let n = src.len();
    if n == 0 {
        return 0.0;
    }
    let ptr = src.as_ptr();
    let len = n;
    let mut out: u32;
    unsafe {
        std::arch::asm!("
                movi v0.4s, #0
                movi v1.4s, #0
                movi v2.4s, #0
                movi v3.4s, #0
                movi v31.4s, #0
                lsr {c16}, {len}, #4
                cbz {c16}, 3f
            2:
                ld1 {{v4.8h, v5.8h}}, [{ptr}], #32
                fcvtl  v16.4s, v4.4h
                fcvtl2 v17.4s, v4.8h
                fcvtl  v18.4s, v5.4h
                fcvtl2 v19.4s, v5.8h
                fadd   v0.4s, v0.4s, v16.4s
                fadd   v1.4s, v1.4s, v17.4s
                fadd   v2.4s, v2.4s, v18.4s
                fadd   v3.4s, v3.4s, v19.4s
                subs   {c16}, {c16}, #1
                bne    2b
            3:
                and    {c8}, {len}, #8
                cbz    {c8}, 5f
                ld1    {{v4.8h}}, [{ptr}], #16
                fcvtl  v16.4s, v4.4h
                fcvtl2 v17.4s, v4.8h
                fadd   v0.4s, v0.4s, v16.4s
                fadd   v1.4s, v1.4s, v17.4s
            5:
                and    {c1}, {len}, #7
                cbz    {c1}, 7f
            6:
                ldr    h4, [{ptr}], #2
                fcvt   s16, h4
                fadd   s31, s31, s16
                subs   {c1}, {c1}, #1
                bne    6b
            7:
                fadd   v0.4s, v0.4s, v1.4s
                fadd   v2.4s, v2.4s, v3.4s
                fadd   v0.4s, v0.4s, v2.4s
                faddp  v0.4s, v0.4s, v0.4s
                faddp  v0.4s, v0.4s, v0.4s
                fadd   s0, s0, s31
                umov   {out:w}, v0.s[0]
            ",
            ptr = inout(reg) ptr => _,
            len = in(reg) len,
            c16 = out(reg) _,
            c8 = out(reg) _,
            c1 = out(reg) _,
            out = out(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v31") _,
            options(nostack, readonly),
        );
    }
    f32::from_bits(out)
}

bail_stub!(aarch64; pub fn arm64simd_sum_f16_f32(&[f16]) -> f32);

submit_routine!(aarch64; F16SumF32, SumWide, "arm64simd_sum_f16_f32", arm64simd_sum_f16_f32);

routine_ew_via_f32!(aarch64;
    arm64simd_sigmoid_f16_4n,
    4,
    4,
    CHUNK,
    16,
    cvt_f16_to_f32,
    cvt_f32_to_f16,
    super::arm64simd_sigmoid_f32_4n,
    func(Sigmoid)
);

// f32-roundtrip f16 SiLU for arm64 cores without FEAT_FP16.
routine_ew_via_f32!(aarch64;
    arm64simd_silu_f16_4n,
    4,
    4,
    CHUNK,
    16,
    cvt_f16_to_f32,
    cvt_f32_to_f16,
    super::arm64simd_silu_f32_4n_fused,
    func(Silu),
    boost(crate::isa::NEVER_PREFERRED)
);

// f32-roundtrip f16 GELU for arm64 cores without FEAT_FP16.
routine_ew_via_f32!(aarch64;
    arm64simd_gelu_f16_4n,
    4,
    4,
    CHUNK,
    16,
    cvt_f16_to_f32,
    cvt_f32_to_f16,
    super::arm64simd_gelu_f32_4n_fused,
    func(Gelu)
);

/// Every f16 bit pattern mapped through the NEON f32 SiLU kernel and rounded
/// back, so the activation is one load per element.
///
/// The table is filled by the same kernel the f32-roundtrip path runs, over an
/// aligned whole number of `nr`-blocks — which is the case the element-wise
/// frame hands to that kernel directly — so the two agree bit for bit. Calling
/// the kernel raw rather than through the frame also keeps this off the frame's
/// thread-local scratch, which is already borrowed whenever a kernel runs.
/// 128 KiB, built on first use.
#[cfg(target_arch = "aarch64")]
fn silu_lut() -> &'static [u16; 1 << 16] {
    use crate::frame::element_wise::ElementWiseKer;
    use tract_data::prelude::Tensor;
    static LUT: std::sync::OnceLock<Box<[u16; 1 << 16]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut values = unsafe {
            Tensor::uninitialized_aligned::<f32>(&[1 << 16], 16)
                .expect("silu lookup table allocation")
        };
        let widened = unsafe { values.as_slice_mut_unchecked::<f32>() };
        widened
            .iter_mut()
            .enumerate()
            .for_each(|(bits, v)| *v = f16::from_bits(bits as u16).to_f32());
        // SAFETY: a NEON kernel, which every aarch64 host runs, over a whole aligned tensor.
        unsafe {
            super::arm64simd_silu_f32_4n_fused::run(widened, ());
        }
        let mut lut = Box::new([0u16; 1 << 16]);
        lut.iter_mut()
            .zip(widened.iter())
            .for_each(|(slot, v)| *slot = f16::from_f32(*v).to_bits());
        lut
    })
}

/// Replaces each value by its `lut` entry. Indices are loaded four to a register and results
/// zipped into two double words, so a step of eight has ten memory operations rather than 24:
/// the load and store units are what bound the loop.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn lookup_f16(buf: &mut [f16], lut: &[u16; 1 << 16]) {
    let (steps, tail) = buf.as_chunks_mut::<8>();
    if !steps.is_empty() {
        unsafe {
            std::arch::asm!("
            2:
                ldp    {i0}, {i4}, [{p}]
                ubfx   {i1}, {i0}, #16, #16
                ubfx   {i2}, {i0}, #32, #16
                lsr    {i3}, {i0}, #48
                and    {i0}, {i0}, #0xffff
                ubfx   {i5}, {i4}, #16, #16
                ubfx   {i6}, {i4}, #32, #16
                lsr    {i7}, {i4}, #48
                and    {i4}, {i4}, #0xffff
                ldr    h0, [{lut}, {i0}, lsl #1]
                ldr    h1, [{lut}, {i1}, lsl #1]
                ldr    h2, [{lut}, {i2}, lsl #1]
                ldr    h3, [{lut}, {i3}, lsl #1]
                ldr    h4, [{lut}, {i4}, lsl #1]
                ldr    h5, [{lut}, {i5}, lsl #1]
                ldr    h6, [{lut}, {i6}, lsl #1]
                ldr    h7, [{lut}, {i7}, lsl #1]
                zip1   v0.4h, v0.4h, v1.4h
                zip1   v2.4h, v2.4h, v3.4h
                zip1   v4.4h, v4.4h, v5.4h
                zip1   v6.4h, v6.4h, v7.4h
                zip1   v0.2s, v0.2s, v2.2s
                zip1   v4.2s, v4.2s, v6.2s
                stp    d0, d4, [{p}], #16
                subs   {n}, {n}, #1
                b.ne   2b
            ",
            p = inout(reg) steps.as_mut_ptr() => _,
            n = inout(reg) steps.len() => _,
            lut = in(reg) lut.as_ptr(),
            i0 = out(reg) _, i1 = out(reg) _, i2 = out(reg) _, i3 = out(reg) _,
            i4 = out(reg) _, i5 = out(reg) _, i6 = out(reg) _, i7 = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            options(nostack),
            );
        }
    }
    for x in tail {
        *x = f16::from_bits(lut[x.to_bits() as usize]);
    }
}

routine_ew_rust!(aarch64;
    f16,
    arm64simd_silu_f16_lut_8n,
    8,
    4,
    #[inline(never)]
    fn run(buf: &mut [f16], _params: ()) {
        unsafe { lookup_f16(buf, silu_lut()) }
    },
    func(Silu)
);

#[cfg(all(test, target_arch = "aarch64"))]
mod silu_f16_agreement {
    use super::*;
    use crate::frame::element_wise::ElementWiseKer;

    #[test]
    fn lut_matches_the_f32_roundtrip_on_every_f16() {
        let all: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let mut roundtrip = all.clone();
        let mut lut = all;
        // SAFETY: NEON kernels, which every aarch64 host runs.
        unsafe {
            arm64simd_silu_f16_4n::ew().run(&mut roundtrip).unwrap();
            arm64simd_silu_f16_lut_8n::ew().run(&mut lut).unwrap();
        }
        let mismatch = roundtrip
            .iter()
            .zip(&lut)
            .position(|(a, b)| a.to_bits() != b.to_bits())
            .map(|i| (f16::from_bits(i as u16), roundtrip[i], lut[i]));
        assert_eq!(mismatch, None);
    }

    #[test]
    fn lut_matches_the_table_on_every_length() {
        let lut = silu_lut();
        let all: Vec<f16> = (0..=u16::MAX).rev().step_by(977).map(f16::from_bits).collect();
        for len in 0..=all.len() {
            let mut got = all.clone();
            arm64simd_silu_f16_lut_8n::run(&mut got[..len], ());
            for (i, (got, x)) in got.iter().zip(&all).enumerate() {
                let want = if i < len { lut[x.to_bits() as usize] } else { x.to_bits() };
                assert_eq!(got.to_bits(), want, "at {i} of {len}");
            }
        }
    }
}

// f32-roundtrip f16 tanh for arm64 cores without FEAT_FP16.
routine_ew_via_f32!(aarch64;
    arm64simd_tanh_f16_4n,
    4,
    4,
    CHUNK,
    16,
    cvt_f16_to_f32,
    cvt_f32_to_f16,
    super::arm64simd_tanh_f32_4n,
    func(Tanh)
);
