//! Slice conversions between f16 and f32.

#[cfg(not(target_arch = "aarch64"))]
use tract_data::half::slice::HalfFloatSliceExt;
use tract_data::internal::f16;

/// Widens `src` into `dst`, a slice of the same length.
pub fn f16_to_f32(src: &[f16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::arm64::cvt_f16_to_f32(src, dst)
    }
    #[cfg(not(target_arch = "aarch64"))]
    src.convert_to_f32_slice(dst)
}

/// Narrows `src` into `dst`, a slice of the same length, rounding to nearest even.
pub fn f32_to_f16(src: &[f32], dst: &mut [f16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        crate::arm64::cvt_f32_to_f16(src, dst)
    }
    #[cfg(not(target_arch = "aarch64"))]
    dst.convert_from_f32_slice(src)
}

/// Sums an f16 slice into an f32 accumulator without widening it to a whole f32
/// buffer first. Arm64 converts and adds sixteen halves per step in four vector
/// lanes; elsewhere the halves are widened one by one.
pub fn f16_sum_f32(src: &[f16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let n = src.len();
        if n == 0 {
            return 0.0;
        }
        let ptr = src.as_ptr();
        let len = n;
        let mut out: u32;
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
            len = inout(reg) len => _,
            c16 = out(reg) _,
            c8 = out(reg) _,
            c1 = out(reg) _,
            out = out(reg) out,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _,
            out("v4") _, out("v5") _,
            out("v16") _, out("v17") _, out("v18") _, out("v19") _,
            out("v31") _,
            options(nostack),
        );
        return f32::from_bits(out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    src.iter().map(|x| x.to_f32()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_matches_half_on_every_f16() {
        let src: Vec<f16> = (0..=u16::MAX).map(f16::from_bits).collect();
        let mut got = vec![0f32; src.len()];
        f16_to_f32(&src, &mut got);
        for (x, got) in src.iter().zip(&got) {
            let want = x.to_f32();
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "{x:?}");
        }
    }

    #[test]
    fn narrowing_matches_half_around_every_f16() {
        let src: Vec<f32> = (0..=u16::MAX)
            .map(|bits| f16::from_bits(bits).to_f32())
            .filter(|x| x.is_finite())
            .flat_map(|x| {
                [0.9998, 0.99975, 1.0, 1.00024, 1.00048828125, 1.0005].map(|scale| x * scale)
            })
            .chain([
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::MAX,
                f32::MIN_POSITIVE,
                65519.9,
                65520.0,
            ])
            .collect();
        let mut got = vec![f16::ZERO; src.len()];
        f32_to_f16(&src, &mut got);
        for (x, got) in src.iter().zip(&got) {
            assert_eq!(got.to_bits(), f16::from_f32(*x).to_bits(), "{x:?}");
        }
    }

    #[test]
    fn f16_sum_f32_matches_f64_for_tail_lengths() {
        for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 31, 33, 127, 1000] {
            let data: Vec<f16> =
                (0..len).map(|i| f16::from_f32((((i * 37) % 113) as f32 - 40.0) * 0.125)).collect();
            let want: f64 = data.iter().map(|x| x.to_f32() as f64).sum();
            let got = f16_sum_f32(&data) as f64;
            assert!((got - want).abs() <= want.abs().max(1.0) * 1e-6, "len {len}: {got} vs {want}");
        }
    }

    #[test]
    fn every_length_converts_whole_and_nothing_else() {
        for len in 0..100 {
            let wide: Vec<f32> = (0..len).map(|i| i as f32 - 20.5).collect();
            let half: Vec<f16> = wide.iter().copied().map(f16::from_f32).collect();
            let mut got_wide = vec![1000f32; len + 8];
            let mut got_half = vec![f16::from_f32(1000.0); len + 8];
            f16_to_f32(&half, &mut got_wide[..len]);
            f32_to_f16(&wide, &mut got_half[..len]);
            assert_eq!(got_wide[..len], wide);
            assert_eq!(got_half[..len], half);
            assert!(got_wide[len..].iter().all(|x| *x == 1000.0));
            assert!(got_half[len..].iter().all(|x| x.to_f32() == 1000.0));
        }
    }
}
