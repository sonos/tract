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
        crate::arm64::f16_sum_f32(src)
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
        for len in [0usize, 1, 2, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 40, 41, 127, 1000] {
            let data: Vec<f16> =
                (0..len).map(|i| f16::from_f32((((i * 37) % 113) as f32 - 40.0) * 0.125)).collect();
            let want: f64 = data.iter().map(|x| x.to_f32() as f64).sum();
            let got = f16_sum_f32(&data) as f64;
            assert!((got - want).abs() <= want.abs().max(1.0) * 1e-6, "len {len}: {got} vs {want}");
        }
    }

    #[test]
    fn f16_sum_f32_handles_special_values_and_offset_starts() {
        let inf = f16::INFINITY;
        let neg_inf = f16::NEG_INFINITY;
        let nan = f16::NAN;
        assert_eq!(f16_sum_f32(&[inf, f16::from_f32(1.0)]), f32::INFINITY);
        assert_eq!(f16_sum_f32(&[neg_inf, f16::from_f32(1.0)]), f32::NEG_INFINITY);
        assert!(f16_sum_f32(&[inf, neg_inf]).is_nan());
        assert!(f16_sum_f32(&[nan]).is_nan());
        assert!(f16_sum_f32(&[f16::from_f32(1.0), nan, f16::from_f32(2.0)]).is_nan());
        assert_eq!(f16_sum_f32(&[f16::from_f32(-0.0), f16::from_f32(-0.0)]), 0.0);
        assert_eq!(f16_sum_f32(&[f16::from_f32(60000.0); 8]), 480000.0);
        let data: Vec<f16> = (0..40).map(|i| f16::from_f32(i as f32 * 0.5 - 10.0)).collect();
        let want: f32 = data[1..33].iter().map(|x| x.to_f32()).sum();
        assert_eq!(f16_sum_f32(&data[1..33]), want);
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
