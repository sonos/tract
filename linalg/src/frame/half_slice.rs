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
