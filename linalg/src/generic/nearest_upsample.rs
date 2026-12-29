use tract_data::internal::f16;

/// Writes each element of `src` twice in a row into `dst`, over the first
/// `min(src.len(), dst.len() / 2)` elements of `src`.
pub fn double_row<T: Copy>(src: &[T], dst: &mut [T]) {
    for (pair, v) in dst.chunks_exact_mut(2).zip(src) {
        pair[0] = *v;
        pair[1] = *v;
    }
}

/// Runs [`crate::routines::NearestUpsampleW2F32`]'s contract with `double` writing each doubled
/// row: a row is doubled, then copied to its `sh - 1` other rows while still in cache.
#[inline(always)]
pub fn upsample_w2<T: Copy>(
    src: &[T],
    w: usize,
    sh: usize,
    dst: &mut [T],
    mut double: impl FnMut(&[T], &mut [T]),
) {
    let ow = 2 * w;
    if ow == 0 || sh == 0 {
        return;
    }
    for (s, block) in src.chunks_exact(w).zip(dst.chunks_mut(sh * ow)) {
        let rows = block.len() / ow;
        if rows == 0 {
            return;
        }
        double(s, &mut block[..ow]);
        for r in 1..rows {
            block.copy_within(..ow, r * ow);
        }
    }
}

/// The generic [`crate::routines::NearestUpsampleW2F32`].
pub fn nearest_upsample_w2_f32(src: &[f32], w: usize, sh: usize, dst: &mut [f32]) {
    upsample_w2(src, w, sh, dst, double_row)
}

/// The generic [`crate::routines::NearestUpsampleW2F16`].
pub fn nearest_upsample_w2_f16(src: &[f16], w: usize, sh: usize, dst: &mut [f16]) {
    upsample_w2(src, w, sh, dst, double_row)
}

submit_routine!(
    NearestUpsampleW2F32,
    NearestUpsampleW2,
    "generic_nearest_upsample_w2_f32",
    nearest_upsample_w2_f32
);
submit_routine!(
    NearestUpsampleW2F16,
    NearestUpsampleW2,
    "generic_nearest_upsample_w2_f16",
    nearest_upsample_w2_f16
);

#[cfg(test)]
mod tests {
    use super::*;

    /// Upsamples three rows of every width up to 40 by every row factor up to 3, against a
    /// plain reference, also into a `dst` cut short mid-row.
    fn check<T: Copy + PartialEq + std::fmt::Debug>(
        run: fn(&[T], usize, usize, &mut [T]),
        from: impl Fn(usize) -> T,
        fill: T,
    ) {
        let rows = 3;
        for w in 0..40 {
            let src: Vec<T> = (0..rows * w).map(&from).collect();
            for sh in 0..4 {
                let whole = rows * sh * 2 * w;
                for short in [0, w + 1] {
                    let len = whole.saturating_sub(short);
                    let mut got = vec![fill; len];
                    run(&src, w, sh, &mut got);
                    let mut want = vec![fill; len];
                    let full_rows = len / (2 * w).max(1);
                    for r in 0..rows {
                        for k in 0..sh {
                            let out_row = r * sh + k;
                            if out_row >= full_rows {
                                continue;
                            }
                            for x in 0..2 * w {
                                want[out_row * 2 * w + x] = src[r * w + x / 2];
                            }
                        }
                    }
                    assert_eq!(got, want, "w={w} sh={sh} short={short}");
                }
            }
        }
    }

    fn f32_kernels() -> Vec<crate::routines::NearestUpsampleW2F32> {
        vec![
            nearest_upsample_w2_f32,
            #[cfg(target_arch = "aarch64")]
            crate::arm64::arm64simd_nearest_upsample_w2_f32,
            crate::routines::nearest_upsample_w2_f32().unwrap(),
        ]
    }

    fn f16_kernels() -> Vec<crate::routines::NearestUpsampleW2F16> {
        vec![
            nearest_upsample_w2_f16,
            #[cfg(target_arch = "aarch64")]
            crate::arm64::arm64simd_nearest_upsample_w2_f16,
            crate::routines::nearest_upsample_w2_f16().unwrap(),
        ]
    }

    #[test]
    fn f32_matches_reference_across_tails_and_factors() {
        for run in f32_kernels() {
            check(run, |i| i as f32 * 0.5 - 3.0, -7.25);
        }
    }

    #[test]
    fn f16_matches_reference_across_tails_and_factors() {
        for run in f16_kernels() {
            check(run, |i| f16::from_bits(0x3c00 ^ (i as u16 & 0x3ff)), f16::from_bits(0xc0aa));
        }
    }

    #[test]
    fn f16_keeps_nan_payloads() {
        let src: Vec<f16> = (0..17u16).map(|i| f16::from_bits(0x7c01 + i)).collect();
        for run in f16_kernels() {
            let mut dst = vec![f16::ZERO; 68];
            run(&src, 17, 2, &mut dst);
            for (i, v) in src.iter().enumerate() {
                for at in [2 * i, 2 * i + 1, 34 + 2 * i, 34 + 2 * i + 1] {
                    assert_eq!(dst[at].to_bits(), v.to_bits());
                }
            }
        }
    }
}
