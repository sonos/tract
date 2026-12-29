#[cfg(target_arch = "aarch64")]
pub fn arm64simd_range_with_zero_f32(xs: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let (chunks, rest) = xs.as_chunks::<16>();
    unsafe {
        let zero = vdupq_n_f32(0.);
        let (mut min, mut max) = ([zero; 4], [zero; 4]);
        for chunk in chunks {
            for i in 0..4 {
                let x = vld1q_f32(chunk.as_ptr().add(4 * i));
                // Once they meet a NaN, these return NaNs to the end.
                min[i] = vminq_f32(min[i], x);
                max[i] = vmaxq_f32(max[i], x);
            }
        }
        let min = vminq_f32(vminq_f32(min[0], min[1]), vminq_f32(min[2], min[3]));
        let max = vmaxq_f32(vmaxq_f32(max[0], max[1]), vmaxq_f32(max[2], max[3]));
        let (min, max) = (vminvq_f32(min), vmaxvq_f32(max));
        if min.is_nan() || max.is_nan() {
            return crate::generic::quantize::range_with_zero_f32(xs);
        }
        let (least, most) = crate::generic::quantize::range_with_zero_f32(rest);
        // Adding zero turns -0. into 0.
        (min.min(least) + 0., max.max(most) + 0.)
    }
}

/// How far from a tie, in 65536ths, a quotient by the reciprocal has to be to round as the quotient
/// by the scale does. Next to the range of u8 the two are less than four apart.
#[cfg(target_arch = "aarch64")]
const NEAR_TIE: u16 = 8;

#[cfg(target_arch = "aarch64")]
pub fn arm64simd_quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    assert_eq!(xs.len(), ys.len());
    let (xs, last_xs) = xs.as_chunks::<32>();
    let (ys, last_ys) = ys.as_chunks_mut::<32>();
    let reciprocal = scale.recip() * 65536.;
    let is_accurate = scale.is_normal() && reciprocal.is_normal();
    for (xs, ys) in xs.iter().zip(ys) {
        if !is_accurate || unsafe { !quantize_32(xs, ys, reciprocal, zero_point) } {
            unsafe { divide_32(xs, ys, scale, zero_point) }
        }
    }
    crate::generic::quantize::quantize_u8_f32(last_xs, last_ys, scale, zero_point);
}

/// Quantizes by a multiplication, in integers with 16 bits of fraction: with a half added, the high
/// half of each is the rounded value and the low half tells how far it was from a tie. Returns
/// whether all were far enough.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn quantize_32(xs: &[f32; 32], ys: &mut [u8; 32], reciprocal: f32, zero_point: u8) -> bool {
    use std::arch::aarch64::*;
    unsafe {
        let reciprocal = vdupq_n_f32(reciprocal);
        let offset = vdupq_n_s32(((zero_point as i32) << 16) + (1 << 15) + NEAR_TIE as i32);
        let mut nearest = vdupq_n_u16(u16::MAX);
        let quantize_4 = |xs: *const f32| {
            let quotient = vcvtq_s32_f32(vmulq_f32(vld1q_f32(xs), reciprocal));
            vreinterpretq_u16_s32(vqaddq_s32(quotient, offset))
        };
        let mut quantize_8 = |xs: *const f32| {
            let (low, high) = (quantize_4(xs), quantize_4(xs.add(4)));
            nearest = vminq_u16(nearest, vuzp1q_u16(low, high));
            vreinterpretq_s16_u16(vuzp2q_u16(low, high))
        };
        for i in 0..2 {
            let low = quantize_8(xs.as_ptr().add(16 * i));
            let high = quantize_8(xs.as_ptr().add(16 * i + 8));
            let y = vqmovun_high_s16(vqmovun_s16(low), high);
            vst1q_u8(ys.as_mut_ptr().add(16 * i), y);
        }
        vminvq_u16(nearest) > 2 * NEAR_TIE
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn divide_32(xs: &[f32; 32], ys: &mut [u8; 32], scale: f32, zero_point: u8) {
    use std::arch::aarch64::*;
    unsafe {
        let scale = vdupq_n_f32(scale);
        let zero_point = vdupq_n_s16(zero_point as i16);
        let quantize_8 = |xs: *const f32| {
            let low = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(xs), scale));
            let high = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(xs.add(4)), scale));
            vqaddq_s16(vqmovn_high_s32(vqmovn_s32(low), high), zero_point)
        };
        for i in 0..2 {
            let low = quantize_8(xs.as_ptr().add(16 * i));
            let high = quantize_8(xs.as_ptr().add(16 * i + 8));
            let y = vqmovun_high_s16(vqmovun_s16(low), high);
            vst1q_u8(ys.as_mut_ptr().add(16 * i), y);
        }
    }
}

submit_routine!(aarch64; RANGE_WITH_ZERO_F32, "arm64simd_range_with_zero_f32",
                arm64simd_range_with_zero_f32);
submit_routine!(aarch64; QUANTIZE_U8_F32, "arm64simd_quantize_u8_f32", arm64simd_quantize_u8_f32);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use crate::generic::quantize::tests;

    #[test]
    fn range_with_zero() {
        tests::check_range(super::arm64simd_range_with_zero_f32);
    }

    #[test]
    fn quantize() {
        tests::check_quantize(super::arm64simd_quantize_u8_f32);
    }
}
