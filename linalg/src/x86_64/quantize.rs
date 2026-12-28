#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
fn avx2_range_with_zero_f32(xs: &[f32]) -> (f32, f32) {
    unsafe { range_with_zero(xs) }
}

#[cfg(target_arch = "x86_64")]
fn avx2_quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    assert_eq!(xs.len(), ys.len());
    unsafe { quantize_avx2(xs, ys, scale, zero_point) }
}

#[cfg(target_arch = "x86_64")]
fn avx512_quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    assert_eq!(xs.len(), ys.len());
    unsafe { quantize_avx512(xs, ys, scale, zero_point) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn range_with_zero(xs: &[f32]) -> (f32, f32) {
    let (chunks, rest) = xs.as_chunks::<32>();
    let zero = _mm256_setzero_ps();
    let (mut min, mut max) = ([zero; 4], [zero; 4]);
    for chunk in chunks {
        for i in 0..4 {
            let x = unsafe { _mm256_loadu_ps(chunk.as_ptr().add(8 * i)) };
            // The second operand is the result when one of the two is a NaN.
            min[i] = _mm256_min_ps(x, min[i]);
            max[i] = _mm256_max_ps(x, max[i]);
        }
    }
    let min = _mm256_min_ps(_mm256_min_ps(min[0], min[1]), _mm256_min_ps(min[2], min[3]));
    let max = _mm256_max_ps(_mm256_max_ps(max[0], max[1]), _mm256_max_ps(max[2], max[3]));
    let (mut mins, mut maxs) = ([0f32; 8], [0f32; 8]);
    unsafe {
        _mm256_storeu_ps(mins.as_mut_ptr(), min);
        _mm256_storeu_ps(maxs.as_mut_ptr(), max);
    }
    let (least, most) = crate::generic::quantize::range_with_zero_f32(rest);
    // Adding zero turns -0. into 0.
    (mins.into_iter().fold(least, f32::min) + 0., maxs.into_iter().fold(most, f32::max) + 0.)
}

/// Next to this value, 1.5 * 2^23, an f32 has no fraction: adding a number to it rounds the number
/// to an integer, which is in the low bits of the sum. The bits of a sum out of the range where this
/// holds are above or below those of any u8.
#[cfg(target_arch = "x86_64")]
const SHIFT: f32 = 12_582_912.;

/// The multiplier that stands for the division by `scale`, and how far from its rounding a product
/// can be. Next to the range of u8 a product is within 1e-4 of the quotient: when no product of a
/// block is further than this from an integer, the products and the quotients round to the same
/// ones, and a block with a product near a tie is divided. `None` when the reciprocal is not that
/// accurate.
#[cfg(target_arch = "x86_64")]
fn reciprocal(scale: f32) -> Option<(f32, f32)> {
    let reciprocal = scale.recip();
    (scale.is_normal() && reciprocal.is_normal()).then_some((reciprocal, 0.4999))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn quantize_avx2(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    let Some((reciprocal, far)) = reciprocal(scale) else {
        return crate::generic::quantize::quantize_u8_f32(xs, ys, scale, zero_point);
    };
    let (xs, last_xs) = xs.as_chunks::<32>();
    let (ys, last_ys) = ys.as_chunks_mut::<32>();
    let reciprocals = _mm256_set1_ps(reciprocal);
    let far = _mm256_castps_si256(_mm256_set1_ps(far));
    let shift = _mm256_set1_ps(SHIFT + zero_point as f32);
    let no_sign = _mm256_set1_epi32(i32::MAX);
    // The packs work by half: this puts the groups of four bytes back in order.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (xs, ys) in xs.iter().zip(ys) {
        let mut fractions = _mm256_setzero_si256();
        let [a, b, c, d] = std::array::from_fn(|i| {
            let x = unsafe { _mm256_loadu_ps(xs.as_ptr().add(8 * i)) };
            let sum = _mm256_fmadd_ps(x, reciprocals, shift);
            let sum = _mm256_max_ps(sum, _mm256_setzero_ps());
            let fraction = _mm256_fmsub_ps(x, reciprocals, _mm256_sub_ps(sum, shift));
            // Compared as integers, a NaN is above any number.
            let fraction = _mm256_and_si256(_mm256_castps_si256(fraction), no_sign);
            fractions = _mm256_max_epi32(fractions, fraction);
            _mm256_sub_epi32(_mm256_castps_si256(sum), _mm256_set1_epi32(SHIFT.to_bits() as i32))
        });
        let near_tie = _mm256_movemask_epi8(_mm256_cmpgt_epi32(fractions, far)) != 0;
        if near_tie {
            crate::generic::quantize::quantize_u8_f32(xs, ys, scale, zero_point);
        } else {
            let y = _mm256_packus_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            let y = _mm256_permutevar8x32_epi32(y, order);
            unsafe { _mm256_storeu_si256(ys.as_mut_ptr() as *mut __m256i, y) }
        }
    }
    crate::generic::quantize::quantize_u8_f32(last_xs, last_ys, scale, zero_point);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
fn quantize_avx512(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    let Some((reciprocal, far)) = reciprocal(scale) else {
        return crate::generic::quantize::quantize_u8_f32(xs, ys, scale, zero_point);
    };
    let (xs, last_xs) = xs.as_chunks::<64>();
    let (ys, last_ys) = ys.as_chunks_mut::<64>();
    let reciprocals = _mm512_set1_ps(reciprocal);
    let far = _mm512_castps_si512(_mm512_set1_ps(far));
    let shift = _mm512_set1_ps(SHIFT + zero_point as f32);
    let no_sign = _mm512_set1_epi32(i32::MAX);
    // The packs work by quarter: this puts the groups of four bytes back in order.
    let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    for (xs, ys) in xs.iter().zip(ys) {
        let mut fractions = _mm512_setzero_si512();
        let [a, b, c, d] = std::array::from_fn(|i| {
            let x = unsafe { _mm512_loadu_ps(xs.as_ptr().add(16 * i)) };
            let sum = _mm512_fmadd_ps(x, reciprocals, shift);
            let sum = _mm512_max_ps(sum, _mm512_setzero_ps());
            let fraction = _mm512_fmsub_ps(x, reciprocals, _mm512_sub_ps(sum, shift));
            // Compared as integers, a NaN is above any number.
            let fraction = _mm512_and_si512(_mm512_castps_si512(fraction), no_sign);
            fractions = _mm512_max_epi32(fractions, fraction);
            _mm512_sub_epi32(_mm512_castps_si512(sum), _mm512_set1_epi32(SHIFT.to_bits() as i32))
        });
        let near_tie = _mm512_cmpgt_epi32_mask(fractions, far) != 0;
        if near_tie {
            crate::generic::quantize::quantize_u8_f32(xs, ys, scale, zero_point);
        } else {
            let y = _mm512_packus_epi16(_mm512_packs_epi32(a, b), _mm512_packs_epi32(c, d));
            let y = _mm512_permutexvar_epi32(order, y);
            unsafe { _mm512_storeu_si512(ys.as_mut_ptr() as *mut __m512i, y) }
        }
    }
    crate::generic::quantize::quantize_u8_f32(last_xs, last_ys, scale, zero_point);
}

submit_routine!(x86_64; RANGE_WITH_ZERO_F32, "avx2_range_with_zero_f32",
                avx2_range_with_zero_f32, isa(X86_64Avx2));
submit_routine!(x86_64; QUANTIZE_U8_F32, "avx2_quantize_u8_f32", avx2_quantize_u8_f32,
                isa(X86_64Avx2, X86_64Fma));
// Every core with AVX512_VNNI has the AVX512BW this kernel needs.
submit_routine!(x86_64; QUANTIZE_U8_F32, "avx512_quantize_u8_f32", avx512_quantize_u8_f32,
                isa(X86_64Avx512f, X86_64Avx512Vnni));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use crate::generic::quantize::tests;

    #[test]
    fn range_with_zero() {
        if is_x86_feature_detected!("avx2") {
            tests::check_range(super::avx2_range_with_zero_f32);
        }
    }

    #[test]
    fn quantize() {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            tests::check_quantize(super::avx2_quantize_u8_f32);
        }
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            tests::check_quantize(super::avx512_quantize_u8_f32);
        }
    }
}
