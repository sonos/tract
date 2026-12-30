//! f16 strided adds through F16C: eight points widened to f32, added, and narrowed back, which
//! rounds each sum once to f16 as a native f16 add does, an f32 sum of two f16 being exact.

#[cfg(target_arch = "x86_64")]
use tract_data::half::f16;

/// `output += input` on eight f16 lanes carried as u16, through f32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn add_8(output: [u16; 8], input: [u16; 8]) -> [u16; 8] {
    use std::arch::x86_64::*;
    let mut sum = [0u16; 8];
    unsafe {
        let o = _mm256_cvtph_ps(_mm_loadu_si128(output.as_ptr() as *const __m128i));
        let x = _mm256_cvtph_ps(_mm_loadu_si128(input.as_ptr() as *const __m128i));
        let s = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_add_ps(o, x));
        _mm_storeu_si128(sum.as_mut_ptr() as *mut __m128i, s);
    }
    sum
}

/// Up to eight points at the given strides, gathered, added and scattered back.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[inline]
unsafe fn add_gathered(
    output: *mut u16,
    output_stride: isize,
    input: *const u16,
    input_stride: isize,
    len: usize,
) {
    let mut i = 0;
    while i < len {
        let n = (len - i).min(8);
        let mut o = [0u16; 8];
        let mut x = [0u16; 8];
        unsafe {
            for j in 0..n {
                o[j] = *output.offset((i + j) as isize * output_stride);
                x[j] = *input.offset((i + j) as isize * input_stride);
            }
            let sum = add_8(o, x);
            for (j, &s) in sum.iter().enumerate().take(n) {
                *output.offset((i + j) as isize * output_stride) = s;
            }
        }
        i += n;
    }
}

/// See [`crate::routines::AddContiguous`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn add_contiguous_f16(output: *mut f16, input: *const f16, len: usize) {
    use std::arch::x86_64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            let o = _mm256_cvtph_ps(_mm_loadu_si128(output.add(i) as *const __m128i));
            let x = _mm256_cvtph_ps(_mm_loadu_si128(input.add(i) as *const __m128i));
            let sum = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_add_ps(o, x));
            _mm_storeu_si128(output.add(i) as *mut __m128i, sum);
            i += 8;
        }
        add_gathered(output.add(i), 1, input.add(i), 1, len - i);
    }
}

/// See [`crate::routines::AddStride2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn add_stride2_f16(output: *mut f16, input: *const f16, len: usize) {
    unsafe { add_gathered(output as *mut u16, 2, input as *const u16, 1, len) }
}

/// See [`crate::routines::AddStrided`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn add_strided_f16(
    output: *mut f16,
    output_stride: isize,
    input: *const f16,
    input_stride: isize,
    len: usize,
) {
    unsafe {
        add_gathered(output as *mut u16, output_stride, input as *const u16, input_stride, len)
    }
}

submit_routine!(x86_64; ADD_CONTIGUOUS_F16, "x86_64_f16c_add_contiguous_f16", add_contiguous_f16,
    isa(X86_64Avx2, X86_64F16c));
submit_routine!(x86_64; ADD_STRIDE2_F16, "x86_64_f16c_add_stride2_f16", add_stride2_f16,
    isa(X86_64Avx2, X86_64F16c));
submit_routine!(x86_64; ADD_STRIDED_F16, "x86_64_f16c_add_strided_f16", add_strided_f16,
    isa(X86_64Avx2, X86_64F16c));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn check(os: usize, is: usize, kernel: impl Fn(*mut f16, *const f16, usize)) {
        for len in 0..40 {
            let mut output: Vec<f16> =
                (0..len * os).map(|i| f16::from_f32(i as f32 * 0.37 - 5.0)).collect();
            let input: Vec<f16> =
                (0..len * is).map(|i| f16::from_f32(1.3 - i as f32 * 0.011)).collect();
            let mut expected = output.clone();
            for k in 0..len {
                expected[k * os] =
                    f16::from_f32(expected[k * os].to_f32() + input[k * is].to_f32());
            }
            kernel(output.as_mut_ptr(), input.as_ptr(), len);
            assert_eq!(output, expected, "os={os} is={is} len={len}");
        }
    }

    #[test]
    fn every_add_variant_matches_the_rounded_f32_sum() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
            return;
        }
        check(1, 1, |o, i, n| unsafe { add_contiguous_f16(o, i, n) });
        check(2, 1, |o, i, n| unsafe { add_stride2_f16(o, i, n) });
        for (os, is) in [(1, 1), (2, 1), (1, 3), (3, 2), (2, 2)] {
            check(os, is, |o, i, n| unsafe { add_strided_f16(o, os as isize, i, is as isize, n) });
        }
    }
}
