//! f16 strided accumulation through F16C: eight points widened to f32, added, and narrowed back,
//! which rounds each sum once to f16 as a native f16 add does, an f32 sum of two f16 being exact.

#[cfg(target_arch = "x86_64")]
use tract_data::half::f16;

/// See [`crate::routines::AccumulateStrided`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub unsafe fn accumulate_strided_f16(
    output: *mut f16,
    output_stride: isize,
    input: *const f16,
    input_stride: isize,
    len: usize,
) {
    use std::arch::x86_64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        if output_stride == 1 && input_stride == 1 {
            while i + 8 <= len {
                let o = _mm256_cvtph_ps(_mm_loadu_si128(output.add(i) as *const __m128i));
                let x = _mm256_cvtph_ps(_mm_loadu_si128(input.add(i) as *const __m128i));
                let sum = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_add_ps(o, x));
                _mm_storeu_si128(output.add(i) as *mut __m128i, sum);
                i += 8;
            }
        }
        while i < len {
            let n = (len - i).min(8);
            let mut o = [0u16; 8];
            let mut x = [0u16; 8];
            for j in 0..n {
                o[j] = *output.offset((i + j) as isize * output_stride);
                x[j] = *input.offset((i + j) as isize * input_stride);
            }
            let ov = _mm256_cvtph_ps(_mm_loadu_si128(o.as_ptr() as *const __m128i));
            let xv = _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr() as *const __m128i));
            let sum = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_add_ps(ov, xv));
            _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, sum);
            for j in 0..n {
                *output.offset((i + j) as isize * output_stride) = o[j];
            }
            i += n;
        }
    }
}

submit_routine!(x86_64; ACCUMULATE_STRIDED_F16, "x86_64_f16c_accumulate_strided_f16",
    accumulate_strided_f16, isa(X86_64Avx2, X86_64F16c));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    fn accumulate_strided_f16_matches_the_rounded_f32_sum() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c")) {
            return;
        }
        for (os, is) in [(1, 1), (2, 1), (1, 3), (3, 2), (2, 2)] {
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
                unsafe {
                    accumulate_strided_f16(
                        output.as_mut_ptr(),
                        os as isize,
                        input.as_ptr(),
                        is as isize,
                        len,
                    )
                };
                assert_eq!(output, expected, "os={os} is={is} len={len}");
            }
        }
    }
}
