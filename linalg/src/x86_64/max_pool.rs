#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// [`crate::routines::MaxPool2x2ValidF32`] eight points to a vector, each row finished point by
/// point.
///
/// # Safety
/// As [`crate::routines::MaxPool2x2ValidF32`], on a machine with AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
pub unsafe fn max_pool_2x2_valid_f32(
    input: *const f32,
    output: *mut f32,
    rows: usize,
    width: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        for y in 0..rows {
            let row0 = input.offset(y as isize * in_stride);
            let row1 = row0.offset(in_stride);
            let dst = output.offset(y as isize * out_stride);
            let mut x = 0;
            while x + 8 <= width {
                let a = _mm256_loadu_ps(row0.add(x));
                let b = _mm256_loadu_ps(row0.add(x + 1));
                let c = _mm256_loadu_ps(row1.add(x));
                let d = _mm256_loadu_ps(row1.add(x + 1));
                _mm256_storeu_ps(
                    dst.add(x),
                    _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)),
                );
                x += 8;
            }
            crate::generic::max_pool::max_pool_2x2_row_tail_f32(row0, row1, dst, x, width);
        }
    }
}

bail_stub!(x86_64; pub unsafe fn max_pool_2x2_valid_f32(*const f32, *mut f32, usize, usize, isize, isize));

submit_routine!(x86_64; MaxPool2x2ValidF32, MaxPool2x2Valid, "x86_64_avx_max_pool_2x2_valid_f32",
    max_pool_2x2_valid_f32, isa(X86_64Avx));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn avx_valid_f32() {
        if is_x86_feature_detected!("avx") {
            crate::generic::max_pool::tests::check_valid_f32(super::max_pool_2x2_valid_f32);
        }
    }
}
