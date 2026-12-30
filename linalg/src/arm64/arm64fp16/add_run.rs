//! f16 strided adds on native fp16 arithmetic.

#[cfg(target_arch = "aarch64")]
use tract_data::half::f16;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn add_h(a: u16, b: u16) -> u16 {
    let result: u16;
    unsafe {
        std::arch::asm!(
            "fadd {0:h}, {1:h}, {2:h}",
            lateout(vreg) result,
            in(vreg) a,
            in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    result
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn add_8h(
    a: std::arch::aarch64::uint16x8_t,
    b: std::arch::aarch64::uint16x8_t,
) -> std::arch::aarch64::uint16x8_t {
    let result;
    unsafe {
        std::arch::asm!(
            "fadd {0:v}.8h, {1:v}.8h, {2:v}.8h",
            lateout(vreg) result,
            in(vreg) a,
            in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    result
}

/// See [`crate::routines::AddContiguous`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
pub unsafe fn add_contiguous_f16(output: *mut f16, input: *const f16, len: usize) {
    use std::arch::aarch64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            let sum = add_8h(vld1q_u16(output.add(i)), vld1q_u16(input.add(i)));
            vst1q_u16(output.add(i), sum);
            i += 8;
        }
        for j in i..len {
            *output.add(j) = add_h(*output.add(j), *input.add(j));
        }
    }
}

/// See [`crate::routines::AddStride2`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
pub unsafe fn add_stride2_f16(output: *mut f16, input: *const f16, len: usize) {
    use std::arch::aarch64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        // The last output point is not followed by its odd neighbour, so the paired load stops
        // one block early.
        while i + 8 < len {
            let mut pair = vld2q_u16(output.add(2 * i));
            pair.0 = add_8h(pair.0, vld1q_u16(input.add(i)));
            vst2q_u16(output.add(2 * i), pair);
            i += 8;
        }
        for j in i..len {
            *output.add(2 * j) = add_h(*output.add(2 * j), *input.add(j));
        }
    }
}

/// See [`crate::routines::AddStrided`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
pub unsafe fn add_strided_f16(
    output: *mut f16,
    output_stride: isize,
    input: *const f16,
    input_stride: isize,
    len: usize,
) {
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            for j in i..i + 8 {
                let o = output.offset(j as isize * output_stride);
                *o = add_h(*o, *input.offset(j as isize * input_stride));
            }
            i += 8;
        }
        for j in i..len {
            let o = output.offset(j as isize * output_stride);
            *o = add_h(*o, *input.offset(j as isize * input_stride));
        }
    }
}

submit_routine!(aarch64; ADD_CONTIGUOUS_F16, "arm64fp16_add_contiguous_f16", add_contiguous_f16,
    isa(Aarch64Fp16));
submit_routine!(aarch64; ADD_STRIDE2_F16, "arm64fp16_add_stride2_f16", add_stride2_f16,
    isa(Aarch64Fp16));
submit_routine!(aarch64; ADD_STRIDED_F16, "arm64fp16_add_strided_f16", add_strided_f16,
    isa(Aarch64Fp16));

#[cfg(all(test, target_arch = "aarch64"))]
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
        if !(crate::arm64::has_fp16()) {
            return;
        }
        check(1, 1, |o, i, n| unsafe { add_contiguous_f16(o, i, n) });
        check(2, 1, |o, i, n| unsafe { add_stride2_f16(o, i, n) });
        for (os, is) in [(1, 1), (2, 1), (1, 3), (3, 2), (2, 2)] {
            check(os, is, |o, i, n| unsafe { add_strided_f16(o, os as isize, i, is as isize, n) });
        }
    }
}
