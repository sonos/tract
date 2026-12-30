//! f16 strided adds on baseline ASIMD, for cores without FEAT_FP16: eight points widened to f32
//! with FCVTL, added, and narrowed back with FCVTN. f32 carries more than twice f16's precision,
//! so each sum is rounded once to f16, as a native f16 add rounds it.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::uint16x8_t;
#[cfg(target_arch = "aarch64")]
use tract_data::half::f16;

/// `output + input` on eight f16 lanes carried as u16, through f32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_8(output: uint16x8_t, input: uint16x8_t) -> uint16x8_t {
    let sum;
    unsafe {
        std::arch::asm!("
            fcvtl  {o_lo:v}.4s, {o:v}.4h
            fcvtl2 {o_hi:v}.4s, {o:v}.8h
            fcvtl  {x_lo:v}.4s, {x:v}.4h
            fcvtl2 {x_hi:v}.4s, {x:v}.8h
            fadd   {o_lo:v}.4s, {o_lo:v}.4s, {x_lo:v}.4s
            fadd   {o_hi:v}.4s, {o_hi:v}.4s, {x_hi:v}.4s
            fcvtn  {sum:v}.4h, {o_lo:v}.4s
            fcvtn2 {sum:v}.8h, {o_hi:v}.4s
            ",
            o = in(vreg) output,
            x = in(vreg) input,
            sum = lateout(vreg) sum,
            o_lo = out(vreg) _,
            o_hi = out(vreg) _,
            x_lo = out(vreg) _,
            x_hi = out(vreg) _,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    sum
}

/// `output + input` on one f16 point carried as u16, through f32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_1(output: u16, input: u16) -> u16 {
    let mut sum = output;
    unsafe {
        std::arch::asm!("
            fcvt {o:s}, {o:h}
            fcvt {x:s}, {x:h}
            fadd {o:s}, {o:s}, {x:s}
            fcvt {o:h}, {o:s}
            ",
            o = inout(vreg) sum,
            x = inout(vreg) input => _,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    sum
}

/// Point by point at the given strides, for the runs too short for a block of eight.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_each(
    output: *mut u16,
    output_stride: isize,
    input: *const u16,
    input_stride: isize,
    len: usize,
) {
    for i in 0..len as isize {
        unsafe {
            let o = output.offset(i * output_stride);
            *o = add_1(*o, *input.offset(i * input_stride));
        }
    }
}

/// Eight points at a stride, loaded lane by lane.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gather_8(p: *const u16, stride: isize) -> uint16x8_t {
    use std::arch::aarch64::*;
    unsafe {
        let mut v = vdupq_n_u16(0);
        v = vld1q_lane_u16::<0>(p, v);
        v = vld1q_lane_u16::<1>(p.offset(stride), v);
        v = vld1q_lane_u16::<2>(p.offset(2 * stride), v);
        v = vld1q_lane_u16::<3>(p.offset(3 * stride), v);
        v = vld1q_lane_u16::<4>(p.offset(4 * stride), v);
        v = vld1q_lane_u16::<5>(p.offset(5 * stride), v);
        v = vld1q_lane_u16::<6>(p.offset(6 * stride), v);
        vld1q_lane_u16::<7>(p.offset(7 * stride), v)
    }
}

/// Eight points at a stride, stored lane by lane.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scatter_8(p: *mut u16, stride: isize, v: uint16x8_t) {
    use std::arch::aarch64::*;
    unsafe {
        vst1q_lane_u16::<0>(p, v);
        vst1q_lane_u16::<1>(p.offset(stride), v);
        vst1q_lane_u16::<2>(p.offset(2 * stride), v);
        vst1q_lane_u16::<3>(p.offset(3 * stride), v);
        vst1q_lane_u16::<4>(p.offset(4 * stride), v);
        vst1q_lane_u16::<5>(p.offset(5 * stride), v);
        vst1q_lane_u16::<6>(p.offset(6 * stride), v);
        vst1q_lane_u16::<7>(p.offset(7 * stride), v);
    }
}

/// See [`crate::routines::AddContiguous`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn add_contiguous_f16(output: *mut f16, input: *const f16, len: usize) {
    use std::arch::aarch64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        while i + 8 <= len {
            let sum = add_8(vld1q_u16(output.add(i)), vld1q_u16(input.add(i)));
            vst1q_u16(output.add(i), sum);
            i += 8;
        }
        add_each(output.add(i), 1, input.add(i), 1, len - i);
    }
}

/// See [`crate::routines::AddStride2`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn add_stride2_f16(output: *mut f16, input: *const f16, len: usize) {
    use std::arch::aarch64::*;
    let (output, input) = (output as *mut u16, input as *const u16);
    let mut i = 0;
    unsafe {
        // The last output point is not followed by its odd neighbour, so the paired load stops
        // one block early.
        while i + 8 < len {
            let mut pair = vld2q_u16(output.add(2 * i));
            pair.0 = add_8(pair.0, vld1q_u16(input.add(i)));
            vst2q_u16(output.add(2 * i), pair);
            i += 8;
        }
        add_each(output.add(2 * i), 2, input.add(i), 1, len - i);
    }
}

/// See [`crate::routines::AddStrided`].
#[cfg(target_arch = "aarch64")]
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
            let o = output.offset(i as isize * output_stride);
            let x = input.offset(i as isize * input_stride);
            scatter_8(
                o,
                output_stride,
                add_8(gather_8(o, output_stride), gather_8(x, input_stride)),
            );
            i += 8;
        }
        add_each(
            output.offset(i as isize * output_stride),
            output_stride,
            input.offset(i as isize * input_stride),
            input_stride,
            len - i,
        );
    }
}

submit_routine!(aarch64; ADD_CONTIGUOUS_F16, "arm64simd_add_contiguous_f16", add_contiguous_f16);
submit_routine!(aarch64; ADD_STRIDE2_F16, "arm64simd_add_stride2_f16", add_stride2_f16);
submit_routine!(aarch64; ADD_STRIDED_F16, "arm64simd_add_strided_f16", add_strided_f16);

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
        check(1, 1, |o, i, n| unsafe { add_contiguous_f16(o, i, n) });
        check(2, 1, |o, i, n| unsafe { add_stride2_f16(o, i, n) });
        for (os, is) in [(1, 1), (2, 1), (1, 3), (3, 2), (2, 2)] {
            check(os, is, |o, i, n| unsafe { add_strided_f16(o, os as isize, i, is as isize, n) });
        }
    }

    #[test]
    fn extreme_magnitudes_match_the_rounded_f32_sum() {
        let bits = [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0x3c01, 0x6800, 0x7bff, 0x8001, 0xbc00];
        let values: Vec<f16> = bits.iter().map(|&b| f16::from_bits(b)).collect();
        let (mut output, mut input) = (vec![], vec![]);
        for &a in &values {
            for &b in &values {
                output.push(a);
                input.push(b);
            }
        }
        let expected: Vec<f16> = output
            .iter()
            .zip(&input)
            .map(|(a, b)| f16::from_f32(a.to_f32() + b.to_f32()))
            .collect();
        unsafe { add_contiguous_f16(output.as_mut_ptr(), input.as_ptr(), output.len()) };
        assert_eq!(output, expected);
    }
}
