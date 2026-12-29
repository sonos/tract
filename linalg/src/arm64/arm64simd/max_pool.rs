#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
use tract_data::internal::f16;

/// [`crate::routines::MaxPool2x2ValidF32`] four points to a vector, each row finished point by
/// point.
///
/// # Safety
/// As [`crate::routines::MaxPool2x2ValidF32`].
#[cfg(target_arch = "aarch64")]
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
            while x + 4 <= width {
                let a = vld1q_f32(row0.add(x));
                let b = vld1q_f32(row0.add(x + 1));
                let c = vld1q_f32(row1.add(x));
                let d = vld1q_f32(row1.add(x + 1));
                vst1q_f32(dst.add(x), vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
                x += 4;
            }
            crate::generic::max_pool::max_pool_2x2_row_tail_f32(row0, row1, dst, x, width);
        }
    }
}

/// Eight f16 values as integers ordered as the values they encode, NaN as the key of `f16::MIN`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16_bits_to_key(bits: uint16x8_t) -> int16x8_t {
    unsafe {
        let abs = vandq_u16(bits, vdupq_n_u16(0x7fff));
        let is_nan = vcgtq_u16(abs, vdupq_n_u16(0x7c00));
        let neg = vceqq_u16(vandq_u16(bits, vdupq_n_u16(0x8000)), vdupq_n_u16(0x8000));
        let key = veorq_u16(bits, vandq_u16(neg, vdupq_n_u16(0x7fff)));
        let key = vbslq_u16(is_nan, vdupq_n_u16(0x8400), key);
        std::mem::transmute(key)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn key_to_f16_bits(key: int16x8_t) -> uint16x8_t {
    unsafe {
        let bits: uint16x8_t = std::mem::transmute(key);
        let neg = vceqq_u16(vandq_u16(bits, vdupq_n_u16(0x8000)), vdupq_n_u16(0x8000));
        veorq_u16(bits, vandq_u16(neg, vdupq_n_u16(0x7fff)))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16_row_keys(src: *const f16, dst: *mut i16, w: usize) {
    unsafe {
        let mut x = 0;
        while x + 8 <= w {
            let bits = vld1q_u16(src.add(x) as *const u16);
            vst1q_s16(dst.add(x), f16_bits_to_key(bits));
            x += 8;
        }
        if x < w {
            let at = w - 8;
            let bits = vld1q_u16(src.add(at) as *const u16);
            vst1q_s16(dst.add(at), f16_bits_to_key(bits));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn max_key_rows(a: *const i16, b: *const i16, dst: *mut i16, w: usize) {
    unsafe {
        let mut x = 0;
        while x + 8 <= w {
            let v = vmaxq_s16(vld1q_s16(a.add(x)), vld1q_s16(b.add(x)));
            vst1q_s16(dst.add(x), v);
            x += 8;
        }
        if x < w {
            let at = w - 8;
            let v = vmaxq_s16(vld1q_s16(a.add(at)), vld1q_s16(b.add(at)));
            vst1q_s16(dst.add(at), v);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn max_key_pairs_f16(v: *const i16, dst: *mut f16, ow: usize) {
    unsafe {
        let mut x = 0;
        while x + 8 <= ow {
            let m = vmaxq_s16(vld1q_s16(v.add(x)), vld1q_s16(v.add(x + 1)));
            vst1q_u16(dst.add(x) as *mut u16, key_to_f16_bits(m));
            x += 8;
        }
        if x < ow {
            let at = ow - 8;
            let m = vmaxq_s16(vld1q_s16(v.add(at)), vld1q_s16(v.add(at + 1)));
            vst1q_u16(dst.add(at) as *mut u16, key_to_f16_bits(m));
        }
    }
}

/// [`crate::routines::MaxPool2x2PlanesF16`] over order-preserving integer keys. Each input row
/// is turned into keys once, vertically maxed against the row before, then horizontally against
/// its neighbour one lane over, so the work is a single pass over the input and output, with two
/// key rows and one vertical-max row as scratch.
///
/// # Safety
/// As [`crate::routines::MaxPool2x2PlanesF16`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn max_pool_2x2_planes_f16(
    input: *const f16,
    output: *mut f16,
    h: usize,
    w: usize,
    planes: usize,
) {
    let (oh, ow) = (h - 1, w - 1);
    unsafe {
        let mut row_a = vec![0i16; w];
        let mut row_b = vec![0i16; w];
        let mut vrow = vec![0i16; w];
        for p in 0..planes {
            let src = input.add(p * h * w);
            let dst = output.add(p * oh * ow);
            f16_row_keys(src, row_a.as_mut_ptr(), w);
            for y in 0..oh {
                f16_row_keys(src.add((y + 1) * w), row_b.as_mut_ptr(), w);
                max_key_rows(row_a.as_ptr(), row_b.as_ptr(), vrow.as_mut_ptr(), w);
                max_key_pairs_f16(vrow.as_ptr(), dst.add(y * ow), ow);
                std::mem::swap(&mut row_a, &mut row_b);
            }
        }
    }
}

bail_stub!(aarch64; pub unsafe fn max_pool_2x2_valid_f32(*const f32, *mut f32, usize, usize, isize, isize));
bail_stub!(aarch64; pub unsafe fn max_pool_2x2_planes_f16(*const f16, *mut f16, usize, usize, usize));

submit_routine!(aarch64; MaxPool2x2ValidF32, MaxPool2x2Valid, "arm64simd_max_pool_2x2_valid_f32", max_pool_2x2_valid_f32);
submit_routine!(aarch64; MaxPool2x2PlanesF16, MaxPool2x2Planes, "arm64simd_max_pool_2x2_planes_f16", max_pool_2x2_planes_f16);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn f16_key(x: f16) -> i16 {
        let bits = x.to_bits();
        let bits = if bits & 0x7fff > 0x7c00 { f16::MIN.to_bits() } else { bits } as i16;
        bits ^ ((bits >> 15) & 0x7fff)
    }

    fn values(n: usize, seed: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7919 + seed * 104729) % 1013) as f32 / 37.0 - 13.0).collect()
    }

    #[test]
    fn neon_valid_f32() {
        crate::generic::max_pool::tests::check_valid_f32(max_pool_2x2_valid_f32);
    }

    #[test]
    fn planes_f16_matches_key_fold() {
        let specials =
            [f16::NAN, f16::INFINITY, f16::NEG_INFINITY, f16::ZERO, f16::NEG_ZERO, f16::MIN];
        for (h, w, planes) in [(2, 9, 1), (3, 10, 2), (5, 17, 3), (4, 33, 1), (2, 40, 2)] {
            let mut input: Vec<f16> =
                values(planes * h * w, h + w).into_iter().map(f16::from_f32).collect();
            let len = input.len();
            for (i, s) in specials.iter().enumerate() {
                input[(i * 13) % len] = *s;
            }
            let (oh, ow) = (h - 1, w - 1);
            let mut out = vec![f16::ZERO; planes * oh * ow];
            unsafe { max_pool_2x2_planes_f16(input.as_ptr(), out.as_mut_ptr(), h, w, planes) };
            for p in 0..planes {
                for y in 0..oh {
                    for x in 0..ow {
                        let at = |dy: usize, dx: usize| input[p * h * w + (y + dy) * w + x + dx];
                        let key = [at(0, 0), at(0, 1), at(1, 0), at(1, 1)]
                            .into_iter()
                            .map(f16_key)
                            .max()
                            .unwrap();
                        let expected = f16::from_bits((key ^ ((key >> 15) & 0x7fff)) as u16);
                        let got = out[p * oh * ow + y * ow + x];
                        assert_eq!(got.to_bits(), expected.to_bits(), "{h}x{w} p{p} y{y} x{x}");
                    }
                }
            }
        }
    }
}
