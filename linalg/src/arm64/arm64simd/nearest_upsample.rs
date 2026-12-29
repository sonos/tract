use tract_data::internal::f16;

/// The NEON [`crate::routines::NearestUpsampleW2F32`]: rows are doubled four elements per
/// step, interleaved with themselves by `vst2q`.
#[cfg(target_arch = "aarch64")]
pub fn arm64simd_nearest_upsample_w2_f32(src: &[f32], w: usize, sh: usize, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    crate::generic::nearest_upsample::upsample_w2(src, w, sh, dst, |s, d| {
        let n = s.len().min(d.len() / 2);
        let mut x = 0;
        // SAFETY: `x + 4 <= n` keeps the loads in `s` and the stores in `d`; NEON is baseline.
        unsafe {
            while x + 4 <= n {
                let v = vld1q_f32(s.as_ptr().add(x));
                vst2q_f32(d.as_mut_ptr().add(2 * x), float32x4x2_t(v, v));
                x += 4;
            }
        }
        crate::generic::nearest_upsample::double_row(&s[x..n], &mut d[2 * x..]);
    })
}

/// The NEON [`crate::routines::NearestUpsampleW2F16`]: rows are doubled eight elements per
/// step, moved as bits.
#[cfg(target_arch = "aarch64")]
pub fn arm64simd_nearest_upsample_w2_f16(src: &[f16], w: usize, sh: usize, dst: &mut [f16]) {
    use std::arch::aarch64::*;
    crate::generic::nearest_upsample::upsample_w2(src, w, sh, dst, |s, d| {
        let n = s.len().min(d.len() / 2);
        let mut x = 0;
        // SAFETY: `x + 8 <= n` keeps the loads in `s` and the stores in `d`; NEON is baseline.
        unsafe {
            while x + 8 <= n {
                let v = vld1q_u16(s.as_ptr().add(x) as *const u16);
                vst2q_u16(d.as_mut_ptr().add(2 * x) as *mut u16, uint16x8x2_t(v, v));
                x += 8;
            }
        }
        crate::generic::nearest_upsample::double_row(&s[x..n], &mut d[2 * x..]);
    })
}

bail_stub!(aarch64; pub fn arm64simd_nearest_upsample_w2_f32(&[f32], usize, usize, &mut [f32]));
bail_stub!(aarch64; pub fn arm64simd_nearest_upsample_w2_f16(&[f16], usize, usize, &mut [f16]));

submit_routine!(
    aarch64;
    NearestUpsampleW2F32,
    NearestUpsampleW2,
    "arm64simd_nearest_upsample_w2_f32",
    arm64simd_nearest_upsample_w2_f32
);
submit_routine!(
    aarch64;
    NearestUpsampleW2F16,
    NearestUpsampleW2,
    "arm64simd_nearest_upsample_w2_f16",
    arm64simd_nearest_upsample_w2_f16
);
