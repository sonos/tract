#[cfg(target_arch = "aarch64")]
use crate::generic::panel_sum::panel_sum_i8;
#[cfg(target_arch = "aarch64")]
use crate::generic::panel_sum::panel_sum_u8;

/// Column sums of a packed i8 panel, as [`crate::routines::PanelSum`] specifies: NEON for `r` a
/// multiple of 4 (K=4-inner) or 8 (K-major), the generic sum otherwise.
#[cfg(target_arch = "aarch64")]
pub fn arm64simd_panel_sum_i8(panel: &[i8], r: usize, k: usize, k4: bool, acc: &mut [i32]) {
    let acc = &mut acc[..r];
    if k4 && r > 0 && r.is_multiple_of(4) {
        let panel = &panel[..r * k.div_ceil(4) * 4];
        acc.fill(0);
        // SAFETY: NEON is baseline on aarch64, and the slices above are the layout's length.
        unsafe { sum_k4_i8(panel.as_ptr(), r, k, acc) }
    } else if !k4 && r > 0 && r.is_multiple_of(8) {
        let panel = &panel[..r * k];
        acc.fill(0);
        // SAFETY: as above.
        unsafe { sum_k_major_i8(panel.as_ptr(), r, k, acc) }
    } else {
        panel_sum_i8(panel, r, k, k4, acc)
    }
}

/// Column sums of a packed u8 panel, as [`crate::routines::PanelSum`] specifies: NEON for `r` a
/// multiple of 4 (K=4-inner) or 8 (K-major), the generic sum otherwise.
#[cfg(target_arch = "aarch64")]
pub fn arm64simd_panel_sum_u8(panel: &[u8], r: usize, k: usize, k4: bool, acc: &mut [i32]) {
    let acc = &mut acc[..r];
    if k4 && r > 0 && r.is_multiple_of(4) {
        let panel = &panel[..r * k.div_ceil(4) * 4];
        acc.fill(0);
        // SAFETY: NEON is baseline on aarch64, and the slices above are the layout's length.
        unsafe { sum_k4_u8(panel.as_ptr(), r, k, acc) }
    } else if !k4 && r > 0 && r.is_multiple_of(8) {
        let panel = &panel[..r * k];
        acc.fill(0);
        // SAFETY: as above.
        unsafe { sum_k_major_u8(panel.as_ptr(), r, k, acc) }
    } else {
        panel_sum_u8(panel, r, k, k4, acc)
    }
}

bail_stub!(aarch64; pub fn arm64simd_panel_sum_i8(&[i8], usize, usize, bool, &mut [i32]));
bail_stub!(aarch64; pub fn arm64simd_panel_sum_u8(&[u8], usize, usize, bool, &mut [i32]));

submit_routine!(aarch64; I8PanelSum, PanelSum, "arm64simd_panel_sum_i8", arm64simd_panel_sum_i8);
submit_routine!(aarch64; U8PanelSum, PanelSum, "arm64simd_panel_sum_u8", arm64simd_panel_sum_u8);

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hsum4_i8(v: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let pair = vpaddq_s16(vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
    vmovl_s16(vget_low_s16(vpaddq_s16(pair, pair)))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hsum4_u8(v: std::arch::aarch64::uint8x16_t) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let pair = vpaddq_u16(vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vpaddq_u16(pair, pair))))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k4_i8(panel: *const i8, r: usize, k: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let groups = k / 4;
        let chunks = r / 4;
        // Keep the column accumulators in registers across K so each group
        // only reads the packed bytes. Sixteen vectors cover r up to 64.
        if chunks <= 16 {
            let mut regs = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                for c in 0..chunks {
                    let v = vld1q_s8(base.add(c * 16));
                    regs[c] = vaddq_s32(regs[c], hsum4_i8(v));
                }
            }
            for c in 0..chunks {
                vst1q_s32(acc.as_mut_ptr().add(c * 4), regs[c]);
            }
        } else {
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                let mut ir = 0;
                while ir < r {
                    let v = vld1q_s8(base.add(ir * 4));
                    let prev = vld1q_s32(acc.as_ptr().add(ir));
                    vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev, hsum4_i8(v)));
                    ir += 4;
                }
            }
        }
        for ik in (groups * 4)..k {
            let kbase = (ik / 4) * r * 4 + ik % 4;
            for ir in 0..r {
                acc[ir] += *panel.add(kbase + ir * 4) as i32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k4_u8(panel: *const u8, r: usize, k: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let groups = k / 4;
        let chunks = r / 4;
        if chunks <= 16 {
            let mut regs = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                for c in 0..chunks {
                    let v = vld1q_u8(base.add(c * 16));
                    regs[c] = vaddq_s32(regs[c], hsum4_u8(v));
                }
            }
            for c in 0..chunks {
                vst1q_s32(acc.as_mut_ptr().add(c * 4), regs[c]);
            }
        } else {
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                let mut ir = 0;
                while ir < r {
                    let v = vld1q_u8(base.add(ir * 4));
                    let prev = vld1q_s32(acc.as_ptr().add(ir));
                    vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev, hsum4_u8(v)));
                    ir += 4;
                }
            }
        }
        for ik in (groups * 4)..k {
            let kbase = (ik / 4) * r * 4 + ik % 4;
            for ir in 0..r {
                acc[ir] += *panel.add(kbase + ir * 4) as i32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_i8_row(row: *const i8, r: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut ir = 0;
        while ir < r {
            let v = vld1_s8(row.add(ir));
            let wide = vmovl_s8(v);
            let lo = vmovl_s16(vget_low_s16(wide));
            let hi = vmovl_high_s16(wide);
            let prev_lo = vld1q_s32(acc.as_ptr().add(ir));
            let prev_hi = vld1q_s32(acc.as_ptr().add(ir + 4));
            vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev_lo, lo));
            vst1q_s32(acc.as_mut_ptr().add(ir + 4), vaddq_s32(prev_hi, hi));
            ir += 8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_u8_row(row: *const u8, r: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut ir = 0;
        while ir < r {
            let v = vld1_u8(row.add(ir));
            let wide = vmovl_u8(v);
            let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(wide)));
            let hi = vreinterpretq_s32_u32(vmovl_high_u16(wide));
            let prev_lo = vld1q_s32(acc.as_ptr().add(ir));
            let prev_hi = vld1q_s32(acc.as_ptr().add(ir + 4));
            vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev_lo, lo));
            vst1q_s32(acc.as_mut_ptr().add(ir + 4), vaddq_s32(prev_hi, hi));
            ir += 8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k_major_i8(panel: *const i8, r: usize, k: usize, acc: &mut [i32]) {
    unsafe {
        for ik in 0..k {
            add_i8_row(panel.add(ik * r), r, acc);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k_major_u8(panel: *const u8, r: usize, k: usize, acc: &mut [i32]) {
    unsafe {
        for ik in 0..k {
            add_u8_row(panel.add(ik * r), r, acc);
        }
    }
}
