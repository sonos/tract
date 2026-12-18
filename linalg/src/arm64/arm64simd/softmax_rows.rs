/// Softmax in place over each `row_len` row of `buf`, `row_len` non-zero: per row, the
/// row max, `exp(x - max)` with the same arithmetic as the generic `Softmax2` kernel's NEON
/// path, summed in its order, then a multiply by `1 / sum`; a row holding a NaN comes out all
/// NaN, as through the per-row kernels. Rows go in pairs so two exp chains overlap.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn simplex_exp_ps(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    unsafe {
        use std::arch::aarch64::*;
        let kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_04)));
        let mut rr = vfmsq_f32(x, kf, vdupq_n_f32(0.693_145_75));
        rr = vfmsq_f32(rr, kf, vdupq_n_f32(1.428_606_8e-6));
        let mut q = vdupq_n_f32(8.297653546e-03);
        q = vfmaq_f32(vdupq_n_f32(4.191538191e-02), q, rr);
        q = vfmaq_f32(vdupq_n_f32(1.666757475e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(4.999889485e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(9.999996920e-01), q, rr);
        q = vfmaq_f32(vdupq_n_f32(1.000000072e+00), q, rr);
        let k = vcvtq_s32_f32(kf);
        let biased =
            vmaxq_s32(vminq_s32(vaddq_s32(k, vdupq_n_s32(127)), vdupq_n_s32(254)), vdupq_n_s32(1));
        let scale = vreinterpretq_f32_s32(vshlq_n_s32(biased, 23));
        let out = vorrq_u32(vcltq_f32(x, vdupq_n_f32(-103.0)), vcgtq_f32(x, vdupq_n_f32(0.0)));
        vbslq_f32(out, vdupq_n_f32(0.0), vmulq_f32(q, scale))
    }
}

/// Rows whose length is not a multiple of four. This reproduces the per-row
/// `ReduceMax` + `Softmax2` + `MulByScalar` sequence bit for bit: the map-reduce
/// aligns each row pointer to sixteen bytes, runs the four-wide exponential on
/// a padded temporary for the prefix and remainder, accumulates the four lanes
/// of the aligned middle in one vector and adds the prefix, middle and remainder
/// sums in that order. Only the dispatch overhead and the repeated setup of the
/// per-row kernels are removed.
#[cfg(target_arch = "aarch64")]
unsafe fn softmax_rows_odd_f32(buf: &mut [f32], row_len: usize) {
    use std::arch::aarch64::*;
    let num_rows = buf.len() / row_len;
    for row_idx in 0..num_rows {
        let row = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr().add(row_idx * row_len), row_len)
        };
        let p = row.as_mut_ptr();
        let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 4 <= row_len {
            vmax = vmaxq_f32(vmax, vld1q_f32(p.add(i)));
            i += 4;
        }
        if i < row_len {
            let mut t = [f32::NEG_INFINITY; 4];
            std::ptr::copy_nonoverlapping(p.add(i), t.as_mut_ptr(), row_len - i);
            vmax = vmaxq_f32(vmax, vld1q_f32(t.as_ptr()));
        }
        let m = vdupq_n_f32(vmaxvq_f32(vmax));
        let prefix_len = p.align_offset(16).min(row_len);
        let aligned_len = (row_len - prefix_len) / 4 * 4;
        let rem = row_len - prefix_len - aligned_len;
        let mut red = 0.0f32;
        if prefix_len > 0 {
            let mut t = [f32::NEG_INFINITY; 4];
            std::ptr::copy_nonoverlapping(p, t.as_mut_ptr(), prefix_len);
            let y = simplex_exp_ps(vsubq_f32(vld1q_f32(t.as_ptr()), m));
            vst1q_f32(t.as_mut_ptr(), y);
            std::ptr::copy_nonoverlapping(t.as_ptr(), p, prefix_len);
            red += vaddvq_f32(y);
        }
        if aligned_len > 0 {
            let mut vsum = vdupq_n_f32(0.0);
            let mut i = prefix_len;
            while i < prefix_len + aligned_len {
                let y = simplex_exp_ps(vsubq_f32(vld1q_f32(p.add(i)), m));
                vst1q_f32(p.add(i), y);
                vsum = vaddq_f32(vsum, y);
                i += 4;
            }
            red += vaddvq_f32(vsum);
        }
        if rem > 0 {
            let base = prefix_len + aligned_len;
            let mut t = [f32::NEG_INFINITY; 4];
            std::ptr::copy_nonoverlapping(p.add(base), t.as_mut_ptr(), rem);
            let y = simplex_exp_ps(vsubq_f32(vld1q_f32(t.as_ptr()), m));
            vst1q_f32(t.as_mut_ptr(), y);
            std::ptr::copy_nonoverlapping(t.as_ptr(), p.add(base), rem);
            red += vaddvq_f32(y);
        }
        let rs = red.recip();
        for v in row.iter_mut() {
            *v *= rs;
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub fn softmax_rows_f32(buf: &mut [f32], row_len: usize) {
    use crate::generic::reduce::softmax_l2::accurate_exp_f32;
    use std::arch::aarch64::*;
    debug_assert!(row_len > 0);
    if row_len % 4 != 0 {
        unsafe { softmax_rows_odd_f32(buf, row_len) };
        return;
    }
    let body = row_len & !3;
    let tail = row_len - body;

    #[inline(always)]
    unsafe fn exp_ps(x: float32x4_t) -> float32x4_t {
        unsafe {
            let kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_04)));
            let mut rr = vfmsq_f32(x, kf, vdupq_n_f32(0.693_145_75));
            rr = vfmsq_f32(rr, kf, vdupq_n_f32(1.428_606_8e-6));
            let mut q = vdupq_n_f32(8.297653546e-03);
            q = vfmaq_f32(vdupq_n_f32(4.191538191e-02), q, rr);
            q = vfmaq_f32(vdupq_n_f32(1.666757475e-01), q, rr);
            q = vfmaq_f32(vdupq_n_f32(4.999889485e-01), q, rr);
            q = vfmaq_f32(vdupq_n_f32(9.999996920e-01), q, rr);
            q = vfmaq_f32(vdupq_n_f32(1.000000072e+00), q, rr);
            let k = vcvtq_s32_f32(kf);
            let biased = vmaxq_s32(
                vminq_s32(vaddq_s32(k, vdupq_n_s32(127)), vdupq_n_s32(254)),
                vdupq_n_s32(1),
            );
            let scale = vreinterpretq_f32_s32(vshlq_n_s32(biased, 23));
            let out = vorrq_u32(vcltq_f32(x, vdupq_n_f32(-103.0)), vcgtq_f32(x, vdupq_n_f32(0.0)));
            vbslq_f32(out, vdupq_n_f32(0.0), vmulq_f32(q, scale))
        }
    }

    #[inline(always)]
    unsafe fn load_tail(p: *const f32, tail: usize) -> [f32; 4] {
        let mut t = [f32::NEG_INFINITY; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(p, t.as_mut_ptr(), tail);
        }
        t
    }

    let num_rows = buf.len() / row_len;
    let mut row_idx = 0;

    while row_idx + 1 < num_rows {
        unsafe {
            let p1 = buf.as_mut_ptr().add(row_idx * row_len);
            let p2 = buf.as_mut_ptr().add((row_idx + 1) * row_len);

            let mut vmax1a = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax1b = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax2a = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax2b = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 8 <= body {
                vmax1a = vmaxq_f32(vmax1a, vld1q_f32(p1.add(i)));
                vmax1b = vmaxq_f32(vmax1b, vld1q_f32(p1.add(i + 4)));
                vmax2a = vmaxq_f32(vmax2a, vld1q_f32(p2.add(i)));
                vmax2b = vmaxq_f32(vmax2b, vld1q_f32(p2.add(i + 4)));
                i += 8;
            }
            while i < body {
                vmax1a = vmaxq_f32(vmax1a, vld1q_f32(p1.add(i)));
                vmax2a = vmaxq_f32(vmax2a, vld1q_f32(p2.add(i)));
                i += 4;
            }
            if tail > 0 {
                let t1 = load_tail(p1.add(body), tail);
                let t2 = load_tail(p2.add(body), tail);
                vmax1a = vmaxq_f32(vmax1a, vld1q_f32(t1.as_ptr()));
                vmax2a = vmaxq_f32(vmax2a, vld1q_f32(t2.as_ptr()));
            }
            let m1 = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmax1a, vmax1b)));
            let m2 = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmax2a, vmax2b)));
            let m1s = vgetq_lane_f32(m1, 0);
            let m2s = vgetq_lane_f32(m2, 0);

            let mut vsum1 = vdupq_n_f32(0.0);
            let mut vsum2 = vdupq_n_f32(0.0);
            i = 0;
            while i + 4 <= body {
                let y1 = exp_ps(vsubq_f32(vld1q_f32(p1.add(i)), m1));
                let y2 = exp_ps(vsubq_f32(vld1q_f32(p2.add(i)), m2));
                vst1q_f32(p1.add(i), y1);
                vst1q_f32(p2.add(i), y2);
                vsum1 = vaddq_f32(vsum1, y1);
                vsum2 = vaddq_f32(vsum2, y2);
                i += 4;
            }
            let mut s1 = vaddvq_f32(vsum1);
            let mut s2 = vaddvq_f32(vsum2);
            for j in body..row_len {
                let y1 = accurate_exp_f32(*p1.add(j) - m1s);
                *p1.add(j) = y1;
                s1 += y1;
                let y2 = accurate_exp_f32(*p2.add(j) - m2s);
                *p2.add(j) = y2;
                s2 += y2;
            }
            let rs1 = 1.0 / s1;
            let rs2 = 1.0 / s2;
            let r1 = vdupq_n_f32(rs1);
            let r2 = vdupq_n_f32(rs2);

            i = 0;
            while i + 8 <= body {
                vst1q_f32(p1.add(i), vmulq_f32(vld1q_f32(p1.add(i)), r1));
                vst1q_f32(p1.add(i + 4), vmulq_f32(vld1q_f32(p1.add(i + 4)), r1));
                vst1q_f32(p2.add(i), vmulq_f32(vld1q_f32(p2.add(i)), r2));
                vst1q_f32(p2.add(i + 4), vmulq_f32(vld1q_f32(p2.add(i + 4)), r2));
                i += 8;
            }
            while i < body {
                vst1q_f32(p1.add(i), vmulq_f32(vld1q_f32(p1.add(i)), r1));
                vst1q_f32(p2.add(i), vmulq_f32(vld1q_f32(p2.add(i)), r2));
                i += 4;
            }
            for j in body..row_len {
                *p1.add(j) *= rs1;
                *p2.add(j) *= rs2;
            }
        }
        row_idx += 2;
    }

    if row_idx < num_rows {
        unsafe {
            let p = buf.as_mut_ptr().add(row_idx * row_len);

            let mut vmax1 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut vmax2 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0;
            while i + 8 <= body {
                vmax1 = vmaxq_f32(vmax1, vld1q_f32(p.add(i)));
                vmax2 = vmaxq_f32(vmax2, vld1q_f32(p.add(i + 4)));
                i += 8;
            }
            while i < body {
                vmax1 = vmaxq_f32(vmax1, vld1q_f32(p.add(i)));
                i += 4;
            }
            if tail > 0 {
                let t = load_tail(p.add(body), tail);
                vmax1 = vmaxq_f32(vmax1, vld1q_f32(t.as_ptr()));
            }
            let m = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmax1, vmax2)));
            let ms = vgetq_lane_f32(m, 0);

            let mut vsum = vdupq_n_f32(0.0);
            i = 0;
            while i + 4 <= body {
                let y = exp_ps(vsubq_f32(vld1q_f32(p.add(i)), m));
                vst1q_f32(p.add(i), y);
                vsum = vaddq_f32(vsum, y);
                i += 4;
            }
            let mut s = vaddvq_f32(vsum);
            for j in body..row_len {
                let y = accurate_exp_f32(*p.add(j) - ms);
                *p.add(j) = y;
                s += y;
            }
            let rs = 1.0 / s;
            let r = vdupq_n_f32(rs);

            i = 0;
            while i + 8 <= body {
                vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), r));
                vst1q_f32(p.add(i + 4), vmulq_f32(vld1q_f32(p.add(i + 4)), r));
                i += 8;
            }
            while i < body {
                vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), r));
                i += 4;
            }
            for j in body..row_len {
                *p.add(j) *= rs;
            }
        }
    }
}

bail_stub!(aarch64; pub fn softmax_rows_f32(&mut [f32], usize));

submit_routine!(aarch64; SoftmaxRowsF32, SoftmaxRows, "arm64simd_softmax_rows_f32", softmax_rows_f32);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::routines::Func;

    /// The per-row kernels the softmax op runs without this one.
    fn per_row(buf: &mut [f32], row_len: usize) {
        let max = Func::ReduceMax.reduce_f32().unwrap();
        let exp_sum = Func::Softmax2.map_reduce_f32().unwrap();
        let scale = Func::MulByScalar.ew_f32_param().unwrap();
        for row in buf.chunks_mut(row_len) {
            let m = max.run(row).unwrap();
            let s = exp_sum.run_with_params(row, m).unwrap();
            scale.run_with_params(row, s.recip()).unwrap();
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn matches_the_per_row_kernels_bit_for_bit() {
        for row_len in (4..=128).step_by(4) {
            for rows in [1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17] {
                let base: Vec<f32> =
                    (0..rows * row_len).map(|i| ((i as f32) * 0.37).sin() * 6.0).collect();
                let mut want = base.clone();
                per_row(&mut want, row_len);
                let mut got = base.clone();
                softmax_rows_f32(&mut got, row_len);
                assert_eq!(bits(&got), bits(&want), "rows={rows} row_len={row_len}");
            }
        }
    }

    /// NaN, a fully masked row and an infinite logit come out as through the per-row kernels.
    #[test]
    fn edge_rows_match_the_per_row_kernels() {
        let row_len = 12;
        let mut base: Vec<f32> = (0..4 * row_len).map(|i| (i as f32 * 0.21).cos()).collect();
        base[3] = f32::NAN;
        base[row_len..2 * row_len].fill(f32::NEG_INFINITY);
        base[2 * row_len + 5] = f32::INFINITY;
        let mut want = base.clone();
        per_row(&mut want, row_len);
        let mut got = base.clone();
        softmax_rows_f32(&mut got, row_len);
        assert!(got[..row_len].iter().all(|x| x.is_nan()));
        for r in 1..4 {
            let (g, w) = (&got[r * row_len..][..row_len], &want[r * row_len..][..row_len]);
            assert!(
                g.iter()
                    .zip(w)
                    .all(|(g, w)| g.to_bits() == w.to_bits() || g.is_nan() && w.is_nan()),
                "row {r}: {g:?} vs {w:?}"
            );
        }
    }

    #[test]
    fn odd_row_lengths_match_the_per_row_kernels() {
        for row_len in [1usize, 2, 3, 5, 6, 7, 13, 17, 57, 63, 519, 1081] {
            for rows in [1usize, 2, 3, 5] {
                let base: Vec<f32> =
                    (0..rows * row_len).map(|i| ((i as f32) * 0.37).sin() * 6.0).collect();
                let mut want = base.clone();
                per_row(&mut want, row_len);
                let mut got = base.clone();
                softmax_rows_f32(&mut got, row_len);
                assert_eq!(bits(&got), bits(&want), "rows={rows} row_len={row_len}");
            }
        }
    }

    #[test]
    fn registered_as_this_hosts_row_softmax() {
        assert!(crate::routines::softmax_rows_f32().is_some());
    }
}
