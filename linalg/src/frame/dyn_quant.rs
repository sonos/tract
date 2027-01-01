//! Dynamic-quantised linear layer.
//!
//! `Wq` is a per-row i8 matrix prepared once, read as `w = scale * q` or, with a per-row offset
//! (see [`DynQuantGemm::with_offset`]), as `w = scale * q + offset`. `x` is a float matrix quantised
//! on the fly, asymmetric per column: column `j` maps its `[min, max]` range onto `-128..=127` with
//! `x = sx[j] * (q - z[j])`. The matmul runs on an i8 kernel selected from the platform, a block of
//! `x` columns at a time: each block is ranged, quantised and packed into a small reusable buffer,
//! multiplied into an i32 tile buffer that stays in cache, and dequantised with the bias straight
//! into the float output. The zero point and the weight offset are folded in after the product:
//! `y = sx * (scale * (acc - z * rowsum) + offset * (colsum - k * z)) + bias`.

use std::sync::Arc;

use tract_data::internal::*;

use crate::WeightType;
use crate::mmm::{
    AsInputValue, EagerPackedInput, FusedSpec, MMMInputValue, MatMatMul, MmmDispatch,
    PackedExoticFact, Query, ScratchSpace,
};
use crate::pack::PackedI8K4;

/// A float type [`DynQuantGemm::run`] reads activations from and writes results to.
pub trait DynQuantElem: Copy {
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;

    /// Folds `row` into the running per-column minima and maxima.
    fn min_max_rows(row: &[Self], lo: &mut [f32], hi: &mut [f32]) {
        for ((l, h), &v) in lo.iter_mut().zip(hi).zip(row) {
            let v = v.to_f32();
            *l = if v < *l { v } else { *l };
            *h = if v > *h { v } else { *h };
        }
    }

    /// Per-column minima and maxima of `k` rows `row_stride` apart, starting at `first`.
    fn measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        for r in 0..k {
            Self::min_max_rows(&x[r * row_stride + first..][..lo.len()], lo, hi);
        }
    }

    /// Dequantises a block into a row-major output (`y[mi * row_stride + n0 + j]`).
    #[allow(clippy::too_many_arguments)]
    fn dequantize_row_major(
        tmp: &[i32],
        rows: Rows,
        cols: Cols,
        y: &mut [Self],
        row_stride: usize,
        n0: usize,
        nc: usize,
        m: usize,
    ) {
        dequantize_row_major_scalar(tmp, rows, cols, y, row_stride, n0, nc, m)
    }

    /// Per-column minima and maxima of eight columns starting at `first`, over `k` rows `row_stride` apart.
    fn panel_min_max_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> ([f32; 8], [f32; 8]) {
        let (mut lo, mut hi) = ([f32::INFINITY; 8], [f32::NEG_INFINITY; 8]);
        for r in 0..k {
            Self::min_max_rows(&x[r * row_stride + first..][..8], &mut lo, &mut hi);
        }
        (lo, hi)
    }

    /// Smallest and largest value of `xs`.
    fn min_max_slice(xs: &[Self]) -> (f32, f32) {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in xs {
            let v = v.to_f32();
            lo = if v < lo { v } else { lo };
            hi = if v > hi { v } else { hi };
        }
        (lo, hi)
    }

    /// `dst[i] = src[i]`, for slices of equal length.
    fn from_f32_slice(src: &[f32], dst: &mut [Self]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = Self::from_f32(v);
        }
    }

    /// `dst[j] = dequantize(src[j])` for one output row.
    fn dequantize_row(src: &[i32], dst: &mut [Self], row: RowParams, cols: Cols) {
        let mut tmp = [0f32; MAX_BLOCK];
        let tmp = &mut tmp[..dst.len()];
        dequantize_f32(tmp, src, row, cols);
        Self::from_f32_slice(tmp, dst);
    }

    /// `dst[i] = dequantize(src[i])` for rows `from..` of one output column.
    fn dequantize_col(src: &[i32], dst: &mut [Self], rows: Rows, from: usize, col: ColTerms) {
        let mut tmp = [0f32; MAX_BLOCK];
        for (off, (src, dst)) in src.chunks(MAX_BLOCK).zip(dst.chunks_mut(MAX_BLOCK)).enumerate() {
            let tmp = &mut tmp[..dst.len()];
            dequantize_f32_col(tmp, src, rows, from + off * MAX_BLOCK, col);
            Self::from_f32_slice(tmp, dst);
        }
    }

    /// `dst[i] = quantize(src[i])`, for slices of equal length.
    fn quantize_into(src: &[Self], inv_scale: f32, zero: f32, dst: &mut [i8]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = quantize(v, inv_scale, zero);
        }
    }

    /// Quantises four rows of eight columns and interleaves them: `dst[4 * lane + row]`.
    fn quantize_4x8(
        rows: [&[Self; 8]; 4],
        inv_scales: &[f32; 8],
        zeros: &[f32; 8],
        dst: &mut [i8; 32],
    ) {
        for (kr, row) in rows.iter().enumerate() {
            for (lane, &v) in row.iter().enumerate() {
                dst[lane * 4 + kr] = quantize(v, inv_scales[lane], zeros[lane]);
            }
        }
    }
}

impl DynQuantElem for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn dequantize_row(src: &[i32], dst: &mut [Self], row: RowParams, cols: Cols) {
        dequantize_f32(dst, src, row, cols)
    }

    fn dequantize_col(src: &[i32], dst: &mut [Self], rows: Rows, from: usize, col: ColTerms) {
        dequantize_f32_col(dst, src, rows, from, col)
    }

    #[cfg(target_arch = "aarch64")]
    fn dequantize_row(src: &[i32], dst: &mut [Self], row: RowParams, cols: Cols) {
        neon::dequantize_row(src, dst, row, cols)
    }

    #[cfg(target_arch = "aarch64")]
    fn min_max_rows(row: &[Self], lo: &mut [f32], hi: &mut [f32]) {
        neon::min_max_rows(row, lo, hi)
    }

    #[cfg(target_arch = "aarch64")]
    fn measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        neon::measure_rows(x, row_stride, first, k, lo, hi)
    }

    #[cfg(target_arch = "aarch64")]
    fn dequantize_row_major(
        tmp: &[i32],
        rows: Rows,
        cols: Cols,
        y: &mut [Self],
        row_stride: usize,
        n0: usize,
        nc: usize,
        m: usize,
    ) {
        let nc8 = nc / 8 * 8;
        let m4 = m / 4 * 4;
        neon::dequantize_row_major(
            tmp,
            rows.scale,
            rows.offset,
            rows.zero_term,
            rows.bias,
            cols.sx,
            cols.c1,
            cols.c2,
            y,
            row_stride,
            n0,
            nc8,
            m,
            m4,
        );
        if nc8 < nc || m4 < m {
            dequantize_row_major_tail(tmp, rows, cols, y, row_stride, n0, nc, m, m4, nc8);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn panel_min_max_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> ([f32; 8], [f32; 8]) {
        neon::panel_min_max_8(x, row_stride, first, k)
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_into(src: &[Self], inv_scale: f32, zero: f32, dst: &mut [i8]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            *d = neon::quantize_8(s, inv_scale, zero);
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = quantize(v, inv_scale, zero);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_4x8(
        rows: [&[Self; 8]; 4],
        inv_scales: &[f32; 8],
        zeros: &[f32; 8],
        dst: &mut [i8; 32],
    ) {
        neon::quantize_4x8(rows, inv_scales, zeros, dst)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn quantize_vec(
        lo: float32x4_t,
        hi: float32x4_t,
        inv: (float32x4_t, float32x4_t),
        zero: (float32x4_t, float32x4_t),
    ) -> int8x8_t {
        unsafe {
            let lo = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(lo, inv.0), zero.0));
            let hi = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(hi, inv.1), zero.1));
            vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
        }
    }

    #[inline(always)]
    unsafe fn quantize_8_vec(
        src: &[f32; 8],
        inv: (float32x4_t, float32x4_t),
        zero: (float32x4_t, float32x4_t),
    ) -> int8x8_t {
        unsafe { quantize_vec(vld1q_f32(src.as_ptr()), vld1q_f32(src.as_ptr().add(4)), inv, zero) }
    }

    #[inline(always)]
    pub fn quantize_8(src: &[f32; 8], inv_scale: f32, zero: f32) -> [i8; 8] {
        let mut out = [0i8; 8];
        unsafe {
            let (inv, zero) = (vdupq_n_f32(inv_scale), vdupq_n_f32(zero));
            vst1_s8(out.as_mut_ptr(), quantize_8_vec(src, (inv, inv), (zero, zero)))
        };
        out
    }

    pub fn min_max_rows(row: &[f32], lo: &mut [f32], hi: &mut [f32]) {
        let (row8, tail) = row.as_chunks::<8>();
        let (lo8, lo_tail) = lo.as_chunks_mut::<8>();
        let (hi8, hi_tail) = hi.as_chunks_mut::<8>();
        for ((r, l), h) in row8.iter().zip(lo8).zip(hi8) {
            unsafe {
                let (a, b) = (vld1q_f32(r.as_ptr()), vld1q_f32(r.as_ptr().add(4)));
                vst1q_f32(l.as_mut_ptr(), vminq_f32(vld1q_f32(l.as_ptr()), a));
                vst1q_f32(l.as_mut_ptr().add(4), vminq_f32(vld1q_f32(l.as_ptr().add(4)), b));
                vst1q_f32(h.as_mut_ptr(), vmaxq_f32(vld1q_f32(h.as_ptr()), a));
                vst1q_f32(h.as_mut_ptr().add(4), vmaxq_f32(vld1q_f32(h.as_ptr().add(4)), b));
            }
        }
        for ((&v, l), h) in tail.iter().zip(lo_tail).zip(hi_tail) {
            *l = l.min(v);
            *h = h.max(v);
        }
    }

    pub fn measure_rows(
        x: &[f32],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        let n = lo.len();
        assert!(k == 0 || (k - 1) * row_stride + first + n <= x.len());
        let mut j = 0;
        while j + 16 <= n {
            unsafe {
                let (mut l0, mut l1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
                let (mut l2, mut l3) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
                let (mut h0, mut h1) =
                    (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
                let (mut h2, mut h3) =
                    (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
                for r in 0..k {
                    let p = x.as_ptr().add(r * row_stride + first + j);
                    let (a, b) = (vld1q_f32(p), vld1q_f32(p.add(4)));
                    let (c, d) = (vld1q_f32(p.add(8)), vld1q_f32(p.add(12)));
                    l0 = vminq_f32(l0, a);
                    l1 = vminq_f32(l1, b);
                    l2 = vminq_f32(l2, c);
                    l3 = vminq_f32(l3, d);
                    h0 = vmaxq_f32(h0, a);
                    h1 = vmaxq_f32(h1, b);
                    h2 = vmaxq_f32(h2, c);
                    h3 = vmaxq_f32(h3, d);
                }
                vst1q_f32(lo.as_mut_ptr().add(j), l0);
                vst1q_f32(lo.as_mut_ptr().add(j + 4), l1);
                vst1q_f32(lo.as_mut_ptr().add(j + 8), l2);
                vst1q_f32(lo.as_mut_ptr().add(j + 12), l3);
                vst1q_f32(hi.as_mut_ptr().add(j), h0);
                vst1q_f32(hi.as_mut_ptr().add(j + 4), h1);
                vst1q_f32(hi.as_mut_ptr().add(j + 8), h2);
                vst1q_f32(hi.as_mut_ptr().add(j + 12), h3);
            }
            j += 16;
        }
        while j + 8 <= n {
            let (l, h) = panel_min_max_8(x, row_stride, first + j, k);
            lo[j..j + 8].copy_from_slice(&l);
            hi[j..j + 8].copy_from_slice(&h);
            j += 8;
        }
        for r in 0..k {
            min_max_rows(&x[r * row_stride + first + j..][..n - j], &mut lo[j..], &mut hi[j..]);
        }
    }

    pub fn dequantize_row(src: &[i32], dst: &mut [f32], row: super::RowParams, cols: super::Cols) {
        let n = dst.len().min(src.len());
        let (src, dst, sx, c1, c2) =
            (&src[..n], &mut dst[..n], &cols.sx[..n], &cols.c1[..n], &cols.c2[..n]);
        let mut j = 0;
        unsafe {
            let bias = vdupq_n_f32(row.bias);
            while j + 4 <= n {
                let f = vcvtq_f32_s32(vld1q_s32(src.as_ptr().add(j)));
                let a = vmulq_n_f32(vld1q_f32(sx.as_ptr().add(j)), row.scale);
                let b = vaddq_f32(
                    vsubq_f32(
                        vmulq_n_f32(vld1q_f32(c1.as_ptr().add(j)), row.offset),
                        vmulq_n_f32(vld1q_f32(c2.as_ptr().add(j)), row.zero_term),
                    ),
                    bias,
                );
                vst1q_f32(dst.as_mut_ptr().add(j), vfmaq_f32(b, f, a));
                j += 4;
            }
        }
        for j in j..n {
            dst[j] = src[j] as f32 * (row.scale * sx[j])
                + (row.offset * c1[j] - row.zero_term * c2[j])
                + row.bias;
        }
    }

    #[inline(always)]
    pub(super) unsafe fn transpose_4x4(
        v0: int32x4_t,
        v1: int32x4_t,
        v2: int32x4_t,
        v3: int32x4_t,
    ) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
        unsafe {
            let t0 = vtrn1q_s32(v0, v1);
            let t1 = vtrn2q_s32(v0, v1);
            let t2 = vtrn1q_s32(v2, v3);
            let t3 = vtrn2q_s32(v2, v3);
            (
                vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(t0),
                    vreinterpretq_s64_s32(t2),
                )),
                vreinterpretq_s32_s64(vtrn1q_s64(
                    vreinterpretq_s64_s32(t1),
                    vreinterpretq_s64_s32(t3),
                )),
                vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(t0),
                    vreinterpretq_s64_s32(t2),
                )),
                vreinterpretq_s32_s64(vtrn2q_s64(
                    vreinterpretq_s64_s32(t1),
                    vreinterpretq_s64_s32(t3),
                )),
            )
        }
    }

    #[inline(always)]
    pub(super) unsafe fn dequant_4(
        src: int32x4_t,
        sx: float32x4_t,
        c1: float32x4_t,
        c2: float32x4_t,
        scale: f32,
        offset: f32,
        zero_term: f32,
        bias: f32,
    ) -> float32x4_t {
        unsafe {
            let f = vcvtq_f32_s32(src);
            let a = vmulq_n_f32(sx, scale);
            let b = vaddq_f32(
                vsubq_f32(vmulq_n_f32(c1, offset), vmulq_n_f32(c2, zero_term)),
                vdupq_n_f32(bias),
            );
            vfmaq_f32(b, f, a)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_row_major(
        tmp: &[i32],
        scale: &[f32],
        offset: &[f32],
        zero_term: &[f32],
        bias: &[f32],
        sx: &[f32],
        c1: &[f32],
        c2: &[f32],
        y: &mut [f32],
        row_stride: usize,
        n0: usize,
        nc8: usize,
        m: usize,
        m4: usize,
    ) {
        for mi in (0..m4).step_by(4) {
            for j in (0..nc8).step_by(8) {
                unsafe {
                    let mut t = [vdupq_n_s32(0); 8];
                    for dj in 0..8 {
                        t[dj] = vld1q_s32(tmp.as_ptr().add((j + dj) * m + mi));
                    }
                    let (lo0, lo1, lo2, lo3) = transpose_4x4(t[0], t[1], t[2], t[3]);
                    let (hi0, hi1, hi2, hi3) = transpose_4x4(t[4], t[5], t[6], t[7]);
                    let sx_lo = vld1q_f32(sx.as_ptr().add(j));
                    let sx_hi = vld1q_f32(sx.as_ptr().add(j + 4));
                    let c1_lo = vld1q_f32(c1.as_ptr().add(j));
                    let c1_hi = vld1q_f32(c1.as_ptr().add(j + 4));
                    let c2_lo = vld1q_f32(c2.as_ptr().add(j));
                    let c2_hi = vld1q_f32(c2.as_ptr().add(j + 4));
                    for (r, (lo, hi)) in
                        [(lo0, hi0), (lo1, hi1), (lo2, hi2), (lo3, hi3)].into_iter().enumerate()
                    {
                        let mr = mi + r;
                        let out_lo = dequant_4(
                            lo,
                            sx_lo,
                            c1_lo,
                            c2_lo,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let out_hi = dequant_4(
                            hi,
                            sx_hi,
                            c1_hi,
                            c2_hi,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let dst = y.as_mut_ptr().add(mr * row_stride + n0 + j);
                        vst1q_f32(dst, out_lo);
                        vst1q_f32(dst.add(4), out_hi);
                    }
                }
            }
        }
    }

    pub fn panel_min_max_8(
        x: &[f32],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> ([f32; 8], [f32; 8]) {
        let (mut lo, mut hi) = ([0f32; 8], [0f32; 8]);
        assert!(k == 0 || (k - 1) * row_stride + first + 8 <= x.len());
        unsafe {
            let (mut lo0, mut lo1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
            let (mut hi0, mut hi1) =
                (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
            for r in 0..k {
                let p = x.as_ptr().add(r * row_stride + first);
                let (a, b) = (vld1q_f32(p), vld1q_f32(p.add(4)));
                lo0 = vminq_f32(lo0, a);
                lo1 = vminq_f32(lo1, b);
                hi0 = vmaxq_f32(hi0, a);
                hi1 = vmaxq_f32(hi1, b);
            }
            vst1q_f32(lo.as_mut_ptr(), lo0);
            vst1q_f32(lo.as_mut_ptr().add(4), lo1);
            vst1q_f32(hi.as_mut_ptr(), hi0);
            vst1q_f32(hi.as_mut_ptr().add(4), hi1);
        }
        (lo, hi)
    }

    /// Per-column sums of an 8-column K4 panel: 32 bytes per k block, column `c` at `4 * c..4 * c + 4`.
    pub fn panel_sums_8(panel: &[u8]) -> [i32; 8] {
        let mut out = [0i32; 8];
        unsafe {
            let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for block in panel.as_chunks::<32>().0 {
                let p = block.as_ptr() as *const i8;
                lo = vpadalq_s16(lo, vpaddlq_s8(vld1q_s8(p)));
                hi = vpadalq_s16(hi, vpaddlq_s8(vld1q_s8(p.add(16))));
            }
            vst1q_s32(out.as_mut_ptr(), lo);
            vst1q_s32(out.as_mut_ptr().add(4), hi);
        }
        out
    }

    #[inline(always)]
    pub fn quantize_4x8(
        rows: [&[f32; 8]; 4],
        inv_scales: &[f32; 8],
        zeros: &[f32; 8],
        dst: &mut [i8; 32],
    ) {
        unsafe {
            let inv = (vld1q_f32(inv_scales.as_ptr()), vld1q_f32(inv_scales.as_ptr().add(4)));
            let zero = (vld1q_f32(zeros.as_ptr()), vld1q_f32(zeros.as_ptr().add(4)));
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv, zero),
                quantize_8_vec(rows[1], inv, zero),
                quantize_8_vec(rows[2], inv, zero),
                quantize_8_vec(rows[3], inv, zero),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
    }
}

impl DynQuantElem for f16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f16::from_f32(v)
    }

    #[cfg(target_arch = "aarch64")]
    fn dequantize_row(src: &[i32], dst: &mut [Self], row: RowParams, cols: Cols) {
        neon_f16::dequantize_row(src, dst, row, cols)
    }

    #[cfg(target_arch = "aarch64")]
    fn min_max_rows(row: &[Self], lo: &mut [f32], hi: &mut [f32]) {
        neon_f16::min_max_rows(row, lo, hi)
    }

    #[cfg(target_arch = "aarch64")]
    fn min_max_slice(xs: &[Self]) -> (f32, f32) {
        neon_f16::min_max_slice(xs)
    }

    #[cfg(target_arch = "aarch64")]
    fn measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        neon_f16::measure_rows(x, row_stride, first, k, lo, hi)
    }

    #[cfg(target_arch = "aarch64")]
    fn dequantize_row_major(
        tmp: &[i32],
        rows: Rows,
        cols: Cols,
        y: &mut [Self],
        row_stride: usize,
        n0: usize,
        nc: usize,
        m: usize,
    ) {
        let nc8 = nc / 8 * 8;
        let m4 = m / 4 * 4;
        neon_f16::dequantize_row_major(
            tmp,
            rows.scale,
            rows.offset,
            rows.zero_term,
            rows.bias,
            cols.sx,
            cols.c1,
            cols.c2,
            y,
            row_stride,
            n0,
            nc8,
            m,
            m4,
        );
        if nc8 < nc || m4 < m {
            dequantize_row_major_tail(tmp, rows, cols, y, row_stride, n0, nc, m, m4, nc8);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn panel_min_max_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> ([f32; 8], [f32; 8]) {
        neon_f16::panel_min_max_8(x, row_stride, first, k)
    }

    #[cfg(target_arch = "aarch64")]
    fn from_f32_slice(src: &[f32], dst: &mut [Self]) {
        neon_f16::from_f32_slice(src, dst)
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_into(src: &[Self], inv_scale: f32, zero: f32, dst: &mut [i8]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            *d = neon_f16::quantize_8(s, inv_scale, zero);
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = quantize(v, inv_scale, zero);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_4x8(
        rows: [&[Self; 8]; 4],
        inv_scales: &[f32; 8],
        zeros: &[f32; 8],
        dst: &mut [i8; 32],
    ) {
        neon_f16::quantize_4x8(rows, inv_scales, zeros, dst)
    }
}

/// f16 conversions go through `fcvtl`/`fcvtn`, which need no fp16 target feature.
#[cfg(target_arch = "aarch64")]
mod neon_f16 {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use tract_data::internal::f16;

    #[inline(always)]
    unsafe fn load_8(src: &[f16; 8]) -> uint16x8_t {
        unsafe { vld1q_u16(src.as_ptr() as *const u16) }
    }

    #[inline(always)]
    unsafe fn widen(v: uint16x8_t) -> (float32x4_t, float32x4_t) {
        let (lo, hi): (float32x4_t, float32x4_t);
        unsafe {
            asm!(
                "fcvtl {lo:v}.4s, {v:v}.4h",
                "fcvtl2 {hi:v}.4s, {v:v}.8h",
                v = in(vreg) v,
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack),
            );
        }
        (lo, hi)
    }

    #[inline(always)]
    unsafe fn narrow(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
        let out: uint16x8_t;
        unsafe {
            asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) lo,
                hi = in(vreg) hi,
                out = out(vreg) out,
                options(pure, nomem, nostack),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn quantize_8_vec(
        src: &[f16; 8],
        inv: (float32x4_t, float32x4_t),
        zero: (float32x4_t, float32x4_t),
    ) -> int8x8_t {
        unsafe {
            let (lo, hi) = widen(load_8(src));
            super::neon::quantize_vec(lo, hi, inv, zero)
        }
    }

    pub fn quantize_8(src: &[f16; 8], inv_scale: f32, zero: f32) -> [i8; 8] {
        let mut out = [0i8; 8];
        unsafe {
            let (inv, zero) = (vdupq_n_f32(inv_scale), vdupq_n_f32(zero));
            vst1_s8(out.as_mut_ptr(), quantize_8_vec(src, (inv, inv), (zero, zero)))
        };
        out
    }

    pub fn quantize_4x8(
        rows: [&[f16; 8]; 4],
        inv_scales: &[f32; 8],
        zeros: &[f32; 8],
        dst: &mut [i8; 32],
    ) {
        unsafe {
            let inv = (vld1q_f32(inv_scales.as_ptr()), vld1q_f32(inv_scales.as_ptr().add(4)));
            let zero = (vld1q_f32(zeros.as_ptr()), vld1q_f32(zeros.as_ptr().add(4)));
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv, zero),
                quantize_8_vec(rows[1], inv, zero),
                quantize_8_vec(rows[2], inv, zero),
                quantize_8_vec(rows[3], inv, zero),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
    }

    pub fn min_max_rows(row: &[f16], lo: &mut [f32], hi: &mut [f32]) {
        let (row8, tail) = row.as_chunks::<8>();
        let (lo8, lo_tail) = lo.as_chunks_mut::<8>();
        let (hi8, hi_tail) = hi.as_chunks_mut::<8>();
        for ((r, l), h) in row8.iter().zip(lo8).zip(hi8) {
            unsafe {
                let (a, b) = widen(load_8(r));
                vst1q_f32(l.as_mut_ptr(), vminq_f32(vld1q_f32(l.as_ptr()), a));
                vst1q_f32(l.as_mut_ptr().add(4), vminq_f32(vld1q_f32(l.as_ptr().add(4)), b));
                vst1q_f32(h.as_mut_ptr(), vmaxq_f32(vld1q_f32(h.as_ptr()), a));
                vst1q_f32(h.as_mut_ptr().add(4), vmaxq_f32(vld1q_f32(h.as_ptr().add(4)), b));
            }
        }
        for ((&v, l), h) in tail.iter().zip(lo_tail).zip(hi_tail) {
            let v = v.to_f32();
            *l = l.min(v);
            *h = h.max(v);
        }
    }

    pub fn measure_rows(
        x: &[f16],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        let n = lo.len();
        assert!(k == 0 || (k - 1) * row_stride + first + n <= x.len());
        let mut j = 0;
        while j + 16 <= n {
            unsafe {
                let (mut l0, mut l1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
                let (mut l2, mut l3) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
                let (mut h0, mut h1) =
                    (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
                let (mut h2, mut h3) =
                    (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
                for r in 0..k {
                    let p = x.as_ptr().add(r * row_stride + first + j);
                    let row0: &[f16; 8] = std::slice::from_raw_parts(p, 8).try_into().unwrap();
                    let row1: &[f16; 8] =
                        std::slice::from_raw_parts(p.add(8), 8).try_into().unwrap();
                    let (a0, a1) = widen(load_8(row0));
                    let (b0, b1) = widen(load_8(row1));
                    l0 = vminq_f32(l0, a0);
                    l1 = vminq_f32(l1, a1);
                    l2 = vminq_f32(l2, b0);
                    l3 = vminq_f32(l3, b1);
                    h0 = vmaxq_f32(h0, a0);
                    h1 = vmaxq_f32(h1, a1);
                    h2 = vmaxq_f32(h2, b0);
                    h3 = vmaxq_f32(h3, b1);
                }
                vst1q_f32(lo.as_mut_ptr().add(j), l0);
                vst1q_f32(lo.as_mut_ptr().add(j + 4), l1);
                vst1q_f32(lo.as_mut_ptr().add(j + 8), l2);
                vst1q_f32(lo.as_mut_ptr().add(j + 12), l3);
                vst1q_f32(hi.as_mut_ptr().add(j), h0);
                vst1q_f32(hi.as_mut_ptr().add(j + 4), h1);
                vst1q_f32(hi.as_mut_ptr().add(j + 8), h2);
                vst1q_f32(hi.as_mut_ptr().add(j + 12), h3);
            }
            j += 16;
        }
        while j + 8 <= n {
            let (l, h) = panel_min_max_8(x, row_stride, first + j, k);
            lo[j..j + 8].copy_from_slice(&l);
            hi[j..j + 8].copy_from_slice(&h);
            j += 8;
        }
        for r in 0..k {
            let row = &x[r * row_stride + first + j..][..n - j];
            min_max_rows(row, &mut lo[j..], &mut hi[j..]);
        }
    }

    pub fn panel_min_max_8(
        x: &[f16],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> ([f32; 8], [f32; 8]) {
        let (mut lo, mut hi) = ([0f32; 8], [0f32; 8]);
        unsafe {
            let (mut lo0, mut lo1) = (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::INFINITY));
            let (mut hi0, mut hi1) =
                (vdupq_n_f32(f32::NEG_INFINITY), vdupq_n_f32(f32::NEG_INFINITY));
            for r in 0..k {
                let row: &[f16; 8] = x[r * row_stride + first..][..8].try_into().unwrap();
                let (a, b) = widen(load_8(row));
                lo0 = vminq_f32(lo0, a);
                lo1 = vminq_f32(lo1, b);
                hi0 = vmaxq_f32(hi0, a);
                hi1 = vmaxq_f32(hi1, b);
            }
            vst1q_f32(lo.as_mut_ptr(), lo0);
            vst1q_f32(lo.as_mut_ptr().add(4), lo1);
            vst1q_f32(hi.as_mut_ptr(), hi0);
            vst1q_f32(hi.as_mut_ptr().add(4), hi1);
        }
        (lo, hi)
    }

    pub fn min_max_slice(xs: &[f16]) -> (f32, f32) {
        let (chunks, remainder) = xs.as_chunks::<8>();
        let (mut lo, mut hi) =
            unsafe { (vdupq_n_f32(f32::INFINITY), vdupq_n_f32(f32::NEG_INFINITY)) };
        for c in chunks {
            unsafe {
                let (a, b) = widen(load_8(c));
                lo = vminq_f32(lo, vminq_f32(a, b));
                hi = vmaxq_f32(hi, vmaxq_f32(a, b));
            }
        }
        let (mut lo, mut hi) = unsafe { (vminvq_f32(lo), vmaxvq_f32(hi)) };
        for v in remainder {
            let v = v.to_f32();
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    }

    pub fn from_f32_slice(src: &[f32], dst: &mut [f16]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            unsafe {
                let v = narrow(vld1q_f32(s.as_ptr()), vld1q_f32(s.as_ptr().add(4)));
                vst1q_u16(d.as_mut_ptr() as *mut u16, v);
            }
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = f16::from_f32(v);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_row(src: &[i32], dst: &mut [f16], row: super::RowParams, cols: super::Cols) {
        let n = dst.len().min(src.len());
        let (src, dst, sx, c1, c2) =
            (&src[..n], &mut dst[..n], &cols.sx[..n], &cols.c1[..n], &cols.c2[..n]);
        let mut j = 0;
        unsafe {
            while j + 8 <= n {
                let lo = super::neon::dequant_4(
                    vld1q_s32(src.as_ptr().add(j)),
                    vld1q_f32(sx.as_ptr().add(j)),
                    vld1q_f32(c1.as_ptr().add(j)),
                    vld1q_f32(c2.as_ptr().add(j)),
                    row.scale,
                    row.offset,
                    row.zero_term,
                    row.bias,
                );
                let hi = super::neon::dequant_4(
                    vld1q_s32(src.as_ptr().add(j + 4)),
                    vld1q_f32(sx.as_ptr().add(j + 4)),
                    vld1q_f32(c1.as_ptr().add(j + 4)),
                    vld1q_f32(c2.as_ptr().add(j + 4)),
                    row.scale,
                    row.offset,
                    row.zero_term,
                    row.bias,
                );
                vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                j += 8;
            }
        }
        for j in j..n {
            dst[j] = f16::from_f32(
                src[j] as f32 * (row.scale * sx[j])
                    + (row.offset * c1[j] - row.zero_term * c2[j])
                    + row.bias,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_row_major(
        tmp: &[i32],
        scale: &[f32],
        offset: &[f32],
        zero_term: &[f32],
        bias: &[f32],
        sx: &[f32],
        c1: &[f32],
        c2: &[f32],
        y: &mut [f16],
        row_stride: usize,
        n0: usize,
        nc8: usize,
        m: usize,
        m4: usize,
    ) {
        for mi in (0..m4).step_by(4) {
            for j in (0..nc8).step_by(8) {
                unsafe {
                    let mut t = [vdupq_n_s32(0); 8];
                    for dj in 0..8 {
                        t[dj] = vld1q_s32(tmp.as_ptr().add((j + dj) * m + mi));
                    }
                    let (lo0, lo1, lo2, lo3) = super::neon::transpose_4x4(t[0], t[1], t[2], t[3]);
                    let (hi0, hi1, hi2, hi3) = super::neon::transpose_4x4(t[4], t[5], t[6], t[7]);
                    let sx_lo = vld1q_f32(sx.as_ptr().add(j));
                    let sx_hi = vld1q_f32(sx.as_ptr().add(j + 4));
                    let c1_lo = vld1q_f32(c1.as_ptr().add(j));
                    let c1_hi = vld1q_f32(c1.as_ptr().add(j + 4));
                    let c2_lo = vld1q_f32(c2.as_ptr().add(j));
                    let c2_hi = vld1q_f32(c2.as_ptr().add(j + 4));
                    for (r, (lo, hi)) in
                        [(lo0, hi0), (lo1, hi1), (lo2, hi2), (lo3, hi3)].into_iter().enumerate()
                    {
                        let mr = mi + r;
                        let out_lo = super::neon::dequant_4(
                            lo,
                            sx_lo,
                            c1_lo,
                            c2_lo,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let out_hi = super::neon::dequant_4(
                            hi,
                            sx_hi,
                            c1_hi,
                            c2_hi,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let dst = y.as_mut_ptr().add(mr * row_stride + n0 + j);
                        vst1q_u16(dst as *mut u16, narrow(out_lo, out_hi));
                    }
                }
            }
        }
    }
}

const TMP_BYTES: usize = 256 << 10;
const MAX_BLOCK: usize = 256;

pub struct DynQuantGemm {
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    plain_weights: Vec<i8>,
    weights: Box<dyn MMMInputValue>,
    weights_as_b: Option<Box<dyn MMMInputValue>>,
    scale: Vec<f32>,
    offset: Vec<f32>,
    has_offset: bool,
    zero_term: Vec<f32>,
    bias: Vec<f32>,
    m: usize,
    k: usize,
}

impl std::fmt::Debug for DynQuantGemm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DynQuantGemm({}x{}, {})", self.m, self.k, self.mmm.name())
    }
}

/// Reusable buffers of one [`DynQuantGemm::run`] call.
#[derive(Default)]
pub struct DynQuantScratch {
    tmp: Vec<i32>,
    cols: ColParams,
    col_sum: Vec<f32>,
    space: Option<Box<dyn ScratchSpace>>,
    packed: Option<EagerPackedInput>,
    quantized: Vec<i8>,
}

/// Where the elements of a float matrix with `k` rows and `n` columns live in a slice: element
/// `(row, col)` is at `row * row_stride + col * col_stride`.
#[derive(Clone, Copy, Debug)]
pub struct MatrixLayout {
    pub row_stride: usize,
    pub col_stride: usize,
}

impl MatrixLayout {
    fn last_index(&self, rows: usize, cols: usize) -> usize {
        if rows == 0 || cols == 0 {
            0
        } else {
            (rows - 1) * self.row_stride + (cols - 1) * self.col_stride
        }
    }
}

/// Quantisation parameters of a run of columns: `q = round(x * qs + zp)`, `x = sx * (q - zp)`.
/// `c1` and `c2` are the per-column terms of the dequantisation, `sx * (sum - k * zp)` and `sx * zp`.
#[derive(Default)]
struct ColParams {
    lo: Vec<f32>,
    hi: Vec<f32>,
    qs: Vec<f32>,
    zp: Vec<f32>,
    sx: Vec<f32>,
    c1: Vec<f32>,
    c2: Vec<f32>,
}

impl ColParams {
    fn begin(&mut self, len: usize) {
        for v in [&mut self.qs, &mut self.zp, &mut self.sx, &mut self.c1, &mut self.c2] {
            v.clear();
            v.resize(len, 0.0);
        }
    }

    fn set_range(&mut self, j: usize, mut lo: f32, mut hi: f32) {
        if hi == lo {
            (lo, hi) = (lo.min(0.0), hi.max(0.0));
        }
        if hi > lo {
            let qs = 255.0 / (hi - lo);
            self.qs[j] = qs;
            self.zp[j] = (-lo * qs).round() - 128.0;
            self.sx[j] = (hi - lo) / 255.0;
            self.c2[j] = self.sx[j] * self.zp[j];
        }
    }

    /// Ranges of the columns `n0 + j0..n0 + j1` of `x`, stored from index `c0 + j0`.
    #[allow(clippy::too_many_arguments)]
    fn measure_cols<T: DynQuantElem>(
        &mut self,
        x: &[T],
        layout: MatrixLayout,
        k: usize,
        n0: usize,
        c0: usize,
        j0: usize,
        j1: usize,
    ) {
        let nc = j1 - j0;
        self.lo.clear();
        self.lo.resize(nc, f32::INFINITY);
        self.hi.clear();
        self.hi.resize(nc, f32::NEG_INFINITY);
        if layout.col_stride == 1 {
            T::measure_rows(x, layout.row_stride, n0 + j0, k, &mut self.lo, &mut self.hi);
        } else if layout.row_stride == 1 {
            for j in 0..nc {
                (self.lo[j], self.hi[j]) =
                    T::min_max_slice(&x[(n0 + j0 + j) * layout.col_stride..][..k]);
            }
        } else {
            for r in 0..k {
                for j in 0..nc {
                    let v = x[r * layout.row_stride + (n0 + j0 + j) * layout.col_stride].to_f32();
                    self.lo[j] = self.lo[j].min(v);
                    self.hi[j] = self.hi[j].max(v);
                }
            }
        }
        for j in 0..nc {
            self.set_range(c0 + j0 + j, self.lo[j], self.hi[j]);
        }
    }

    fn set_sums(&mut self, sums: &[f32], k: usize) {
        for (((c, &s), &sx), &z) in self.c1.iter_mut().zip(sums).zip(&self.sx).zip(&self.zp) {
            *c = sx * (s - k as f32 * z);
        }
    }

    fn view(&self, n0: usize, nc: usize) -> Cols<'_> {
        Cols { sx: &self.sx[n0..][..nc], c1: &self.c1[n0..][..nc], c2: &self.c2[n0..][..nc] }
    }
}

/// Per-column dequantisation terms of a block of columns.
#[derive(Clone, Copy)]
pub struct Cols<'a> {
    sx: &'a [f32],
    c1: &'a [f32],
    c2: &'a [f32],
}

/// Dequantisation terms of one output column.
#[derive(Clone, Copy)]
pub struct ColTerms {
    sx: f32,
    c1: f32,
    c2: f32,
}

/// Per-row dequantisation terms of one output row.
#[derive(Clone, Copy)]
pub struct RowParams {
    scale: f32,
    offset: f32,
    zero_term: f32,
    bias: f32,
}

#[derive(Clone, Copy)]
pub struct Rows<'a> {
    scale: &'a [f32],
    offset: &'a [f32],
    zero_term: &'a [f32],
    bias: &'a [f32],
}

impl Rows<'_> {
    #[inline(always)]
    fn row(&self, mi: usize) -> RowParams {
        RowParams {
            scale: self.scale[mi],
            offset: self.offset[mi],
            zero_term: self.zero_term[mi],
            bias: self.bias[mi],
        }
    }

    #[inline(always)]
    fn at(&self, cols: Cols, mi: usize, j: usize, acc: i32) -> f32 {
        let r = self.row(mi);
        acc as f32 * (r.scale * cols.sx[j])
            + (r.offset * cols.c1[j] - r.zero_term * cols.c2[j])
            + r.bias
    }
}

impl DynQuantGemm {
    /// `weights` is `m x k` row-major, `scale` has one entry per row, `bias` one per row too.
    pub fn new(
        weights: &[i8],
        m: usize,
        k: usize,
        scale: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> TractResult<DynQuantGemm> {
        Self::with_kernel(weights, m, k, scale, bias, None)
    }

    /// Like [`Self::new`], on the kernel called `kernel` when given instead of the platform's pick.
    pub fn with_kernel(
        weights: &[i8],
        m: usize,
        k: usize,
        scale: Vec<f32>,
        bias: Option<Vec<f32>>,
        kernel: Option<&str>,
    ) -> TractResult<DynQuantGemm> {
        ensure!(weights.len() == m * k, "weights hold {} items, expected {m}x{k}", weights.len());
        ensure!(scale.len() == m, "{} scales for {m} rows", scale.len());
        ensure!(bias.as_ref().is_none_or(|b| b.len() == m), "bias length differs from {m}");
        let query = Query {
            weight: WeightType::Plain(DatumType::I8),
            activation: DatumType::I8,
            accumulators: tvec!(DatumType::I32),
            store: Some(DatumType::I32),
            allow_extractor: false,
            m: Some(m),
            k: Some(k),
            n: None,
        };
        let dispatch = MmmDispatch::native();
        let (mmm, packing, _) = match kernel {
            None => dispatch.pick(&query),
            Some(name) => dispatch.suitable(&query).into_iter().find(|s| s.0.name() == name),
        }
        .context("no i8 matmul kernel on this platform")?;
        let weights_tensor = Tensor::from_shape(&[m, k], weights)?;
        let packed_weights = mmm.packings()[packing].0.prepare_one(&weights_tensor, 1, 0)?;
        let (fmt_a, fmt_b) = &mmm.packings()[packing];
        let symmetric =
            match (fmt_a.downcast_ref::<PackedI8K4>(), fmt_b.downcast_ref::<PackedI8K4>()) {
                (Some(a), Some(b)) => a == b && mmm.mr() == mmm.nr(),
                _ => false,
            };
        let weights_as_b =
            if symmetric { Some(fmt_b.prepare_one(&weights_tensor, 1, 0)?) } else { None };
        let zero_term = (0..m)
            .map(|i| scale[i] * weights[i * k..][..k].iter().map(|&q| q as i32).sum::<i32>() as f32)
            .collect();
        Ok(DynQuantGemm {
            mmm,
            packing,
            plain_weights: weights.to_vec(),
            weights: packed_weights,
            weights_as_b,
            scale,
            offset: vec![0.0; m],
            has_offset: false,
            zero_term,
            bias: bias.unwrap_or_else(|| vec![0.0; m]),
            m,
            k,
        })
    }

    /// Makes row `i` of the weights `scale[i] * q + offset[i]`.
    pub fn with_offset(mut self, offset: Vec<f32>) -> TractResult<DynQuantGemm> {
        ensure!(offset.len() == self.m, "{} offsets for {} rows", offset.len(), self.m);
        self.offset = offset;
        self.has_offset = true;
        Ok(self)
    }

    /// Names of the kernels the platform can run an i8 product with.
    pub fn kernel_names() -> Vec<String> {
        let query = Query {
            weight: WeightType::Plain(DatumType::I8),
            activation: DatumType::I8,
            accumulators: tvec!(DatumType::I32),
            store: Some(DatumType::I32),
            allow_extractor: false,
            m: None,
            k: None,
            n: None,
        };
        MmmDispatch::native().suitable(&query).iter().map(|s| s.0.name().to_string()).collect()
    }

    /// The `m x k` row-major i8 weights this gemm was built from.
    pub fn weights(&self) -> &[i8] {
        &self.plain_weights
    }

    pub fn scale(&self) -> &[f32] {
        &self.scale
    }

    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// The per-row offsets, when they were set with [`Self::with_offset`].
    pub fn offset(&self) -> Option<&[f32]> {
        self.has_offset.then_some(&self.offset[..])
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn kernel_name(&self) -> &str {
        self.mmm.name()
    }

    fn rows(&self) -> Rows<'_> {
        Rows {
            scale: &self.scale,
            offset: &self.offset,
            zero_term: &self.zero_term,
            bias: &self.bias,
        }
    }

    /// `x` is `k x n`, `y` is `m x n`, both float, laid out as described by their layouts.
    pub fn run<T: DynQuantElem>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
    ) -> TractResult<()> {
        let (m, k) = (self.m, self.k);
        if n == 0 {
            return Ok(());
        }
        ensure!(x_layout.last_index(k, n) < x.len(), "input too short for its layout");
        ensure!(y_layout.last_index(m, n) < y.len(), "output too short for its layout");
        let swap = self.weights_as_b.is_some() && y_layout.col_stride == 1;
        let nr = if swap { self.mmm.mr() } else { self.mmm.nr() };
        let block = ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr);
        scratch.tmp.resize(block * m, 0);
        let packings = &self.mmm.packings()[self.packing];
        let packing_format = if swap { &packings.0 } else { &packings.1 };
        let k4 = packing_format.downcast_ref::<PackedI8K4>().cloned();
        if !unsafe { scratch.space.as_deref().is_some_and(|s| self.mmm.can_use_scratch_space(s)) } {
            scratch.space = Some(unsafe { self.mmm.allocate_scratch_space() });
        }
        let tile_stride = if swap { block } else { m };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, tile_stride as isize) };
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            scratch.cols.begin(nc);
            let boxed;
            let b: &dyn MMMInputValue = if let Some(fmt) = &k4 {
                let fits = scratch.packed.as_ref().is_some_and(|p| {
                    p.fact.k == k
                        && p.fact.format.downcast_ref::<PackedI8K4>() == Some(fmt)
                        && p.packed.len() >= block.div_ceil(fmt.r) * p.panel_bytes
                });
                if !fits {
                    scratch.packed = Some(empty_packed(fmt, k, block));
                }
                let packed = scratch.packed.as_mut().unwrap();
                pack_k4(packed, fmt, x, x_layout, n0, nc, k, &mut scratch.cols, 0)?;
                if self.has_offset {
                    column_sums_k4(packed, fmt.r, nc, &mut scratch.col_sum);
                    scratch.cols.set_sums(&scratch.col_sum, k);
                }
                packed
            } else {
                scratch.cols.measure_cols(x, x_layout, k, n0, 0, 0, nc);
                scratch.quantized.clear();
                scratch.quantized.resize(k * nc, 0);
                for kk in 0..k {
                    for j in 0..nc {
                        scratch.quantized[kk * nc + j] = quantize(
                            x[kk * x_layout.row_stride + (n0 + j) * x_layout.col_stride],
                            scratch.cols.qs[j],
                            scratch.cols.zp[j],
                        );
                    }
                }
                if self.has_offset {
                    scratch.col_sum.clear();
                    scratch.col_sum.resize(nc, 0.0);
                    for row in scratch.quantized.chunks_exact(nc) {
                        for (s, &q) in scratch.col_sum.iter_mut().zip(row) {
                            *s += q as f32;
                        }
                    }
                    scratch.cols.set_sums(&scratch.col_sum, k);
                }
                let t = Tensor::from_shape(&[k, nc], &scratch.quantized)?;
                boxed = packing_format.prepare_one(&t, 0, 1)?;
                &*boxed
            };
            let tmp_bytes = unsafe {
                std::slice::from_raw_parts_mut(scratch.tmp.as_mut_ptr() as *mut u8, block * m * 4)
            };
            let (shape, strides) =
                if swap { ([m, nc], [block as isize, 1]) } else { ([nc, m], [m as isize, 1]) };
            let mut view =
                TensorViewMut::from_pod_bytes(DatumType::I32, tmp_bytes, &shape, &strides)?;
            let store = unsafe { store_spec.wrap(&mut view) };
            let (a, b) = match &self.weights_as_b {
                Some(weights) if swap => (b, &**weights),
                _ => (&*self.weights, b),
            };
            let uops = [
                FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(a),
                    b: AsInputValue::Borrowed(b),
                    packing: self.packing,
                },
                FusedSpec::Store(store),
            ];
            let (rows, cols) = if swap { (nc, m) } else { (m, nc) };
            unsafe {
                self.mmm.run_with_scratch_space(
                    rows,
                    cols,
                    &mut **scratch.space.as_mut().unwrap(),
                    &uops,
                )?
            };
            let col_terms = scratch.cols.view(0, nc);
            if swap {
                dequantize_rows(
                    &scratch.tmp,
                    block,
                    self.rows(),
                    col_terms,
                    y,
                    y_layout,
                    n0,
                    nc,
                    m,
                );
            } else {
                dequantize(&scratch.tmp[..nc * m], self.rows(), col_terms, y, y_layout, n0, nc, m);
            }
        }
        Ok(())
    }

    /// Mean nanoseconds per call of each phase of [`Self::run`] on a `k x n` activation matrix
    /// laid out with `n` contiguous, outputting `m x n` with `n` contiguous, plus a full-width
    /// product of the same operands on the platform kernel for reference.
    pub fn time_phases(
        &self,
        x: &[f32],
        n: usize,
        iters: usize,
    ) -> TractResult<Vec<(String, f64)>> {
        use std::time::Instant;
        let (m, k) = (self.m, self.k);
        ensure!(x.len() == k * n, "x must hold k*n items");
        let layout = MatrixLayout { row_stride: n, col_stride: 1 };
        let mut y = vec![0f32; m * n];
        let mut scratch = DynQuantScratch::default();
        let mean = |f: &mut dyn FnMut() -> TractResult<()>| -> TractResult<f64> {
            f()?;
            let t = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            Ok(t.elapsed().as_nanos() as f64 / iters as f64)
        };
        let mut out = vec![];
        let mut cols = ColParams::default();
        cols.begin(n);
        let packings = &self.mmm.packings()[self.packing];
        let fmt = packings.0.downcast_ref::<PackedI8K4>().context("kernel does not take K4")?;
        let nr = self.mmm.mr();
        let block = ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr);
        let weights_b = self.weights_as_b.as_deref().context("kernel is not symmetric")?;
        let mut blocks = vec![];
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            let mut packed = empty_packed(fmt, k, block);
            pack_k4(&mut packed, fmt, x, layout, n0, nc, k, &mut cols, n0)?;
            blocks.push((n0, nc, packed));
        }
        out.push((
            "range+quantise+pack".to_string(),
            mean(&mut || {
                for (n0, nc, packed) in blocks.iter_mut() {
                    pack_k4(packed, fmt, x, layout, *n0, *nc, k, &mut cols, *n0)?;
                }
                Ok(())
            })?,
        ));
        let mut tmp = vec![0i32; block * m];
        let mut space = unsafe { self.mmm.allocate_scratch_space() };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, block as isize) };
        out.push((
            "kernel loop (blocked)".to_string(),
            mean(&mut || {
                for (_, nc, packed) in blocks.iter() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, block * m * 4)
                    };
                    let (shape, strides) = ([m, *nc], [block as isize, 1]);
                    let mut view =
                        TensorViewMut::from_pod_bytes(DatumType::I32, bytes, &shape, &strides)?;
                    let store = unsafe { store_spec.wrap(&mut view) };
                    let uops = [
                        FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(packed),
                            b: AsInputValue::Borrowed(weights_b),
                            packing: self.packing,
                        },
                        FusedSpec::Store(store),
                    ];
                    unsafe { self.mmm.run_with_scratch_space(*nc, m, &mut *space, &uops)? };
                }
                Ok(())
            })?,
        ));
        out.push((
            "dequantise (blocked)".to_string(),
            mean(&mut || {
                for (n0, nc, _) in blocks.iter() {
                    let (rows, view) = (self.rows(), cols.view(*n0, *nc));
                    dequantize_rows(&tmp, block, rows, view, &mut y, layout, *n0, *nc, m);
                }
                Ok(())
            })?,
        ));
        out.push((
            "whole run".to_string(),
            mean(&mut || self.run(&mut scratch, x, layout, n, &mut y, layout))?,
        ));
        let (xt, yt) = (
            MatrixLayout { row_stride: 1, col_stride: k },
            MatrixLayout { row_stride: 1, col_stride: m },
        );
        out.push((
            "whole run (columns contiguous in and out)".to_string(),
            mean(&mut || self.run(&mut scratch, x, xt, n, &mut y, yt))?,
        ));
        let q: Vec<i8> =
            (0..k * n).map(|i| quantize(x[i], cols.qs[i % n], cols.zp[i % n])).collect();
        let b_tensor = Tensor::from_shape(&[k, n], &q)?;
        let b_full = packings.1.prepare_one(&b_tensor, 0, 1)?;
        let stock_store = unsafe { self.mmm.c_from_data_and_strides(4, n as isize, 1) };
        let mut c = vec![0i32; m * n];
        out.push((
            "stock-style kernel (weights left, full n, [m][n] i32)".to_string(),
            mean(&mut || {
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, m * n * 4) };
                let (shape, strides) = ([m, n], [n as isize, 1]);
                let mut view =
                    TensorViewMut::from_pod_bytes(DatumType::I32, bytes, &shape, &strides)?;
                let store = unsafe { stock_store.wrap(&mut view) };
                let uops = [
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*self.weights),
                        b: AsInputValue::Borrowed(&*b_full),
                        packing: self.packing,
                    },
                    FusedSpec::Store(store),
                ];
                unsafe { self.mmm.run_with_scratch_space(m, n, &mut *space, &uops)? };
                Ok(())
            })?,
        ));
        Ok(out)
    }
}

#[inline(always)]
fn dequantize_f32(dst: &mut [f32], src: &[i32], row: RowParams, cols: Cols) {
    let n = dst.len();
    let (src, sx, c1, c2) = (&src[..n], &cols.sx[..n], &cols.c1[..n], &cols.c2[..n]);
    for j in 0..n {
        dst[j] = src[j] as f32 * (row.scale * sx[j])
            + (row.offset * c1[j] - row.zero_term * c2[j])
            + row.bias;
    }
}

#[inline(always)]
fn dequantize_f32_col(dst: &mut [f32], src: &[i32], rows: Rows, from: usize, col: ColTerms) {
    let n = dst.len();
    let (scale, offset) = (&rows.scale[from..][..n], &rows.offset[from..][..n]);
    let (zero_term, bias) = (&rows.zero_term[from..][..n], &rows.bias[from..][..n]);
    let src = &src[..n];
    for i in 0..n {
        dst[i] = src[i] as f32 * (scale[i] * col.sx)
            + (offset[i] * col.c1 - zero_term[i] * col.c2)
            + bias[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize_row_major_scalar<T: DynQuantElem>(
    tmp: &[i32],
    rows: Rows,
    cols: Cols,
    y: &mut [T],
    row_stride: usize,
    n0: usize,
    nc: usize,
    m: usize,
) {
    for mi in 0..m {
        for j in 0..nc {
            y[mi * row_stride + n0 + j] = T::from_f32(rows.at(cols, mi, j, tmp[j * m + mi]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize_row_major_tail<T: DynQuantElem>(
    tmp: &[i32],
    rows: Rows,
    cols: Cols,
    y: &mut [T],
    row_stride: usize,
    n0: usize,
    nc: usize,
    m: usize,
    m4: usize,
    nc8: usize,
) {
    for mi in 0..m {
        let from = if mi < m4 { nc8 } else { 0 };
        for j in from..nc {
            y[mi * row_stride + n0 + j] = T::from_f32(rows.at(cols, mi, j, tmp[j * m + mi]));
        }
    }
}

fn column_sums_k4(packed: &EagerPackedInput, r: usize, nc: usize, sums: &mut Vec<f32>) {
    sums.clear();
    sums.resize(nc.div_ceil(r) * r, 0.0);
    for (panel, sums) in
        packed.packed.chunks_exact(packed.panel_bytes).zip(sums.chunks_exact_mut(r))
    {
        let mut acc = [0i32; 64];
        let acc = &mut acc[..r];
        #[cfg(target_arch = "aarch64")]
        if r == 8 {
            acc.copy_from_slice(&neon::panel_sums_8(panel));
        }
        #[cfg(target_arch = "aarch64")]
        let panel = if r == 8 { &panel[..0] } else { panel };
        for group in panel.chunks_exact(r * 4) {
            for (a, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
                *a += quad.iter().map(|&b| b as i8 as i32).sum::<i32>();
            }
        }
        for (s, a) in sums.iter_mut().zip(acc) {
            *s = *a as f32;
        }
    }
}

#[inline(always)]
fn quantize<T: DynQuantElem>(v: T, inv_scale: f32, zero: f32) -> i8 {
    (v.to_f32() * inv_scale + zero).round_ties_even().clamp(-128.0, 127.0) as i8
}

fn empty_packed(fmt: &PackedI8K4, k: usize, block: usize) -> EagerPackedInput {
    let panel_bytes = fmt.single_panel_len(k);
    let panels = block.div_ceil(fmt.r);
    let blob = unsafe { Blob::new_for_size_and_align(panels * panel_bytes, fmt.alignment()) };
    EagerPackedInput {
        fact: PackedExoticFact { format: Box::new(fmt.clone()), mn: block.to_dim(), k },
        packed: Arc::new(blob),
        panel_bytes,
        mn: block,
    }
}

/// Measures and quantises columns `n0..n0 + nc` of `x` into `packed`; their parameters are
/// stored in `cols` from index `c0`, which must be sized for them.
#[allow(clippy::too_many_arguments)]
fn pack_k4<T: DynQuantElem>(
    packed: &mut EagerPackedInput,
    fmt: &PackedI8K4,
    x: &[T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    k: usize,
    cols: &mut ColParams,
    c0: usize,
) -> TractResult<()> {
    let r = fmt.r;
    let panel_bytes = packed.panel_bytes;
    packed.mn = nc;
    packed.fact.mn = nc.to_dim();
    let blob = Arc::get_mut(&mut packed.packed).context("packed block still shared")?;
    let out = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr() as *mut i8, blob.len()) };
    let used = nc.div_ceil(r) * panel_bytes;
    out[..used].fill(0);
    let row_pass = r == 8 && layout.col_stride == 1 && layout.row_stride != 1;
    if row_pass {
        cols.measure_cols(x, layout, k, n0, c0, 0, nc);
        for kb in 0..k / 4 {
            for p in 0..nc / 8 {
                let first = n0 + p * 8;
                let inv: &[f32; 8] = cols.qs[c0 + p * 8..][..8].try_into().unwrap();
                let zero: &[f32; 8] = cols.zp[c0 + p * 8..][..8].try_into().unwrap();
                let row = |kr: usize| -> &[T; 8] {
                    x[(kb * 4 + kr) * layout.row_stride + first..][..8].try_into().unwrap()
                };
                let dst: &mut [i8; 32] =
                    (&mut out[p * panel_bytes + kb * 32..][..32]).try_into().unwrap();
                T::quantize_4x8([row(0), row(1), row(2), row(3)], inv, zero, dst);
            }
        }
    } else {
        cols.measure_cols(x, layout, k, n0, c0, 0, nc);
    }
    let (qs, zp) = (&cols.qs[c0..], &cols.zp[c0..]);
    for (p, panel) in out[..used].chunks_exact_mut(panel_bytes).enumerate() {
        let cols = r.min(nc - p * r);
        let first = (n0 + p * r) * layout.col_stride;
        let mut done = 0;
        if layout.row_stride == 1 {
            done = k / 4 * 4;
            let mut buf = [0i8; 64];
            for lm in 0..cols {
                let src = &x[first + lm * layout.col_stride..][..done];
                for (chunk, src) in src.chunks(64).enumerate() {
                    let q = &mut buf[..src.len()];
                    T::quantize_into(src, qs[p * r + lm], zp[p * r + lm], q);
                    for (g, q) in q.as_chunks::<4>().0.iter().enumerate() {
                        let kb = chunk * 16 + g;
                        panel[kb * r * 4 + lm * 4..][..4].copy_from_slice(q);
                    }
                }
            }
        } else if row_pass && cols == 8 {
            done = k / 4 * 4;
        }
        for kk in done..k {
            let dst = &mut panel[(kk / 4) * r * 4 + kk % 4..];
            let row = kk * layout.row_stride + first;
            for lm in 0..cols {
                dst[lm * 4] =
                    quantize(x[row + lm * layout.col_stride], qs[p * r + lm], zp[p * r + lm]);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dequantize_rows<T: DynQuantElem>(
    tmp: &[i32],
    tmp_stride: usize,
    rows: Rows,
    cols: Cols,
    y: &mut [T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    m: usize,
) {
    for mi in 0..m {
        T::dequantize_row(
            &tmp[mi * tmp_stride..][..nc],
            &mut y[mi * layout.row_stride + n0..][..nc],
            rows.row(mi),
            cols,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize<T: DynQuantElem>(
    tmp: &[i32],
    rows: Rows,
    cols: Cols,
    y: &mut [T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    m: usize,
) {
    if layout.row_stride == 1 {
        for j in 0..nc {
            let dst = &mut y[(n0 + j) * layout.col_stride..][..m];
            let col = ColTerms { sx: cols.sx[j], c1: cols.c1[j], c2: cols.c2[j] };
            T::dequantize_col(&tmp[j * m..][..m], dst, rows, 0, col);
        }
    } else if layout.col_stride == 1 {
        T::dequantize_row_major(tmp, rows, cols, y, layout.row_stride, n0, nc, m);
    } else {
        for mi in 0..m {
            for j in 0..nc {
                y[mi * layout.row_stride + (n0 + j) * layout.col_stride] =
                    T::from_f32(rows.at(cols, mi, j, tmp[j * m + mi]));
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn reference(
        w: &[i8],
        scale: &[f32],
        offset: Option<&[f32]>,
        bias: &[f32],
        x: &[f32],
        xl: MatrixLayout,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let mut y = vec![0f32; m * n];
        for c in 0..n {
            let col: Vec<f32> = (0..k).map(|r| x[r * xl.row_stride + c * xl.col_stride]).collect();
            let mut lo = col.iter().cloned().fold(f32::INFINITY, f32::min);
            let mut hi = col.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if lo == hi {
                (lo, hi) = (lo.min(0.0), hi.max(0.0));
            }
            let qs = 255.0 / (hi - lo);
            let zp = (-lo * qs).round() - 128.0;
            let sx = (hi - lo) / 255.0;
            for mi in 0..m {
                let q = |r: usize| quantize(col[r], qs, zp) as i32 - zp as i32;
                let acc: i32 = (0..k).map(|r| w[mi * k + r] as i32 * q(r)).sum();
                let sum: i32 = (0..k).map(q).sum();
                let off = offset.map_or(0.0, |o| o[mi] * sum as f32);
                y[mi * n + c] = (acc as f32 * scale[mi] + off) * sx + bias[mi];
            }
        }
        y
    }

    fn check(
        m: usize,
        k: usize,
        n: usize,
        x_transposed: bool,
        y_transposed: bool,
        with_offset: bool,
    ) {
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
        let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
        let x: Vec<f32> = (0..k * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
        let xl = if x_transposed {
            MatrixLayout { row_stride: 1, col_stride: k }
        } else {
            MatrixLayout { row_stride: n, col_stride: 1 }
        };
        let yl = if y_transposed {
            MatrixLayout { row_stride: 1, col_stride: m }
        } else {
            MatrixLayout { row_stride: n, col_stride: 1 }
        };
        let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
        let expected =
            reference(&w, &scale, with_offset.then_some(&offset[..]), &bias, &x, xl, m, k, n);
        for kernel in DynQuantGemm::kernel_names() {
            let mut gemm = DynQuantGemm::with_kernel(
                &w,
                m,
                k,
                scale.clone(),
                Some(bias.clone()),
                Some(&kernel),
            )
            .unwrap();
            if with_offset {
                gemm = gemm.with_offset(offset.clone()).unwrap();
            }
            let mut y = vec![0f32; m * n];
            gemm.run(&mut DynQuantScratch::default(), &x, xl, n, &mut y, yl).unwrap();
            compare(&y, &expected, yl, m, n, k, &kernel);
        }
    }

    fn compare(
        y: &[f32],
        expected: &[f32],
        yl: MatrixLayout,
        m: usize,
        n: usize,
        k: usize,
        kernel: &str,
    ) {
        for mi in 0..m {
            for c in 0..n {
                let got = y[mi * yl.row_stride + c * yl.col_stride];
                let want = expected[mi * n + c];
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{} m={m} k={k} n={n} [{mi},{c}] {got} != {want}",
                    kernel
                );
            }
        }
    }

    #[test]
    fn f16_matches_f32() {
        for (m, k, n) in [(13, 7, 19), (96, 48, 300), (160, 320, 618)] {
            let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
            let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
            let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
            let x: Vec<f16> = (0..k * n)
                .map(|i| f16::from_f32(((i * 53 + 7) % 201) as f32 / 40.0 - 2.5))
                .collect();
            let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
            let gemm = DynQuantGemm::new(&w, m, k, scale, Some(bias))
                .unwrap()
                .with_offset(offset)
                .unwrap();
            let rm = |c| MatrixLayout { row_stride: c, col_stride: 1 };
            let cm = |r| MatrixLayout { row_stride: 1, col_stride: r };
            for (xl, yl) in [(rm(n), rm(n)), (cm(k), cm(m)), (cm(k), rm(n)), (rm(n), cm(m))] {
                let mut want = vec![0f32; m * n];
                let mut scratch = DynQuantScratch::default();
                gemm.run(&mut scratch, &xf, xl, n, &mut want, yl).unwrap();
                let mut got = vec![f16::ZERO; m * n];
                gemm.run(&mut scratch, &x, xl, n, &mut got, yl).unwrap();
                for (g, w) in got.iter().zip(&want) {
                    assert!((g.to_f32() - w).abs() <= 2e-3 * w.abs().max(1.0), "{g} != {w}");
                }
            }
        }
    }

    #[test]
    fn matches_reference() {
        for (m, k, n) in [(1, 1, 1), (8, 4, 8), (13, 7, 19), (96, 48, 300), (40, 160, 1)] {
            for xt in [false, true] {
                for yt in [false, true] {
                    check(m, k, n, xt, yt, false);
                    check(m, k, n, xt, yt, true);
                }
            }
        }
    }
}
