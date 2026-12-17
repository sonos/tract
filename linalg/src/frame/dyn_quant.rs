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

#[cfg(target_arch = "aarch64")]
#[path = "lean_dq.rs"]
pub mod lean;

#[cfg(not(target_arch = "aarch64"))]
pub mod lean {
    use super::DynQuantElem;
    pub trait LeanStore: DynQuantElem {}
    impl LeanStore for f32 {}
    impl LeanStore for f16 {}
}

/// Activation applied to the dequantised output inside a [`DynQuantGemm`] run.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum PostAct {
    #[default]
    None,
    /// `x * clamp(x + 3, 0, 6) / 6`.
    HardSwish,
    /// `clamp(x * alpha + beta, lo, hi)`.
    HardSigmoid { alpha: f32, beta: f32, lo: f32, hi: f32 },
}

/// Binary operation combining the dequantised output with a second operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PostBin {
    #[default]
    None,
    Add,
    Mul,
}

/// Element-wise epilogue of a [`DynQuantGemm::run`] call, applied to the f32 dequantised values
/// before they are rounded to the output element type. `row_scale` and `row_shift` have one entry
/// per output row; `other` holds the second operand at the same memory offsets as the output.
#[derive(Clone, Copy, Debug)]
pub struct PostOp<'a, T> {
    pub row_scale: Option<&'a [f32]>,
    pub row_shift: Option<&'a [f32]>,
    pub act: PostAct,
    pub bin: PostBin,
    pub other: Option<&'a [T]>,
}

impl<T> Default for PostOp<'_, T> {
    fn default() -> Self {
        PostOp {
            row_scale: None,
            row_shift: None,
            act: PostAct::None,
            bin: PostBin::None,
            other: None,
        }
    }
}

impl<T> PostOp<'_, T> {
    pub fn is_none(&self) -> bool {
        self.row_scale.is_none()
            && self.row_shift.is_none()
            && self.act == PostAct::None
            && self.bin == PostBin::None
    }
}

#[inline(always)]
fn apply_post_scalar<T: DynQuantElem>(
    mut v: f32,
    row: usize,
    idx: usize,
    post: &PostOp<'_, T>,
) -> f32 {
    if let Some(scale) = post.row_scale {
        v *= scale[row];
    }
    if let Some(shift) = post.row_shift {
        v += shift[row];
    }
    match post.act {
        PostAct::None => {}
        PostAct::HardSwish => {
            let r = (v + 3.0).clamp(0.0, 6.0);
            v = v * r * (1.0 / 6.0);
        }
        PostAct::HardSigmoid { alpha, beta, lo, hi } => {
            v = (v * alpha + beta).clamp(lo, hi);
        }
    }
    if let Some(other) = post.other {
        let o = other[idx].to_f32();
        match post.bin {
            PostBin::None => {}
            PostBin::Add => v += o,
            PostBin::Mul => v *= o,
        }
    }
    v
}

/// A float type [`DynQuantGemm::run`] reads activations from and writes results to.
pub trait DynQuantElem: Copy {
    /// Whether row-major packing ranges and packs 16-column groups together.
    const PANEL_ROW_PACK: bool = true;

    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;

    #[cfg(target_arch = "aarch64")]
    unsafe fn load4_f32(ptr: *const Self) -> std::arch::aarch64::float32x4_t;
    #[cfg(target_arch = "aarch64")]
    unsafe fn load8_f32(
        ptr: *const Self,
    ) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t);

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
        post: &PostOp<'_, Self>,
    ) {
        dequantize_row_major_scalar(tmp, rows, cols, y, row_stride, n0, nc, m, post)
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

    /// `dst[j] = dequantize(src[j])` for one output row; `post.row_scale`, `post.row_shift` and
    /// `post.other` are already sliced to this row.
    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        row: RowParams,
        cols: Cols,
        post: &PostOp<'_, Self>,
    ) {
        let mut tmp = [0f32; MAX_BLOCK];
        let tmp = &mut tmp[..dst.len()];
        dequantize_f32(tmp, src, row, cols);
        if post.is_none() {
            Self::from_f32_slice(tmp, dst);
        } else {
            for (j, (d, &v)) in dst.iter_mut().zip(tmp.iter()).enumerate() {
                *d = Self::from_f32(apply_post_scalar(v, 0, j, post));
            }
        }
    }

    /// `dst[i] = dequantize(src[i])` for rows `from..` of one output column.
    fn dequantize_col(
        src: &[i32],
        dst: &mut [Self],
        rows: Rows,
        from: usize,
        col: ColTerms,
        post: &PostOp<'_, Self>,
    ) {
        let mut tmp = [0f32; MAX_BLOCK];
        for (off, (src, dst)) in src.chunks(MAX_BLOCK).zip(dst.chunks_mut(MAX_BLOCK)).enumerate() {
            let tmp = &mut tmp[..dst.len()];
            dequantize_f32_col(tmp, src, rows, from + off * MAX_BLOCK, col);
            if post.is_none() {
                Self::from_f32_slice(tmp, dst);
            } else {
                for (i, (d, &v)) in dst.iter_mut().zip(tmp.iter()).enumerate() {
                    let mi = from + off * MAX_BLOCK + i;
                    *d = Self::from_f32(apply_post_scalar(v, mi, mi, post));
                }
            }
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

    /// Quantises eight columns of `k` rows starting at column `first` into a K4 panel.
    #[allow(clippy::too_many_arguments)]
    fn quantize_panel_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        for kb in 0..k / 4 {
            let row = |kr: usize| -> &[Self; 8] {
                x[(kb * 4 + kr) * row_stride + first..][..8].try_into().unwrap()
            };
            let dst: &mut [i8; 32] = (&mut panel[kb * 32..][..32]).try_into().unwrap();
            Self::quantize_4x8([row(0), row(1), row(2), row(3)], qs, zp, dst);
        }
    }
}

impl DynQuantElem for f32 {
    const PANEL_ROW_PACK: bool = false;

    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        row: RowParams,
        cols: Cols,
        post: &PostOp<'_, Self>,
    ) {
        dequantize_f32(dst, src, row, cols);
        if !post.is_none() {
            for (j, v) in dst.iter_mut().enumerate() {
                *v = apply_post_scalar(*v, 0, j, post);
            }
        }
    }

    fn dequantize_col(
        src: &[i32],
        dst: &mut [Self],
        rows: Rows,
        from: usize,
        col: ColTerms,
        post: &PostOp<'_, Self>,
    ) {
        dequantize_f32_col(dst, src, rows, from, col);
        if !post.is_none() {
            for (i, v) in dst.iter_mut().enumerate() {
                let mi = from + i;
                *v = apply_post_scalar(*v, mi, mi, post);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        row: RowParams,
        cols: Cols,
        post: &PostOp<'_, Self>,
    ) {
        neon::dequantize_row(src, dst, row, cols, post)
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn load4_f32(ptr: *const Self) -> std::arch::aarch64::float32x4_t {
        unsafe { std::arch::aarch64::vld1q_f32(ptr) }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn load8_f32(
        ptr: *const Self,
    ) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
        unsafe { (std::arch::aarch64::vld1q_f32(ptr), std::arch::aarch64::vld1q_f32(ptr.add(4))) }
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
        post: &PostOp<'_, Self>,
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
            post,
        );
        if nc8 < nc || m4 < m {
            dequantize_row_major_tail(tmp, rows, cols, y, row_stride, n0, nc, m, m4, nc8, post);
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

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    fn quantize_panel_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        neon::quantize_panel_8(x, row_stride, first, k, qs, zp, panel)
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

    #[inline(always)]
    unsafe fn dequant_at(
        src: &[i32],
        sx: &[f32],
        c1: &[f32],
        c2: &[f32],
        j: usize,
        row: super::RowParams,
        bias: float32x4_t,
    ) -> float32x4_t {
        unsafe {
            let f = vcvtq_f32_s32(vld1q_s32(src.as_ptr().add(j)));
            let a = vmulq_n_f32(vld1q_f32(sx.as_ptr().add(j)), row.scale);
            let b = vaddq_f32(
                vsubq_f32(
                    vmulq_n_f32(vld1q_f32(c1.as_ptr().add(j)), row.offset),
                    vmulq_n_f32(vld1q_f32(c2.as_ptr().add(j)), row.zero_term),
                ),
                bias,
            );
            vfmaq_f32(b, f, a)
        }
    }

    pub fn dequantize_row(
        src: &[i32],
        dst: &mut [f32],
        row: super::RowParams,
        cols: super::Cols,
        post: &super::PostOp<'_, f32>,
    ) {
        let n = dst.len().min(src.len());
        let (src, dst, sx, c1, c2) =
            (&src[..n], &mut dst[..n], &cols.sx[..n], &cols.c1[..n], &cols.c2[..n]);
        let plain = post.is_none();
        let hs_only = !plain
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::None
            && post.other.is_none()
            && post.act == super::PostAct::HardSwish;
        let add_only = !plain
            && post.act == super::PostAct::None
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::Add
            && post.other.is_some();
        let hs_add = !plain
            && post.act == super::PostAct::HardSwish
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::Add
            && post.other.is_some();
        let mut j = 0;
        unsafe {
            let bias = vdupq_n_f32(row.bias);
            if plain {
                while j + 4 <= n {
                    let out = dequant_at(src, sx, c1, c2, j, row, bias);
                    vst1q_f32(dst.as_mut_ptr().add(j), out);
                    j += 4;
                }
            } else if hs_only {
                while j + 4 <= n {
                    let out = hardswish_vec4(dequant_at(src, sx, c1, c2, j, row, bias));
                    vst1q_f32(dst.as_mut_ptr().add(j), out);
                    j += 4;
                }
            } else if add_only {
                let other = post.other.unwrap();
                while j + 4 <= n {
                    let out = dequant_at(src, sx, c1, c2, j, row, bias);
                    let o = vld1q_f32(other.as_ptr().add(j));
                    vst1q_f32(dst.as_mut_ptr().add(j), vaddq_f32(out, o));
                    j += 4;
                }
            } else if hs_add {
                let other = post.other.unwrap();
                while j + 4 <= n {
                    let out = hardswish_vec4(dequant_at(src, sx, c1, c2, j, row, bias));
                    let o = vld1q_f32(other.as_ptr().add(j));
                    vst1q_f32(dst.as_mut_ptr().add(j), vaddq_f32(out, o));
                    j += 4;
                }
            } else {
                while j + 4 <= n {
                    let out =
                        apply_post_vec4(dequant_at(src, sx, c1, c2, j, row, bias), 0, j, post);
                    vst1q_f32(dst.as_mut_ptr().add(j), out);
                    j += 4;
                }
            }
        }
        for j in j..n {
            let v = src[j] as f32 * (row.scale * sx[j])
                + (row.offset * c1[j] - row.zero_term * c2[j])
                + row.bias;
            dst[j] = if plain { v } else { super::apply_post_scalar(v, 0, j, post) };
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
        post: &super::PostOp<'_, f32>,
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
                        let mut out_lo = dequant_4(
                            lo,
                            sx_lo,
                            c1_lo,
                            c2_lo,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let mut out_hi = dequant_4(
                            hi,
                            sx_hi,
                            c1_hi,
                            c2_hi,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let idx = mr * row_stride + n0 + j;
                        if !post.is_none() {
                            out_lo = apply_post_vec4(out_lo, mr, idx, post);
                            out_hi = apply_post_vec4(out_hi, mr, idx + 4, post);
                        }
                        let dst = y.as_mut_ptr().add(idx);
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
    unsafe fn quantize_4x8_vec(
        rows: [&[f32; 8]; 4],
        inv: (float32x4_t, float32x4_t),
        zero: (float32x4_t, float32x4_t),
        dst: &mut [i8; 32],
    ) {
        unsafe {
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv, zero),
                quantize_8_vec(rows[1], inv, zero),
                quantize_8_vec(rows[2], inv, zero),
                quantize_8_vec(rows[3], inv, zero),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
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
            quantize_4x8_vec(rows, inv, zero, dst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_panel_8(
        x: &[f32],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        unsafe {
            let inv = (vld1q_f32(qs.as_ptr()), vld1q_f32(qs.as_ptr().add(4)));
            let zero = (vld1q_f32(zp.as_ptr()), vld1q_f32(zp.as_ptr().add(4)));
            for kb in 0..k / 4 {
                let row = |kr: usize| -> &[f32; 8] {
                    x[(kb * 4 + kr) * row_stride + first..][..8].try_into().unwrap()
                };
                let dst: &mut [i8; 32] = (&mut panel[kb * 32..][..32]).try_into().unwrap();
                quantize_4x8_vec([row(0), row(1), row(2), row(3)], inv, zero, dst);
            }
        }
    }

    #[inline(always)]
    pub unsafe fn hardswish_vec4(v: float32x4_t) -> float32x4_t {
        unsafe {
            let r = vminq_f32(
                vmaxq_f32(vaddq_f32(v, vdupq_n_f32(3.0)), vdupq_n_f32(0.0)),
                vdupq_n_f32(6.0),
            );
            vmulq_f32(vmulq_f32(v, r), vdupq_n_f32(1.0 / 6.0))
        }
    }

    #[inline(always)]
    pub unsafe fn apply_post_vec4<T: super::DynQuantElem>(
        mut v: float32x4_t,
        row: usize,
        idx: usize,
        post: &super::PostOp<'_, T>,
    ) -> float32x4_t {
        unsafe {
            if let Some(scale) = post.row_scale {
                v = vmulq_n_f32(v, scale[row]);
            }
            if let Some(shift) = post.row_shift {
                v = vaddq_f32(v, vdupq_n_f32(shift[row]));
            }
            match post.act {
                super::PostAct::None => {}
                super::PostAct::HardSwish => {
                    v = hardswish_vec4(v);
                }
                super::PostAct::HardSigmoid { alpha, beta, lo, hi } => {
                    v = vminq_f32(
                        vmaxq_f32(
                            vaddq_f32(vmulq_n_f32(v, alpha), vdupq_n_f32(beta)),
                            vdupq_n_f32(lo),
                        ),
                        vdupq_n_f32(hi),
                    );
                }
            }
            if let Some(other) = post.other {
                let o = T::load4_f32(other.as_ptr().add(idx));
                match post.bin {
                    super::PostBin::None => {}
                    super::PostBin::Add => v = vaddq_f32(v, o),
                    super::PostBin::Mul => v = vmulq_f32(v, o),
                }
            }
            v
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
    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        row: RowParams,
        cols: Cols,
        post: &PostOp<'_, Self>,
    ) {
        neon_f16::dequantize_row(src, dst, row, cols, post)
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn load4_f32(ptr: *const Self) -> std::arch::aarch64::float32x4_t {
        unsafe {
            let v = std::arch::aarch64::vcombine_u16(
                std::arch::aarch64::vld1_u16(ptr as *const u16),
                std::arch::aarch64::vdup_n_u16(0),
            );
            neon_f16::widen(v).0
        }
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn load8_f32(
        ptr: *const Self,
    ) -> (std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t) {
        unsafe { neon_f16::widen(std::arch::aarch64::vld1q_u16(ptr as *const u16)) }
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
        post: &PostOp<'_, Self>,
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
            post,
        );
        if nc8 < nc || m4 < m {
            dequantize_row_major_tail(tmp, rows, cols, y, row_stride, n0, nc, m, m4, nc8, post);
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

    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    fn quantize_panel_8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        neon_f16::quantize_panel_8(x, row_stride, first, k, qs, zp, panel)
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
    pub(super) unsafe fn widen(v: uint16x8_t) -> (float32x4_t, float32x4_t) {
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

    #[inline(always)]
    unsafe fn quantize_4x8_vec(
        rows: [&[f16; 8]; 4],
        inv: (float32x4_t, float32x4_t),
        zero: (float32x4_t, float32x4_t),
        dst: &mut [i8; 32],
    ) {
        unsafe {
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv, zero),
                quantize_8_vec(rows[1], inv, zero),
                quantize_8_vec(rows[2], inv, zero),
                quantize_8_vec(rows[3], inv, zero),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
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
            quantize_4x8_vec(rows, inv, zero, dst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn quantize_panel_8(
        x: &[f16],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        unsafe {
            let inv = (vld1q_f32(qs.as_ptr()), vld1q_f32(qs.as_ptr().add(4)));
            let zero = (vld1q_f32(zp.as_ptr()), vld1q_f32(zp.as_ptr().add(4)));
            let blocks = k / 4;
            let mut kb = 0;
            while kb + 2 <= blocks {
                let row = |r: usize, kr: usize| -> &[f16; 8] {
                    x[(r * 4 + kr) * row_stride + first..][..8].try_into().unwrap()
                };
                let (d0, d1) = panel[kb * 32..][..64].split_at_mut(32);
                quantize_4x8_vec(
                    [row(kb, 0), row(kb, 1), row(kb, 2), row(kb, 3)],
                    inv,
                    zero,
                    d0.try_into().unwrap(),
                );
                quantize_4x8_vec(
                    [row(kb + 1, 0), row(kb + 1, 1), row(kb + 1, 2), row(kb + 1, 3)],
                    inv,
                    zero,
                    d1.try_into().unwrap(),
                );
                kb += 2;
            }
            if kb < blocks {
                let row = |kr: usize| -> &[f16; 8] {
                    x[(kb * 4 + kr) * row_stride + first..][..8].try_into().unwrap()
                };
                let dst: &mut [i8; 32] = (&mut panel[kb * 32..][..32]).try_into().unwrap();
                quantize_4x8_vec([row(0), row(1), row(2), row(3)], inv, zero, dst);
            }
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

    #[target_feature(enable = "fp16")]
    unsafe fn min_max_16_fp16(
        x: &[f16],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: *mut f32,
        hi: *mut f32,
    ) {
        unsafe {
            let mut l0 = vdupq_n_u16(0x7c00);
            let mut l1 = vdupq_n_u16(0x7c00);
            let mut h0 = vdupq_n_u16(0xfc00);
            let mut h1 = vdupq_n_u16(0xfc00);
            for r in 0..k {
                let p = x.as_ptr().add(r * row_stride + first) as *const u16;
                let a = vld1q_u16(p);
                let b = vld1q_u16(p.add(8));
                asm!(
                    "fmin {l0:v}.8h, {l0:v}.8h, {a:v}.8h",
                    "fmin {l1:v}.8h, {l1:v}.8h, {b:v}.8h",
                    "fmax {h0:v}.8h, {h0:v}.8h, {a:v}.8h",
                    "fmax {h1:v}.8h, {h1:v}.8h, {b:v}.8h",
                    l0 = inout(vreg) l0,
                    l1 = inout(vreg) l1,
                    h0 = inout(vreg) h0,
                    h1 = inout(vreg) h1,
                    a = in(vreg) a,
                    b = in(vreg) b,
                    options(pure, nomem, nostack),
                );
            }
            let (a0, a1) = widen(l0);
            let (b0, b1) = widen(l1);
            let (c0, c1) = widen(h0);
            let (d0, d1) = widen(h1);
            vst1q_f32(lo, a0);
            vst1q_f32(lo.add(4), a1);
            vst1q_f32(lo.add(8), b0);
            vst1q_f32(lo.add(12), b1);
            vst1q_f32(hi, c0);
            vst1q_f32(hi.add(4), c1);
            vst1q_f32(hi.add(8), d0);
            vst1q_f32(hi.add(12), d1);
        }
    }

    #[target_feature(enable = "fp16")]
    unsafe fn min_max_8_fp16(
        x: &[f16],
        row_stride: usize,
        first: usize,
        k: usize,
    ) -> (uint16x8_t, uint16x8_t) {
        unsafe {
            let mut l = vdupq_n_u16(0x7c00);
            let mut h = vdupq_n_u16(0xfc00);
            for r in 0..k {
                let a = vld1q_u16(x.as_ptr().add(r * row_stride + first) as *const u16);
                asm!(
                    "fmin {l:v}.8h, {l:v}.8h, {a:v}.8h",
                    "fmax {h:v}.8h, {h:v}.8h, {a:v}.8h",
                    l = inout(vreg) l,
                    h = inout(vreg) h,
                    a = in(vreg) a,
                    options(pure, nomem, nostack),
                );
            }
            (l, h)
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
        let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
        let mut j = 0;
        while j + 16 <= n {
            if fp16 {
                unsafe {
                    min_max_16_fp16(
                        x,
                        row_stride,
                        first + j,
                        k,
                        lo.as_mut_ptr().add(j),
                        hi.as_mut_ptr().add(j),
                    );
                }
            } else {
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
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe {
                let (l, h) = min_max_8_fp16(x, row_stride, first, k);
                let (a, b) = widen(l);
                let (c, d) = widen(h);
                vst1q_f32(lo.as_mut_ptr(), a);
                vst1q_f32(lo.as_mut_ptr().add(4), b);
                vst1q_f32(hi.as_mut_ptr(), c);
                vst1q_f32(hi.as_mut_ptr().add(4), d);
            }
        } else {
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
        }
        (lo, hi)
    }

    #[target_feature(enable = "fp16")]
    unsafe fn min_max_slice_fp16(xs: &[f16]) -> (f32, f32) {
        unsafe {
            let (chunks, remainder) = xs.as_chunks::<8>();
            let mut l = [vdupq_n_u16(0x7c00); 4];
            let mut h = [vdupq_n_u16(0xfc00); 4];
            let mut i = 0;
            while i + 4 <= chunks.len() {
                let p = chunks.as_ptr().add(i) as *const u16;
                let (a, b, c, d) =
                    (vld1q_u16(p), vld1q_u16(p.add(8)), vld1q_u16(p.add(16)), vld1q_u16(p.add(24)));
                asm!(
                    "fmin {l0:v}.8h, {l0:v}.8h, {a:v}.8h",
                    "fmin {l1:v}.8h, {l1:v}.8h, {b:v}.8h",
                    "fmin {l2:v}.8h, {l2:v}.8h, {c:v}.8h",
                    "fmin {l3:v}.8h, {l3:v}.8h, {d:v}.8h",
                    "fmax {h0:v}.8h, {h0:v}.8h, {a:v}.8h",
                    "fmax {h1:v}.8h, {h1:v}.8h, {b:v}.8h",
                    "fmax {h2:v}.8h, {h2:v}.8h, {c:v}.8h",
                    "fmax {h3:v}.8h, {h3:v}.8h, {d:v}.8h",
                    l0 = inout(vreg) l[0],
                    l1 = inout(vreg) l[1],
                    l2 = inout(vreg) l[2],
                    l3 = inout(vreg) l[3],
                    h0 = inout(vreg) h[0],
                    h1 = inout(vreg) h[1],
                    h2 = inout(vreg) h[2],
                    h3 = inout(vreg) h[3],
                    a = in(vreg) a,
                    b = in(vreg) b,
                    c = in(vreg) c,
                    d = in(vreg) d,
                    options(pure, nomem, nostack),
                );
                i += 4;
            }
            while i < chunks.len() {
                let a = vld1q_u16(chunks.as_ptr().add(i) as *const u16);
                asm!(
                    "fmin {l:v}.8h, {l:v}.8h, {a:v}.8h",
                    "fmax {h:v}.8h, {h:v}.8h, {a:v}.8h",
                    l = inout(vreg) l[0],
                    h = inout(vreg) h[0],
                    a = in(vreg) a,
                    options(pure, nomem, nostack),
                );
                i += 1;
            }
            asm!(
                "fmin {l0:v}.8h, {l0:v}.8h, {l1:v}.8h",
                "fmin {l2:v}.8h, {l2:v}.8h, {l3:v}.8h",
                "fmin {l0:v}.8h, {l0:v}.8h, {l2:v}.8h",
                "fmax {h0:v}.8h, {h0:v}.8h, {h1:v}.8h",
                "fmax {h2:v}.8h, {h2:v}.8h, {h3:v}.8h",
                "fmax {h0:v}.8h, {h0:v}.8h, {h2:v}.8h",
                l0 = inout(vreg) l[0],
                l1 = in(vreg) l[1],
                l2 = inout(vreg) l[2],
                l3 = in(vreg) l[3],
                h0 = inout(vreg) h[0],
                h1 = in(vreg) h[1],
                h2 = inout(vreg) h[2],
                h3 = in(vreg) h[3],
                options(pure, nomem, nostack),
            );
            let (la, lb) = widen(l[0]);
            let (ha, hb) = widen(h[0]);
            let mut lo = vminvq_f32(vminq_f32(la, lb));
            let mut hi = vmaxvq_f32(vmaxq_f32(ha, hb));
            for v in remainder {
                let v = v.to_f32();
                lo = lo.min(v);
                hi = hi.max(v);
            }
            (lo, hi)
        }
    }

    pub fn min_max_slice(xs: &[f16]) -> (f32, f32) {
        if std::arch::is_aarch64_feature_detected!("fp16") {
            return unsafe { min_max_slice_fp16(xs) };
        }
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

    #[inline(always)]
    unsafe fn dequant_8_at(
        src: &[i32],
        sx: &[f32],
        c1: &[f32],
        c2: &[f32],
        j: usize,
        row: super::RowParams,
    ) -> (float32x4_t, float32x4_t) {
        unsafe {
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
            (lo, hi)
        }
    }

    fn has_fp16() -> bool {
        std::arch::is_aarch64_feature_detected!("fp16")
    }

    /// In-place f16 HardSwish over a row with the fp16 arithmetic extension: `x * clamp(x + 3, 0, 6) / 6`
    /// in f16, matching the standalone f16 `HardSwish` op.
    #[target_feature(enable = "fp16")]
    pub unsafe fn hardswish_f16_slice(buf: &mut [f16]) {
        let chunks = buf.len() / 8;
        if chunks > 0 {
            unsafe {
                let mut ptr = buf.as_mut_ptr() as *mut u16;
                let mut len = chunks;
                asm!(
                    "dup v0.8h, {three:v}.h[0]",
                    "dup v1.8h, {six:v}.h[0]",
                    "dup v2.8h, {inv6:v}.h[0]",
                    "movi v3.8h, #0",
                    "2:",
                    "ldr q4, [{ptr}]",
                    "fadd v6.8h, v4.8h, v0.8h",
                    "fmin v6.8h, v6.8h, v1.8h",
                    "fmax v6.8h, v6.8h, v3.8h",
                    "fmul v6.8h, v6.8h, v2.8h",
                    "fmul v6.8h, v6.8h, v4.8h",
                    "str q6, [{ptr}], #16",
                    "subs {len}, {len}, #1",
                    "bne 2b",
                    three = in(vreg) f16::from_f32(3.0).to_bits(),
                    six = in(vreg) f16::from_f32(6.0).to_bits(),
                    inv6 = in(vreg) f16::from_f32(1.0 / 6.0).to_bits(),
                    len = inout(reg) len => _,
                    ptr = inout(reg) ptr => _,
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    out("v3") _,
                    out("q4") _,
                    out("q6") _,
                );
            }
        }
        let three = f16::from_f32(3.0);
        let six = f16::from_f32(6.0);
        let inv6 = f16::from_f32(1.0 / 6.0);
        for v in &mut buf[chunks * 8..] {
            let relu6 = ((*v + three).min(six)).max(f16::ZERO);
            *v *= relu6 * inv6;
        }
    }

    /// In-place f16 addition `dst[i] += other[i]` in f16 arithmetic.
    #[target_feature(enable = "fp16")]
    pub unsafe fn add_f16_slice(dst: &mut [f16], other: &[f16]) {
        let n = dst.len().min(other.len());
        let chunks = n / 8;
        if chunks > 0 {
            unsafe {
                let mut p = dst.as_mut_ptr() as *mut u16;
                let mut q = other.as_ptr() as *const u16;
                let mut len = chunks;
                asm!(
                    "2:",
                    "ldr q4, [{p}]",
                    "ldr q5, [{q}]",
                    "fadd v4.8h, v4.8h, v5.8h",
                    "str q4, [{p}], #16",
                    "add {q}, {q}, #16",
                    "subs {len}, {len}, #1",
                    "bne 2b",
                    p = inout(reg) p => _,
                    q = inout(reg) q => _,
                    len = inout(reg) len => _,
                    out("q4") _,
                    out("q5") _,
                );
            }
        }
        for (d, &o) in dst[chunks * 8..n].iter_mut().zip(&other[chunks * 8..n]) {
            *d = *d + o;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dequantize_row(
        src: &[i32],
        dst: &mut [f16],
        row: super::RowParams,
        cols: super::Cols,
        post: &super::PostOp<'_, f16>,
    ) {
        let n = dst.len().min(src.len());
        let (src, dst, sx, c1, c2) =
            (&src[..n], &mut dst[..n], &cols.sx[..n], &cols.c1[..n], &cols.c2[..n]);
        let plain = post.is_none();
        let hs_only = !plain
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::None
            && post.other.is_none()
            && post.act == super::PostAct::HardSwish;
        let add_only = !plain
            && post.act == super::PostAct::None
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::Add
            && post.other.is_some();
        let hs_add = !plain
            && post.act == super::PostAct::HardSwish
            && post.row_scale.is_none()
            && post.row_shift.is_none()
            && post.bin == super::PostBin::Add
            && post.other.is_some();
        let native = has_fp16();
        let native_hs = hs_only && native;
        let native_add = add_only && native;
        let native_combo = hs_add && native;
        let mut j = 0;
        unsafe {
            if plain || native_hs || native_add || native_combo {
                while j + 8 <= n {
                    let (lo, hi) = dequant_8_at(src, sx, c1, c2, j, row);
                    vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                    j += 8;
                }
            } else if hs_only {
                while j + 8 <= n {
                    let (lo, hi) = dequant_8_at(src, sx, c1, c2, j, row);
                    let lo = super::neon::hardswish_vec4(lo);
                    let hi = super::neon::hardswish_vec4(hi);
                    vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                    j += 8;
                }
            } else if add_only {
                let other = post.other.unwrap();
                while j + 8 <= n {
                    let (lo, hi) = dequant_8_at(src, sx, c1, c2, j, row);
                    let (o0, o1) = <f16 as super::DynQuantElem>::load8_f32(other.as_ptr().add(j));
                    let lo = vaddq_f32(lo, o0);
                    let hi = vaddq_f32(hi, o1);
                    vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                    j += 8;
                }
            } else if hs_add {
                let other = post.other.unwrap();
                while j + 8 <= n {
                    let (lo, hi) = dequant_8_at(src, sx, c1, c2, j, row);
                    let lo = super::neon::hardswish_vec4(lo);
                    let hi = super::neon::hardswish_vec4(hi);
                    let (o0, o1) = <f16 as super::DynQuantElem>::load8_f32(other.as_ptr().add(j));
                    let lo = vaddq_f32(lo, o0);
                    let hi = vaddq_f32(hi, o1);
                    vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                    j += 8;
                }
            } else {
                while j + 8 <= n {
                    let (lo, hi) = dequant_8_at(src, sx, c1, c2, j, row);
                    let lo = super::neon::apply_post_vec4(lo, 0, j, post);
                    let hi = super::neon::apply_post_vec4(hi, 0, j + 4, post);
                    vst1q_u16(dst.as_mut_ptr().add(j) as *mut u16, narrow(lo, hi));
                    j += 8;
                }
            }
        }
        let scalar_post = !plain && !native_hs && !native_add && !native_combo;
        for j in j..n {
            let v = src[j] as f32 * (row.scale * sx[j])
                + (row.offset * c1[j] - row.zero_term * c2[j])
                + row.bias;
            let v = if scalar_post { super::apply_post_scalar(v, 0, j, post) } else { v };
            dst[j] = f16::from_f32(v);
        }
        if native_hs {
            unsafe { hardswish_f16_slice(dst) };
        } else if native_add {
            unsafe { add_f16_slice(dst, &post.other.unwrap()[..n]) };
        } else if native_combo {
            unsafe { hardswish_f16_slice(dst) };
            unsafe { add_f16_slice(dst, &post.other.unwrap()[..n]) };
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
        post: &super::PostOp<'_, f16>,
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
                        let mut out_lo = super::neon::dequant_4(
                            lo,
                            sx_lo,
                            c1_lo,
                            c2_lo,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let mut out_hi = super::neon::dequant_4(
                            hi,
                            sx_hi,
                            c1_hi,
                            c2_hi,
                            scale[mr],
                            offset[mr],
                            zero_term[mr],
                            bias[mr],
                        );
                        let idx = mr * row_stride + n0 + j;
                        if !post.is_none() {
                            out_lo = super::neon::apply_post_vec4(out_lo, mr, idx, post);
                            out_hi = super::neon::apply_post_vec4(out_hi, mr, idx + 4, post);
                        }
                        let dst = y.as_mut_ptr().add(idx);
                        vst1q_u16(dst as *mut u16, narrow(out_lo, out_hi));
                    }
                }
            }
        }
    }
}

const TMP_BYTES: usize = 256 << 10;
const MAX_BLOCK: usize = 256;

fn block_size(m: usize, nr: usize) -> usize {
    ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr)
}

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
    #[cfg(target_arch = "aarch64")]
    lean: Option<lean::LeanGemm>,
    #[cfg(target_arch = "aarch64")]
    lean_enabled: bool,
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
    mid: Vec<f32>,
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
        let zero_term: Vec<f32> = (0..m)
            .map(|i| scale[i] * weights[i * k..][..k].iter().map(|&q| q as i32).sum::<i32>() as f32)
            .collect();
        let bias = bias.unwrap_or_else(|| vec![0.0; m]);
        #[cfg(target_arch = "aarch64")]
        let lean = Some(lean::LeanGemm::new(weights, m, k, &scale, &zero_term, &bias)?);
        #[cfg(target_arch = "aarch64")]
        let lean_enabled = std::env::var_os("TRACT_DQL_LEGACY").is_none();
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
            bias,
            m,
            k,
            #[cfg(target_arch = "aarch64")]
            lean,
            #[cfg(target_arch = "aarch64")]
            lean_enabled,
        })
    }

    /// Makes row `i` of the weights `scale[i] * q + offset[i]`.
    pub fn with_offset(mut self, offset: Vec<f32>) -> TractResult<DynQuantGemm> {
        ensure!(offset.len() == self.m, "{} offsets for {} rows", offset.len(), self.m);
        self.offset = offset;
        self.has_offset = true;
        #[cfg(target_arch = "aarch64")]
        if let Some(l) = &mut self.lean {
            l.set_offset(&self.offset, true);
        }
        Ok(self)
    }

    /// Enables or disables the aarch64 fused SDOT path (enabled by default). The legacy
    /// path is kept for A/B benchmarking and non-aarch64 targets.
    pub fn with_lean(mut self, enabled: bool) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            self.lean_enabled = enabled;
        }
        let _ = enabled;
        self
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

    fn block_size(&self, swap: bool) -> usize {
        let nr = if swap { self.mmm.mr() } else { self.mmm.nr() };
        block_size(self.m, nr)
    }

    /// True when `next` can run directly on the f32 tile this gemm dequantises into.
    pub fn can_chain(&self, next: &DynQuantGemm) -> bool {
        self.mmm.name() == next.mmm.name()
            && self.mmm.mr() == next.mmm.mr()
            && self.mmm.nr() == next.mmm.nr()
            && self.weights_as_b.is_some() == next.weights_as_b.is_some()
            && self.m > 0
            && self.m == next.k()
    }

    /// Quantises and multiplies columns `n0_in..n0_in + nc` of `x` into `scratch.tmp`.
    #[allow(clippy::too_many_arguments)]
    fn compute_block<T: DynQuantElem>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n0_in: usize,
        nc: usize,
        block: usize,
        swap: bool,
    ) -> TractResult<()> {
        let (m, k) = (self.m, self.k);
        scratch.tmp.resize(block * m, 0);
        let packings = &self.mmm.packings()[self.packing];
        let packing_format = if swap { &packings.0 } else { &packings.1 };
        let k4 = packing_format.downcast_ref::<PackedI8K4>();
        if !unsafe { scratch.space.as_deref().is_some_and(|s| self.mmm.can_use_scratch_space(s)) } {
            scratch.space = Some(unsafe { self.mmm.allocate_scratch_space() });
        }
        let tile_stride = if swap { block } else { m };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, tile_stride as isize) };
        scratch.cols.begin(nc);
        let boxed;
        let b: &dyn MMMInputValue = if let Some(fmt) = k4 {
            let fits = scratch.packed.as_ref().is_some_and(|p| {
                p.fact.k == k
                    && p.fact.format.downcast_ref::<PackedI8K4>() == Some(fmt)
                    && p.packed.len() >= block.div_ceil(fmt.r) * p.panel_bytes
            });
            if !fits {
                scratch.packed = Some(empty_packed(fmt, k, block));
            }
            let packed = scratch.packed.as_mut().unwrap();
            pack_k4(packed, fmt, x, x_layout, n0_in, nc, k, &mut scratch.cols, 0)?;
            if self.has_offset {
                column_sums_k4(packed, fmt.r, nc, &mut scratch.col_sum);
                scratch.cols.set_sums(&scratch.col_sum, k);
            }
            packed
        } else {
            scratch.cols.measure_cols(x, x_layout, k, n0_in, 0, 0, nc);
            scratch.quantized.clear();
            scratch.quantized.resize(k * nc, 0);
            for kk in 0..k {
                for j in 0..nc {
                    scratch.quantized[kk * nc + j] = quantize(
                        x[kk * x_layout.row_stride + (n0_in + j) * x_layout.col_stride],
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
        let mut view = TensorViewMut::from_pod_bytes(DatumType::I32, tmp_bytes, &shape, &strides)?;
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dequantize_block<T: DynQuantElem>(
        &self,
        tmp: &[i32],
        col_terms: Cols<'_>,
        block: usize,
        swap: bool,
        nc: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
        n0_out: usize,
        post: &PostOp<'_, T>,
    ) {
        let m = self.m;
        if swap {
            dequantize_rows(tmp, block, self.rows(), col_terms, y, y_layout, n0_out, nc, m, post);
        } else {
            dequantize(&tmp[..nc * m], self.rows(), col_terms, y, y_layout, n0_out, nc, m, post);
        }
    }

    /// `x` is `k x n`, `y` is `m x n`, both float, laid out as described by their layouts.
    pub fn run<T: DynQuantElem + lean::LeanStore>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
    ) -> TractResult<()> {
        self.run_with_post(scratch, x, x_layout, n, y, y_layout, &PostOp::default())
    }

    /// Like [`Self::run`], applying `post` to the dequantised values before rounding them.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_post<T: DynQuantElem + lean::LeanStore>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
        post: &PostOp<'_, T>,
    ) -> TractResult<()> {
        let (m, k) = (self.m, self.k);
        if n == 0 {
            y.fill(T::from_f32(0.0));
            return Ok(());
        }
        ensure!(x_layout.last_index(k, n) < x.len(), "input too short for its layout");
        ensure!(y_layout.last_index(m, n) < y.len(), "output too short for its layout");
        #[cfg(target_arch = "aarch64")]
        if self.lean_enabled {
            if let Some(l) = &self.lean {
                if l.m == m
                    && l.k == k
                    && l.supports_layout::<T>(x_layout, y_layout, n)
                    && lean::post_supported(post)
                {
                    return l.run_with_post(scratch, x, x_layout, n, y, y_layout, post);
                }
            }
        }
        let swap = self.weights_as_b.is_some() && y_layout.col_stride == 1;
        let block = self.block_size(swap);
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            self.compute_block(scratch, x, x_layout, n0, nc, block, swap)?;
            let cols = scratch.cols.view(0, nc);
            self.dequantize_block(&scratch.tmp, cols, block, swap, nc, y, y_layout, n0, post);
        }
        Ok(())
    }

    /// Runs this gemm, applies `mid_act` to its f32 result, and feeds that tile directly to
    /// `next` without materialising the intermediate float tensor.
    #[allow(clippy::too_many_arguments)]
    pub fn run_chain<T: DynQuantElem + lean::LeanStore>(
        &self,
        next: &DynQuantGemm,
        scratch1: &mut DynQuantScratch,
        scratch2: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
        mid_act: PostAct,
        post: &PostOp<'_, T>,
    ) -> TractResult<()> {
        ensure!(self.can_chain(next), "gemms can not be chained");
        let (m1, k1) = (self.m, self.k);
        let m2 = next.m;
        if n == 0 {
            y.fill(T::from_f32(0.0));
            return Ok(());
        }
        ensure!(x_layout.last_index(k1, n) < x.len(), "input too short for its layout");
        ensure!(y_layout.last_index(m2, n) < y.len(), "output too short for its layout");
        #[cfg(target_arch = "aarch64")]
        if self.lean_enabled {
            if let (Some(l1), Some(l2)) = (&self.lean, &next.lean) {
                if l1.m == m1
                    && l1.k == k1
                    && l2.m == m2
                    && l2.k == next.k
                    && l1.m == next.k
                    && l1.supports_layout::<T>(x_layout, y_layout, n)
                    && matches!(mid_act, PostAct::None | PostAct::HardSwish)
                    && lean::post_supported(post)
                {
                    return l1.run_chain(
                        l2, scratch1, scratch2, x, x_layout, n, y, y_layout, mid_act, post,
                    );
                }
            }
        }
        let swap1 = self.weights_as_b.is_some();
        let swap2 = next.weights_as_b.is_some() && y_layout.col_stride == 1;
        let nr1 = if swap1 { self.mmm.mr() } else { self.mmm.nr() };
        let nr2 = if swap2 { next.mmm.mr() } else { next.mmm.nr() };
        ensure!(nr1 == nr2, "chained gemms use different block sizes");
        let block = block_size(m1, nr1).max(block_size(m2, nr1));
        let mid_layout = MatrixLayout { row_stride: block, col_stride: 1 };
        let post1 = PostOp::<T> { act: mid_act, ..Default::default() };
        let mid_len = block * m1;
        scratch1.mid.resize(mid_len, 0.0);
        let mid_bytes = mid_len * std::mem::size_of::<T>();
        ensure!(
            mid_bytes <= scratch1.mid.len() * std::mem::size_of::<f32>(),
            "mid scratch too small"
        );
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            self.compute_block(scratch1, x, x_layout, n0, nc, block, swap1)?;
            let cols1 = scratch1.cols.view(0, nc);
            let mid: &mut [T] = unsafe {
                std::slice::from_raw_parts_mut(scratch1.mid.as_mut_ptr() as *mut T, mid_len)
            };
            self.dequantize_block(
                &scratch1.tmp,
                cols1,
                block,
                swap1,
                nc,
                mid,
                mid_layout,
                0,
                &post1,
            );
            let mid: &[T] =
                unsafe { std::slice::from_raw_parts(scratch1.mid.as_ptr() as *const T, mid_len) };
            next.compute_block(scratch2, mid, mid_layout, 0, nc, block, swap2)?;
            let cols2 = scratch2.cols.view(0, nc);
            next.dequantize_block(&scratch2.tmp, cols2, block, swap2, nc, y, y_layout, n0, post);
        }
        Ok(())
    }

    /// Phase timing for the lean fused SDOT path (whole run, pack, derived gemm+epilogue).
    pub fn time_lean_phases<T: DynQuantElem + lean::LeanStore>(
        &self,
        x: &[T],
        x_layout: MatrixLayout,
        y_layout: MatrixLayout,
        n: usize,
        iters: usize,
    ) -> TractResult<Vec<(String, f64)>> {
        #[cfg(target_arch = "aarch64")]
        {
            if let Some(l) = &self.lean {
                if l.supports_layout::<T>(x_layout, y_layout, n) {
                    return l.time_phases(x, x_layout, y_layout, n, iters);
                }
            }
            bail!("lean path unavailable for this layout/target")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (x, x_layout, y_layout, n, iters);
            bail!("lean path requires aarch64")
        }
    }

    /// Mean nanoseconds per call of each phase of [`Self::run`] on a `k x n` activation matrix
    /// laid out with `n` contiguous, outputting `m x n` with `n` contiguous, plus a full-width
    /// product of the same operands on the platform kernel for reference.
    pub fn time_phases<T: DynQuantElem + lean::LeanStore>(
        &self,
        x: &[T],
        x_layout: MatrixLayout,
        y_layout: MatrixLayout,
        n: usize,
        iters: usize,
    ) -> TractResult<Vec<(String, f64)>> {
        use std::time::Instant;
        let (m, k) = (self.m, self.k);
        if n == 0 {
            return Ok(vec![]);
        }
        ensure!(x_layout.last_index(k, n) < x.len(), "input too short for its layout");
        let mut y = vec![T::from_f32(0.0); m * n];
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
        let swap = self.weights_as_b.is_some() && y_layout.col_stride == 1;
        let nr = if swap { self.mmm.mr() } else { self.mmm.nr() };
        let block = ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr);
        let mut blocks = vec![];
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            let mut packed = empty_packed(fmt, k, block);
            pack_k4(&mut packed, fmt, x, x_layout, n0, nc, k, &mut cols, n0)?;
            blocks.push((n0, nc, packed));
        }
        out.push((
            "range (blocked)".to_string(),
            mean(&mut || {
                for (n0, nc, _) in blocks.iter() {
                    cols.measure_cols(x, x_layout, k, *n0, *n0, 0, *nc);
                }
                Ok(())
            })?,
        ));
        out.push((
            "range+quantise+pack (blocked)".to_string(),
            mean(&mut || {
                for (n0, nc, packed) in blocks.iter_mut() {
                    pack_k4(packed, fmt, x, x_layout, *n0, *nc, k, &mut cols, *n0)?;
                    if self.has_offset {
                        column_sums_k4(packed, fmt.r, *nc, &mut scratch.col_sum);
                        cols.set_sums(&scratch.col_sum, k);
                    }
                }
                Ok(())
            })?,
        ));
        let mut tmp = vec![0i32; block * m];
        let mut space = unsafe { self.mmm.allocate_scratch_space() };
        let tile_stride = if swap { block } else { m };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, tile_stride as isize) };
        out.push((
            "kernel loop (blocked)".to_string(),
            mean(&mut || {
                for (_, nc, packed) in blocks.iter() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, block * m * 4)
                    };
                    let (shape, strides) = if swap {
                        ([m, *nc], [block as isize, 1])
                    } else {
                        ([*nc, m], [m as isize, 1])
                    };
                    let mut view =
                        TensorViewMut::from_pod_bytes(DatumType::I32, bytes, &shape, &strides)?;
                    let store = unsafe { store_spec.wrap(&mut view) };
                    let matmul = match &self.weights_as_b {
                        Some(weights) if swap => FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(packed),
                            b: AsInputValue::Borrowed(&**weights),
                            packing: self.packing,
                        },
                        _ => FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(&*self.weights),
                            b: AsInputValue::Borrowed(packed),
                            packing: self.packing,
                        },
                    };
                    let uops = [matmul, FusedSpec::Store(store)];
                    let (rows, cols) = if swap { (*nc, m) } else { (m, *nc) };
                    unsafe { self.mmm.run_with_scratch_space(rows, cols, &mut *space, &uops)? };
                }
                Ok(())
            })?,
        ));
        out.push((
            "dequantise (blocked)".to_string(),
            mean(&mut || {
                for (n0, nc, _) in blocks.iter() {
                    let (rows, view) = (self.rows(), cols.view(*n0, *nc));
                    if swap {
                        dequantize_rows(
                            &tmp,
                            block,
                            rows,
                            view,
                            &mut y,
                            y_layout,
                            *n0,
                            *nc,
                            m,
                            &PostOp::default(),
                        );
                    } else {
                        dequantize(
                            &tmp[..*nc * m],
                            rows,
                            view,
                            &mut y,
                            y_layout,
                            *n0,
                            *nc,
                            m,
                            &PostOp::default(),
                        );
                    }
                }
                Ok(())
            })?,
        ));
        out.push((
            "whole run".to_string(),
            mean(&mut || self.run(&mut scratch, x, x_layout, n, &mut y, y_layout))?,
        ));
        if x_layout.col_stride == 1 && x_layout.row_stride == n {
            let (xt, yt) = (
                MatrixLayout { row_stride: 1, col_stride: k },
                MatrixLayout { row_stride: 1, col_stride: m },
            );
            out.push((
                "whole run (columns contiguous in and out)".to_string(),
                mean(&mut || self.run(&mut scratch, x, xt, n, &mut y, yt))?,
            ));
        }
        if x_layout.col_stride == 1 && x_layout.row_stride == n {
            let q: Vec<i8> =
                (0..k * n).map(|i| quantize(x[i], cols.qs[i % n], cols.zp[i % n])).collect();
            let b_tensor = Tensor::from_shape(&[k, n], &q)?;
            let b_full = packings.1.prepare_one(&b_tensor, 0, 1)?;
            let stock_store = unsafe { self.mmm.c_from_data_and_strides(4, n as isize, 1) };
            let mut c = vec![0i32; m * n];
            out.push((
                "stock-style kernel (weights left, full n, [m][n] i32)".to_string(),
                mean(&mut || {
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, m * n * 4)
                    };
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
        }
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
    post: &PostOp<'_, T>,
) {
    for mi in 0..m {
        for j in 0..nc {
            let idx = mi * row_stride + n0 + j;
            let v = rows.at(cols, mi, j, tmp[j * m + mi]);
            y[idx] = T::from_f32(apply_post_scalar(v, mi, idx, post));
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
    post: &PostOp<'_, T>,
) {
    for mi in 0..m {
        let from = if mi < m4 { nc8 } else { 0 };
        for j in from..nc {
            let idx = mi * row_stride + n0 + j;
            let v = rows.at(cols, mi, j, tmp[j * m + mi]);
            y[idx] = T::from_f32(apply_post_scalar(v, mi, idx, post));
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

#[allow(clippy::too_many_arguments)]
fn pack_panel_8<T: DynQuantElem>(
    panel: &mut [i8],
    x: &[T],
    row_stride: usize,
    first: usize,
    k: usize,
    qs: &[f32],
    zp: &[f32],
) {
    let qs: &[f32; 8] = qs[..8].try_into().unwrap();
    let zp: &[f32; 8] = zp[..8].try_into().unwrap();
    T::quantize_panel_8(x, row_stride, first, k, qs, zp, panel);
    for kk in k / 4 * 4..k {
        let dst = &mut panel[(kk / 4) * 8 * 4 + kk % 4..];
        let row = kk * row_stride + first;
        for lm in 0..8 {
            dst[lm * 4] = quantize(x[row + lm], qs[lm], zp[lm]);
        }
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
    if r > 0 {
        let tail_cols = nc % r;
        let tail_k = k % 4;
        let panels = nc.div_ceil(r);
        if tail_cols != 0 {
            out[(panels - 1) * panel_bytes..used].fill(0);
        }
        if tail_k != 0 {
            let last_group = k / 4 * r * 4;
            for p in 0..panels {
                if tail_cols != 0 && p == panels - 1 {
                    continue;
                }
                let off = p * panel_bytes + last_group;
                out[off..off + r * 4].fill(0);
            }
        }
    }
    let row_pass = r == 8 && layout.col_stride == 1 && layout.row_stride != 1;
    if row_pass && !T::PANEL_ROW_PACK {
        cols.measure_cols(x, layout, k, n0, c0, 0, nc);
        let full_panels = nc / 8;
        for kb in 0..k / 4 {
            for p in 0..full_panels {
                let first = n0 + p * 8;
                let inv: &[f32; 8] = (&cols.qs[c0 + p * 8..][..8]).try_into().unwrap();
                let zero: &[f32; 8] = (&cols.zp[c0 + p * 8..][..8]).try_into().unwrap();
                let row = |kr: usize| -> &[T; 8] {
                    x[(kb * 4 + kr) * layout.row_stride + first..][..8].try_into().unwrap()
                };
                let dst: &mut [i8; 32] =
                    (&mut out[p * panel_bytes + kb * 32..][..32]).try_into().unwrap();
                T::quantize_4x8([row(0), row(1), row(2), row(3)], inv, zero, dst);
            }
        }
        for p in 0..nc.div_ceil(8) {
            let panel = &mut out[p * panel_bytes..][..panel_bytes];
            let cols_p = 8.min(nc - p * 8);
            let first = n0 + p * 8;
            let done = if cols_p == 8 { k / 4 * 4 } else { 0 };
            for kk in done..k {
                let dst = &mut panel[(kk / 4) * 8 * 4 + kk % 4..];
                let row = kk * layout.row_stride + first;
                for lm in 0..cols_p {
                    dst[lm * 4] =
                        quantize(x[row + lm], cols.qs[c0 + p * 8 + lm], cols.zp[c0 + p * 8 + lm]);
                }
            }
        }
        return Ok(());
    }
    if row_pass {
        let mut first_col = 0;
        while first_col + 16 <= nc {
            let idx = c0 + first_col;
            let mut lo = [0f32; 16];
            let mut hi = [0f32; 16];
            T::measure_rows(x, layout.row_stride, n0 + first_col, k, &mut lo, &mut hi);
            for j in 0..16 {
                cols.set_range(idx + j, lo[j], hi[j]);
            }
            let p0 = first_col / 8;
            for dp in 0..2 {
                let p = p0 + dp;
                let at = idx + dp * 8;
                pack_panel_8(
                    &mut out[p * panel_bytes..][..panel_bytes],
                    x,
                    layout.row_stride,
                    n0 + p * 8,
                    k,
                    &cols.qs[at..at + 8],
                    &cols.zp[at..at + 8],
                );
            }
            first_col += 16;
        }
        while first_col < nc {
            let p = first_col / 8;
            let cols_p = 8.min(nc - first_col);
            let idx = c0 + first_col;
            let panel = &mut out[p * panel_bytes..][..panel_bytes];
            if cols_p == 8 {
                let (lo, hi) = T::panel_min_max_8(x, layout.row_stride, n0 + first_col, k);
                for j in 0..8 {
                    cols.set_range(idx + j, lo[j], hi[j]);
                }
                pack_panel_8(
                    panel,
                    x,
                    layout.row_stride,
                    n0 + first_col,
                    k,
                    &cols.qs[idx..idx + 8],
                    &cols.zp[idx..idx + 8],
                );
            } else {
                cols.measure_cols(x, layout, k, n0 + first_col, idx, 0, cols_p);
                for kk in 0..k {
                    let dst = &mut panel[(kk / 4) * 8 * 4 + kk % 4..];
                    let row = kk * layout.row_stride + n0 + first_col;
                    for lm in 0..cols_p {
                        dst[lm * 4] = quantize(x[row + lm], cols.qs[idx + lm], cols.zp[idx + lm]);
                    }
                }
            }
            first_col += 8;
        }
        return Ok(());
    }
    cols.measure_cols(x, layout, k, n0, c0, 0, nc);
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
    post: &PostOp<'_, T>,
) {
    for mi in 0..m {
        let row_post = PostOp {
            row_scale: post.row_scale.map(|s| &s[mi..][..1]),
            row_shift: post.row_shift.map(|s| &s[mi..][..1]),
            act: post.act,
            bin: post.bin,
            other: post.other.map(|o| &o[mi * layout.row_stride + n0..]),
        };
        T::dequantize_row(
            &tmp[mi * tmp_stride..][..nc],
            &mut y[mi * layout.row_stride + n0..][..nc],
            rows.row(mi),
            cols,
            &row_post,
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
    post: &PostOp<'_, T>,
) {
    if layout.row_stride == 1 {
        for j in 0..nc {
            let base = (n0 + j) * layout.col_stride;
            let dst = &mut y[base..][..m];
            let col = ColTerms { sx: cols.sx[j], c1: cols.c1[j], c2: cols.c2[j] };
            let col_post = PostOp {
                row_scale: post.row_scale,
                row_shift: post.row_shift,
                act: post.act,
                bin: post.bin,
                other: post.other.map(|o| &o[base..]),
            };
            T::dequantize_col(&tmp[j * m..][..m], dst, rows, 0, col, &col_post);
        }
    } else if layout.col_stride == 1 {
        T::dequantize_row_major(tmp, rows, cols, y, layout.row_stride, n0, nc, m, post);
    } else {
        for mi in 0..m {
            for j in 0..nc {
                let idx = mi * layout.row_stride + (n0 + j) * layout.col_stride;
                let v = rows.at(cols, mi, j, tmp[j * m + mi]);
                y[idx] = T::from_f32(apply_post_scalar(v, mi, idx, post));
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[cfg(target_arch = "aarch64")]
    fn lean_bits<T: DynQuantElem>(v: &[T]) -> Vec<u32> {
        v.iter().map(|x| x.to_f32().to_bits()).collect()
    }

    /// The quantisation spec computed directly, per element: each column's range
    /// expanded to include zero when constant, parameters from the range as in
    /// [`ColParams::set_range`], `q = round_ties_even(x * qs + zp)` clamped to
    /// `[-128, 127]`, activations dequantised as `sx * (q - zp)`, weights as
    /// `scale * w + offset`, all summed in f64.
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
            let (mut lo, mut hi) = (
                col.iter().cloned().fold(f32::INFINITY, f32::min),
                col.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            );
            if lo == hi {
                lo = lo.min(0.0);
                hi = hi.max(0.0);
            }
            let (qs, zp, sx) = if hi > lo {
                let qs = 255.0 / (hi - lo);
                (qs, (-lo * qs).round() - 128.0, (hi - lo) / 255.0)
            } else {
                (0.0, 0.0, 0.0)
            };
            let deq: Vec<f64> = col
                .iter()
                .map(|&v| {
                    let q = (v * qs + zp) as f64;
                    let q = q.round_ties_even().clamp(-128.0, 127.0);
                    sx as f64 * (q - zp as f64)
                })
                .collect();
            for mi in 0..m {
                let off = offset.map_or(0.0, |o| o[mi] as f64);
                let sum: f64 =
                    (0..k).map(|r| (scale[mi] as f64 * w[mi * k + r] as f64 + off) * deq[r]).sum();
                y[mi * n + c] = (sum + bias[mi] as f64) as f32;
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

    #[test]
    fn hand_computed_cases() {
        let run1 = |w: &[i8], x: &[f32], bias: f32| {
            let (m, k, n) = (1usize, x.len(), 1usize);
            let gemm = DynQuantGemm::new(w, m, k, vec![1.0], Some(vec![bias])).unwrap();
            let mut y = vec![0f32; m * n];
            gemm.run(
                &mut DynQuantScratch::default(),
                x,
                MatrixLayout { row_stride: n, col_stride: 1 },
                n,
                &mut y,
                MatrixLayout { row_stride: n, col_stride: 1 },
            )
            .unwrap();
            y[0]
        };
        // Range [-128, 127]: qs = 1, zp = 0, sx = 1. Ties round to even: 0.5 -> 0,
        // 1.5 -> 2, 2.5 -> 2, so the three tapped outputs sum to 4, not 6.
        assert!((run1(&[0, 0, 1, 1, 1], &[-128.0, 127.0, 0.5, 1.5, 2.5], 0.0) - 4.0).abs() < 1e-4);
        // Constant column: the range expands to [0, 2] and dequantises back to 2.
        assert!((run1(&[1, 1, 1], &[2.0, 2.0, 2.0], 0.5) - 6.5).abs() < 1e-4);
        // All-zero column: empty range, only the bias remains.
        assert!((run1(&[1, 1, 1], &[0.0, 0.0, 0.0], -1.25) + 1.25).abs() < 1e-4);
        // k = 1: the single value is its own min and max.
        assert!((run1(&[3], &[-4.0], 0.25) + 11.75).abs() < 1e-4);
    }

    fn ref_apply(
        v: f32,
        row: usize,
        idx: usize,
        scale: Option<&[f32]>,
        shift: Option<&[f32]>,
        act: PostAct,
        bin: PostBin,
        other: Option<&[f32]>,
    ) -> f32 {
        let mut v = v;
        if let Some(s) = scale {
            v *= s[row];
        }
        if let Some(s) = shift {
            v += s[row];
        }
        match act {
            PostAct::None => {}
            PostAct::HardSwish => {
                let r = (v + 3.0).clamp(0.0, 6.0);
                v = v * r * (1.0 / 6.0);
            }
            PostAct::HardSigmoid { alpha, beta, lo, hi } => {
                v = (v * alpha + beta).clamp(lo, hi);
            }
        }
        if let Some(o) = other {
            match bin {
                PostBin::None => {}
                PostBin::Add => v += o[idx],
                PostBin::Mul => v *= o[idx],
            }
        }
        v
    }

    #[test]
    fn post_ops_match_reference() {
        let (m, k, n) = (13, 7, 19);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
        let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
        let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
        let x: Vec<f32> = (0..k * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
        let other: Vec<f32> = (0..m * n).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
        let row_scale: Vec<f32> = (0..m).map(|i| 0.5 + i as f32 * 0.02).collect();
        let row_shift: Vec<f32> = (0..m).map(|i| i as f32 * 0.01 - 0.05).collect();
        let gemm =
            DynQuantGemm::new(&w, m, k, scale, Some(bias)).unwrap().with_offset(offset).unwrap();
        let nr = DynQuantGemm::kernel_names();
        let _ = nr;
        let xl = MatrixLayout { row_stride: n, col_stride: 1 };
        let configs = [
            (None, None, PostAct::None, PostBin::None, false),
            (None, None, PostAct::HardSwish, PostBin::None, false),
            (
                None,
                None,
                PostAct::HardSigmoid { alpha: 0.166667, beta: 0.5, lo: 0.0, hi: 1.0 },
                PostBin::None,
                false,
            ),
            (Some(&row_scale[..]), Some(&row_shift[..]), PostAct::HardSwish, PostBin::None, false),
            (None, None, PostAct::None, PostBin::Add, true),
            (None, None, PostAct::HardSwish, PostBin::Add, true),
            (
                None,
                None,
                PostAct::HardSigmoid { alpha: 0.166667, beta: 0.5, lo: 0.0, hi: 1.0 },
                PostBin::Mul,
                true,
            ),
        ];
        for y_transposed in [false, true] {
            let yl = if y_transposed {
                MatrixLayout { row_stride: 1, col_stride: m }
            } else {
                MatrixLayout { row_stride: n, col_stride: 1 }
            };
            let mut base = vec![0f32; m * n];
            let mut scratch = DynQuantScratch::default();
            gemm.run(&mut scratch, &x, xl, n, &mut base, yl).unwrap();
            let row_of = |idx: usize| {
                if yl.row_stride == 1 && yl.col_stride == m { idx % m } else { idx / yl.row_stride }
            };
            for (rs, sh, act, bin, with_other) in configs {
                let post = PostOp {
                    row_scale: rs,
                    row_shift: sh,
                    act,
                    bin,
                    other: with_other.then_some(&other[..]),
                };
                let mut want = base.clone();
                for (idx, v) in want.iter_mut().enumerate() {
                    *v = ref_apply(*v, row_of(idx), idx, rs, sh, act, bin, post.other);
                }
                let mut got = vec![0f32; m * n];
                gemm.run_with_post(&mut scratch, &x, xl, n, &mut got, yl, &post).unwrap();
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                        "layout transposed={y_transposed} act={act:?} bin={bin:?}: {g} != {w}"
                    );
                }
            }
        }
    }

    #[test]
    fn post_ops_f16() {
        let (m, k, n) = (48, 96, 300);
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
        let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
        let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
        let xf: Vec<f32> = (0..k * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
        let x: Vec<f16> = xf.iter().map(|&v| f16::from_f32(v)).collect();
        let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let otherf: Vec<f32> =
            (0..m * n).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
        let other: Vec<f16> = otherf.iter().map(|&v| f16::from_f32(v)).collect();
        let otherf: Vec<f32> = other.iter().map(|v| v.to_f32()).collect();
        let gemm =
            DynQuantGemm::new(&w, m, k, scale, Some(bias)).unwrap().with_offset(offset).unwrap();
        let xl = MatrixLayout { row_stride: n, col_stride: 1 };
        let yl = MatrixLayout { row_stride: n, col_stride: 1 };
        let mut want = vec![0f32; m * n];
        let mut scratch = DynQuantScratch::default();
        gemm.run(&mut scratch, &xf, xl, n, &mut want, yl).unwrap();
        let post_f32 = PostOp::<f32> {
            act: PostAct::HardSwish,
            bin: PostBin::Add,
            other: Some(&otherf),
            ..Default::default()
        };
        let mut want_f32 = vec![0f32; m * n];
        gemm.run_with_post(&mut scratch, &xf, xl, n, &mut want_f32, yl, &post_f32).unwrap();
        let post = PostOp::<f16> {
            act: PostAct::HardSwish,
            bin: PostBin::Add,
            other: Some(&other),
            ..Default::default()
        };
        let mut got = vec![f16::ZERO; m * n];
        gemm.run_with_post(&mut scratch, &x, xl, n, &mut got, yl, &post).unwrap();
        for (g, w) in got.iter().zip(&want_f32) {
            assert!((g.to_f32() - w).abs() <= 3e-3 * w.abs().max(1.0), "{g} != {w}");
        }
    }

    #[test]
    fn chain_matches_sequential() {
        for with_mid_act in [false, true] {
            let (m1, k1, m2, n) = (96, 48, 48, 300);
            let k2 = m1;
            let w1: Vec<i8> =
                (0..m1 * k1).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let w2: Vec<i8> = (0..m2 * k2).map(|i| ((i * 41 + 3) % 255) as i32 as i8 / 2).collect();
            let s1: Vec<f32> = (0..m1).map(|i| 0.01 + i as f32 * 0.001).collect();
            let s2: Vec<f32> = (0..m2).map(|i| 0.02 + i as f32 * 0.001).collect();
            let o1: Vec<f32> = (0..m1).map(|i| 0.2 - i as f32 * 0.01).collect();
            let o2: Vec<f32> = (0..m2).map(|i| 0.1 - i as f32 * 0.005).collect();
            let b1: Vec<f32> = (0..m1).map(|i| i as f32 * 0.01 - 0.5).collect();
            let b2: Vec<f32> = (0..m2).map(|i| i as f32 * 0.02 - 0.5).collect();
            let g1 = DynQuantGemm::new(&w1, m1, k1, s1, Some(b1)).unwrap().with_offset(o1).unwrap();
            let g2 = DynQuantGemm::new(&w2, m2, k2, s2, Some(b2)).unwrap().with_offset(o2).unwrap();
            assert!(g1.can_chain(&g2));
            let xf: Vec<f32> =
                (0..k1 * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let otherf: Vec<f32> =
                (0..m2 * n).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
            let rm = |cols| MatrixLayout { row_stride: cols, col_stride: 1 };
            let mid_act = if with_mid_act { PostAct::HardSwish } else { PostAct::None };
            let mut mid = vec![0f32; m1 * n];
            let mut scratch = DynQuantScratch::default();
            let post1 = PostOp::<f32> { act: mid_act, ..Default::default() };
            g1.run_with_post(&mut scratch, &xf, rm(n), n, &mut mid, rm(n), &post1).unwrap();
            let post2 = PostOp::<f32> {
                act: PostAct::None,
                bin: PostBin::Add,
                other: Some(&otherf),
                ..Default::default()
            };
            let mut want = vec![0f32; m2 * n];
            g2.run_with_post(&mut scratch, &mid, rm(n), n, &mut want, rm(n), &post2).unwrap();
            let mut got = vec![0f32; m2 * n];
            let mut s1s = DynQuantScratch::default();
            let mut s2s = DynQuantScratch::default();
            g1.run_chain(&g2, &mut s1s, &mut s2s, &xf, rm(n), n, &mut got, rm(n), mid_act, &post2)
                .unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 2e-4 * w.abs().max(1.0),
                    "mid_act={with_mid_act}: {g} != {w}"
                );
            }
            // f16 input and f16 intermediate match the sequential f16 layers.
            let x: Vec<f16> = xf.iter().map(|&v| f16::from_f32(v)).collect();
            let other: Vec<f16> = otherf.iter().map(|&v| f16::from_f32(v)).collect();
            let post2_16 = PostOp::<f16> {
                act: PostAct::None,
                bin: PostBin::Add,
                other: Some(&other),
                ..Default::default()
            };
            let mut got16 = vec![f16::ZERO; m2 * n];
            let mut s1s = DynQuantScratch::default();
            let mut s2s = DynQuantScratch::default();
            g1.run_chain(
                &g2,
                &mut s1s,
                &mut s2s,
                &x,
                rm(n),
                n,
                &mut got16,
                rm(n),
                mid_act,
                &post2_16,
            )
            .unwrap();
            let post1f16 = PostOp::<f16> { act: mid_act, ..Default::default() };
            let mut mid16 = vec![f16::ZERO; m1 * n];
            let mut scr = DynQuantScratch::default();
            g1.run_with_post(&mut scr, &x, rm(n), n, &mut mid16, rm(n), &post1f16).unwrap();
            let mut want16 = vec![f16::ZERO; m2 * n];
            g2.run_with_post(&mut scr, &mid16, rm(n), n, &mut want16, rm(n), &post2_16).unwrap();
            for (g, w) in got16.iter().zip(&want16) {
                assert!(
                    (g.to_f32() - w.to_f32()).abs() <= 2e-3 * w.to_f32().abs().max(1.0),
                    "f16 mid_act={with_mid_act}: {g} != {w}"
                );
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn lean_matches_legacy_bitwise() {
        let shapes = [
            (1, 1, 1),
            (8, 4, 8),
            (13, 7, 19),
            (48, 96, 228),
            (96, 48, 136),
            (60, 120, 57),
            (40, 160, 16),
            (160, 160, 154),
            (320, 160, 128),
        ];
        for &(m, k, n) in &shapes {
            let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
            let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
            let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
            let xf: Vec<f32> =
                (0..k * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let other_f: Vec<f32> =
                (0..m * n).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
            let x16: Vec<f16> = xf.iter().map(|&v| f16::from_f32(v)).collect();
            let other_16: Vec<f16> = other_f.iter().map(|&v| f16::from_f32(v)).collect();
            let xl = MatrixLayout { row_stride: n, col_stride: 1 };
            let yl = MatrixLayout { row_stride: n, col_stride: 1 };
            for with_offset in [false, true] {
                let mut base =
                    DynQuantGemm::new(&w, m, k, scale.clone(), Some(bias.clone())).unwrap();
                let mut lean =
                    DynQuantGemm::new(&w, m, k, scale.clone(), Some(bias.clone())).unwrap();
                base = base.with_lean(false);
                if with_offset {
                    base = base.with_offset(offset.clone()).unwrap();
                    lean = lean.with_offset(offset.clone()).unwrap();
                }
                for kind in 0..4 {
                    let (act, bin) = match kind {
                        0 => (PostAct::None, PostBin::None),
                        1 => (PostAct::HardSwish, PostBin::None),
                        2 => (PostAct::None, PostBin::Add),
                        _ => (PostAct::HardSwish, PostBin::Add),
                    };
                    for dt16 in [false, true] {
                        if dt16 {
                            let post = PostOp::<f16> {
                                act,
                                bin,
                                other: (bin == PostBin::Add).then_some(&other_16[..]),
                                ..Default::default()
                            };
                            let mut a = vec![f16::ZERO; m * n];
                            let mut b = vec![f16::ZERO; m * n];
                            let mut s = DynQuantScratch::default();
                            base.run_with_post(&mut s, &x16, xl, n, &mut a, yl, &post).unwrap();
                            let mut s = DynQuantScratch::default();
                            lean.run_with_post(&mut s, &x16, xl, n, &mut b, yl, &post).unwrap();
                            let (ba, bb) = (lean_bits(&a), lean_bits(&b));
                            assert_eq!(
                                ba, bb,
                                "f16 m={m} k={k} n={n} off={with_offset} kind={kind}"
                            );
                        } else {
                            let post = PostOp::<f32> {
                                act,
                                bin,
                                other: (bin == PostBin::Add).then_some(&other_f[..]),
                                ..Default::default()
                            };
                            let mut a = vec![0f32; m * n];
                            let mut b = vec![0f32; m * n];
                            let mut s = DynQuantScratch::default();
                            base.run_with_post(&mut s, &xf, xl, n, &mut a, yl, &post).unwrap();
                            let mut s = DynQuantScratch::default();
                            lean.run_with_post(&mut s, &xf, xl, n, &mut b, yl, &post).unwrap();
                            assert_eq!(a, b, "f32 m={m} k={k} n={n} off={with_offset} kind={kind}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn lean_chain_matches_legacy_bitwise() {
        let cases = [(13usize, 7usize, 11usize, 19usize), (60, 120, 40, 57), (96, 48, 48, 136)];
        for &(m1, k1, m2, n) in &cases {
            let w1: Vec<i8> =
                (0..m1 * k1).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let w2: Vec<i8> = (0..m2 * m1).map(|i| ((i * 41 + 3) % 255) as i32 as i8 / 2).collect();
            let s1: Vec<f32> = (0..m1).map(|i| 0.01 + i as f32 * 0.001).collect();
            let s2: Vec<f32> = (0..m2).map(|i| 0.02 + i as f32 * 0.001).collect();
            let o1: Vec<f32> = (0..m1).map(|i| 0.2 - i as f32 * 0.01).collect();
            let o2: Vec<f32> = (0..m2).map(|i| 0.1 - i as f32 * 0.005).collect();
            let b1: Vec<f32> = (0..m1).map(|i| i as f32 * 0.01 - 0.5).collect();
            let b2: Vec<f32> = (0..m2).map(|i| i as f32 * 0.02 - 0.5).collect();
            let xf: Vec<f32> =
                (0..k1 * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let otherf: Vec<f32> =
                (0..m2 * n).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
            let x16: Vec<f16> = xf.iter().map(|&v| f16::from_f32(v)).collect();
            let other16: Vec<f16> = otherf.iter().map(|&v| f16::from_f32(v)).collect();
            let rm = |cols| MatrixLayout { row_stride: cols, col_stride: 1 };
            for mid_act in [PostAct::None, PostAct::HardSwish] {
                let mk =
                    |lean: bool, w: &[i8], m: usize, k: usize, s: &[f32], b: &[f32], o: &[f32]| {
                        DynQuantGemm::new(w, m, k, s.to_vec(), Some(b.to_vec()))
                            .unwrap()
                            .with_offset(o.to_vec())
                            .unwrap()
                            .with_lean(lean)
                    };
                let (la, lb) =
                    (mk(false, &w1, m1, k1, &s1, &b1, &o1), mk(false, &w2, m2, m1, &s2, &b2, &o2));
                let (ea, eb) =
                    (mk(true, &w1, m1, k1, &s1, &b1, &o1), mk(true, &w2, m2, m1, &s2, &b2, &o2));
                let postf = PostOp::<f32> {
                    act: PostAct::HardSwish,
                    bin: PostBin::Add,
                    other: Some(&otherf),
                    ..Default::default()
                };
                let mut a = vec![0f32; m2 * n];
                let mut b = vec![0f32; m2 * n];
                let (mut s1a, mut s2a) = (DynQuantScratch::default(), DynQuantScratch::default());
                la.run_chain(
                    &lb,
                    &mut s1a,
                    &mut s2a,
                    &xf,
                    rm(n),
                    n,
                    &mut a,
                    rm(n),
                    mid_act,
                    &postf,
                )
                .unwrap();
                let (mut s1b, mut s2b) = (DynQuantScratch::default(), DynQuantScratch::default());
                ea.run_chain(
                    &eb,
                    &mut s1b,
                    &mut s2b,
                    &xf,
                    rm(n),
                    n,
                    &mut b,
                    rm(n),
                    mid_act,
                    &postf,
                )
                .unwrap();
                assert_eq!(a, b, "f32 chain m1={m1} k1={k1} m2={m2} n={n} mid={mid_act:?}");
                let post16 = PostOp::<f16> {
                    act: PostAct::HardSwish,
                    bin: PostBin::Add,
                    other: Some(&other16),
                    ..Default::default()
                };
                let mut a = vec![f16::ZERO; m2 * n];
                let mut b = vec![f16::ZERO; m2 * n];
                let (mut s1a, mut s2a) = (DynQuantScratch::default(), DynQuantScratch::default());
                la.run_chain(
                    &lb,
                    &mut s1a,
                    &mut s2a,
                    &x16,
                    rm(n),
                    n,
                    &mut a,
                    rm(n),
                    mid_act,
                    &post16,
                )
                .unwrap();
                let (mut s1b, mut s2b) = (DynQuantScratch::default(), DynQuantScratch::default());
                ea.run_chain(
                    &eb,
                    &mut s1b,
                    &mut s2b,
                    &x16,
                    rm(n),
                    n,
                    &mut b,
                    rm(n),
                    mid_act,
                    &post16,
                )
                .unwrap();
                assert_eq!(
                    lean_bits(&a),
                    lean_bits(&b),
                    "f16 chain m1={m1} k1={k1} m2={m2} n={n} mid={mid_act:?}"
                );
            }
        }
    }
}
