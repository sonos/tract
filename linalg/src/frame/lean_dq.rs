//! Lean fused dynamic-int8 1x1 conv / GEMM path for aarch64 NEON + SDOT.
//!
//! Shape orientation: activation `x` is a `k x n` row-major matrix (one spatial
//! column per output column, channels along rows), weights are `m x k` per-output-channel
//! i8, output `y` is `m x n` row-major. This is the layout of every 1x1 conv in the
//! NCHW recognisers (k_axis = 1, spatial axes flattened to n).
//!
//! Unlike the generic MMM-based `DynQuantGemm` path, the SDOT micro-kernel writes the
//! dequantised, post-activated float output (and optional residual add) straight from its
//! 16 int32 accumulator registers: no i32 tile buffer, no separate dequantisation pass,
//! no column transpose. Weights are prepacked once per output-channel panel (8 channels
//! x K4). Activation quantisation still needs a range pass and a K4 packed panel per
//! 8-column tile, kept in a small L1-resident reusable buffer (8 * k_pad bytes) rather
//! than a full block.

use std::arch::aarch64::*;
use std::arch::asm;

use super::*;

/// True when the runtime CPU has both FEAT_DotProd and FEAT_FP16 (N1 / M-series).
pub fn available() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("fp16")
}

/// Per-channel constants of the lean path, padded to a whole 8-channel panel.
pub struct LeanGemm {
    pub m: usize,
    pub k: usize,
    k_blocks: usize,
    m_panels: usize,
    /// panel-major packed weights: [m_panel][kb][ch 0..7][k 0..3]
    weights: Vec<i8>,
    scale: Vec<f32>,
    offset: Vec<f32>,
    zero_term: Vec<f32>,
    bias: Vec<f32>,
    has_offset: bool,
}

impl LeanGemm {
    pub fn new(
        weights: &[i8],
        m: usize,
        k: usize,
        scale: &[f32],
        zero_term: &[f32],
        bias: &[f32],
    ) -> TractResult<Self> {
        let m_panels = m.div_ceil(8);
        let k_blocks = k.div_ceil(4);
        let mut w = vec![0i8; m_panels * k_blocks * 32];
        for p in 0..m_panels {
            for kb in 0..k_blocks {
                let base = (p * k_blocks + kb) * 32;
                for ch in 0..8 {
                    let mi = p * 8 + ch;
                    if mi >= m {
                        continue;
                    }
                    for kr in 0..4 {
                        let kk = kb * 4 + kr;
                        if kk < k {
                            w[base + ch * 4 + kr] = weights[mi * k + kk];
                        }
                    }
                }
            }
        }
        let pad = m_panels * 8;
        let mut sc = scale.to_vec();
        sc.resize(pad, 0.0);
        let mut zt = zero_term.to_vec();
        zt.resize(pad, 0.0);
        let mut bi = bias.to_vec();
        bi.resize(pad, 0.0);
        Ok(LeanGemm {
            m,
            k,
            k_blocks,
            m_panels,
            weights: w,
            scale: sc,
            offset: vec![0.0; pad],
            zero_term: zt,
            bias: bi,
            has_offset: false,
        })
    }

    pub fn set_offset(&mut self, offset: &[f32], has_offset: bool) {
        let pad = self.m_panels * 8;
        self.offset.clear();
        self.offset.extend_from_slice(&offset[..offset.len().min(self.m)]);
        self.offset.resize(pad, 0.0);
        self.has_offset = has_offset;
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn m(&self) -> usize {
        self.m
    }
}

fn block_cols(k: usize) -> usize {
    let raw = (32768usize / k.max(1)).clamp(32, 512);
    (raw & !7).max(8)
}

#[inline(always)]
unsafe fn narrow_f16(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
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
unsafe fn widen_f16(v: uint16x8_t) -> (float32x4_t, float32x4_t) {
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
unsafe fn quant_row_f16(
    ptr: *const u16,
    inv0: float32x4_t,
    inv1: float32x4_t,
    zero0: float32x4_t,
    zero1: float32x4_t,
) -> int8x8_t {
    unsafe {
        let v = vld1q_u16(ptr);
        let (lo, hi) = widen_f16(v);
        let lo = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(lo, inv0), zero0));
        let hi = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(hi, inv1), zero1));
        vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
    }
}

#[inline(always)]
unsafe fn quant_row_f32(
    ptr: *const f32,
    inv0: float32x4_t,
    inv1: float32x4_t,
    zero0: float32x4_t,
    zero1: float32x4_t,
) -> int8x8_t {
    unsafe {
        let lo = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(vld1q_f32(ptr), inv0), zero0));
        let hi = vcvtnq_s32_f32(vaddq_f32(vmulq_f32(vld1q_f32(ptr.add(4)), inv1), zero1));
        vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
    }
}

#[inline(always)]
unsafe fn hs_f16_vec(
    x: uint16x8_t,
    three: uint16x8_t,
    six: uint16x8_t,
    inv6: uint16x8_t,
) -> uint16x8_t {
    let out: uint16x8_t;
    unsafe {
        asm!(
            "movi {z:v}.8h, #0",
            "fadd {t:v}.8h, {x:v}.8h, {three:v}.8h",
            "fmin {t:v}.8h, {t:v}.8h, {six:v}.8h",
            "fmax {t:v}.8h, {t:v}.8h, {z:v}.8h",
            "fmul {t:v}.8h, {t:v}.8h, {inv6:v}.8h",
            "fmul {out:v}.8h, {t:v}.8h, {x:v}.8h",
            x = in(vreg) x,
            three = in(vreg) three,
            six = in(vreg) six,
            inv6 = in(vreg) inv6,
            z = out(vreg) _,
            t = out(vreg) _,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[inline(always)]
unsafe fn add_f16_vec(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    let out: uint16x8_t;
    unsafe {
        asm!(
            "fadd {out:v}.8h, {a:v}.8h, {b:v}.8h",
            a = in(vreg) a,
            b = in(vreg) b,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[inline(always)]
unsafe fn dequant_vec(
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

#[target_feature(enable = "fp16")]
unsafe fn measure16_f16_raw(
    x: *const f16,
    row_stride: usize,
    first: usize,
    k: usize,
    lo: *mut f32,
    hi: *mut f32,
) {
    unsafe {
        let mut al0 = vdupq_n_u16(0x7c00);
        let mut al1 = vdupq_n_u16(0x7c00);
        let mut ah0 = vdupq_n_u16(0xfc00);
        let mut ah1 = vdupq_n_u16(0xfc00);
        let mut bl0 = vdupq_n_u16(0x7c00);
        let mut bl1 = vdupq_n_u16(0x7c00);
        let mut bh0 = vdupq_n_u16(0xfc00);
        let mut bh1 = vdupq_n_u16(0xfc00);
        let mut r = 0usize;
        while r + 2 <= k {
            let p0 = x.add(r * row_stride + first) as *const u16;
            let p1 = x.add((r + 1) * row_stride + first) as *const u16;
            let x00 = vld1q_u16(p0);
            let x01 = vld1q_u16(p0.add(8));
            let x10 = vld1q_u16(p1);
            let x11 = vld1q_u16(p1.add(8));
            asm!(
                "fmin {al0:v}.8h, {al0:v}.8h, {x00:v}.8h",
                "fmin {al1:v}.8h, {al1:v}.8h, {x01:v}.8h",
                "fmax {ah0:v}.8h, {ah0:v}.8h, {x00:v}.8h",
                "fmax {ah1:v}.8h, {ah1:v}.8h, {x01:v}.8h",
                "fmin {bl0:v}.8h, {bl0:v}.8h, {x10:v}.8h",
                "fmin {bl1:v}.8h, {bl1:v}.8h, {x11:v}.8h",
                "fmax {bh0:v}.8h, {bh0:v}.8h, {x10:v}.8h",
                "fmax {bh1:v}.8h, {bh1:v}.8h, {x11:v}.8h",
                al0 = inout(vreg) al0, al1 = inout(vreg) al1,
                ah0 = inout(vreg) ah0, ah1 = inout(vreg) ah1,
                bl0 = inout(vreg) bl0, bl1 = inout(vreg) bl1,
                bh0 = inout(vreg) bh0, bh1 = inout(vreg) bh1,
                x00 = in(vreg) x00, x01 = in(vreg) x01,
                x10 = in(vreg) x10, x11 = in(vreg) x11,
                options(pure, nomem, nostack),
            );
            r += 2;
        }
        if r < k {
            let p0 = x.add(r * row_stride + first) as *const u16;
            let x00 = vld1q_u16(p0);
            let x01 = vld1q_u16(p0.add(8));
            asm!(
                "fmin {al0:v}.8h, {al0:v}.8h, {x00:v}.8h",
                "fmin {al1:v}.8h, {al1:v}.8h, {x01:v}.8h",
                "fmax {ah0:v}.8h, {ah0:v}.8h, {x00:v}.8h",
                "fmax {ah1:v}.8h, {ah1:v}.8h, {x01:v}.8h",
                al0 = inout(vreg) al0, al1 = inout(vreg) al1,
                ah0 = inout(vreg) ah0, ah1 = inout(vreg) ah1,
                x00 = in(vreg) x00, x01 = in(vreg) x01,
                options(pure, nomem, nostack),
            );
        }
        asm!(
            "fmin {al0:v}.8h, {al0:v}.8h, {bl0:v}.8h",
            "fmin {al1:v}.8h, {al1:v}.8h, {bl1:v}.8h",
            "fmax {ah0:v}.8h, {ah0:v}.8h, {bh0:v}.8h",
            "fmax {ah1:v}.8h, {ah1:v}.8h, {bh1:v}.8h",
            al0 = inout(vreg) al0, al1 = inout(vreg) al1,
            ah0 = inout(vreg) ah0, ah1 = inout(vreg) ah1,
            bl0 = in(vreg) bl0, bl1 = in(vreg) bl1,
            bh0 = in(vreg) bh0, bh1 = in(vreg) bh1,
            options(pure, nomem, nostack),
        );
        let (la, lb) = widen_f16(al0);
        let (lc, ld) = widen_f16(al1);
        let (ha, hb) = widen_f16(ah0);
        let (hc, hd) = widen_f16(ah1);
        vst1q_f32(lo, la);
        vst1q_f32(lo.add(4), lb);
        vst1q_f32(lo.add(8), lc);
        vst1q_f32(lo.add(12), ld);
        vst1q_f32(hi, ha);
        vst1q_f32(hi.add(4), hb);
        vst1q_f32(hi.add(8), hc);
        vst1q_f32(hi.add(12), hd);
    }
}

#[target_feature(enable = "fp16")]
unsafe fn measure8_f16_raw(
    x: *const f16,
    row_stride: usize,
    first: usize,
    k: usize,
    lo: *mut f32,
    hi: *mut f32,
) {
    unsafe {
        let mut al = vdupq_n_u16(0x7c00);
        let mut ah = vdupq_n_u16(0xfc00);
        let mut bl = vdupq_n_u16(0x7c00);
        let mut bh = vdupq_n_u16(0xfc00);
        let mut r = 0usize;
        while r + 2 <= k {
            let x0 = vld1q_u16(x.add(r * row_stride + first) as *const u16);
            let x1 = vld1q_u16(x.add((r + 1) * row_stride + first) as *const u16);
            asm!(
                "fmin {al:v}.8h, {al:v}.8h, {x0:v}.8h",
                "fmax {ah:v}.8h, {ah:v}.8h, {x0:v}.8h",
                "fmin {bl:v}.8h, {bl:v}.8h, {x1:v}.8h",
                "fmax {bh:v}.8h, {bh:v}.8h, {x1:v}.8h",
                al = inout(vreg) al, ah = inout(vreg) ah,
                bl = inout(vreg) bl, bh = inout(vreg) bh,
                x0 = in(vreg) x0, x1 = in(vreg) x1,
                options(pure, nomem, nostack),
            );
            r += 2;
        }
        if r < k {
            let x0 = vld1q_u16(x.add(r * row_stride + first) as *const u16);
            asm!(
                "fmin {al:v}.8h, {al:v}.8h, {x0:v}.8h",
                "fmax {ah:v}.8h, {ah:v}.8h, {x0:v}.8h",
                al = inout(vreg) al, ah = inout(vreg) ah,
                x0 = in(vreg) x0,
                options(pure, nomem, nostack),
            );
        }
        asm!(
            "fmin {al:v}.8h, {al:v}.8h, {bl:v}.8h",
            "fmax {ah:v}.8h, {ah:v}.8h, {bh:v}.8h",
            al = inout(vreg) al, ah = inout(vreg) ah,
            bl = in(vreg) bl, bh = in(vreg) bh,
            options(pure, nomem, nostack),
        );
        let (la, lb) = widen_f16(al);
        let (ha, hb) = widen_f16(ah);
        vst1q_f32(lo, la);
        vst1q_f32(lo.add(4), lb);
        vst1q_f32(hi, ha);
        vst1q_f32(hi.add(4), hb);
    }
}

#[inline(always)]
unsafe fn measure_rows_f16(
    x: &[f16],
    row_stride: usize,
    first: usize,
    k: usize,
    lo: &mut [f32],
    hi: &mut [f32],
) {
    unsafe {
        let n = lo.len();
        let src = x.as_ptr();
        let mut j = 0usize;
        while j + 16 <= n {
            measure16_f16_raw(
                src,
                row_stride,
                first + j,
                k,
                lo.as_mut_ptr().add(j),
                hi.as_mut_ptr().add(j),
            );
            j += 16;
        }
        if j + 8 <= n {
            measure8_f16_raw(
                src,
                row_stride,
                first + j,
                k,
                lo.as_mut_ptr().add(j),
                hi.as_mut_ptr().add(j),
            );
            j += 8;
        }
        while j < n {
            let mut l = f32::INFINITY;
            let mut h = f32::NEG_INFINITY;
            for r in 0..k {
                let v = (*src.add(r * row_stride + first + j)).to_f32();
                if v < l {
                    l = v;
                }
                if v > h {
                    h = v;
                }
            }
            *lo.get_unchecked_mut(j) = l;
            *hi.get_unchecked_mut(j) = h;
            j += 1;
        }
    }
}

#[inline(always)]
unsafe fn measure_rows_f32(
    x: &[f32],
    row_stride: usize,
    first: usize,
    k: usize,
    lo: &mut [f32],
    hi: &mut [f32],
) {
    unsafe {
        let n = lo.len();
        let src = x.as_ptr();
        let mut j = 0usize;
        while j + 16 <= n {
            let mut l0 = vdupq_n_f32(f32::INFINITY);
            let mut l1 = l0;
            let mut l2 = l0;
            let mut l3 = l0;
            let mut h0 = vdupq_n_f32(f32::NEG_INFINITY);
            let mut h1 = h0;
            let mut h2 = h0;
            let mut h3 = h0;
            for r in 0..k {
                let p = src.add(r * row_stride + first + j);
                let a = vld1q_f32(p);
                let b = vld1q_f32(p.add(4));
                let c = vld1q_f32(p.add(8));
                let d = vld1q_f32(p.add(12));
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
            j += 16;
        }
        while j < n {
            let mut l = f32::INFINITY;
            let mut h = f32::NEG_INFINITY;
            for r in 0..k {
                let v = *src.add(r * row_stride + first + j);
                if v < l {
                    l = v;
                }
                if v > h {
                    h = v;
                }
            }
            *lo.get_unchecked_mut(j) = l;
            *hi.get_unchecked_mut(j) = h;
            j += 1;
        }
    }
}

/// Epilogue store for one 8x8 tile. `c0..c15` are the SDOT accumulators:
/// channel `ch` has `(c[2*ch], c[2*ch+1])` holding spatial columns 0..3 and 4..7.
#[allow(clippy::too_many_arguments)]
pub trait LeanStore: DynQuantElem {
    /// Quantise and K4-pack 8 columns (`k` rows, `k % 4 == 0`) without slice bounds checks.
    unsafe fn lean_quantize_panel8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    );

    unsafe fn lean_measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    );

    /// Hot path: full 8-column tile.
    unsafe fn lean_store_tile_full(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
    );

    /// Cold path: last partial panel of a row (`1..=7` columns).
    unsafe fn lean_store_tile_tail(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
        n_valid: usize,
    );
}

impl LeanStore for f32 {
    #[inline(always)]
    unsafe fn lean_measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        unsafe { measure_rows_f32(x, row_stride, first, k, lo, hi) }
    }

    #[inline(always)]
    unsafe fn lean_quantize_panel8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        unsafe {
            let inv0 = vld1q_f32(qs.as_ptr());
            let inv1 = vld1q_f32(qs.as_ptr().add(4));
            let zero0 = vld1q_f32(zp.as_ptr());
            let zero1 = vld1q_f32(zp.as_ptr().add(4));
            let src = x.as_ptr();
            let dst = panel.as_mut_ptr();
            let blocks = k / 4;
            let mut kb = 0usize;
            while kb + 2 <= blocks {
                let b0 = (kb * 4) * row_stride + first;
                let b1 = ((kb + 1) * 4) * row_stride + first;
                let r0 = quant_row_f32(src.add(b0), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f32(src.add(b0 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f32(src.add(b0 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f32(src.add(b0 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add(kb * 32), int8x8x4_t(r0, r1, r2, r3));
                let r0 = quant_row_f32(src.add(b1), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f32(src.add(b1 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f32(src.add(b1 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f32(src.add(b1 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add((kb + 1) * 32), int8x8x4_t(r0, r1, r2, r3));
                kb += 2;
            }
            if kb < blocks {
                let b0 = (kb * 4) * row_stride + first;
                let r0 = quant_row_f32(src.add(b0), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f32(src.add(b0 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f32(src.add(b0 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f32(src.add(b0 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add(kb * 32), int8x8x4_t(r0, r1, r2, r3));
            }
        }
    }

    #[inline(always)]
    unsafe fn lean_store_tile_full(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
    ) {
        unsafe {
            let sx0 = vld1q_f32(sx);
            let sx1 = vld1q_f32(sx.add(4));
            let a10 = vld1q_f32(col_c1);
            let a11 = vld1q_f32(col_c1.add(4));
            let a20 = vld1q_f32(col_c2);
            let a21 = vld1q_f32(col_c2.add(4));
            macro_rules! store_ch {
                ($chk:literal, $hs:literal, $add:literal, $ch:expr, $lo:expr, $hi:expr) => {{
                    if !$chk || $ch < m_valid {
                        let sc = *scale.add($ch);
                        let off = *offset.add($ch);
                        let zt = *zero_term.add($ch);
                        let bi = *bias.add($ch);
                        let mut lo = dequant_vec($lo, sx0, a10, a20, sc, off, zt, bi);
                        let mut hi = dequant_vec($hi, sx1, a11, a21, sc, off, zt, bi);
                        if $hs {
                            lo = neon::hardswish_vec4(lo);
                            hi = neon::hardswish_vec4(hi);
                        }
                        if $add {
                            let o = other.add($ch * y_row_stride);
                            lo = vaddq_f32(lo, vld1q_f32(o));
                            hi = vaddq_f32(hi, vld1q_f32(o.add(4)));
                        }
                        let dst = y.add($ch * y_row_stride);
                        vst1q_f32(dst, lo);
                        vst1q_f32(dst.add(4), hi);
                    }
                }};
            }
            macro_rules! store_all {
                ($chk:literal, $hs:literal, $add:literal) => {{
                    store_ch!($chk, $hs, $add, 0, c0, c1);
                    store_ch!($chk, $hs, $add, 1, c2, c3);
                    store_ch!($chk, $hs, $add, 2, c4, c5);
                    store_ch!($chk, $hs, $add, 3, c6, c7);
                    store_ch!($chk, $hs, $add, 4, c8, c9);
                    store_ch!($chk, $hs, $add, 5, c10, c11);
                    store_ch!($chk, $hs, $add, 6, c12, c13);
                    store_ch!($chk, $hs, $add, 7, c14, c15);
                }};
            }
            let hs = act == PostAct::HardSwish;
            let add = bin == PostBin::Add;
            if m_valid == 8 {
                match (hs, add) {
                    (false, false) => store_all!(false, false, false),
                    (true, false) => store_all!(false, true, false),
                    (false, true) => store_all!(false, false, true),
                    (true, true) => store_all!(false, true, true),
                }
            } else {
                match (hs, add) {
                    (false, false) => store_all!(true, false, false),
                    (true, false) => store_all!(true, true, false),
                    (false, true) => store_all!(true, false, true),
                    (true, true) => store_all!(true, true, true),
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn lean_store_tile_tail(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
        n_valid: usize,
    ) {
        unsafe {
            macro_rules! store_ch {
                ($ch:expr, $lo:expr, $hi:expr) => {{
                    if $ch < m_valid {
                        let sc = *scale.add($ch);
                        let off = *offset.add($ch);
                        let zt = *zero_term.add($ch);
                        let bi = *bias.add($ch);
                        let mut acc = [0i32; 8];
                        vst1q_s32(acc.as_mut_ptr(), $lo);
                        vst1q_s32(acc.as_mut_ptr().add(4), $hi);
                        let dst = y.add($ch * y_row_stride);
                        let op =
                            if bin == PostBin::Add { other.add($ch * y_row_stride) } else { other };
                        let mut j = 0usize;
                        if n_valid >= 4 {
                            let sxv = vld1q_f32(sx);
                            let c1v = vld1q_f32(col_c1);
                            let c2v = vld1q_f32(col_c2);
                            let mut out = dequant_vec($lo, sxv, c1v, c2v, sc, off, zt, bi);
                            if act == PostAct::HardSwish {
                                out = neon::hardswish_vec4(out);
                            }
                            if bin == PostBin::Add {
                                out = vaddq_f32(out, vld1q_f32(op));
                            }
                            vst1q_f32(dst, out);
                            j = 4;
                        }
                        while j < n_valid {
                            let v = acc[j] as f32 * (sc * *sx.add(j))
                                + (off * *col_c1.add(j) - zt * *col_c2.add(j))
                                + bi;
                            let v = if act == PostAct::HardSwish {
                                let r = (v + 3.0).clamp(0.0, 6.0);
                                v * r * (1.0 / 6.0)
                            } else {
                                v
                            };
                            let v = if bin == PostBin::Add { v + *op.add(j) } else { v };
                            *dst.add(j) = v;
                            j += 1;
                        }
                    }
                }};
            }
            store_ch!(0, c0, c1);
            store_ch!(1, c2, c3);
            store_ch!(2, c4, c5);
            store_ch!(3, c6, c7);
            store_ch!(4, c8, c9);
            store_ch!(5, c10, c11);
            store_ch!(6, c12, c13);
            store_ch!(7, c14, c15);
        }
    }
}

impl LeanStore for f16 {
    #[inline(always)]
    unsafe fn lean_measure_rows(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        lo: &mut [f32],
        hi: &mut [f32],
    ) {
        unsafe { measure_rows_f16(x, row_stride, first, k, lo, hi) }
    }

    #[inline(always)]
    unsafe fn lean_quantize_panel8(
        x: &[Self],
        row_stride: usize,
        first: usize,
        k: usize,
        qs: &[f32; 8],
        zp: &[f32; 8],
        panel: &mut [i8],
    ) {
        unsafe {
            let inv0 = vld1q_f32(qs.as_ptr());
            let inv1 = vld1q_f32(qs.as_ptr().add(4));
            let zero0 = vld1q_f32(zp.as_ptr());
            let zero1 = vld1q_f32(zp.as_ptr().add(4));
            let src = x.as_ptr() as *const u16;
            let dst = panel.as_mut_ptr();
            let blocks = k / 4;
            let mut kb = 0usize;
            while kb + 2 <= blocks {
                let b0 = (kb * 4) * row_stride + first;
                let b1 = ((kb + 1) * 4) * row_stride + first;
                let r0 = quant_row_f16(src.add(b0), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f16(src.add(b0 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f16(src.add(b0 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f16(src.add(b0 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add(kb * 32), int8x8x4_t(r0, r1, r2, r3));
                let r0 = quant_row_f16(src.add(b1), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f16(src.add(b1 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f16(src.add(b1 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f16(src.add(b1 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add((kb + 1) * 32), int8x8x4_t(r0, r1, r2, r3));
                kb += 2;
            }
            if kb < blocks {
                let b0 = (kb * 4) * row_stride + first;
                let r0 = quant_row_f16(src.add(b0), inv0, inv1, zero0, zero1);
                let r1 = quant_row_f16(src.add(b0 + row_stride), inv0, inv1, zero0, zero1);
                let r2 = quant_row_f16(src.add(b0 + 2 * row_stride), inv0, inv1, zero0, zero1);
                let r3 = quant_row_f16(src.add(b0 + 3 * row_stride), inv0, inv1, zero0, zero1);
                vst4_s8(dst.add(kb * 32), int8x8x4_t(r0, r1, r2, r3));
            }
        }
    }

    #[inline]
    #[target_feature(enable = "fp16")]
    unsafe fn lean_store_tile_full(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
    ) {
        unsafe {
            let three = vdupq_n_u16(0x4200);
            let six = vdupq_n_u16(0x4600);
            let inv6 = vdupq_n_u16(0x3155);
            let sx0 = vld1q_f32(sx);
            let sx1 = vld1q_f32(sx.add(4));
            let a10 = vld1q_f32(col_c1);
            let a11 = vld1q_f32(col_c1.add(4));
            let a20 = vld1q_f32(col_c2);
            let a21 = vld1q_f32(col_c2.add(4));
            macro_rules! store_ch {
                ($chk:literal, $hs:literal, $add:literal, $ch:expr, $lo:expr, $hi:expr) => {{
                    if !$chk || $ch < m_valid {
                        let sc = *scale.add($ch);
                        let off = *offset.add($ch);
                        let zt = *zero_term.add($ch);
                        let bi = *bias.add($ch);
                        let lo = dequant_vec($lo, sx0, a10, a20, sc, off, zt, bi);
                        let hi = dequant_vec($hi, sx1, a11, a21, sc, off, zt, bi);
                        let mut v = narrow_f16(lo, hi);
                        if $hs {
                            v = hs_f16_vec(v, three, six, inv6);
                        }
                        if $add {
                            let o = vld1q_u16(other.add($ch * y_row_stride) as *const u16);
                            v = add_f16_vec(v, o);
                        }
                        vst1q_u16(y.add($ch * y_row_stride) as *mut u16, v);
                    }
                }};
            }
            macro_rules! store_all {
                ($chk:literal, $hs:literal, $add:literal) => {{
                    store_ch!($chk, $hs, $add, 0, c0, c1);
                    store_ch!($chk, $hs, $add, 1, c2, c3);
                    store_ch!($chk, $hs, $add, 2, c4, c5);
                    store_ch!($chk, $hs, $add, 3, c6, c7);
                    store_ch!($chk, $hs, $add, 4, c8, c9);
                    store_ch!($chk, $hs, $add, 5, c10, c11);
                    store_ch!($chk, $hs, $add, 6, c12, c13);
                    store_ch!($chk, $hs, $add, 7, c14, c15);
                }};
            }
            let hs = act == PostAct::HardSwish;
            let add = bin == PostBin::Add;
            if m_valid == 8 {
                match (hs, add) {
                    (false, false) => store_all!(false, false, false),
                    (true, false) => store_all!(false, true, false),
                    (false, true) => store_all!(false, false, true),
                    (true, true) => store_all!(false, true, true),
                }
            } else {
                match (hs, add) {
                    (false, false) => store_all!(true, false, false),
                    (true, false) => store_all!(true, true, false),
                    (false, true) => store_all!(true, false, true),
                    (true, true) => store_all!(true, true, true),
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "fp16")]
    unsafe fn lean_store_tile_tail(
        c0: int32x4_t,
        c1: int32x4_t,
        c2: int32x4_t,
        c3: int32x4_t,
        c4: int32x4_t,
        c5: int32x4_t,
        c6: int32x4_t,
        c7: int32x4_t,
        c8: int32x4_t,
        c9: int32x4_t,
        c10: int32x4_t,
        c11: int32x4_t,
        c12: int32x4_t,
        c13: int32x4_t,
        c14: int32x4_t,
        c15: int32x4_t,
        scale: *const f32,
        offset: *const f32,
        zero_term: *const f32,
        bias: *const f32,
        sx: *const f32,
        col_c1: *const f32,
        col_c2: *const f32,
        act: PostAct,
        bin: PostBin,
        other: *const Self,
        y: *mut Self,
        y_row_stride: usize,
        m_valid: usize,
        n_valid: usize,
    ) {
        unsafe {
            let three_s = f16::from_bits(0x4200);
            let six_s = f16::from_bits(0x4600);
            let inv6_s = f16::from_bits(0x3155);
            macro_rules! store_ch {
                ($ch:expr, $lo:expr, $hi:expr) => {{
                    if $ch < m_valid {
                        let sc = *scale.add($ch);
                        let off = *offset.add($ch);
                        let zt = *zero_term.add($ch);
                        let bi = *bias.add($ch);
                        let mut acc = [0i32; 8];
                        vst1q_s32(acc.as_mut_ptr(), $lo);
                        vst1q_s32(acc.as_mut_ptr().add(4), $hi);
                        let dst = y.add($ch * y_row_stride) as *mut u16;
                        let op =
                            if bin == PostBin::Add { other.add($ch * y_row_stride) } else { other };
                        for j in 0..n_valid {
                            let v = acc[j] as f32 * (sc * *sx.add(j))
                                + (off * *col_c1.add(j) - zt * *col_c2.add(j))
                                + bi;
                            let mut f = f16::from_f32(v);
                            if act == PostAct::HardSwish {
                                let relu6 = ((f + three_s).min(six_s)).max(f16::ZERO);
                                f *= relu6 * inv6_s;
                            }
                            if bin == PostBin::Add {
                                f += *op.add(j);
                            }
                            *dst.add(j) = f.to_bits();
                        }
                    }
                }};
            }
            store_ch!(0, c0, c1);
            store_ch!(1, c2, c3);
            store_ch!(2, c4, c5);
            store_ch!(3, c6, c7);
            store_ch!(4, c8, c9);
            store_ch!(5, c10, c11);
            store_ch!(6, c12, c13);
            store_ch!(7, c14, c15);
        }
    }
}

#[inline(always)]
pub fn post_supported<T>(post: &PostOp<'_, T>) -> bool {
    post.row_scale.is_none()
        && post.row_shift.is_none()
        && matches!(post.act, PostAct::None | PostAct::HardSwish)
        && match post.bin {
            PostBin::None => true,
            PostBin::Add => post.other.is_some(),
            PostBin::Mul => false,
        }
}

#[inline]
unsafe fn panel_column_sums(panel: &[i8], out: &mut [f32], cols: usize) {
    // out has 8 entries; column c in 0..cols gets the sum over k of its quantised ints.
    unsafe {
        let mut lo = vdupq_n_s32(0);
        let mut hi = vdupq_n_s32(0);
        for blk in panel.chunks_exact(32) {
            let p = blk.as_ptr();
            updated_sums(&mut lo, &mut hi, p);
        }
        let mut sums = [0i32; 8];
        vst1q_s32(sums.as_mut_ptr(), lo);
        vst1q_s32(sums.as_mut_ptr().add(4), hi);
        for c in 0..cols {
            out[c] = sums[c] as f32;
        }
    }
    for c in cols..8 {
        out[c] = 0.0;
    }
}

#[inline(always)]
unsafe fn updated_sums(lo: &mut int32x4_t, hi: &mut int32x4_t, p: *const i8) {
    unsafe {
        let a = vld1q_s8(p);
        let b = vld1q_s8(p.add(16));
        *lo = vpadalq_s16(*lo, vpaddlq_s8(a));
        *hi = vpadalq_s16(*hi, vpaddlq_s8(b));
    }
}

#[inline(always)]
unsafe fn quantize_scalar<T: DynQuantElem>(v: T, inv_scale: f32, zero: f32) -> i8 {
    (v.to_f32() * inv_scale + zero).round_ties_even().clamp(-128.0, 127.0) as i8
}

/// Computes the per-column ranges, quantises and packs one block of `nc` columns
/// (`n0..n0+nc`) of activation `x` (row stride `row_stride`, `k` rows) into K4
/// panels of 8 spatial columns (layout [panel][kb][col 0..7][k 0..3]).
/// Ranges are measured per 16-column chunk and immediately quantised/packed while the
/// strip is hot in L1, mirroring the legacy packer's cache behaviour but without slice
/// bounds checks or a block-wide zero fill.
#[allow(clippy::too_many_arguments)]
unsafe fn pack_block<T: LeanStore>(
    x: &[T],
    row_stride: usize,
    k: usize,
    n0: usize,
    nc: usize,
    cols: &mut ColParams,
    col_sum: &mut Vec<f32>,
    packed: &mut Vec<i8>,
    has_offset: bool,
) {
    let panels = nc.div_ceil(8);
    let k_blocks = k.div_ceil(4);
    let panel_bytes = k_blocks * 32;
    let padded = panels * 8;
    cols.begin(padded);
    let need = panels * panel_bytes;
    if packed.len() < need {
        packed.resize(need, 0);
    } else {
        packed.truncate(need);
    }
    if has_offset {
        col_sum.clear();
        col_sum.resize(padded, 0.0);
    }
    let k_full = k / 4 * 4;
    let mut chunk_start = 0usize;
    while chunk_start < nc {
        let chunk = (nc - chunk_start).min(16);
        let mut lo = [f32::INFINITY; 16];
        let mut hi = [f32::NEG_INFINITY; 16];
        unsafe {
            T::lean_measure_rows(
                x,
                row_stride,
                n0 + chunk_start,
                k,
                &mut lo[..chunk],
                &mut hi[..chunk],
            );
        }
        for t in 0..chunk {
            cols.set_range(chunk_start + t, lo[t], hi[t]);
        }
        let p0 = chunk_start / 8;
        let p1 = (chunk_start + chunk).div_ceil(8);
        for p in p0..p1 {
            let valid = (nc - p * 8).min(8);
            let first = n0 + p * 8;
            let panel = &mut packed[p * panel_bytes..][..panel_bytes];
            if valid == 8 && k % 4 == 0 {
                let qs: &[f32; 8] = (&cols.qs[p * 8..][..8]).try_into().unwrap();
                let zp: &[f32; 8] = (&cols.zp[p * 8..][..8]).try_into().unwrap();
                unsafe {
                    T::lean_quantize_panel8(x, row_stride, first, k, qs, zp, panel);
                }
            } else if valid == 8 {
                panel.fill(0);
                let qs: &[f32; 8] = (&cols.qs[p * 8..][..8]).try_into().unwrap();
                let zp: &[f32; 8] = (&cols.zp[p * 8..][..8]).try_into().unwrap();
                unsafe {
                    T::lean_quantize_panel8(x, row_stride, first, k_full, qs, zp, panel);
                }
                let kb = k / 4;
                for kk in k_full..k {
                    let kr = kk % 4;
                    for c in 0..8 {
                        let v = x[kk * row_stride + first + c];
                        panel[kb * 32 + c * 4 + kr] =
                            unsafe { quantize_scalar(v, cols.qs[p * 8 + c], cols.zp[p * 8 + c]) };
                    }
                }
            } else {
                panel.fill(0);
                for kb in 0..k_blocks {
                    for kr in 0..4 {
                        let kk = kb * 4 + kr;
                        if kk >= k {
                            continue;
                        }
                        for c in 0..valid {
                            let v = x[kk * row_stride + first + c];
                            panel[kb * 32 + c * 4 + kr] = unsafe {
                                quantize_scalar(v, cols.qs[p * 8 + c], cols.zp[p * 8 + c])
                            };
                        }
                    }
                }
            }
            if has_offset {
                unsafe {
                    panel_column_sums(panel, &mut col_sum[p * 8..][..8], valid);
                }
            }
        }
        chunk_start += chunk;
    }
    if has_offset {
        cols.set_sums(&col_sum[..padded], k);
    }
}

macro_rules! sdot_block16 {
    ($c0:ident,$c1:ident,$c2:ident,$c3:ident,$c4:ident,$c5:ident,$c6:ident,$c7:ident,
     $c8:ident,$c9:ident,$c10:ident,$c11:ident,$c12:ident,$c13:ident,$c14:ident,$c15:ident,
     $a0:expr,$a1:expr,$b0:expr,$b1:expr) => {{
        let (a0, a1, b0, b1) = ($a0, $a1, $b0, $b1);
        $c0 = vdotq_laneq_s32($c0, a0, b0, 0);
        $c1 = vdotq_laneq_s32($c1, a1, b0, 0);
        $c2 = vdotq_laneq_s32($c2, a0, b0, 1);
        $c3 = vdotq_laneq_s32($c3, a1, b0, 1);
        $c4 = vdotq_laneq_s32($c4, a0, b0, 2);
        $c5 = vdotq_laneq_s32($c5, a1, b0, 2);
        $c6 = vdotq_laneq_s32($c6, a0, b0, 3);
        $c7 = vdotq_laneq_s32($c7, a1, b0, 3);
        $c8 = vdotq_laneq_s32($c8, a0, b1, 0);
        $c9 = vdotq_laneq_s32($c9, a1, b1, 0);
        $c10 = vdotq_laneq_s32($c10, a0, b1, 1);
        $c11 = vdotq_laneq_s32($c11, a1, b1, 1);
        $c12 = vdotq_laneq_s32($c12, a0, b1, 2);
        $c13 = vdotq_laneq_s32($c13, a1, b1, 2);
        $c14 = vdotq_laneq_s32($c14, a0, b1, 3);
        $c15 = vdotq_laneq_s32($c15, a1, b1, 3);
    }};
}

#[inline]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tile<T: LeanStore, const TAIL: bool>(
    px: *const i8,
    pw: *const i8,
    k_blocks: usize,
    scale: *const f32,
    offset: *const f32,
    zero_term: *const f32,
    bias: *const f32,
    sx: *const f32,
    col_c1: *const f32,
    col_c2: *const f32,
    act: PostAct,
    bin: PostBin,
    other: *const T,
    y: *mut T,
    y_row_stride: usize,
    m_valid: usize,
    n_valid: usize,
) {
    let mut c0 = vdupq_n_s32(0);
    let mut c1 = vdupq_n_s32(0);
    let mut c2 = vdupq_n_s32(0);
    let mut c3 = vdupq_n_s32(0);
    let mut c4 = vdupq_n_s32(0);
    let mut c5 = vdupq_n_s32(0);
    let mut c6 = vdupq_n_s32(0);
    let mut c7 = vdupq_n_s32(0);
    let mut c8 = vdupq_n_s32(0);
    let mut c9 = vdupq_n_s32(0);
    let mut c10 = vdupq_n_s32(0);
    let mut c11 = vdupq_n_s32(0);
    let mut c12 = vdupq_n_s32(0);
    let mut c13 = vdupq_n_s32(0);
    let mut c14 = vdupq_n_s32(0);
    let mut c15 = vdupq_n_s32(0);
    let mut kb = 0usize;
    while kb + 2 <= k_blocks {
        unsafe {
            let off0 = kb * 32;
            let off1 = off0 + 32;
            let a0 = vld1q_s8(px.add(off0));
            let a1 = vld1q_s8(px.add(off0 + 16));
            let b0 = vld1q_s8(pw.add(off0));
            let b1 = vld1q_s8(pw.add(off0 + 16));
            let na0 = vld1q_s8(px.add(off1));
            let na1 = vld1q_s8(px.add(off1 + 16));
            let nb0 = vld1q_s8(pw.add(off1));
            let nb1 = vld1q_s8(pw.add(off1 + 16));
            sdot_block16!(
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, a0, a1, b0,
                b1
            );
            sdot_block16!(
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, na0, na1,
                nb0, nb1
            );
        }
        kb += 2;
    }
    if kb < k_blocks {
        unsafe {
            let off = kb * 32;
            let a0 = vld1q_s8(px.add(off));
            let a1 = vld1q_s8(px.add(off + 16));
            let b0 = vld1q_s8(pw.add(off));
            let b1 = vld1q_s8(pw.add(off + 16));
            sdot_block16!(
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, a0, a1, b0,
                b1
            );
        }
    }
    unsafe {
        if TAIL {
            T::lean_store_tile_tail(
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                c8,
                c9,
                c10,
                c11,
                c12,
                c13,
                c14,
                c15,
                scale,
                offset,
                zero_term,
                bias,
                sx,
                col_c1,
                col_c2,
                act,
                bin,
                other,
                y,
                y_row_stride,
                m_valid,
                n_valid,
            );
        } else {
            T::lean_store_tile_full(
                c0,
                c1,
                c2,
                c3,
                c4,
                c5,
                c6,
                c7,
                c8,
                c9,
                c10,
                c11,
                c12,
                c13,
                c14,
                c15,
                scale,
                offset,
                zero_term,
                bias,
                sx,
                col_c1,
                col_c2,
                act,
                bin,
                other,
                y,
                y_row_stride,
                m_valid,
            );
        }
    }
}

#[inline]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block<T: LeanStore>(
    lean: &LeanGemm,
    packed: &[i8],
    cols: &ColParams,
    nc: usize,
    y: *mut T,
    y_row_stride: usize,
    out_col0: usize,
    other: *const T,
    post: &PostOp<'_, T>,
) {
    let panels = nc.div_ceil(8);
    let panel_bytes = lean.k_blocks * 32;
    let wbase = lean.weights.as_ptr();
    let sc = lean.scale.as_ptr();
    let off = lean.offset.as_ptr();
    let zt = lean.zero_term.as_ptr();
    let bi = lean.bias.as_ptr();
    let sx = cols.sx.as_ptr();
    let cc1 = cols.c1.as_ptr();
    let cc2 = cols.c2.as_ptr();
    for p in 0..lean.m_panels {
        let m_valid = (lean.m - p * 8).min(8);
        let pw = unsafe { wbase.add(p * panel_bytes) };
        let rsp = unsafe { sc.add(p * 8) };
        let rop = unsafe { off.add(p * 8) };
        let rzt = unsafe { zt.add(p * 8) };
        let rbi = unsafe { bi.add(p * 8) };
        let yrow = unsafe { y.add(p * 8 * y_row_stride) };
        let orow = if post.bin == PostBin::Add {
            unsafe { other.add(p * 8 * y_row_stride) }
        } else {
            other
        };
        for q in 0..panels {
            let n_valid = (nc - q * 8).min(8);
            let px = unsafe { packed.as_ptr().add(q * panel_bytes) };
            let yptr = unsafe { yrow.add(out_col0 + q * 8) };
            let optr =
                if post.bin == PostBin::Add { unsafe { orow.add(out_col0 + q * 8) } } else { orow };
            unsafe {
                if n_valid == 8 {
                    gemm_tile::<T, false>(
                        px,
                        pw,
                        lean.k_blocks,
                        rsp,
                        rop,
                        rzt,
                        rbi,
                        sx.add(q * 8),
                        cc1.add(q * 8),
                        cc2.add(q * 8),
                        post.act,
                        post.bin,
                        optr,
                        yptr,
                        y_row_stride,
                        m_valid,
                        n_valid,
                    );
                } else {
                    gemm_tile::<T, true>(
                        px,
                        pw,
                        lean.k_blocks,
                        rsp,
                        rop,
                        rzt,
                        rbi,
                        sx.add(q * 8),
                        cc1.add(q * 8),
                        cc2.add(q * 8),
                        post.act,
                        post.bin,
                        optr,
                        yptr,
                        y_row_stride,
                        m_valid,
                        n_valid,
                    );
                }
            }
        }
    }
}

#[target_feature(enable = "dotprod,fp16")]
unsafe fn run_fused_blocks<T: LeanStore>(
    lean: &LeanGemm,
    scratch: &mut DynQuantScratch,
    x: &[T],
    x_row_stride: usize,
    n: usize,
    y: &mut [T],
    y_row_stride: usize,
    post: &PostOp<'_, T>,
) -> TractResult<()> {
    let nb = block_cols(lean.k);
    let panels = nb.div_ceil(8);
    let panel_bytes = lean.k_blocks * 32;
    scratch.quantized.resize(panels * panel_bytes, 0);
    // safe to move out? borrow fields separately
    let yptr = y.as_mut_ptr();
    let other_ptr = match post.other {
        Some(o) => o.as_ptr(),
        None => std::ptr::null(),
    };
    for n0 in (0..n).step_by(nb) {
        let nc = nb.min(n - n0);
        unsafe {
            pack_block::<T>(
                x,
                x_row_stride,
                lean.k,
                n0,
                nc,
                &mut scratch.cols,
                &mut scratch.col_sum,
                &mut scratch.quantized,
                lean.has_offset,
            );
            gemm_block::<T>(
                lean,
                &scratch.quantized,
                &scratch.cols,
                nc,
                yptr,
                y_row_stride,
                n0,
                other_ptr,
                post,
            );
        }
    }
    Ok(())
}

#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_chain_blocks<T: LeanStore>(
    lean1: &LeanGemm,
    lean2: &LeanGemm,
    scratch1: &mut DynQuantScratch,
    scratch2: &mut DynQuantScratch,
    x: &[T],
    x_row_stride: usize,
    n: usize,
    y: &mut [T],
    y_row_stride: usize,
    mid_act: PostAct,
    post: &PostOp<'_, T>,
) -> TractResult<()> {
    let nb = block_cols(lean1.k.max(lean2.k));
    let bytes_mid = lean1.m * nb * std::mem::size_of::<T>();
    let mid_words = bytes_mid.div_ceil(4);
    scratch1.mid.resize(mid_words, 0.0);
    let panels = nb.div_ceil(8);
    let pb1 = lean1.k_blocks * 32;
    let pb2 = lean2.k_blocks * 32;
    scratch1.quantized.resize(panels * pb1, 0);
    scratch2.quantized.resize(panels * pb2, 0);
    let other_ptr = match post.other {
        Some(o) => o.as_ptr(),
        None => std::ptr::null(),
    };
    let post1 = PostOp::<T> { act: mid_act, ..Default::default() };
    for n0 in (0..n).step_by(nb) {
        let nc = nb.min(n - n0);
        let mid_ptr = scratch1.mid.as_mut_ptr() as *mut T;
        let mid_len = lean1.m * nb;
        let mid_slice = unsafe { std::slice::from_raw_parts(mid_ptr as *const T, mid_len) };
        unsafe {
            pack_block::<T>(
                x,
                x_row_stride,
                lean1.k,
                n0,
                nc,
                &mut scratch1.cols,
                &mut scratch1.col_sum,
                &mut scratch1.quantized,
                lean1.has_offset,
            );
            gemm_block::<T>(
                lean1,
                &scratch1.quantized,
                &scratch1.cols,
                nc,
                mid_ptr,
                nb,
                0,
                std::ptr::null(),
                &post1,
            );
            pack_block::<T>(
                mid_slice,
                nb,
                lean2.k,
                0,
                nc,
                &mut scratch2.cols,
                &mut scratch2.col_sum,
                &mut scratch2.quantized,
                lean2.has_offset,
            );
            gemm_block::<T>(
                lean2,
                &scratch2.quantized,
                &scratch2.cols,
                nc,
                y.as_mut_ptr(),
                y_row_stride,
                n0,
                other_ptr,
                post,
            );
        }
    }
    Ok(())
}

impl LeanGemm {
    pub fn supports_layout<T: LeanStore>(
        &self,
        x_layout: MatrixLayout,
        y_layout: MatrixLayout,
        n: usize,
    ) -> bool {
        let _ = std::marker::PhantomData::<T>;
        x_layout.col_stride == 1
            && x_layout.row_stride >= n
            && y_layout.col_stride == 1
            && y_layout.row_stride >= n
            && available()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_with_post<T: LeanStore>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
        post: &PostOp<'_, T>,
    ) -> TractResult<()> {
        ensure!(self.supports_layout::<T>(x_layout, y_layout, n), "lean layout unsupported");
        ensure!(post_supported(post), "lean post unsupported");
        unsafe {
            run_fused_blocks::<T>(
                self,
                scratch,
                x,
                x_layout.row_stride,
                n,
                y,
                y_layout.row_stride,
                post,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_chain<T: LeanStore>(
        &self,
        next: &LeanGemm,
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
        ensure!(
            self.m == next.k && self.supports_layout::<T>(x_layout, y_layout, n),
            "lean chain unsupported"
        );
        ensure!(post_supported(post), "lean post unsupported");
        ensure!(
            matches!(mid_act, PostAct::None | PostAct::HardSwish),
            "lean mid activation unsupported"
        );
        unsafe {
            run_chain_blocks::<T>(
                self,
                next,
                scratch1,
                scratch2,
                x,
                x_layout.row_stride,
                n,
                y,
                y_layout.row_stride,
                mid_act,
                post,
            )
        }
    }

    /// Timing helper for microbenchmarks: whole lean run and pack-only phases.
    pub fn time_phases<T: LeanStore>(
        &self,
        x: &[T],
        x_layout: MatrixLayout,
        y_layout: MatrixLayout,
        n: usize,
        iters: usize,
    ) -> TractResult<Vec<(String, f64)>> {
        use std::time::Instant;
        let m = self.m;
        let macs = (m * self.k * n) as f64;
        let mut y = vec![T::from_f32(0.0); y_layout.last_index(m, n) + 1];
        let mut scratch = DynQuantScratch::default();
        let post = PostOp::default();
        let mut out = vec![];
        let mut whole = || -> TractResult<f64> {
            let t = Instant::now();
            for _ in 0..iters {
                unsafe {
                    run_fused_blocks::<T>(
                        self,
                        &mut scratch,
                        x,
                        x_layout.row_stride,
                        n,
                        &mut y,
                        y_layout.row_stride,
                        &post,
                    )?;
                }
            }
            Ok(t.elapsed().as_nanos() as f64 / iters as f64)
        };
        let whole_ns = whole()?;
        let nb = block_cols(self.k);
        let panels = nb.div_ceil(8);
        let panel_bytes = self.k_blocks * 32;
        let mut packed: Vec<i8> = vec![0; panels * panel_bytes];
        let mut cols = ColParams::default();
        let mut col_sum = Vec::new();
        let mut pack = || -> f64 {
            let t = Instant::now();
            for _ in 0..iters {
                for n0 in (0..n).step_by(nb) {
                    let nc = nb.min(n - n0);
                    unsafe {
                        pack_block::<T>(
                            x,
                            x_layout.row_stride,
                            self.k,
                            n0,
                            nc,
                            &mut cols,
                            &mut col_sum,
                            &mut packed,
                            self.has_offset,
                        );
                    }
                }
            }
            t.elapsed().as_nanos() as f64 / iters as f64
        };
        let pack_ns = pack();
        let mut range = || -> f64 {
            let t = Instant::now();
            for _ in 0..iters {
                for n0 in (0..n).step_by(nb) {
                    let nc = nb.min(n - n0);
                    let panels = nc.div_ceil(8);
                    let padded = panels * 8;
                    cols.begin(padded);
                    let mut cs = 0usize;
                    while cs < nc {
                        let ch = (nc - cs).min(16);
                        let mut lo = [f32::INFINITY; 16];
                        let mut hi = [f32::NEG_INFINITY; 16];
                        unsafe {
                            T::lean_measure_rows(
                                x,
                                x_layout.row_stride,
                                n0 + cs,
                                self.k,
                                &mut lo[..ch],
                                &mut hi[..ch],
                            );
                        }
                        for tt in 0..ch {
                            cols.set_range(cs + tt, lo[tt], hi[tt]);
                        }
                        cs += ch;
                    }
                }
            }
            t.elapsed().as_nanos() as f64 / iters as f64
        };
        let range_ns = range();
        out.push(("whole run (lean)".to_string(), whole_ns));
        out.push(("range+quantise+pack (lean)".to_string(), pack_ns));
        out.push(("range+params (lean)".to_string(), range_ns));
        out.push(("gemm+epilogue (lean, derived)".to_string(), (whole_ns - pack_ns).max(0.0)));
        let _ = macs;
        Ok(out)
    }
}

// Store the MAC count in the last entry's ns field? No: keep the tuple shape and
// expose it via a separate helper instead.
