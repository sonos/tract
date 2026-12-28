//! Direct f32 convolution on AVX2 and FMA, reading a zero-padded copy of the input split in
//! stride phases.
//!
//! Every output accumulates its products in one FMA chain from zero, over input channels then
//! kernel rows then kernel columns, and the bias is added last: the order and rounding of the
//! packed matrix product over lazy im2col panels, so both give the same bits.

use std::arch::x86_64::*;

const CO_BLOCK: usize = 6;

/// Geometry of a single-group, batch-of-one convolution over CHW planes, with a stride of 1 or 2
/// on both axes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DirectConv {
    pub ci: usize,
    pub co: usize,
    pub ih: usize,
    pub iw: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub oh: usize,
    pub ow: usize,
}

impl DirectConv {
    fn vector_width(&self) -> usize {
        self.ow.next_multiple_of(8)
    }

    fn phase_rows(&self) -> usize {
        self.oh + (self.kh - 1) / self.stride
    }

    fn phase_cols(&self) -> usize {
        self.vector_width() + (self.kw - 1) / self.stride
    }

    fn phase_len(&self) -> usize {
        self.phase_rows() * self.phase_cols()
    }

    fn channel_len(&self) -> usize {
        self.stride * self.stride * self.phase_len()
    }

    /// Weights from OIHW to the kernel layout: blocks of 6 output channels, each holding the 6
    /// weights of every input channel and tap, zero beyond the last output channel.
    pub fn pack(&self, oihw: &[f32]) -> Vec<f32> {
        let taps = self.kh * self.kw;
        assert_eq!(oihw.len(), self.co * self.ci * taps);
        let blocks = self.co.div_ceil(CO_BLOCK);
        let mut packed = vec![0f32; blocks * self.ci * taps * CO_BLOCK];
        for (ix, w) in packed.iter_mut().enumerate() {
            let j = ix % CO_BLOCK;
            let k = (ix / CO_BLOCK) % (self.ci * taps);
            let o = ix / CO_BLOCK / (self.ci * taps) * CO_BLOCK + j;
            if o < self.co {
                *w = oihw[o * self.ci * taps + k];
            }
        }
        packed
    }

    /// Computes `y` (CHW, `co x oh x ow`) from `x` (CHW, `ci x ih x iw`), with `weights` from
    /// [`Self::pack`] and an optional per-output-channel `bias`. `scratch` holds the padded
    /// copy and can be kept between calls.
    pub fn run(
        &self,
        x: &[f32],
        weights: &[f32],
        bias: Option<&[f32]>,
        y: &mut [f32],
        scratch: &mut Vec<f32>,
    ) {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
        assert!(self.kh >= 1 && self.kw >= 1 && (1..=2).contains(&self.stride));
        assert_eq!(x.len(), self.ci * self.ih * self.iw);
        assert_eq!(y.len(), self.co * self.oh * self.ow);
        assert_eq!(weights.len(), self.co.div_ceil(CO_BLOCK) * self.ci * self.kh * self.kw * 6);
        assert!(bias.is_none_or(|b| b.len() == self.co));
        self.fill_phases(x, scratch);
        unsafe { self.compute(scratch, weights, bias, y) }
    }

    fn fill_phases(&self, x: &[f32], scratch: &mut Vec<f32>) {
        let (s, rows, cols) = (self.stride, self.phase_rows(), self.phase_cols());
        let len = self.ci * self.channel_len();
        if scratch.len() != len {
            scratch.clear();
            scratch.resize(len, 0.0);
        }
        let first = self.pad_left % s;
        let skipped = (s - first) % s;
        let pairs =
            self.iw.saturating_sub(skipped).min((cols * s).saturating_sub(self.pad_left + skipped))
                / s;
        for (c, channel) in scratch.chunks_exact_mut(self.channel_len()).enumerate() {
            let plane = &x[c * self.ih * self.iw..][..self.ih * self.iw];
            for (r, src) in plane.chunks_exact(self.iw).enumerate() {
                let (py, i) = ((r + self.pad_top) % s, (r + self.pad_top) / s);
                if i >= rows {
                    break;
                }
                let at = |px: usize| (py * s + px) * self.phase_len() + i * cols;
                if s == 1 {
                    let n = self.iw.min(cols.saturating_sub(self.pad_left));
                    channel[at(0) + self.pad_left..][..n].copy_from_slice(&src[..n]);
                    continue;
                }
                let (even, odd) = channel.split_at_mut(at(1));
                let even = &mut even[at(0)..][..cols];
                let odd = &mut odd[..cols];
                let j = (self.pad_left + skipped) / 2;
                if skipped == 1 && self.pad_left / 2 < cols {
                    odd[self.pad_left / 2] = src[0];
                }
                let sources = src[skipped..].chunks_exact(2).take(pairs);
                for ((e, o), pair) in even[j..].iter_mut().zip(odd[j..].iter_mut()).zip(sources) {
                    *e = pair[0];
                    *o = pair[1];
                }
                let tail = skipped + 2 * pairs;
                if tail < self.iw && j + pairs < cols {
                    even[j + pairs] = src[tail];
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn compute(&self, padded: &[f32], weights: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
        let s = self.stride;
        let cols = self.phase_cols();
        let taps: Vec<usize> = (0..self.kh)
            .flat_map(|ky| {
                (0..self.kw).map(move |kx| {
                    let phase = (ky % s) * s + kx % s;
                    phase * self.phase_len() + (ky / s) * cols + kx / s
                })
            })
            .collect();
        // One flat loop over channels and taps: a per-channel loop of a few taps mispredicts its
        // exit on every channel.
        let offsets: Vec<usize> = (0..self.ci)
            .flat_map(|c| taps.iter().map(move |t| c * self.channel_len() + t))
            .collect();
        let block_len = offsets.len() * CO_BLOCK;
        let width = self.vector_width();
        for oy in 0..self.oh {
            for (block, w) in weights.chunks_exact(block_len).enumerate() {
                let mut ox = 0;
                while ox + 16 <= width {
                    let acc = unsafe { self.tile::<2>(padded, w, &offsets, oy * cols + ox) };
                    self.store(&acc, block, bias, y, oy, ox);
                    ox += 16;
                }
                if ox < width {
                    let acc = unsafe { self.tile::<1>(padded, w, &offsets, oy * cols + ox) };
                    self.store(&acc, block, bias, y, oy, ox);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn tile<const V: usize>(
        &self,
        padded: &[f32],
        weights: &[f32],
        offsets: &[usize],
        at: usize,
    ) -> [[__m256; V]; CO_BLOCK] {
        let z = _mm256_setzero_ps();
        let (mut a0, mut a1, mut a2, mut a3, mut a4, mut a5) = (z, z, z, z, z, z);
        let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5) = (z, z, z, z, z, z);
        let base = unsafe { padded.as_ptr().add(at) };
        let mut w = weights.as_ptr();
        for &offset in offsets {
            unsafe {
                let p = base.add(offset);
                let v0 = _mm256_loadu_ps(p);
                let v1 = if V == 2 { _mm256_loadu_ps(p.add(8)) } else { z };
                let k = _mm256_broadcast_ss(&*w);
                a0 = _mm256_fmadd_ps(v0, k, a0);
                if V == 2 {
                    b0 = _mm256_fmadd_ps(v1, k, b0);
                }
                let k = _mm256_broadcast_ss(&*w.add(1));
                a1 = _mm256_fmadd_ps(v0, k, a1);
                if V == 2 {
                    b1 = _mm256_fmadd_ps(v1, k, b1);
                }
                let k = _mm256_broadcast_ss(&*w.add(2));
                a2 = _mm256_fmadd_ps(v0, k, a2);
                if V == 2 {
                    b2 = _mm256_fmadd_ps(v1, k, b2);
                }
                let k = _mm256_broadcast_ss(&*w.add(3));
                a3 = _mm256_fmadd_ps(v0, k, a3);
                if V == 2 {
                    b3 = _mm256_fmadd_ps(v1, k, b3);
                }
                let k = _mm256_broadcast_ss(&*w.add(4));
                a4 = _mm256_fmadd_ps(v0, k, a4);
                if V == 2 {
                    b4 = _mm256_fmadd_ps(v1, k, b4);
                }
                let k = _mm256_broadcast_ss(&*w.add(5));
                a5 = _mm256_fmadd_ps(v0, k, a5);
                if V == 2 {
                    b5 = _mm256_fmadd_ps(v1, k, b5);
                }
                w = w.add(CO_BLOCK);
            }
        }
        let a = [a0, a1, a2, a3, a4, a5];
        let b = [b0, b1, b2, b3, b4, b5];
        std::array::from_fn(|j| std::array::from_fn(|i| if i == 0 { a[j] } else { b[j] }))
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn store<const V: usize>(
        &self,
        acc: &[[__m256; V]; CO_BLOCK],
        block: usize,
        bias: Option<&[f32]>,
        y: &mut [f32],
        oy: usize,
        ox: usize,
    ) {
        let lanes = (8 * V).min(self.ow - ox);
        for (j, acc) in acc.iter().enumerate() {
            let o = block * CO_BLOCK + j;
            if o >= self.co {
                break;
            }
            let row = (o * self.oh + oy) * self.ow + ox;
            let v: [__m256; V] = std::array::from_fn(|i| match bias {
                Some(b) => _mm256_add_ps(acc[i], _mm256_set1_ps(b[o])),
                None => acc[i],
            });
            let dst = &mut y[row..][..lanes];
            if lanes == 8 * V {
                for (i, v) in v.iter().enumerate() {
                    unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(8 * i), *v) };
                }
            } else {
                let mut out = [0f32; 16];
                for (i, v) in v.iter().enumerate() {
                    unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), *v) };
                }
                dst.copy_from_slice(&out[..lanes]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn reference(
        g: &DirectConv,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        pad_bottom: usize,
        pad_right: usize,
    ) -> Vec<f32> {
        let ph = g.ih + g.pad_top + pad_bottom;
        let pw = g.iw + g.pad_left + pad_right;
        let at = |c: usize, r: usize, q: usize| {
            if r < g.pad_top || q < g.pad_left || r - g.pad_top >= g.ih || q - g.pad_left >= g.iw {
                0.0
            } else {
                x[(c * g.ih + r - g.pad_top) * g.iw + q - g.pad_left]
            }
        };
        assert_eq!(g.oh, (ph - g.kh) / g.stride + 1);
        assert_eq!(g.ow, (pw - g.kw) / g.stride + 1);
        let mut y = vec![0f32; g.co * g.oh * g.ow];
        for o in 0..g.co {
            for oy in 0..g.oh {
                for ox in 0..g.ow {
                    let mut acc = 0f32;
                    for c in 0..g.ci {
                        for ky in 0..g.kh {
                            for kx in 0..g.kw {
                                let v = at(c, oy * g.stride + ky, ox * g.stride + kx);
                                acc = v.mul_add(w[((o * g.ci + c) * g.kh + ky) * g.kw + kx], acc);
                            }
                        }
                    }
                    y[(o * g.oh + oy) * g.ow + ox] = bias.map_or(acc, |b| acc + b[o]);
                }
            }
        }
        y
    }

    #[test]
    fn matches_fma_chain_bit_for_bit() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let cases = [
            (3, 7, 9, 9, 3, 3, 1, 1, 1, 1, 1),
            (5, 16, 12, 37, 3, 3, 1, 1, 1, 1, 1),
            (4, 6, 20, 20, 2, 2, 1, 0, 0, 1, 1),
            (2, 13, 17, 23, 5, 5, 1, 2, 2, 2, 2),
            (3, 8, 16, 16, 3, 3, 2, 1, 1, 1, 1),
            (6, 11, 15, 33, 3, 3, 2, 1, 1, 1, 1),
            (3, 5, 9, 10, 2, 2, 2, 0, 0, 0, 0),
            (2, 4, 11, 19, 1, 7, 1, 0, 3, 0, 3),
            (2, 4, 6, 6, 4, 4, 1, 3, 3, 0, 0),
            (3, 4, 13, 14, 5, 5, 2, 2, 2, 2, 2),
            (2, 3, 9, 9, 3, 3, 2, 0, 1, 1, 0),
            (2, 7, 12, 31, 4, 4, 2, 1, 1, 1, 1),
        ];
        for (ci, co, ih, iw, kh, kw, stride, pt, pl, pb, pr) in cases {
            let oh = (ih + pt + pb - kh) / stride + 1;
            let ow = (iw + pl + pr - kw) / stride + 1;
            let g =
                DirectConv { ci, co, ih, iw, kh, kw, stride, pad_top: pt, pad_left: pl, oh, ow };
            let x: Vec<f32> =
                (0..ci * ih * iw).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
            let mut x2 = x.clone();
            x2[0] = -0.0;
            x2[1] = f32::INFINITY;
            x2[x.len() / 2] = f32::NAN;
            let w: Vec<f32> =
                (0..co * ci * kh * kw).map(|i| ((i * 53 % 97) as f32 - 48.0) / 31.0).collect();
            let mut w2 = w.clone();
            w2[w.len() - 1] = f32::INFINITY;
            let bias: Vec<f32> = (0..co).map(|i| i as f32 * 0.25 - 1.0).collect();
            for (x, w) in [(&x, &w), (&x2, &w), (&x, &w2)] {
                for b in [None, Some(bias.as_slice())] {
                    let expected = reference(&g, x, w, b, pb, pr);
                    let mut y = vec![0f32; co * oh * ow];
                    g.run(x, &g.pack(w), b, &mut y, &mut vec![]);
                    for (ix, (a, e)) in y.iter().zip(&expected).enumerate() {
                        assert!(
                            a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
                            "{g:?} at {ix}: {a} vs {e}"
                        );
                    }
                }
            }
        }
    }
}
