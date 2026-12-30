//! Winograd F(m x m, r x r) convolution with AVX2 and FMA over 8x8 tiles (`m = 9 - r`, r from 2
//! to 7): an `r x r`, stride 1 convolution padded by `pad` before and `r - 1 - pad` after on both
//! axes, of a `ci x h x w` plane stack into `co` planes. Its rounding differs from a direct convolution, so
//! callers only reach it behind an explicit opt-in.
use std::arch::x86_64::*;

/// The interpolation points of the 8-point transforms, the eighth being the point at infinity.
const POINTS: [f64; 7] = [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5];

const K: usize = 8;
const N: usize = K * K;

/// Row `j` of the kernel transform G: `p_j^k / prod_{l != j}(p_j - p_l)`, then `e_{r-1}`.
fn g_row(j: usize, k: usize, r: usize) -> f64 {
    if j == K - 1 {
        return (k == r - 1) as u8 as f64;
    }
    let p = POINTS[j];
    let f: f64 = POINTS.iter().enumerate().filter(|(l, _)| *l != j).map(|(_, q)| p - q).product();
    p.powi(k as i32) / f
}

/// The largest input or weight magnitude the transform takes; past it, or on a non-finite input,
/// [`Shape::run`] declines and stores nothing.
pub const MAX_MAGNITUDE: f32 = 1.0e12;

/// Geometry of a Winograd F(6x6, 3x3) convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    ci: usize,
    co: usize,
    h: usize,
    w: usize,
    r: usize,
    pad: usize,
}

/// Per-run working buffers of a [`Shape`].
#[derive(Clone, Debug)]
pub struct Scratch {
    x: Vec<__m256>,
    y: Vec<__m256>,
    panel: Vec<__m256>,
    c8_input: Vec<f32>,
}

impl Shape {
    /// A plan for an `r x r` kernel, `r` from 2 to 7, padded by `pad < r` before each axis, from
    /// `ci` input to `co` output channels, both multiples of 8, over `h x w` planes.
    pub fn new(ci: usize, co: usize, h: usize, w: usize, r: usize, pad: usize) -> Option<Self> {
        if ci == 0
            || co == 0
            || ci % 8 != 0
            || co % 8 != 0
            || h == 0
            || w == 0
            || !(2..=7).contains(&r)
            || pad >= r
        {
            return None;
        }
        Some(Self { ci, co, h, w, r, pad })
    }

    /// Transforms OIHW `r x r` weights into the layout [`Shape::run`] reads.
    pub fn pack(self, w: &[f32]) -> Vec<f32> {
        let r = self.r;
        let mut packed = vec![0.; K * K * self.ci * self.co];
        assert_eq!(w.len(), r * r * self.ci * self.co);
        for o in 0..self.co {
            for i in 0..self.ci {
                for y in 0..K {
                    for x in 0..K {
                        let mut a = 0.;
                        for j in 0..r {
                            for k in 0..r {
                                a += g_row(y, j, r)
                                    * g_row(x, k, r)
                                    * f64::from(w[((o * self.ci + i) * r + j) * r + k]);
                            }
                        }
                        packed[(((y * K + x) * (self.co / 8) + o / 8) * self.ci + i) * 8 + o % 8] =
                            a as f32;
                    }
                }
            }
        }
        packed
    }

    pub fn scratch(self) -> Scratch {
        // All-zero bits is a valid __m256 regardless of native ISA.
        let zero: __m256 = unsafe { std::mem::zeroed() };
        Scratch {
            x: vec![zero; N * self.ci],
            y: vec![zero; N * self.co],
            panel: vec![zero; N * 8],
            c8_input: vec![0.; self.ci * self.h * self.w],
        }
    }

    /// Convolves `x` (CHW) with packed weights `w` and per-channel bias `b` into `out` (CHW).
    /// Returns false, leaving `out` untouched, when the CPU lacks AVX2 or FMA, a buffer does
    /// not match the shape, or an input is non-finite or larger than [`MAX_MAGNITUDE`].
    pub fn run(
        self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
        scratch: &mut Scratch,
    ) -> bool {
        let area = self.h * self.w;
        if !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || w.len() != N * self.ci * self.co
            || b.len() != self.co
            || x.len() != area * self.ci
            || out.len() != area * self.co
            || scratch.x.len() != N * self.ci
            || scratch.y.len() != N * self.co
            || scratch.panel.len() != N * 8
            || scratch.c8_input.len() != area * self.ci
        {
            return false;
        }
        unsafe {
            match self.r {
                2 => self.eval::<7>(x, w, b, out, scratch),
                3 => self.eval::<6>(x, w, b, out, scratch),
                4 => self.eval::<5>(x, w, b, out, scratch),
                5 => self.eval::<4>(x, w, b, out, scratch),
                6 => self.eval::<3>(x, w, b, out, scratch),
                _ => self.eval::<2>(x, w, b, out, scratch),
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval<const O: usize>(
        self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
        sc: &mut Scratch,
    ) -> bool {
        let (h, wd) = (self.h, self.w);
        let area = h * wd;
        let tiles_x = wd.div_ceil(O);
        let total = tiles_x * h.div_ceil(O);
        let z = _mm256_setzero_ps();
        let pad = self.pad;
        let mut valid = _mm256_cmp_ps::<_CMP_EQ_OQ>(z, z);
        let sign = _mm256_set1_ps(-0.0);
        let max = _mm256_set1_ps(MAX_MAGNITUDE);
        let mut scalar_valid = true;
        for i in (0..self.ci).step_by(8) {
            let dst = &mut sc.c8_input[i * area..(i + 8) * area];
            let body = area / 8 * 8;
            for j in (0..body).step_by(8) {
                let r: [__m256; 8] = std::array::from_fn(|c| unsafe {
                    let value = _mm256_loadu_ps(x.as_ptr().add((i + c) * area + j));
                    let abs = _mm256_andnot_ps(sign, value);
                    valid = _mm256_and_ps(valid, _mm256_cmp_ps::<_CMP_LE_OQ>(abs, max));
                    value
                });
                for (k, v) in transpose(r).into_iter().enumerate() {
                    unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add((j + k) * 8), v) };
                }
            }
            for j in body..area {
                for c in 0..8 {
                    let value = x[(i + c) * area + j];
                    scalar_valid &= value.abs() <= MAX_MAGNITUDE;
                    dst[j * 8 + c] = value;
                }
            }
        }
        if _mm256_movemask_ps(valid) != 0xff || !scalar_valid {
            return false;
        }
        for first in (0..total).step_by(8) {
            let active = (total - first).min(8);
            let xs: [usize; 8] = std::array::from_fn(|l| O * ((first + l) % tiles_x));
            let ys: [usize; 8] = std::array::from_fn(|l| O * ((first + l) / tiles_x));
            for i in (0..self.ci).step_by(8) {
                let src = &sc.c8_input[i * area..(i + 8) * area];
                for lane in 0..8 {
                    let tile: [[__m256; K]; K] = std::array::from_fn(|row| {
                        bt(std::array::from_fn(|col| {
                            if lane >= active {
                                return z;
                            }
                            let Some((sx, sy)) = (xs[lane] + col)
                                .checked_sub(pad)
                                .zip((ys[lane] + row).checked_sub(pad))
                            else {
                                return z;
                            };
                            if sx < wd && sy < h {
                                unsafe { _mm256_loadu_ps(src.as_ptr().add(8 * (sy * wd + sx))) }
                            } else {
                                z
                            }
                        }))
                    });
                    let columns = (0..K).map(|c| bt(std::array::from_fn(|r| tile[r][c])));
                    for (c, v) in columns.enumerate() {
                        for (r, v) in v.iter().enumerate() {
                            sc.panel[(r * K + c) * 8 + lane] = *v;
                        }
                    }
                }
                for (p, src) in sc.panel.chunks_exact(8).enumerate() {
                    let v = transpose(src.try_into().unwrap());
                    sc.x[p * self.ci + i..p * self.ci + i + 8].copy_from_slice(&v);
                }
            }
            for p in 0..N {
                for o in (0..self.co).step_by(8) {
                    let mut a = [z; 8];
                    for i in 0..self.ci {
                        let x = unsafe { *sc.x.get_unchecked(p * self.ci + i) };
                        let weights = unsafe {
                            w.as_ptr().add(((p * (self.co / 8) + o / 8) * self.ci + i) * 8)
                        };
                        for (j, a) in a.iter_mut().enumerate() {
                            *a = _mm256_fmadd_ps(x, _mm256_set1_ps(unsafe { *weights.add(j) }), *a);
                        }
                    }
                    for (j, a) in a.into_iter().enumerate() {
                        sc.y[(o + j) * N + p] = a;
                    }
                }
            }
            for (c, plane) in out.chunks_exact_mut(area).enumerate() {
                let vals = &sc.y[c * N..][..N];
                let mid: [[__m256; O]; K] =
                    std::array::from_fn(|r| at::<O>(std::array::from_fn(|col| vals[r * K + col])));
                let b = _mm256_set1_ps(b[c]);
                let mut row_vecs = [[z; 8]; O];
                for j in 0..O {
                    let v = at::<O>(std::array::from_fn(|r| mid[r][j]));
                    for (i, value) in v.into_iter().enumerate() {
                        row_vecs[i][j] = _mm256_add_ps(value, b);
                    }
                }
                for (i, row) in row_vecs.into_iter().enumerate() {
                    let rows = transpose(row);
                    for l in 0..active {
                        let (yy, xx) = (ys[l] + i, xs[l]);
                        if yy >= h || xx >= wd {
                            continue;
                        }
                        let n = (wd - xx).min(O);
                        let mut lanes = [0f32; 8];
                        unsafe {
                            _mm256_storeu_ps(lanes.as_mut_ptr(), rows[l]);
                            std::ptr::copy_nonoverlapping(
                                lanes.as_ptr(),
                                plane.as_mut_ptr().add(yy * wd + xx),
                                n,
                            );
                        }
                    }
                }
            }
        }
        true
    }
}

#[target_feature(enable = "avx2")]
fn bt(x: [__m256; K]) -> [__m256; K] {
    let a = |x, y| _mm256_add_ps(x, y);
    let s = |x, y| _mm256_sub_ps(x, y);
    let m = |x, y| _mm256_mul_ps(x, _mm256_set1_ps(y));
    let mut d = [_mm256_setzero_ps(); K];
    d[0] = a(s(x[6], x[0]), m(s(x[2], x[4]), 5.25));
    d[7] = a(s(x[7], x[1]), m(s(x[3], x[5]), 5.25));
    let q1 = a(x[6], s(x[2], m(x[4], 4.25)));
    let r1 = a(x[5], s(x[1], m(x[3], 4.25)));
    let q2 = a(x[6], s(m(x[2], 0.25), m(x[4], 1.25)));
    let r2 = a(m(x[5], 2.), s(m(x[1], 0.5), m(x[3], 2.5)));
    let q3 = a(x[6], s(m(x[2], 4.), m(x[4], 5.)));
    let r3 = a(m(x[5], 0.5), s(m(x[1], 2.), m(x[3], 2.5)));
    d[1] = a(q1, r1);
    d[2] = s(q1, r1);
    d[3] = a(q2, r2);
    d[4] = s(q2, r2);
    d[5] = a(q3, r3);
    d[6] = s(q3, r3);
    d
}

/// The output transform A^T: `d[i] = sum_j p_j^i x[j]`, plus `x[7]` on the last row.
#[target_feature(enable = "avx2")]
fn at<const O: usize>(x: [__m256; K]) -> [__m256; O] {
    let a = |x, y| _mm256_add_ps(x, y);
    let s = |x, y| _mm256_sub_ps(x, y);
    let m = |x, y| _mm256_mul_ps(x, _mm256_set1_ps(y));
    let (s1, d1, s2, d2, s3, d3) =
        (a(x[1], x[2]), s(x[1], x[2]), a(x[3], x[4]), s(x[3], x[4]), a(x[5], x[6]), s(x[5], x[6]));
    std::array::from_fn(|i| {
        let (two, half) = (2f32.powi(i as i32), 0.5f32.powi(i as i32));
        let v = match i {
            0 => a(a(x[0], s1), a(s2, s3)),
            _ if i % 2 == 0 => a(s1, a(m(s2, two), m(s3, half))),
            _ => a(d1, a(m(d2, two), m(d3, half))),
        };
        if i == O - 1 && i > 0 { a(v, x[7]) } else { v }
    })
}

#[target_feature(enable = "avx2")]
fn transpose(r: [__m256; 8]) -> [__m256; 8] {
    let a: [__m256; 8] = std::array::from_fn(|i| {
        if i % 2 == 0 {
            _mm256_unpacklo_ps(r[i], r[i + 1])
        } else {
            _mm256_unpackhi_ps(r[i - 1], r[i])
        }
    });
    let b = [
        _mm256_shuffle_ps::<0x44>(a[0], a[2]),
        _mm256_shuffle_ps::<0xEE>(a[0], a[2]),
        _mm256_shuffle_ps::<0x44>(a[1], a[3]),
        _mm256_shuffle_ps::<0xEE>(a[1], a[3]),
        _mm256_shuffle_ps::<0x44>(a[4], a[6]),
        _mm256_shuffle_ps::<0xEE>(a[4], a[6]),
        _mm256_shuffle_ps::<0x44>(a[5], a[7]),
        _mm256_shuffle_ps::<0xEE>(a[5], a[7]),
    ];
    std::array::from_fn(|i| {
        if i < 4 {
            _mm256_permute2f128_ps::<0x20>(b[i], b[i + 4])
        } else {
            _mm256_permute2f128_ps::<0x31>(b[i - 4], b[i])
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_at_borders_and_tails() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        for (ci, co, h, w, r, pad) in [
            (16, 8, 7, 9, 3, 1),
            (32, 16, 18, 18, 3, 1),
            (8, 24, 13, 20, 3, 1),
            (64, 64, 20, 20, 3, 1),
            (16, 8, 7, 9, 5, 2),
            (32, 16, 17, 22, 5, 2),
            (16, 8, 7, 9, 7, 3),
            (32, 16, 17, 22, 7, 3),
            (16, 8, 7, 9, 2, 0),
            (32, 16, 17, 22, 2, 1),
            (16, 8, 9, 7, 4, 1),
            (16, 8, 9, 7, 6, 2),
        ] {
            let shape = Shape::new(ci, co, h, w, r, pad).unwrap();
            let area = h * w;
            let x: Vec<_> = (0..ci * area).map(|i| (i % 251) as f32 * 0.002 - 0.25).collect();
            let wt: Vec<_> =
                (0..ci * co * r * r).map(|i| (i % 101) as f32 * 0.0004 - 0.02).collect();
            let b: Vec<_> = (0..co).map(|i| i as f32 * 0.0005).collect();
            let mut out = vec![f32::NAN; co * area];
            assert!(shape.run(&x, &shape.pack(&wt), &b, &mut out, &mut shape.scratch()));
            for c in 0..co {
                for y in 0..h {
                    for z in 0..w {
                        let mut reference = f64::from(b[c]);
                        for i in 0..ci {
                            for ky in 0..r {
                                let yy = (y + ky).wrapping_sub(pad);
                                for kx in 0..r {
                                    let xx = (z + kx).wrapping_sub(pad);
                                    if yy < h && xx < w {
                                        reference +=
                                            f64::from(wt[((c * ci + i) * r + ky) * r + kx])
                                                * f64::from(x[(i * h + yy) * w + xx]);
                                    }
                                }
                            }
                        }
                        let v = out[(c * h + y) * w + z];
                        assert!(
                            (f64::from(v) - reference).abs() < 5e-5,
                            "{shape:?} C{c} y={y} x={z}: {v} vs {reference}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn declines_without_storing() {
        assert!(Shape::new(12, 64, 80, 80, 3, 1).is_none());
        assert!(Shape::new(16, 64, 80, 80, 8, 1).is_none());
        let shape = Shape::new(16, 8, 10, 10, 3, 1).unwrap();
        let other = Shape::new(16, 8, 12, 10, 3, 1).unwrap();
        let mut x = vec![0.0; 16 * 100];
        let packed = vec![0.0; 64 * 16 * 8];
        let bias = vec![0.0; 8];
        let mut out = vec![2.0; 8 * 100];
        assert!(!shape.run(&x, &packed, &bias, &mut out, &mut other.scratch()));
        let mut scratch = shape.scratch();
        for v in [f32::INFINITY, f32::NAN, 1.0e13] {
            x[99] = v;
            assert!(!shape.run(&x, &packed, &bias, &mut out, &mut scratch));
        }
        assert!(out.iter().all(|&v| v == 2.0));
    }
}
