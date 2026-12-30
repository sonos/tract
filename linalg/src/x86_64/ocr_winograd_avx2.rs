use std::arch::x86_64::*;
const F6_G: [[f32; 3]; 8] = [
    [-1.0, 0.0, 0.0],
    [-0.2222222222222222, -0.2222222222222222, -0.2222222222222222],
    [-0.2222222222222222, 0.2222222222222222, -0.2222222222222222],
    [0.011111111111111112, 0.022222222222222223, 0.044444444444444446],
    [0.011111111111111112, -0.022222222222222223, 0.044444444444444446],
    [0.7111111111111111, 0.35555555555555557, 0.17777777777777778],
    [0.7111111111111111, -0.35555555555555557, 0.17777777777777778],
    [0.0, 0.0, 1.0],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    ci: usize,
    co: usize,
    s: usize,
    k: usize,
    o: usize,
}
#[derive(Clone, Debug)]
pub struct Scratch {
    x: Vec<__m256>,
    y: Vec<__m256>,
    panel: Vec<__m256>,
    c8_input: Vec<f32>,
}
impl Shape {
    pub fn new(ci: usize, co: usize, s: usize, o: usize) -> Option<Self> {
        if ci != 256 || co != 64 || !matches!(s, 80 | 144) || o != 6 {
            return None;
        }
        Some(Self { ci, co, s, k: o + 2, o })
    }
    pub fn pack(self, w: &[f32]) -> Vec<f32> {
        let g = &F6_G;
        let r = 3;
        let mut packed = vec![0.; self.k * self.k * self.ci * self.co];
        assert_eq!(w.len(), r * r * self.ci * self.co);
        for o in 0..self.co {
            for i in 0..self.ci {
                for y in 0..self.k {
                    for x in 0..self.k {
                        let mut a = 0.;
                        for j in 0..r {
                            for k in 0..r {
                                a += f64::from(g[y][j])
                                    * f64::from(g[x][k])
                                    * f64::from(w[((o * self.ci + i) * r + j) * r + k]);
                            }
                        }
                        packed[(((y * self.k + x) * (self.co / 8) + o / 8) * self.ci + i) * 8
                            + o % 8] = a as f32;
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
            x: vec![zero; self.k * self.k * self.ci],
            y: vec![zero; self.k * self.k * self.co],
            panel: vec![zero; self.k * self.k * 8],
            c8_input: vec![0.; self.ci * self.s * self.s],
        }
    }
    pub fn run(
        self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
        scratch: &mut Scratch,
    ) -> bool {
        let area = self.s * self.s;
        let n = self.k * self.k;
        if !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || w.len() != n * self.ci * self.co
            || b.len() != self.co
            || x.len() != area * self.ci
            || out.len() != area * self.co
            || scratch.x.len() != n * self.ci
            || scratch.y.len() != n * self.co
            || scratch.panel.len() != n * 8
            || scratch.c8_input.len() != area * self.ci
        {
            return false;
        }
        // SAFETY: Shape only constructs supported even output tiles; extents and CPU were checked.
        unsafe { self.eval::<8, 6, 64>(x, w, b, out, scratch) }
    }
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval<const K: usize, const O: usize, const N: usize>(
        self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        out: &mut [f32],
        sc: &mut Scratch,
    ) -> bool {
        let side = self.s;
        let area = side * side;
        let width = side.div_ceil(O);
        let total = width * width;
        let z = _mm256_setzero_ps();
        let pad = 1;
        // Reject non-finite or unusually large inputs before output stores. Bounding
        // both operands also leaves headroom for the larger F(6,3) intermediates.
        let mut valid = _mm256_cmp_ps::<_CMP_EQ_OQ>(z, z);
        let sign = _mm256_set1_ps(-0.0);
        let max = _mm256_set1_ps(1.0e12);
        {
            for i in (0..self.ci).step_by(8) {
                let dst = &mut sc.c8_input[i * area..(i + 8) * area];
                for j in (0..area).step_by(8) {
                    let r: [__m256; 8] = std::array::from_fn(|c| unsafe {
                        let value = _mm256_loadu_ps(x.as_ptr().add((i + c) * area + j));
                        let abs = _mm256_andnot_ps(sign, value);
                        valid = _mm256_and_ps(valid, _mm256_cmp_ps::<_CMP_LE_OQ>(abs, max));
                        value
                    });
                    for (k, v) in transpose(r).into_iter().enumerate() {
                        unsafe {
                            _mm256_storeu_ps(dst.as_mut_ptr().add((j + k) * 8), v);
                        }
                    }
                }
            }
        }
        if _mm256_movemask_ps(valid) != 0xff {
            return false;
        }
        for first in (0..total).step_by(8) {
            let active = (total - first).min(8);
            let xs: [usize; 8] = std::array::from_fn(|l| O * ((first + l) % width));
            let ys: [usize; 8] = std::array::from_fn(|l| O * ((first + l) / width));
            {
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
                                if sx < side && sy < side {
                                    unsafe {
                                        _mm256_loadu_ps(src.as_ptr().add(8 * (sy * side + sx)))
                                    }
                                } else {
                                    z
                                }
                            }))
                        });
                        #[allow(clippy::needless_range_loop)]
                        for c in 0..K {
                            let v = bt::<K>(std::array::from_fn(|r| tile[r][c]));
                            for (r, vr) in v.into_iter().enumerate() {
                                sc.panel[(r * K + c) * 8 + lane] = vr;
                            }
                        }
                    }
                    for (p, src) in sc.panel.as_chunks::<8>().0.iter().enumerate() {
                        let v = transpose(*src);
                        sc.x[p * self.ci + i..p * self.ci + i + 8].copy_from_slice(&v);
                    }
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
                        for (j, aj) in a.iter_mut().enumerate() {
                            *aj =
                                _mm256_fmadd_ps(x, _mm256_set1_ps(unsafe { *weights.add(j) }), *aj);
                        }
                    }
                    for (j, aj) in a.into_iter().enumerate() {
                        sc.y[(o + j) * N + p] = aj;
                    }
                }
            }
            for (c, plane) in out.chunks_exact_mut(area).enumerate() {
                let vals = &sc.y[c * N..][..N];
                let mid: [[__m256; O]; K] = std::array::from_fn(|r| {
                    at(std::array::from_fn::<_, K, _>(|col| vals[r * K + col]))
                });
                let b = _mm256_set1_ps(b[c]);
                let mut row_vecs = [[z; 8]; O];
                for j in 0..O {
                    let v = at::<K, O>(std::array::from_fn(|r| mid[r][j]));
                    for (i, value) in v.into_iter().enumerate() {
                        row_vecs[i][j] = _mm256_add_ps(value, b);
                    }
                }
                for (i, row) in row_vecs.into_iter().enumerate() {
                    let rows = transpose(row);
                    for l in 0..active {
                        let (yy, xx) = (ys[l] + i, xs[l]);
                        if yy >= side || xx >= side {
                            continue;
                        }
                        let n = (side - xx).min(O);
                        unsafe {
                            let ptr = plane.as_mut_ptr().add(yy * side + xx);
                            let low = _mm256_castps256_ps128(rows[l]);
                            if n >= 4 {
                                _mm_storeu_ps(ptr, low);
                                if n == 6 {
                                    _mm_storel_epi64(
                                        ptr.add(4).cast(),
                                        _mm_castps_si128(_mm256_extractf128_ps::<1>(rows[l])),
                                    );
                                } else if n == 5 {
                                    _mm_store_ss(ptr.add(4), _mm256_extractf128_ps::<1>(rows[l]));
                                }
                            } else if n == 2 {
                                _mm_storel_epi64(ptr.cast(), _mm_castps_si128(low));
                            } else {
                                let mask: [i32; 8] = std::array::from_fn(|k| -(i32::from(k < n)));
                                _mm256_maskstore_ps(
                                    ptr,
                                    _mm256_loadu_si256(mask.as_ptr().cast()),
                                    rows[l],
                                );
                            }
                        }
                    }
                }
            }
        }
        true
    }
}
#[target_feature(enable = "avx2")]
fn bt<const K: usize>(x: [__m256; K]) -> [__m256; K] {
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
#[target_feature(enable = "avx2")]
fn at<const K: usize, const O: usize>(x: [__m256; K]) -> [__m256; O] {
    let a = |x, y| _mm256_add_ps(x, y);
    let s = |x, y| _mm256_sub_ps(x, y);
    let m = |x, y| _mm256_mul_ps(x, _mm256_set1_ps(y));
    let mut d = [_mm256_setzero_ps(); O];
    let (s1, d1, s2, d2, s3, d3) =
        (a(x[1], x[2]), s(x[1], x[2]), a(x[3], x[4]), s(x[3], x[4]), a(x[5], x[6]), s(x[5], x[6]));
    d[0] = a(a(x[0], s1), a(s2, s3));
    d[1] = a(d1, a(m(d2, 2.), m(d3, 0.5)));
    d[2] = a(s1, a(m(s2, 4.), m(s3, 0.25)));
    d[3] = a(d1, a(m(d2, 8.), m(d3, 0.125)));
    d[4] = a(s1, a(m(s2, 16.), m(s3, 0.0625)));
    d[5] = a(a(d1, x[7]), a(m(d2, 32.), m(d3, 0.03125)));
    d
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
    fn packed_f6_matches_direct_at_borders_and_tails() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        let (ci, co) = (256, 64);
        for side in [80, 144] {
            let shape = Shape::new(ci, co, side, 6).unwrap();
            let area = side * side;
            let x: Vec<_> = (0..ci * area).map(|i| (i % 251) as f32 * 0.002 - 0.25).collect();
            let w: Vec<_> = (0..ci * co * 9).map(|i| (i % 101) as f32 * 0.0004 - 0.02).collect();
            let b: Vec<_> = (0..co).map(|i| i as f32 * 0.0005).collect();
            let mut out = vec![f32::NAN; co * area];
            assert!(shape.run(&x, &shape.pack(&w), &b, &mut out, &mut shape.scratch()));
            assert!(out.iter().all(|v| v.is_finite()));
            for c in [0, 7, 8, co - 1] {
                for y in [0, 5, 6, side / 2, side - 2, side - 1] {
                    for z in [0, 5, 6, side / 2, side - 2, side - 1] {
                        let mut reference = f64::from(b[c]);
                        for i in 0..ci {
                            for ky in 0..3 {
                                let yy = (y + ky).wrapping_sub(1);
                                for kx in 0..3 {
                                    let xx = (z + kx).wrapping_sub(1);
                                    if yy < side && xx < side {
                                        let ww = w[((c * ci + i) * 3 + ky) * 3 + kx];
                                        reference += f64::from(ww)
                                            * f64::from(x[(i * side + yy) * side + xx]);
                                    }
                                }
                            }
                        }
                        let v = out[(c * side + y) * side + z];
                        assert!(
                            (f64::from(v) - reference).abs() < 5e-5,
                            "side {side}, C{c}, y={y}, x={z}: {v} vs {reference}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unsafe_domain_or_incompatible_scratch_does_not_store() {
        assert!(Shape::new(usize::MAX, 64, 80, 6).is_none());
        assert!(Shape::new(256, 64, 144, 4).is_none());
        let shape = Shape::new(256, 64, 80, 6).unwrap();
        let other = Shape::new(256, 64, 144, 6).unwrap();
        let mut x = vec![0.0; 256 * 80 * 80];
        let packed = vec![0.0; 64 * 64 * 256];
        let bias = vec![0.0; 64];
        let mut out = vec![2.0; 64 * 80 * 80];
        assert!(!shape.run(&x, &packed, &bias, &mut out, &mut other.scratch()));
        let mut scratch = shape.scratch();
        for v in [f32::INFINITY, f32::NAN, 1.0e13] {
            x[100] = v;
            assert!(!shape.run(&x, &packed, &bias, &mut out, &mut scratch));
        }
        assert!(out.iter().all(|&v| v == 2.0));
    }
}
