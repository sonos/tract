/// Depthwise convolution along an axis the output is contiguous on: `len` output points, each
/// the bias plus every `taps[t] * input[offsets[t] + i * in_stride]`.
///
/// Same contract as the aarch64 and wasm kernels. The arithmetic is the scalar walk's, in the
/// same order: the bias, then one multiply and one add per tap. It uses no FMA, so every output
/// is bit-identical to the scalar path and a plan gives the same results with or without this
/// kernel. Input strides 1 and 2 are vectorised at any tap count; other strides stay scalar.
///
/// # Safety
/// `input.offset(offsets[t] + i * in_stride)` must be readable for every tap and every `i` below
/// `len`, and `len` output points writable from `output`. The CPU must support AVX.
#[cfg(target_arch = "x86_64")]
pub unsafe fn depthwise_w_f32(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    offsets: &[isize],
    bias: f32,
    len: usize,
    in_stride: isize,
) {
    unsafe {
        match in_stride {
            1 => vectorized::<1>(input, output, taps, offsets, bias, len),
            2 => vectorized::<2>(input, output, taps, offsets, bias, len),
            _ => scalar(input, output, taps, offsets, bias, 0, len, in_stride),
        }
    }
}

/// Loads eight points at input stride 1 or 2. Stride 2 reads one unused element after
/// its last point, so its caller must retain a following point inside the input run.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn load8<const STRIDE: isize>(p: *const f32) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        if STRIDE == 1 {
            _mm256_loadu_ps(p)
        } else {
            let a = _mm256_loadu_ps(p);
            let b = _mm256_loadu_ps(p.add(8));
            let lo = _mm256_permute2f128_ps(a, b, 0x20);
            let hi = _mm256_permute2f128_ps(a, b, 0x31);
            _mm256_shuffle_ps(lo, hi, 0x88)
        }
    }
}

/// Input strides 1 and 2, with the tap count taken at runtime.
///
/// Taps are the outer loop and 32 output points the inner one: four 8-lane accumulators give
/// the adder independent chains, and each tap's broadcast is paid once per 32 points. Real 3x3,
/// 7x7 or 9x9 kernels reach here with 9, 49 or 81 taps.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn vectorized<const STRIDE: isize>(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    offsets: &[isize],
    bias: f32,
    len: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let biasv = _mm256_set1_ps(bias);
        let in_stride = STRIDE;
        let extra = usize::from(STRIDE == 2);
        let mut i = 0usize;
        while i + 32 + extra <= len {
            let mut a0 = biasv;
            let mut a1 = biasv;
            let mut a2 = biasv;
            let mut a3 = biasv;
            for (tap, offset) in taps.iter().zip(offsets) {
                let k = _mm256_set1_ps(*tap);
                let p = input.offset(*offset + i as isize * in_stride);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(load8::<STRIDE>(p), k));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(load8::<STRIDE>(p.offset(8 * in_stride)), k));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(load8::<STRIDE>(p.offset(16 * in_stride)), k));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(load8::<STRIDE>(p.offset(24 * in_stride)), k));
            }
            _mm256_storeu_ps(output.add(i), a0);
            _mm256_storeu_ps(output.add(i + 8), a1);
            _mm256_storeu_ps(output.add(i + 16), a2);
            _mm256_storeu_ps(output.add(i + 24), a3);
            i += 32;
        }
        while i + 8 + extra <= len {
            let mut acc = biasv;
            for (tap, offset) in taps.iter().zip(offsets) {
                let x = load8::<STRIDE>(input.offset(*offset + i as isize * in_stride));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(x, _mm256_set1_ps(*tap)));
            }
            _mm256_storeu_ps(output.add(i), acc);
            i += 8;
        }
        scalar(input, output, taps, offsets, bias, i, len, in_stride);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
unsafe fn scalar(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    offsets: &[isize],
    bias: f32,
    from: usize,
    len: usize,
    in_stride: isize,
) {
    unsafe {
        for i in from..len {
            let mut sum = bias;
            for (tap, offset) in taps.iter().zip(offsets) {
                sum += tap * *input.offset(*offset + i as isize * in_stride);
            }
            *output.add(i) = sum;
        }
    }
}

/// Geometry of one channel plane of a 2D depthwise convolution with unit dilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthwisePlane {
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub oh: usize,
    pub ow: usize,
}

impl DepthwisePlane {
    /// The widest kernel [`depthwise_plane_f32`] takes.
    pub const MAX_KW: usize = 32;

    /// Whether [`depthwise_plane_f32`] takes this geometry.
    pub fn supported(&self) -> bool {
        (1..=2).contains(&self.stride_h)
            && (1..=2).contains(&self.stride_w)
            && self.kw >= 1
            && self.kw <= Self::MAX_KW
            && self.kh >= 1
            && self.h > 0
            && self.w > 0
            && self.oh > 0
            && self.ow > 0
    }

    /// The first and past-the-last 8-wide output vectors of a row whose lanes all read inside
    /// the row for every tap, the overread of a stride-2 load included.
    #[cfg(target_arch = "x86_64")]
    fn clean_vectors(&self) -> (usize, usize) {
        let vectors = self.ow / 8;
        let clean = |v: usize| {
            let first = (v * 8 * self.stride_w) as isize - self.pad_left as isize;
            let last = ((v * 8 + 7) * self.stride_w + self.kw - 1) as isize
                - self.pad_left as isize
                + (self.stride_w == 2) as isize;
            first >= 0 && last < self.w as isize
        };
        let Some(start) = (0..vectors).find(|&v| clean(v)) else { return (0, 0) };
        let end = (start..vectors).find(|&v| !clean(v)).unwrap_or(vectors);
        (start, end)
    }
}

/// One channel plane of a 2D depthwise convolution with unit dilation and strides of 1 or 2:
/// `output[oy, ox]` is the bias plus, for every tap whose input point lies inside the plane, in
/// row-major tap order, `input[oy * stride_h + ky - pad_top, ox * stride_w + kx - pad_left] *
/// taps[ky * kw + kx]`, one multiply and one add per tap, no FMA. Taps falling in the padding
/// are skipped rather than multiplied by zero, so every output is bit-identical to the
/// zone walk of the depthwise op, which applies the same rule.
///
/// # Safety
/// `input` must be readable for `h * w` points, `output` writable for `oh * ow`, `taps` must
/// hold `kh * kw` values, the geometry must be [`DepthwisePlane::supported`] and the CPU must
/// support AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
pub unsafe fn depthwise_plane_f32(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    bias: f32,
    g: &DepthwisePlane,
) {
    use std::arch::x86_64::*;
    unsafe {
        debug_assert!(g.supported() && taps.len() == g.kh * g.kw);
        let (clean_start, clean_end) = g.clean_vectors();
        let vectors = g.ow.div_ceil(8);
        let border: Vec<usize> =
            (0..clean_start).chain(clean_end.max(clean_start)..vectors).collect();
        if !border.is_empty()
            && border.len() * g.kh * g.kw >= vectors * 2
            && bias.to_bits() != (-0.0f32).to_bits()
            && taps.iter().all(|t| t.is_finite())
        {
            return plane_padded(input, output, taps, bias, g);
        }
        let per_vector = 3 * g.kw + 1;
        let mut masks = vec![_mm256_setzero_si256(); border.len() * per_vector];
        let in_row = |ix: isize| ix >= 0 && ix < g.w as isize;
        for (b, &v) in border.iter().enumerate() {
            let lanes = (g.ow - v * 8).min(8);
            let x0 = (v * 8 * g.stride_w) as isize - g.pad_left as isize;
            let table = &mut masks[b * per_vector..][..per_vector];
            let as_mask = |bits: [bool; 8]| {
                let m = bits.map(|b| -(b as i32));
                _mm256_loadu_si256(m.as_ptr() as *const __m256i)
            };
            for kx in 0..g.kw {
                let base = x0 + kx as isize;
                let take =
                    std::array::from_fn(|l| l < lanes && in_row(base + (l * g.stride_w) as isize));
                table[3 * kx] = as_mask(take);
                table[3 * kx + 1] = as_mask(std::array::from_fn(|l| in_row(base + l as isize)));
                table[3 * kx + 2] = as_mask(std::array::from_fn(|l| in_row(base + 8 + l as isize)));
            }
            table[3 * g.kw] = as_mask(std::array::from_fn(|l| l < lanes));
        }
        let ky_range = |oy: usize| {
            let iy0 = (oy * g.stride_h) as isize - g.pad_top as isize;
            ((-iy0).max(0) as usize, (g.h as isize - iy0).clamp(0, g.kh as isize) as usize)
        };
        let mut oy = 0;
        while oy < g.oh {
            let (ky_lo, ky_hi) = ky_range(oy);
            let mut rows = 1;
            while rows < 4 && oy + rows < g.oh && ky_range(oy + rows) == (ky_lo, ky_hi) {
                rows += 1;
            }
            for oy in oy..oy + rows {
                let iy0 = (oy * g.stride_h) as isize - g.pad_top as isize;
                let out_row = output.add(oy * g.ow);
                let mut v = clean_start;
                while v + 8 <= clean_end {
                    plane_clean::<8>(input, out_row, taps, bias, g, iy0, ky_lo, ky_hi, v);
                    v += 8;
                }
                while v + 4 <= clean_end {
                    plane_clean::<4>(input, out_row, taps, bias, g, iy0, ky_lo, ky_hi, v);
                    v += 4;
                }
                while v < clean_end {
                    plane_clean::<1>(input, out_row, taps, bias, g, iy0, ky_lo, ky_hi, v);
                    v += 1;
                }
            }
            for (b, &v) in border.iter().enumerate() {
                let m = &masks[b * per_vector..][..per_vector];
                macro_rules! masked {
                    ($s: literal) => {
                        match rows {
                            4 => plane_masked::<4, $s>(
                                input, output, taps, bias, g, oy, ky_lo, ky_hi, v, m,
                            ),
                            3 => plane_masked::<3, $s>(
                                input, output, taps, bias, g, oy, ky_lo, ky_hi, v, m,
                            ),
                            2 => plane_masked::<2, $s>(
                                input, output, taps, bias, g, oy, ky_lo, ky_hi, v, m,
                            ),
                            _ => plane_masked::<1, $s>(
                                input, output, taps, bias, g, oy, ky_lo, ky_hi, v, m,
                            ),
                        }
                    };
                }
                if g.stride_w == 1 { masked!(1) } else { masked!(2) }
            }
            oy += rows;
        }
    }
}

std::thread_local! {
    static PADDED_PLANE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`depthwise_plane_f32`] over a zero-padded copy of the plane, every vector taking every tap.
/// A padding tap adds a signed zero to the sum, which leaves it unchanged as long as the sum is
/// never `-0.0`: it starts at a bias other than `-0.0`, and an add yields `-0.0` only from two
/// `-0.0`. A finite tap keeps the product of a padding zero a zero, so the outputs match the
/// skipping rule bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn plane_padded(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    bias: f32,
    g: &DepthwisePlane,
) {
    let vectors = g.ow.div_ceil(8);
    let pw = (vectors * 8 - 1) * g.stride_w + g.kw + (g.stride_w == 2) as usize;
    let ph = (g.oh - 1) * g.stride_h + g.kh;
    let padded = DepthwisePlane { h: ph, w: pw, pad_top: 0, pad_left: 0, ow: vectors * 8, ..*g };
    PADDED_PLANE.with_borrow_mut(|buf| unsafe {
        buf.clear();
        buf.resize(ph * pw + vectors * 8, 0.0);
        let (plane, out_row) = buf.split_at_mut(ph * pw);
        let rows = g.h.min(ph.saturating_sub(g.pad_top));
        let cols = g.w.min(pw.saturating_sub(g.pad_left));
        for y in 0..rows {
            std::ptr::copy_nonoverlapping(
                input.add(y * g.w),
                plane.as_mut_ptr().add((y + g.pad_top) * pw + g.pad_left),
                cols,
            );
        }
        for oy in 0..g.oh {
            let iy0 = (oy * g.stride_h) as isize;
            let mut v = 0;
            while v + 8 <= vectors {
                plane_clean::<8>(
                    plane.as_ptr(),
                    out_row.as_mut_ptr(),
                    taps,
                    bias,
                    &padded,
                    iy0,
                    0,
                    g.kh,
                    v,
                );
                v += 8;
            }
            while v + 4 <= vectors {
                plane_clean::<4>(
                    plane.as_ptr(),
                    out_row.as_mut_ptr(),
                    taps,
                    bias,
                    &padded,
                    iy0,
                    0,
                    g.kh,
                    v,
                );
                v += 4;
            }
            while v < vectors {
                plane_clean::<1>(
                    plane.as_ptr(),
                    out_row.as_mut_ptr(),
                    taps,
                    bias,
                    &padded,
                    iy0,
                    0,
                    g.kh,
                    v,
                );
                v += 1;
            }
            std::ptr::copy_nonoverlapping(out_row.as_ptr(), output.add(oy * g.ow), g.ow);
        }
    })
}

/// `N` adjacent output vectors from `first`, all of whose lanes read inside the row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn plane_clean<const N: usize>(
    input: *const f32,
    out_row: *mut f32,
    taps: &[f32],
    bias: f32,
    g: &DepthwisePlane,
    iy0: isize,
    ky_lo: usize,
    ky_hi: usize,
    first: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = [_mm256_set1_ps(bias); N];
        let x0 = (first * 8 * g.stride_w) as isize - g.pad_left as isize;
        for ky in ky_lo..ky_hi {
            let row = input.offset((iy0 + ky as isize) * g.w as isize + x0);
            let row_taps = taps.as_ptr().add(ky * g.kw);
            for kx in 0..g.kw {
                let k = _mm256_set1_ps(*row_taps.add(kx));
                let p = row.add(kx);
                for (n, acc) in acc.iter_mut().enumerate() {
                    let x = if g.stride_w == 1 {
                        load8::<1>(p.add(n * 8))
                    } else {
                        load8::<2>(p.add(n * 16))
                    };
                    *acc = _mm256_add_ps(*acc, _mm256_mul_ps(x, k));
                }
            }
        }
        for (n, acc) in acc.iter().enumerate() {
            _mm256_storeu_ps(out_row.add((first + n) * 8), *acc);
        }
    }
}

/// One output vector at the same position on `R` rows sharing their tap rows, with lanes
/// reading outside the row or past the row end: those lanes skip the tap, the others take it as
/// in [`plane_clean`]. `masks` holds, per kernel column, the lanes taking the tap and the two
/// in-row masks of the 16 points a stride-2 load spans, then the lanes to store.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
unsafe fn plane_masked<const R: usize, const S: usize>(
    input: *const f32,
    output: *mut f32,
    taps: &[f32],
    bias: f32,
    g: &DepthwisePlane,
    oy: usize,
    ky_lo: usize,
    ky_hi: usize,
    vector: usize,
    masks: &[std::arch::x86_64::__m256i],
) {
    use std::arch::x86_64::*;
    unsafe {
        let x0 = (vector * 8 * S) as isize - g.pad_left as isize;
        let mut acc = [_mm256_set1_ps(bias); R];
        for ky in ky_lo..ky_hi {
            let row_taps = taps.as_ptr().add(ky * g.kw);
            for kx in 0..g.kw {
                let k = _mm256_set1_ps(*row_taps.add(kx));
                let take = masks[3 * kx];
                for (r, acc) in acc.iter_mut().enumerate() {
                    let iy = ((oy + r) * g.stride_h + ky) as isize - g.pad_top as isize;
                    let p = input.wrapping_offset(iy * g.w as isize + x0 + kx as isize);
                    let x = if S == 1 {
                        _mm256_maskload_ps(p, take)
                    } else {
                        let a = _mm256_maskload_ps(p, masks[3 * kx + 1]);
                        let b = _mm256_maskload_ps(p.wrapping_add(8), masks[3 * kx + 2]);
                        let lo = _mm256_permute2f128_ps(a, b, 0x20);
                        let hi = _mm256_permute2f128_ps(a, b, 0x31);
                        _mm256_shuffle_ps(lo, hi, 0x88)
                    };
                    let sum = _mm256_add_ps(*acc, _mm256_mul_ps(x, k));
                    *acc = _mm256_blendv_ps(*acc, sum, _mm256_castsi256_ps(take));
                }
            }
        }
        for (r, acc) in acc.iter().enumerate() {
            _mm256_maskstore_ps(output.add((oy + r) * g.ow + vector * 8), masks[3 * g.kw], *acc);
        }
    }
}

bail_stub!(x86_64; pub unsafe fn depthwise_w_f32(
    *const f32, *mut f32, &[f32], &[isize], f32, usize, isize
));

submit_routine!(x86_64; DepthwiseWF32, DepthwiseW, "x86_64_avx_depthwise_w_f32", depthwise_w_f32,
    isa(X86_64Avx));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn reference(
        input: &[f32],
        taps: &[f32],
        offsets: &[isize],
        bias: f32,
        len: usize,
        in_stride: isize,
        center: usize,
    ) -> Vec<f32> {
        (0..len)
            .map(|i| {
                taps.iter().zip(offsets).fold(bias, |sum, (tap, offset)| {
                    sum + tap * input[(center as isize + offset + i as isize * in_stride) as usize]
                })
            })
            .collect()
    }

    fn compare(taps: usize, len: usize, in_stride: isize) {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        let k: Vec<f32> = (0..taps).map(|t| (t as f32 * 0.7).sin()).collect();
        let offsets: Vec<isize> = (0..taps as isize).map(|t| t - taps as isize / 2).collect();
        let center = taps;
        let extent = if len == 0 {
            center * 2
        } else {
            (center as isize + offsets.last().unwrap() + (len - 1) as isize * in_stride + 1)
                as usize
        };
        let input: Vec<f32> = (0..extent).map(|i| (i as f32 * 0.37).cos()).collect();
        let expected = reference(&input, &k, &offsets, 0.25, len, in_stride, center);
        let mut output = vec![0f32; len];
        unsafe {
            depthwise_w_f32(
                input.as_ptr().add(center),
                output.as_mut_ptr(),
                &k,
                &offsets,
                0.25,
                len,
                in_stride,
            )
        };
        // Same operations in the same order: the results must match bit for bit.
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&output), bits(&expected), "taps {taps} len {len} stride {in_stride}");
    }

    fn plane_reference(input: &[f32], taps: &[f32], bias: f32, g: &DepthwisePlane) -> Vec<f32> {
        let mut out = vec![];
        for oy in 0..g.oh {
            for ox in 0..g.ow {
                let mut sum = bias;
                for ky in 0..g.kh {
                    for kx in 0..g.kw {
                        let iy = (oy * g.stride_h + ky) as isize - g.pad_top as isize;
                        let ix = (ox * g.stride_w + kx) as isize - g.pad_left as isize;
                        if iy >= 0 && iy < g.h as isize && ix >= 0 && ix < g.w as isize {
                            sum += input[iy as usize * g.w + ix as usize] * taps[ky * g.kw + kx];
                        }
                    }
                }
                out.push(sum);
            }
        }
        out
    }

    #[test]
    fn plane_matches_reference_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        for (k, pad) in [(1usize, 0usize), (2, 0), (3, 1), (3, 0), (5, 2), (7, 3), (9, 4), (3, 2)] {
            for stride in [1, 2] {
                for (h, w) in [
                    (1usize, 1usize),
                    (5, 7),
                    (8, 8),
                    (13, 40),
                    (20, 80),
                    (9, 33),
                    (17, 65),
                    (20, 20),
                ] {
                    let oh = (h + 2 * pad).saturating_sub(k) / stride + 1;
                    let ow = (w + 2 * pad).saturating_sub(k) / stride + 1;
                    if h + 2 * pad < k || w + 2 * pad < k {
                        continue;
                    }
                    let g = DepthwisePlane {
                        h,
                        w,
                        kh: k,
                        kw: k,
                        stride_h: stride,
                        stride_w: stride,
                        pad_top: pad,
                        pad_left: pad,
                        oh,
                        ow,
                    };
                    let smooth: Vec<f32> = (0..h * w).map(|i| (i as f32 * 0.37).cos()).collect();
                    let zeros: Vec<f32> =
                        (0..h * w).map(|i| [0.0, -0.0, -1e-30, 1e-30][i % 4]).collect();
                    let taps: Vec<f32> = (0..k * k).map(|t| (t as f32 * 0.7).sin()).collect();
                    let mut infinite = taps.clone();
                    infinite[0] = f32::INFINITY;
                    for (input, taps) in [(&smooth, &taps), (&zeros, &taps), (&smooth, &infinite)] {
                        for bias in [-0.25, 0.0, -0.0] {
                            let expected = plane_reference(input, taps, bias, &g);
                            let mut output = vec![f32::NAN; oh * ow];
                            unsafe {
                                depthwise_plane_f32(
                                    input.as_ptr(),
                                    output.as_mut_ptr(),
                                    taps,
                                    bias,
                                    &g,
                                )
                            };
                            let bits =
                                |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert_eq!(bits(&output), bits(&expected), "{g:?} {bias}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matches_scalar_bit_for_bit() {
        for taps in [1, 2, 3, 4, 5, 9, 25, 49, 81] {
            for len in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 224] {
                compare(taps, len, 1);
                compare(taps, len, 2);
                compare(taps, len, 3);
            }
        }
    }
}
