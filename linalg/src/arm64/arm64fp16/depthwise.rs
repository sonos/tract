//! f16 depthwise kernels: the f32 `arm64simd` depthwise contracts on eight-lane halves,
//! accumulating in f16. Loads and stores go through the u16 NEON intrinsics and only the fused
//! multiply-add is assembly, the f16 NEON intrinsics not being available on stable Rust.

use tract_data::half::f16;

/// `acc + a * b`, lane by lane, on eight f16 lanes carried as u16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fma(
    acc: std::arch::aarch64::uint16x8_t,
    a: std::arch::aarch64::uint16x8_t,
    b: std::arch::aarch64::uint16x8_t,
) -> std::arch::aarch64::uint16x8_t {
    let mut acc = acc;
    unsafe {
        std::arch::asm!(
            "fmla {acc:v}.8h, {a:v}.8h, {b:v}.8h",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    acc
}

/// `acc + a * b`, on one f16.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn fma_scalar(acc: f16, a: f16, b: f16) -> f16 {
    let mut bits = acc.to_bits();
    unsafe {
        std::arch::asm!(
            "fmadd {acc:h}, {a:h}, {b:h}, {acc:h}",
            acc = inout(vreg) bits,
            a = in(vreg) a.to_bits(),
            b = in(vreg) b.to_bits(),
            options(pure, nomem, nostack, preserves_flags)
        );
    }
    f16::from_bits(bits)
}

/// [`crate::routines::DepthwiseWF16`]: input strides 1 and 2 are vectorised, eight output
/// points per vector, the last vector of a run overlapping the one before it. Every other
/// stride, and the points a vector cannot reach, stay scalar. No lane reads past
/// `offsets[t] + (len - 1) * in_stride`.
///
/// # Safety
/// As [`crate::routines::DepthwiseWF32`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn depthwise_w_f16(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: f16,
    len: usize,
    in_stride: isize,
) {
    unsafe {
        match in_stride {
            1 => strided::<1>(input, output, taps, offsets, bias, len),
            2 => strided::<2>(input, output, taps, offsets, bias, len),
            _ => scalar_w(input, output, taps, offsets, bias, 0, len, in_stride),
        }
    }
}

/// Eight consecutive output points' inputs, `S` elements apart, from `p`. Reads `8 * S`
/// elements, `S - 1` more than it keeps.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
unsafe fn load8<const S: usize>(p: *const f16) -> std::arch::aarch64::uint16x8_t {
    unsafe {
        use std::arch::aarch64::*;
        let p = p as *const u16;
        match S {
            1 => vld1q_u16(p),
            _ => vld2q_u16(p).0,
        }
    }
}

/// Taps outer and four vectors inner, so a long run keeps four independent accumulation chains
/// and pays each tap's broadcast once per 32 points. A remainder of at least nine points is one
/// more pass ending on the run's last reachable point, recomputing the points it shares with
/// the pass before; less than that stays with the eight-point passes below.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn strided<const S: usize>(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: f16,
    len: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        // load8 reads past its last point at stride 2, into the next output point's inputs, so
        // that point has to be in the run too.
        let spare = (S > 1) as usize;
        let biasv = vdupq_n_u16(bias.to_bits());
        let pass = |at: usize| {
            let mut acc = [biasv; 4];
            for (&tap, &offset) in taps.iter().zip(offsets) {
                let k = vdupq_n_u16(tap.to_bits());
                let p = input.offset(offset).add(at * S);
                for (v, a) in acc.iter_mut().enumerate() {
                    *a = fma(*a, load8::<S>(p.add(8 * v * S)), k);
                }
            }
            for (v, a) in acc.iter().enumerate() {
                vst1q_u16(output.add(at + 8 * v) as *mut u16, *a);
            }
        };
        let mut i = 0usize;
        while i + 32 + spare <= len {
            pass(i);
            i += 32;
        }
        if i + 9 + spare <= len && len >= 32 + spare {
            pass(len - 32 - spare);
            i = len - spare;
        }
        while i + spare < len && len >= 8 + spare {
            let at = i.min(len - 8 - spare);
            let mut acc = biasv;
            for (&tap, &offset) in taps.iter().zip(offsets) {
                let p = input.offset(offset).add(at * S);
                acc = fma(acc, load8::<S>(p), vdupq_n_u16(tap.to_bits()));
            }
            vst1q_u16(output.add(at) as *mut u16, acc);
            i = at + 8;
        }
        scalar_w(input, output, taps, offsets, bias, i, len, S as isize);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn s2_pass<const V: usize>(
    row_ptrs: [*const f16; 3],
    k: &[std::arch::aarch64::uint16x8_t; 9],
    biasv: std::arch::aarch64::uint16x8_t,
    dst_row: *mut f16,
    x: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut acc = [biasv; V];
        for ky in 0..3 {
            let p = row_ptrs[ky].add(2 * x) as *const u16;
            let mut e = [biasv; V];
            let mut o = [biasv; V];
            for j in 0..V {
                let v = vld2q_u16(p.add(16 * j));
                e[j] = v.0;
                o[j] = v.1;
            }
            let next = vdupq_n_u16(*p.add(16 * V));
            let mut sh = [biasv; V];
            for j in 0..V {
                let nxt = if j + 1 < V { e[j + 1] } else { next };
                sh[j] = vextq_u16(e[j], nxt, 1);
            }
            let (k0, k1, k2) = (k[3 * ky], k[3 * ky + 1], k[3 * ky + 2]);
            for j in 0..V {
                acc[j] = fma(acc[j], e[j], k0);
                acc[j] = fma(acc[j], o[j], k1);
                acc[j] = fma(acc[j], sh[j], k2);
            }
        }
        for (j, a) in acc.iter().enumerate() {
            vst1q_u16(dst_row.add(x + 8 * j) as *mut u16, *a);
        }
    }
}

/// A 3x3 stride-2 depthwise convolution of an f16 plane that was copied into a zero-padded
/// buffer, 32 output columns per pass. Each input row is loaded once per pass as pairs, the
/// three horizontal taps are the even, odd and shifted-even lanes, and four output rows share
/// nothing so callers use the plane kernel once. Returns `false`, having written nothing, for a
/// width under 32 or any tap count other than 9.
///
/// # Safety
/// `input` starts at the top-left of the padded plane and must be readable for `rows` rows of
/// `width` outputs at stride 2 plus two kernel rows, each `in_stride` elements apart; `output`
/// receives `rows * width` f16 values and does not overlap the input.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn depthwise_s2_3x3_f16(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    bias: f16,
    width: usize,
    rows: usize,
    in_stride: isize,
) -> bool {
    if width < 32 || taps.len() != 9 {
        return false;
    }
    unsafe {
        use std::arch::aarch64::*;
        let biasv = vdupq_n_u16(bias.to_bits());
        let mut k = [biasv; 9];
        for (kt, &tap) in k.iter_mut().zip(taps) {
            *kt = vdupq_n_u16(tap.to_bits());
        }
        let out_stride = width as isize;
        for y in 0..rows as isize {
            let p0 = input.offset(2 * y * in_stride);
            let row_ptrs = [p0, p0.offset(in_stride), p0.offset(2 * in_stride)];
            let dst_row = output.offset(y * out_stride);
            let mut x = 0usize;
            while x + 32 <= width {
                s2_pass::<4>(row_ptrs, &k, biasv, dst_row, x);
                x += 32;
            }
            let mut rem = width - x;
            if rem >= 25 {
                s2_pass::<4>(row_ptrs, &k, biasv, dst_row, width - 32);
            } else {
                if rem >= 16 {
                    s2_pass::<2>(row_ptrs, &k, biasv, dst_row, x);
                    x += 16;
                    rem -= 16;
                }
                if rem >= 8 {
                    s2_pass::<1>(row_ptrs, &k, biasv, dst_row, x);
                    rem -= 8;
                }
                if rem > 0 {
                    s2_pass::<1>(row_ptrs, &k, biasv, dst_row, width - 8);
                }
            }
        }
    }
    true
}

bail_stub!(aarch64; pub unsafe fn depthwise_s2_3x3_f16(
    *const f16, *mut f16, &[f16], f16, usize, usize, isize
) -> bool);

submit_routine!(aarch64; DepthwiseS2F16, DepthwiseS2, "arm64fp16_depthwise_s2_3x3_f16", depthwise_s2_3x3_f16,
    isa(Aarch64Fp16));

/// Output columns [`depthwise_rows_f16`] computes per pass.
#[cfg(target_arch = "aarch64")]
pub const ROWS_PASS_WIDTH: usize = 32;

/// The f16 [`crate::arm64::arm64simd_depthwise_rows_f32`]: 3x3 or 5x5 stride-1 depthwise
/// convolution of a zero-padded plane, several output rows per input load. Returns `false`,
/// having written nothing, for any other kernel size or a `width` under [`ROWS_PASS_WIDTH`].
///
/// # Safety
/// As [`crate::arm64::arm64simd_depthwise_rows_f32`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn depthwise_rows_f16(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    kh: usize,
    kw: usize,
    bias: f16,
    width: usize,
    rows: usize,
    in_stride: isize,
    out_stride: isize,
) -> bool {
    if width < ROWS_PASS_WIDTH || taps.len() != kh * kw {
        return false;
    }
    unsafe {
        match (kh, kw) {
            (3, 3) => {
                rows_groups::<3, 3>(input, output, taps, bias, width, rows, in_stride, out_stride)
            }
            (5, 5) => {
                rows_groups::<5, 5>(input, output, taps, bias, width, rows, in_stride, out_stride)
            }
            _ => return false,
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_groups<const KH: usize, const KW: usize>(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    bias: f16,
    width: usize,
    rows: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        let mut y = 0isize;
        let rows = rows as isize;
        while y + 4 <= rows {
            rows_columns::<4, KH, KW>(
                input.offset(y * in_stride),
                output.offset(y * out_stride),
                taps,
                bias,
                width,
                in_stride,
                out_stride,
            );
            y += 4;
        }
        if y + 2 <= rows {
            rows_columns::<2, KH, KW>(
                input.offset(y * in_stride),
                output.offset(y * out_stride),
                taps,
                bias,
                width,
                in_stride,
                out_stride,
            );
            y += 2;
        }
        if y < rows {
            rows_columns::<1, KH, KW>(
                input.offset(y * in_stride),
                output.offset(y * out_stride),
                taps,
                bias,
                width,
                in_stride,
                out_stride,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_columns<const R: usize, const KH: usize, const KW: usize>(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    bias: f16,
    width: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        let mut x = 0usize;
        while x + ROWS_PASS_WIDTH <= width {
            rows_pass::<R, KH, KW>(input, output, taps, bias, x, in_stride, out_stride);
            x += ROWS_PASS_WIDTH;
        }
        if x < width {
            rows_pass::<R, KH, KW>(
                input,
                output,
                taps,
                bias,
                width - ROWS_PASS_WIDTH,
                in_stride,
                out_stride,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn rows_pass<const R: usize, const KH: usize, const KW: usize>(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    bias: f16,
    x: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut acc = [[vdupq_n_u16(bias.to_bits()); 4]; R];
        for i in 0..R + KH - 1 {
            let row = input.offset(i as isize * in_stride).add(x) as *const u16;
            for dx in 0..KW {
                let mut v = [vdupq_n_u16(0); 4];
                for j in 0..4 {
                    v[j] = vld1q_u16(row.add(dx + 8 * j));
                }
                for r in 0..R {
                    if i >= r && i - r < KH {
                        let k = vld1q_dup_u16(taps.as_ptr().add((i - r) * KW + dx) as *const u16);
                        for j in 0..4 {
                            acc[r][j] = fma(acc[r][j], v[j], k);
                        }
                    }
                }
            }
        }
        for r in 0..R {
            for j in 0..4 {
                vst1q_u16(
                    output.offset(r as isize * out_stride).add(x + 8 * j) as *mut u16,
                    acc[r][j],
                );
            }
        }
    }
}

bail_stub!(aarch64; pub unsafe fn depthwise_rows_f16(
    *const f16, *mut f16, &[f16], usize, usize, f16, usize, usize, isize, isize
) -> bool);

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn scalar_w(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: f16,
    from: usize,
    len: usize,
    in_stride: isize,
) {
    unsafe {
        for i in from..len {
            let mut sum = bias;
            for (&tap, &offset) in taps.iter().zip(offsets) {
                sum = fma_scalar(sum, tap, *input.offset(offset + i as isize * in_stride));
            }
            *output.add(i) = sum;
        }
    }
}

bail_stub!(aarch64; pub unsafe fn depthwise_w_f16(
    *const f16, *mut f16, &[f16], &[isize], f16, usize, isize
));

/// [`crate::routines::DepthwiseCF16`]: 32 then 8 channels per step, the remaining channels
/// scalar.
///
/// # Safety
/// As [`crate::routines::DepthwiseCF32`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn depthwise_c_f16(
    input: *const f16,
    output: *mut f16,
    kernel: *const f16,
    tap_indices: &[usize],
    offsets: &[isize],
    bias: *const f16,
    channels: usize,
    k_stride: usize,
    len: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let ld = |p: *const f16| vld1q_u16(p as *const u16);
        let mut i = 0usize;
        while i + POSITIONS <= len {
            let iptr = input.offset(i as isize * in_stride);
            let optr = output.offset(i as isize * out_stride);
            let mut c = 0usize;
            while c + 32 <= channels {
                let b0 = ld(bias.add(c));
                let b1 = ld(bias.add(c + 8));
                let b2 = ld(bias.add(c + 16));
                let b3 = ld(bias.add(c + 24));
                let mut acc = [[b0, b1, b2, b3]; POSITIONS];
                for (&kix, &off) in tap_indices.iter().zip(offsets) {
                    let kt = kernel.add(kix * k_stride + c);
                    let k0 = ld(kt);
                    let k1 = ld(kt.add(8));
                    let k2 = ld(kt.add(16));
                    let k3 = ld(kt.add(24));
                    let xt = iptr.offset(off).add(c);
                    for (p, a) in acc.iter_mut().enumerate() {
                        let x = xt.offset(p as isize * in_stride);
                        a[0] = fma(a[0], ld(x), k0);
                        a[1] = fma(a[1], ld(x.add(8)), k1);
                        a[2] = fma(a[2], ld(x.add(16)), k2);
                        a[3] = fma(a[3], ld(x.add(24)), k3);
                    }
                }
                for (p, a) in acc.iter().enumerate() {
                    let o = optr.offset(p as isize * out_stride).add(c);
                    vst1q_u16(o as *mut u16, a[0]);
                    vst1q_u16(o.add(8) as *mut u16, a[1]);
                    vst1q_u16(o.add(16) as *mut u16, a[2]);
                    vst1q_u16(o.add(24) as *mut u16, a[3]);
                }
                c += 32;
            }
            while c + 16 <= channels {
                let (b0, b1) = (ld(bias.add(c)), ld(bias.add(c + 8)));
                let mut acc = [[b0, b1]; POSITIONS];
                for (&kix, &off) in tap_indices.iter().zip(offsets) {
                    let kt = kernel.add(kix * k_stride + c);
                    let (k0, k1) = (ld(kt), ld(kt.add(8)));
                    let xt = iptr.offset(off).add(c);
                    for (p, a) in acc.iter_mut().enumerate() {
                        let x = xt.offset(p as isize * in_stride);
                        a[0] = fma(a[0], ld(x), k0);
                        a[1] = fma(a[1], ld(x.add(8)), k1);
                    }
                }
                for (p, a) in acc.iter().enumerate() {
                    let o = optr.offset(p as isize * out_stride).add(c);
                    vst1q_u16(o as *mut u16, a[0]);
                    vst1q_u16(o.add(8) as *mut u16, a[1]);
                }
                c += 16;
            }
            for p in 0..POSITIONS as isize {
                let (iptr, optr) = (iptr.offset(p * in_stride), optr.offset(p * out_stride));
                position(iptr, optr, kernel, tap_indices, offsets, bias, channels, k_stride, c);
            }
            i += POSITIONS;
        }
        for i in i..len {
            let iptr = input.offset(i as isize * in_stride);
            let optr = output.offset(i as isize * out_stride);
            position(iptr, optr, kernel, tap_indices, offsets, bias, channels, k_stride, 0);
        }
    }
}

/// Output positions [`depthwise_c_f16`] computes together, so one tap's kernel vectors serve all
/// of them.
#[cfg(target_arch = "aarch64")]
const POSITIONS: usize = 4;

/// One output position of [`depthwise_c_f16`], channels `from..channels`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn position(
    iptr: *const f16,
    optr: *mut f16,
    kernel: *const f16,
    tap_indices: &[usize],
    offsets: &[isize],
    bias: *const f16,
    channels: usize,
    k_stride: usize,
    from: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let ld = |p: *const f16| vld1q_u16(p as *const u16);
        let mut c = from;
        while c + 32 <= channels {
            let mut acc =
                [ld(bias.add(c)), ld(bias.add(c + 8)), ld(bias.add(c + 16)), ld(bias.add(c + 24))];
            for (&kix, &off) in tap_indices.iter().zip(offsets) {
                let kt = kernel.add(kix * k_stride + c);
                let xt = iptr.offset(off).add(c);
                for (v, a) in acc.iter_mut().enumerate() {
                    *a = fma(*a, ld(xt.add(8 * v)), ld(kt.add(8 * v)));
                }
            }
            for (v, a) in acc.iter().enumerate() {
                vst1q_u16(optr.add(c + 8 * v) as *mut u16, *a);
            }
            c += 32;
        }
        while c + 8 <= channels {
            let mut acc = ld(bias.add(c));
            for (&kix, &off) in tap_indices.iter().zip(offsets) {
                acc = fma(acc, ld(iptr.offset(off).add(c)), ld(kernel.add(kix * k_stride + c)));
            }
            vst1q_u16(optr.add(c) as *mut u16, acc);
            c += 8;
        }
        while c < channels {
            let mut sum = *bias.add(c);
            for (&kix, &off) in tap_indices.iter().zip(offsets) {
                sum = fma_scalar(sum, *kernel.add(kix * k_stride + c), *iptr.offset(off).add(c));
            }
            *optr.add(c) = sum;
            c += 1;
        }
    }
}

bail_stub!(aarch64; pub unsafe fn depthwise_c_f16(
    *const f16, *mut f16, *const f16, &[usize], &[isize], *const f16, usize, usize, usize, isize,
    isize
));

submit_routine!(aarch64; DepthwiseWF16, DepthwiseW, "arm64fp16_depthwise_w_f16", depthwise_w_f16,
    isa(Aarch64Fp16));
submit_routine!(aarch64; DepthwiseRowsF16, DepthwiseRows, "arm64fp16_depthwise_rows_f16", depthwise_rows_f16,
    isa(Aarch64Fp16));
submit_routine!(aarch64; DepthwiseCF16, DepthwiseC, "arm64fp16_depthwise_c_f16", depthwise_c_f16,
    isa(Aarch64Fp16));

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn h(x: f32) -> f16 {
        f16::from_f32(x)
    }

    /// The f32 sum of the f16 terms, with the bound an f16 accumulation of them stays within.
    fn reference(terms: impl Iterator<Item = f32>, bias: f32) -> (f32, f32) {
        let (mut sum, mut abs) = (bias, bias.abs());
        for t in terms {
            sum += t;
            abs += t.abs();
        }
        (sum, abs * 4e-3 + 1e-3)
    }

    fn compare_w(taps: usize, len: usize, in_stride: isize) {
        if !crate::arm64::has_fp16() {
            return;
        }
        let k: Vec<f16> = (0..taps).map(|t| h((t as f32 * 0.7).sin())).collect();
        let offsets: Vec<isize> = (0..taps as isize).map(|t| t - taps as isize / 2).collect();
        let center = taps;
        let input: Vec<f16> = (0..center + (len - 1) * in_stride as usize + center)
            .map(|i| h((i as f32 * 0.11).cos()))
            .collect();
        let mut got = vec![f16::ZERO; len];
        unsafe {
            depthwise_w_f16(
                input.as_ptr().add(center),
                got.as_mut_ptr(),
                &k,
                &offsets,
                h(0.25),
                len,
                in_stride,
            )
        };
        for (i, g) in got.iter().enumerate() {
            let (want, tol) = reference(
                k.iter().zip(&offsets).map(|(t, o)| {
                    t.to_f32()
                        * input[(center as isize + o + i as isize * in_stride) as usize].to_f32()
                }),
                0.25,
            );
            assert!(
                (g.to_f32() - want).abs() <= tol,
                "taps={taps} len={len} stride={in_stride} at {i}: got {g}, want {want}"
            );
        }
    }

    #[test]
    fn s2_3x3_matches_reference() {
        if !crate::arm64::has_fp16() {
            return;
        }
        let k: Vec<f16> = (0..9).map(|t| h((t as f32 * 0.7 + 0.3).sin())).collect();
        for width in [32usize, 33, 40, 41, 48, 57, 63, 64, 65, 72, 89, 113, 121] {
            for rows in [1usize, 2, 5] {
                let stride = 2 * width + 1;
                let height = 2 * rows + 1;
                let padded: Vec<f16> = (0..stride * height)
                    .map(|i| h(((i * 37 % 101) as f32 - 50.0) * 0.03125))
                    .collect();
                let bias = h(0.125);
                let mut got = vec![f16::ZERO; width * rows];
                let done = unsafe {
                    depthwise_s2_3x3_f16(
                        padded.as_ptr(),
                        got.as_mut_ptr(),
                        &k,
                        bias,
                        width,
                        rows,
                        stride as isize,
                    )
                };
                assert!(done);
                for y in 0..rows {
                    for x in 0..width {
                        let (mut want, mut abs) = (bias.to_f32(), bias.to_f32().abs());
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let t = k[3 * ky + kx].to_f32()
                                    * padded[(2 * y + ky) * stride + 2 * x + kx].to_f32();
                                want += t;
                                abs += t.abs();
                            }
                        }
                        let tol = abs * 4e-3 + 1e-3;
                        let g = got[y * width + x].to_f32();
                        assert!(
                            (g - want).abs() <= tol,
                            "width={width} rows={rows} at {y},{x}: got {g}, want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn w_matches_reference() {
        for taps in [1usize, 2, 3, 4, 5, 9, 16, 25] {
            for in_stride in [1isize, 2, 3] {
                for len in [1usize, 7, 8, 9, 16, 17, 31, 32, 33, 40, 63, 64, 65, 70, 113, 481] {
                    compare_w(taps, len, in_stride);
                }
            }
        }
    }

    fn compare_rows(kh: usize, kw: usize, width: usize, rows: usize) {
        if !crate::arm64::has_fp16() {
            return;
        }
        let in_stride = width + kw - 1;
        let input: Vec<f16> =
            (0..(rows + kh - 1) * in_stride).map(|i| h((i as f32 * 0.11).cos())).collect();
        let k: Vec<f16> = (0..kh * kw).map(|t| h((t as f32 * 0.7).sin())).collect();
        let mut got = vec![f16::NAN; rows * width];
        let done = unsafe {
            depthwise_rows_f16(
                input.as_ptr(),
                got.as_mut_ptr(),
                &k,
                kh,
                kw,
                h(0.25),
                width,
                rows,
                in_stride as isize,
                width as isize,
            )
        };
        if width < ROWS_PASS_WIDTH || !matches!((kh, kw), (3, 3) | (5, 5)) {
            assert!(
                !done && got.iter().all(|v| v.to_bits() == f16::NAN.to_bits()),
                "kh={kh} w={width} rows={rows}"
            );
            return;
        }
        assert!(done, "kh={kh} w={width} rows={rows}");
        for r in 0..rows {
            for x in 0..width {
                let mut terms = Vec::with_capacity(kh * kw);
                for dy in 0..kh {
                    for dx in 0..kw {
                        terms.push(
                            k[dy * kw + dx].to_f32()
                                * input[(r + dy) * in_stride + x + dx].to_f32(),
                        );
                    }
                }
                let (want, tol) = reference(terms.into_iter(), 0.25);
                assert!(
                    (got[r * width + x].to_f32() - want).abs() <= tol,
                    "kh={kh} kw={kw} w={width} rows={rows} at {r},{x}: got {}, want {want}",
                    got[r * width + x]
                );
            }
        }
    }

    #[test]
    fn depthwise_rows_matches_reference() {
        for (kh, kw) in [(3, 3), (5, 5), (1, 3), (7, 7)] {
            for width in [31usize, 32, 33, 40, 63, 64, 65, 100, 227] {
                for rows in [1usize, 2, 3, 4, 5, 7, 9] {
                    compare_rows(kh, kw, width, rows);
                }
            }
        }
    }

    fn compare_c(
        taps: usize,
        channels: usize,
        block: std::ops::Range<usize>,
        len: usize,
        s: isize,
    ) {
        if !crate::arm64::has_fp16() {
            return;
        }
        let kernel: Vec<f16> = (0..taps * channels).map(|i| h((i as f32 * 0.7).sin())).collect();
        let tap_indices: Vec<usize> = (0..taps).rev().collect();
        let offsets: Vec<isize> =
            (0..taps as isize).map(|t| (t - taps as isize / 2) * channels as isize).collect();
        let bias: Vec<f16> = (0..channels).map(|i| h(i as f32 * 0.05 - 0.1)).collect();
        let in_stride = channels as isize * s;
        let out_stride = channels as isize;
        let center = (taps / 2) * channels;
        let input: Vec<f16> =
            (0..center + (len - 1) * in_stride as usize + (taps - taps / 2) * channels)
                .map(|i| h((i as f32 * 0.11).cos()))
                .collect();
        let out_len = (len - 1) * out_stride as usize + channels;
        let mut got = vec![f16::NAN; out_len];
        unsafe {
            depthwise_c_f16(
                input.as_ptr().add(center + block.start),
                got.as_mut_ptr().add(block.start),
                kernel.as_ptr().add(block.start),
                &tap_indices,
                &offsets,
                bias.as_ptr().add(block.start),
                block.len(),
                channels,
                len,
                in_stride,
                out_stride,
            )
        };
        for i in 0..len {
            for c in 0..channels {
                let g = got[i * out_stride as usize + c];
                if !block.contains(&c) {
                    assert!(g.is_nan(), "wrote outside the block at {i},{c}");
                    continue;
                }
                let (want, tol) = reference(
                    tap_indices.iter().zip(&offsets).map(|(&kix, &off)| {
                        kernel[kix * channels + c].to_f32()
                            * input[(center as isize + i as isize * in_stride + off) as usize + c]
                                .to_f32()
                    }),
                    bias[c].to_f32(),
                );
                assert!(
                    (g.to_f32() - want).abs() <= tol,
                    "taps={taps} ch={channels} len={len} s={s} at {i},{c}: got {g}, want {want}"
                );
            }
        }
    }

    #[test]
    fn c_matches_reference() {
        for taps in [1usize, 2, 3, 4, 5, 9] {
            for channels in [1usize, 7, 8, 9, 16, 31, 32, 33, 40, 64, 80] {
                for len in [1usize, 4, 5, 8, 11] {
                    for s in [1isize, 2] {
                        compare_c(taps, channels, 0..channels, len, s);
                    }
                }
            }
        }
    }

    #[test]
    fn c_block_matches_reference() {
        for taps in [1usize, 9] {
            for block in [0..32, 32..64, 16..48, 5..27, 63..64] {
                compare_c(taps, 64, block, 3, 1);
            }
        }
    }
}
