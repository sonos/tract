//! Vector transposes for the packing of k-contiguous matrices.

use std::arch::x86_64::*;

/// Narrower panels are left to the portable loop.
const MIN_WIDTH: usize = 4;

/// Transpose one panel of 32-bit items: item `(x, k)`, at `src + x * src_stride + k`, goes to
/// `dst + k * r + x`, for `x < width <= r` and `k < k_len`. Nothing else is read or written.
/// Answers false, having done nothing, where the caller's portable loop is the better choice.
///
/// # Safety
///
/// Every item named above must be valid, for reads in `src` and for writes in `dst`.
#[inline]
pub unsafe fn transpose_panel_32(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    r: usize,
    k_len: usize,
    width: usize,
) -> bool {
    let isa = crate::isa::native();
    if width < MIN_WIDTH || !isa.has(crate::isa::Isa::X86_64Avx2) {
        return false;
    }
    // SAFETY: the host has the instructions of the one called, and the caller vouches for the items.
    if width > 8 && isa.has(crate::isa::Isa::X86_64Avx512f) {
        unsafe { transpose_panel_32_avx512(src, src_stride, dst, r, k_len, width) }
    } else {
        unsafe { transpose_panel_32_avx2(src, src_stride, dst, r, k_len, width) }
    }
    true
}

/// # Safety
///
/// As for [`transpose_panel_32`].
#[target_feature(enable = "avx2")]
unsafe fn transpose_panel_32_avx2(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    r: usize,
    k_len: usize,
    width: usize,
) {
    for k in (0..k_len).step_by(8) {
        let ks = (k_len - k).min(8);
        for x in (0..width).step_by(8) {
            // In a panel filled over its whole width, a vector running past its row lands on
            // rows written later, unless it runs past the panel.
            let spill = width == r && k * r + x + (ks - 1) * r + 8 <= k_len * r;
            let rows = (width - x).min(8);
            // SAFETY: a block of the panel, or past its rows only where `spill` found room for it.
            unsafe {
                transpose_8x8_avx2(
                    src.offset(x as isize * src_stride).add(k),
                    src_stride,
                    dst.add(k * r + x),
                    r,
                    ks,
                    rows,
                    if spill && width < 8 { 8 } else { rows },
                )
            }
        }
    }
}

/// Transpose `rows` rows of `cols` items, both 8 at most, into `cols` rows of `rows` items, each
/// written as `written` items, `rows` at least.
///
/// # Safety
///
/// The items read in `src`, and those written in `dst`, must be valid for it.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_8x8_avx2(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    dst_stride: usize,
    cols: usize,
    rows: usize,
    written: usize,
) {
    let mask = |len: usize| {
        let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        _mm256_cmpgt_epi32(_mm256_set1_epi32(len as i32), lanes)
    };
    let mut v = [_mm256_setzero_ps(); 8];
    for (i, v) in v.iter_mut().enumerate().take(rows) {
        // SAFETY: row `i` is one of `rows`, and only its `cols` items are read.
        let row = unsafe { src.offset(i as isize * src_stride) };
        *v = if cols == 8 {
            unsafe { _mm256_loadu_ps(row) }
        } else {
            unsafe { _mm256_maskload_ps(row, mask(cols)) }
        };
    }
    let mut t = v;
    for i in (0..8).step_by(2) {
        t[i] = _mm256_unpacklo_ps(v[i], v[i + 1]);
        t[i + 1] = _mm256_unpackhi_ps(v[i], v[i + 1]);
    }
    for i in (0..8).step_by(4) {
        v[i] = _mm256_shuffle_ps::<0x44>(t[i], t[i + 2]);
        v[i + 1] = _mm256_shuffle_ps::<0xee>(t[i], t[i + 2]);
        v[i + 2] = _mm256_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
        v[i + 3] = _mm256_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
    }
    for i in 0..4 {
        t[i] = _mm256_permute2f128_ps::<0x20>(v[i], v[i + 4]);
        t[i + 4] = _mm256_permute2f128_ps::<0x31>(v[i], v[i + 4]);
    }
    for (j, t) in t.iter().enumerate().take(cols) {
        // SAFETY: row `j` is one of `cols`, and only its `written` items are written.
        let row = unsafe { dst.add(j * dst_stride) };
        if written == 8 {
            unsafe { _mm256_storeu_ps(row, *t) }
        } else {
            unsafe { _mm256_maskstore_ps(row, mask(written), *t) }
        }
    }
}

/// # Safety
///
/// As for [`transpose_panel_32`].
#[target_feature(enable = "avx512f")]
unsafe fn transpose_panel_32_avx512(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    r: usize,
    k_len: usize,
    width: usize,
) {
    for k in (0..k_len).step_by(16) {
        let ks = (k_len - k).min(16);
        for x in (0..width).step_by(16) {
            // SAFETY: `ks` by `width - x` items, or 16 by 16, of the panel.
            unsafe {
                transpose_16x16_avx512(
                    src.offset(x as isize * src_stride).add(k),
                    src_stride,
                    dst.add(k * r + x),
                    r,
                    ks,
                    (width - x).min(16),
                )
            }
        }
    }
}

/// Transpose `rows` rows of `cols` items, both 16 at most, into `cols` rows of `rows` items.
///
/// # Safety
///
/// The items read in `src`, and those written in `dst`, must be valid for it.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_16x16_avx512(
    src: *const f32,
    src_stride: isize,
    dst: *mut f32,
    dst_stride: usize,
    cols: usize,
    rows: usize,
) {
    let load = ((1u32 << cols) - 1) as __mmask16;
    let store = ((1u32 << rows) - 1) as __mmask16;
    let mut v = [_mm512_setzero_ps(); 16];
    for (i, v) in v.iter_mut().enumerate().take(rows) {
        // SAFETY: row `i` is one of `rows`, and only its `cols` items are read.
        *v = unsafe { _mm512_maskz_loadu_ps(load, src.offset(i as isize * src_stride)) };
    }
    let mut t = v;
    for i in (0..16).step_by(2) {
        t[i] = _mm512_unpacklo_ps(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(v[i], v[i + 1]);
    }
    for i in (0..16).step_by(4) {
        v[i] = _mm512_shuffle_ps::<0x44>(t[i], t[i + 2]);
        v[i + 1] = _mm512_shuffle_ps::<0xee>(t[i], t[i + 2]);
        v[i + 2] = _mm512_shuffle_ps::<0x44>(t[i + 1], t[i + 3]);
        v[i + 3] = _mm512_shuffle_ps::<0xee>(t[i + 1], t[i + 3]);
    }
    for i in 0..4 {
        t[i] = _mm512_shuffle_f32x4::<0x88>(v[i], v[i + 4]);
        t[i + 4] = _mm512_shuffle_f32x4::<0xdd>(v[i], v[i + 4]);
        t[i + 8] = _mm512_shuffle_f32x4::<0x88>(v[i + 8], v[i + 12]);
        t[i + 12] = _mm512_shuffle_f32x4::<0xdd>(v[i + 8], v[i + 12]);
    }
    for i in 0..4 {
        v[i] = _mm512_shuffle_f32x4::<0x88>(t[i], t[i + 8]);
        v[i + 4] = _mm512_shuffle_f32x4::<0x88>(t[i + 4], t[i + 12]);
        v[i + 8] = _mm512_shuffle_f32x4::<0xdd>(t[i], t[i + 8]);
        v[i + 12] = _mm512_shuffle_f32x4::<0xdd>(t[i + 4], t[i + 12]);
    }
    for (j, v) in v.iter().enumerate().take(cols) {
        // SAFETY: row `j` is one of `cols`, and only its `rows` items are written.
        unsafe { _mm512_mask_storeu_ps(dst.add(j * dst_stride), store, *v) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Transpose = unsafe fn(*const f32, isize, *mut f32, usize, usize, usize);

    fn check(transpose: Transpose) {
        for r in [4, 5, 6, 8, 12, 16, 32, 40, 80] {
            for width in [1, 4, 5, 6, 7, 8, 12, 15, 16, 17, 33, 80].into_iter().filter(|w| *w <= r)
            {
                for k_len in [1, 2, 3, 7, 8, 9, 15, 16, 17, 40] {
                    let stride = k_len + 3;
                    let src: Vec<f32> = (0..stride * width).map(|i| i as f32).collect();
                    let mut dst = vec![-1f32; r * k_len + 16];
                    // SAFETY: both hold the whole panel, and `check` is given what this host runs.
                    unsafe {
                        transpose(src.as_ptr(), stride as isize, dst.as_mut_ptr(), r, k_len, width)
                    };
                    for (i, found) in dst.iter().enumerate() {
                        let (k, x) = (i / r, i % r);
                        let moved = k < k_len && x < width;
                        let expected = if moved { src[x * stride + k] } else { -1.0 };
                        assert_eq!(*found, expected, "r{r} w{width} k{k_len}: {k},{x}");
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_transposes_the_panel_and_nothing_else() {
        if crate::isa::native().has(crate::isa::Isa::X86_64Avx2) {
            // SAFETY: `check` vouches for the items, and the test above for the instructions.
            check(|a, b, c, d, e, f| unsafe { transpose_panel_32_avx2(a, b, c, d, e, f) });
        }
    }

    #[test]
    fn avx512_transposes_the_panel_and_nothing_else() {
        if crate::isa::native().has(crate::isa::Isa::X86_64Avx512f) {
            // SAFETY: `check` vouches for the items, and the test above for the instructions.
            check(|a, b, c, d, e, f| unsafe { transpose_panel_32_avx512(a, b, c, d, e, f) });
        }
    }
}
