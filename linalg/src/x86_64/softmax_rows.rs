//! Softmax in place over each row of a buffer. With a call for each step of each row, rows of a few
//! dozens of items spend more time around the kernels than in them. The arithmetic of the
//! exponential is the one of `Softmax2`, though subnormal results are null in AVX-512; a row
//! holding a NaN comes out all NaN.

#[cfg(target_arch = "x86_64")]
use super::softmax::exp8;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// The exponential of items that are null or negative, or NaN.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn exp16_of_negative(x: __m512) -> __m512 {
    // Subnormal results are slow to scale, and masked items are all below them. NaNs go through.
    let normal = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(x, _mm512_set1_ps(-87.));
    let k = _mm512_mul_ps(x, _mm512_set1_ps(1.442_695_04));
    let k = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(k);
    let r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693_145_75), x);
    let r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.428_606_8e-6), r);
    let mut q = _mm512_set1_ps(8.297653546e-03);
    for c in [4.191538191e-02, 1.666757475e-01, 4.999889485e-01, 9.999996920e-01, 1.000000072e+00] {
        q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(c));
    }
    _mm512_maskz_scalef_ps(normal, q, k)
}

/// # Safety
/// The host must have AVX-512.
#[cfg(target_arch = "x86_64")]
unsafe fn softmax_rows_f32_avx512(buf: &mut [f32], row_len: usize) {
    #[target_feature(enable = "avx512f")]
    fn run(row: &mut [f32]) {
        let len = row.len();
        let p = row.as_mut_ptr();
        let lanes = |i: usize| if len - i >= 16 { !0 } else { (1u16 << (len - i)) - 1 };
        // SAFETY: whole vectors are read below `len` only, and `lanes(i)` masks off the items past it.
        unsafe {
            let lowest = _mm512_set1_ps(f32::NEG_INFINITY);
            let mut max = lowest;
            let mut done = 0;
            if len >= 128 {
                // Four at a time, as each waits for the one before.
                let mut maxes = [lowest; 4];
                while done + 64 <= len {
                    let [m0, m1, m2, m3] = maxes;
                    let at = |ix: usize| _mm512_loadu_ps(p.add(done + 16 * ix));
                    maxes = [
                        _mm512_max_ps(m0, at(0)),
                        _mm512_max_ps(m1, at(1)),
                        _mm512_max_ps(m2, at(2)),
                        _mm512_max_ps(m3, at(3)),
                    ];
                    done += 64;
                }
                let [m0, m1, m2, m3] = maxes;
                max = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
            }
            for i in (done..len).step_by(16) {
                max = _mm512_max_ps(max, _mm512_mask_loadu_ps(lowest, lanes(i), p.add(i)));
            }
            let max = _mm512_set1_ps(_mm512_reduce_max_ps(max));
            let mut sum = _mm512_setzero_ps();
            for i in (0..len).step_by(16) {
                let x = _mm512_sub_ps(_mm512_maskz_loadu_ps(lanes(i), p.add(i)), max);
                let y = _mm512_maskz_mov_ps(lanes(i), exp16_of_negative(x));
                _mm512_mask_storeu_ps(p.add(i), lanes(i), y);
                sum = _mm512_add_ps(sum, y);
            }
            let scale = _mm512_set1_ps(_mm512_reduce_add_ps(sum).recip());
            for i in (0..len).step_by(16) {
                let y = _mm512_mul_ps(_mm512_maskz_loadu_ps(lanes(i), p.add(i)), scale);
                _mm512_mask_storeu_ps(p.add(i), lanes(i), y);
            }
        }
    }
    // SAFETY: the caller vouches for the instructions `run` is compiled for.
    buf.chunks_exact_mut(row_len).for_each(|row| unsafe { run(row) })
}

bail_stub!(x86_64; unsafe fn softmax_rows_f32_avx512(&mut [f32], usize));

submit_routine!(x86_64; SOFTMAX_ROWS_F32, "x86_64_avx512_softmax_rows_f32",
    softmax_rows_f32_avx512, isa(X86_64Avx512f));

/// # Safety
/// The host must have AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
unsafe fn softmax_rows_f32_fma(buf: &mut [f32], row_len: usize) {
    #[target_feature(enable = "avx2,fma")]
    fn run(row: &mut [f32]) {
        let len = row.len();
        let p = row.as_mut_ptr();
        // All ones, then zeros: a mask of `n` lanes starts `n` before the zeros.
        const LANES: [i32; 16] = [-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: `lanes(i)` reads 8 of the 16 `LANES`, from the 9th at most, and masks off the items
        // past `len`; `items` holds a whole vector.
        unsafe {
            let lanes = |i: usize| {
                _mm256_loadu_si256(LANES.as_ptr().add(8 - (len - i).min(8)) as *const __m256i)
            };
            let lowest = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut max = lowest;
            for i in (0..len).step_by(8) {
                let x = _mm256_maskload_ps(p.add(i), lanes(i));
                max =
                    _mm256_max_ps(max, _mm256_blendv_ps(lowest, x, _mm256_castsi256_ps(lanes(i))));
            }
            let mut items = [0f32; 8];
            _mm256_storeu_ps(items.as_mut_ptr(), max);
            let max = _mm256_set1_ps(items.into_iter().fold(f32::NEG_INFINITY, f32::max));
            let mut sum = _mm256_setzero_ps();
            for i in (0..len).step_by(8) {
                let x = _mm256_sub_ps(_mm256_maskload_ps(p.add(i), lanes(i)), max);
                let y = _mm256_and_ps(_mm256_castsi256_ps(lanes(i)), exp8(x));
                _mm256_maskstore_ps(p.add(i), lanes(i), y);
                sum = _mm256_add_ps(sum, y);
            }
            _mm256_storeu_ps(items.as_mut_ptr(), sum);
            let scale = _mm256_set1_ps(items.iter().sum::<f32>().recip());
            for i in (0..len).step_by(8) {
                let y = _mm256_mul_ps(_mm256_maskload_ps(p.add(i), lanes(i)), scale);
                _mm256_maskstore_ps(p.add(i), lanes(i), y);
            }
        }
    }
    // SAFETY: the caller vouches for the instructions `run` is compiled for.
    buf.chunks_exact_mut(row_len).for_each(|row| unsafe { run(row) })
}

bail_stub!(x86_64; unsafe fn softmax_rows_f32_fma(&mut [f32], usize));

submit_routine!(x86_64; SOFTMAX_ROWS_F32, "x86_64_fma_softmax_rows_f32",
    softmax_rows_f32_fma, isa(X86_64Avx2, X86_64Fma));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::isa::{Isa, native};
    use crate::routines::SoftmaxRowsF32;

    fn kernels() -> Vec<SoftmaxRowsF32> {
        let mut kernels: Vec<SoftmaxRowsF32> = vec![];
        if native().has(Isa::X86_64Avx512f) {
            kernels.push(softmax_rows_f32_avx512);
        }
        if native().has(Isa::X86_64Avx2) && native().has(Isa::X86_64Fma) {
            kernels.push(softmax_rows_f32_fma);
        }
        kernels
    }

    #[test]
    fn matches_the_formula() {
        for kernel in kernels() {
            for row_len in (1..=70).chain([128, 150, 200]) {
                // One row more, which the kernel is not given and must leave alone.
                let base: Vec<f32> =
                    (0..4 * row_len).map(|i| ((i as f32) * 0.37).sin() * 6.0).collect();
                let mut got = base.clone();
                // SAFETY: `kernels` only has those this host runs.
                unsafe { kernel(&mut got[..3 * row_len], row_len) };
                assert_eq!(got[3 * row_len..], base[3 * row_len..]);
                for (got, row) in got.chunks(row_len).zip(base.chunks(row_len)).take(3) {
                    let sum = row.iter().map(|x| (*x as f64).exp()).sum::<f64>();
                    for (got, x) in got.iter().zip(row) {
                        let want = (*x as f64).exp() / sum;
                        // Items are up to 12 below the largest: this difference alone is
                        // rounded by up to 2^-21, about 5e-7, which the exponential passes on.
                        assert!((*got as f64 - want).abs() <= 1e-6 * want, "{got} {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn largest_item_is_found_anywhere() {
        for kernel in kernels() {
            for at in 0..150 {
                let mut row = [0f32; 150];
                row[at] = 100.;
                // SAFETY: `kernels` only has those this host runs.
                unsafe { kernel(&mut row, 150) };
                assert_eq!(row[at], 1.);
            }
        }
    }

    #[test]
    fn masked_items_are_null_and_nans_spread() {
        for kernel in kernels() {
            for lowest in [f32::MIN, f32::NEG_INFINITY] {
                let mut row = [1f32; 20];
                row[3..].fill(lowest);
                // SAFETY: `kernels` only has those this host runs.
                unsafe { kernel(&mut row, 20) };
                assert!(row[..3].iter().all(|x| (x - 1. / 3.).abs() < 1e-6));
                assert!(row[3..].iter().all(|x| *x == 0.));
            }
            for at in [0, 5, 17] {
                let mut rows = [1f32; 40];
                rows[at] = f32::NAN;
                // SAFETY: `kernels` only has those this host runs.
                unsafe { kernel(&mut rows, 20) };
                assert!(rows[..20].iter().all(|x| x.is_nan()));
                assert!(rows[20..].iter().all(|x| (x - 0.05).abs() < 1e-6));
            }
        }
    }
}
