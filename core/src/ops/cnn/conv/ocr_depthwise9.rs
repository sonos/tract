use std::arch::aarch64::*;
use std::arch::is_aarch64_feature_detected;

const KERNEL: usize = 9;
const PAD: usize = KERNEL / 2;

pub(super) fn supports(channels: usize, side: usize) -> bool {
    matches!(
        (channels, side),
        (256, 20 | 36 | 40 | 72 | 80 | 144) | (64, 80 | 144)
    )
}

pub(super) fn run(x: &[f32], weights: &[f32], bias: &[f32], y: &mut [f32], side: usize) -> bool {
    let channels = bias.len();
    if !supports(channels, side) || !is_aarch64_feature_detected!("neon") {
        return false;
    }
    let area = side * side;
    if x.len() != channels * area
        || x.len() != y.len()
        || weights.len() != channels * KERNEL * KERNEL
    {
        return false;
    }
    // The generic border path skips out-of-bounds taps. With explicit zero padding,
    // a non-finite weight would instead introduce NaNs in those positions.
    if weights.iter().any(|w| !w.is_finite()) {
        return false;
    }
    // SAFETY: layouts, extent, and native NEON have been checked.
    unsafe { eval(x, weights, bias, y, side, channels) }
    true
}

#[target_feature(enable = "neon")]
unsafe fn eval(
    x: &[f32],
    weights: &[f32],
    bias: &[f32],
    y: &mut [f32],
    side: usize,
    channels: usize,
) {
    let area = side * side;
    let stride = side + 2 * PAD;
    let mut pad = vec![0.0f32; stride * stride];
    for c in 0..channels {
        let input = &x[c * area..][..area];
        let output = &mut y[c * area..][..area];
        let weights = &weights[c * KERNEL * KERNEL..][..KERNEL * KERNEL];
        for (row, src) in input.chunks_exact(side).enumerate() {
            pad[(row + PAD) * stride + PAD..][..side].copy_from_slice(src);
        }
        let b = vdupq_n_f32(bias[c]);
        for row in 0..side {
            let full = side / 32 * 32;
            for x in (0..full).step_by(32) {
                // SAFETY: a full block and its eight-tap halo fit in the padded row.
                unsafe {
                    tile::<8>(
                        pad.as_ptr().add(row * stride + x),
                        weights.as_ptr(),
                        output.as_mut_ptr().add(row * side + x),
                        stride,
                        b,
                    )
                };
            }
            let full16 = full + (side - full) / 16 * 16;
            for x in (full..full16).step_by(16) {
                // SAFETY: this is one complete 16-position output tile.
                unsafe {
                    tile::<4>(
                        pad.as_ptr().add(row * stride + x),
                        weights.as_ptr(),
                        output.as_mut_ptr().add(row * side + x),
                        stride,
                        b,
                    )
                };
            }
            let full8 = full16 + (side - full16) / 8 * 8;
            for x in (full16..full8).step_by(8) {
                // SAFETY: this is one complete eight-position output tile.
                unsafe {
                    tile::<2>(
                        pad.as_ptr().add(row * stride + x),
                        weights.as_ptr(),
                        output.as_mut_ptr().add(row * side + x),
                        stride,
                        b,
                    )
                };
            }
            if full8 < side {
                // SAFETY: the remaining admitted widths leave exactly four outputs.
                debug_assert_eq!(side - full8, 4);
                unsafe {
                    tile::<1>(
                        pad.as_ptr().add(row * stride + full8),
                        weights.as_ptr(),
                        output.as_mut_ptr().add(row * side + full8),
                        stride,
                        b,
                    )
                };
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn tap<const V: usize>(acc: &mut [float32x4_t; V], x: *const f32, w: f32) {
    let w = vdupq_n_f32(w);
    for (i, dst) in acc.iter_mut().enumerate() {
        // SAFETY: every full output vector and its input window are in bounds.
        let v = unsafe { vld1q_f32(x.add(i * 4)) };
        *dst = vfmaq_f32(*dst, v, w);
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn tile<const V: usize>(
    input: *const f32,
    weights: *const f32,
    output: *mut f32,
    stride: usize,
    bias: float32x4_t,
) {
    let mut acc = [bias; V];
    for ky in 0..KERNEL {
        // SAFETY: see eval's padded rows and blocked output ranges.
        unsafe {
            let x = input.add(ky * stride);
            let w = weights.add(ky * KERNEL);
            tap(&mut acc, x, *w);
            tap(&mut acc, x.add(1), *w.add(1));
            tap(&mut acc, x.add(2), *w.add(2));
            tap(&mut acc, x.add(3), *w.add(3));
            tap(&mut acc, x.add(4), *w.add(4));
            tap(&mut acc, x.add(5), *w.add(5));
            tap(&mut acc, x.add(6), *w.add(6));
            tap(&mut acc, x.add(7), *w.add(7));
            tap(&mut acc, x.add(8), *w.add(8));
        }
    }
    for (i, a) in acc.into_iter().enumerate() {
        // SAFETY: the caller checked the complete output tile extent.
        unsafe { vst1q_f32(output.add(i * 4), a) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn padded_tiles_match_reference() {
        if !is_aarch64_feature_detected!("neon") {
            return;
        }
        let channels = 256;
        // The two widths exercise all four block sizes, plus every border.
        for side in [20, 40] {
            let area = side * side;
            let x: Vec<_> = (0..channels * area)
                .map(|i| (i % 43) as f32 * 0.021 - 0.45)
                .collect();
            let weights: Vec<_> = (0..channels * KERNEL * KERNEL)
                .map(|i| (i % 17) as f32 * 0.013 - 0.105)
                .collect();
            let bias: Vec<_> = (0..channels).map(|i| (i % 9) as f32 * 0.015 - 0.06).collect();
            let mut y = vec![f32::NAN; x.len()];
            assert!(run(&x, &weights, &bias, &mut y, side));
            assert!(y.iter().all(|v| v.is_finite()));
            for c in [0, channels / 2, channels - 1] {
                for row in 0..side {
                    for col in 0..side {
                        let mut reference = f64::from(bias[c]);
                        for ky in 0..KERNEL {
                            let iy = (row + ky).wrapping_sub(PAD);
                            for kx in 0..KERNEL {
                                let ix = (col + kx).wrapping_sub(PAD);
                                if iy < side && ix < side {
                                    let w = weights[(c * KERNEL + ky) * KERNEL + kx];
                                    reference += f64::from(w)
                                        * f64::from(x[c * area + iy * side + ix]);
                                }
                            }
                        }
                        let actual = y[c * area + row * side + col];
                        assert!((f64::from(actual) - reference).abs() < 1e-6,
                            "{side}x{side}, channel {c} at ({row}, {col}): {actual} vs {reference}");
                    }
                }
            }
        }
    }

    #[test]
    fn unsupported_shape_and_nonfinite_weights_do_not_write() {
        let channels = 256;
        let side = 20;
        let x = vec![1.0; channels * side * side];
        let mut weights = vec![1.0; channels * KERNEL * KERNEL];
        let bias = vec![0.0; channels];
        let mut y = vec![2.0; x.len()];
        assert!(!run(&x, &weights, &bias, &mut y, 19));
        assert!(!run(&x[..x.len() - 1], &weights, &bias, &mut y, side));
        for w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            weights[0] = w;
            assert!(!run(&x, &weights, &bias, &mut y, side));
        }
        assert!(y.iter().all(|&v| v == 2.0));
    }
}
