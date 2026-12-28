/// See [`RangeWithZeroF32`](crate::routines::RangeWithZeroF32).
pub fn range_with_zero_f32(xs: &[f32]) -> (f32, f32) {
    const LANES: usize = 16;
    let (chunks, rest) = xs.as_chunks::<LANES>();
    let (mut min, mut max) = ([0f32; LANES], [0f32; LANES]);
    for chunk in chunks {
        for ((min, max), x) in min.iter_mut().zip(&mut max).zip(chunk) {
            *min = if *x < *min { *x } else { *min };
            *max = if *x > *max { *x } else { *max };
        }
    }
    let least = min.iter().chain(rest).fold(0., |least, x| if *x < least { *x } else { least });
    let most = max.iter().chain(rest).fold(0., |most, x| if *x > most { *x } else { most });
    (least, most)
}

/// See [`QuantizeU8F32`](crate::routines::QuantizeU8F32).
pub fn quantize_u8_f32(xs: &[f32], ys: &mut [u8], scale: f32, zero_point: u8) {
    assert_eq!(xs.len(), ys.len());
    for (x, y) in xs.iter().zip(ys) {
        *y = quantize_one(*x, scale, zero_point);
    }
}

fn quantize_one(x: f32, scale: f32, zero_point: u8) -> u8 {
    // Next to 1.5 * 2^23 an f32 has no fraction: adding it rounds the ties to even as
    // `round_ties_even` does, and leaves the integer in the low bits. On x86-64 without SSE4.1, the
    // default target, `round_ties_even` is a call to libm, and a cast to i32 is not vectorised.
    const SHIFT: f32 = 12_582_912.;
    let x = x / scale;
    // Values further away end up at the same bound of u8.
    let x = if x.is_nan() { 0. } else { x.clamp(-256., 256.) };
    let rounded = (x + SHIFT).to_bits() as i32 - SHIFT.to_bits() as i32;
    (rounded + zero_point as i32).clamp(u8::MIN as i32, u8::MAX as i32) as u8
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::routines::QuantizeU8F32;
    use crate::routines::RangeWithZeroF32;
    use proptest::prelude::*;

    const SIGNALING_NAN: f32 = f32::from_bits(0x7f80_0001);

    fn value() -> impl Strategy<Value = f32> {
        prop_oneof![
            8 => -10f32..10.,
            1 => any::<f32>(),
            1 => proptest::sample::select(vec![
                f32::NAN, SIGNALING_NAN, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, -1e-30, 1e30,
            ]),
        ]
    }

    pub fn check_range(kernel: RangeWithZeroF32) {
        for nan in [f32::NAN, SIGNALING_NAN] {
            let mut xs = [0f32; 64];
            (xs[0], xs[1]) = (-10., 10.);
            (xs[16], xs[17]) = (nan, nan);
            assert_eq!(kernel(&xs), (-10., 10.));
        }
        proptest!(|(xs in proptest::collection::vec(value(), 0..200))| {
            let expected = xs.iter().filter(|x| !x.is_nan()).fold((0f32, 0f32), |(min, max), x| {
                (if *x < min { *x } else { min }, if *x > max { *x } else { max })
            });
            let found = kernel(&xs);
            prop_assert_eq!(found.0.to_bits(), expected.0.to_bits());
            prop_assert_eq!(found.1.to_bits(), expected.1.to_bits());
        });
    }

    pub fn check_quantize(kernel: QuantizeU8F32) {
        let check = |xs: &[f32], scale: f32, zero_point: u8| {
            let mut found = vec![0; xs.len()];
            kernel(xs, &mut found, scale, zero_point);
            for (x, found) in xs.iter().zip(found) {
                let quotient = x / scale;
                let rounded = if quotient.is_nan() { 0. } else { quotient.round_ties_even() };
                let expected = (rounded + zero_point as f32).clamp(0., 255.) as u8;
                assert_eq!(found, expected, "{x:e} / {scale:e} + {zero_point}");
            }
        };
        let far = [f32::MIN, -1e10, 1e10, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let near_ties =
            (-1200..1200).map(|i| i as f32 / 4.).flat_map(|x| [x.next_down(), x, x.next_up()]);
        let values: Vec<f32> = far.into_iter().chain(near_ties).collect();
        for zero_point in [0, 1, 127, 128, 254, 255] {
            for scale in [1., 0.3, 7., 0.019607844, 1. / 3., 1e-39, 3e38, 0., f32::INFINITY] {
                let xs: Vec<f32> = values.iter().map(|x| x * scale).collect();
                check(&xs, scale, zero_point);
            }
        }
        proptest!(|(xs in proptest::collection::vec(value(), 0..200), scale in value(),
                    zero_point: u8)| {
            check(&xs, scale, zero_point);
        });
    }

    #[test]
    fn range_with_zero() {
        check_range(range_with_zero_f32);
    }

    #[test]
    fn quantize() {
        check_quantize(quantize_u8_f32);
    }
}
