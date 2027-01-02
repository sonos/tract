#[cfg(test)]
#[macro_use]
pub mod test {
    use crate::frame::element_wise::*;
    use proptest::test_runner::TestCaseResult;

    #[macro_export]
    macro_rules! gelu_exact_frame_tests {
        ($cond:expr, $t: ty, $ker:ty) => {
            proptest::proptest! {
                #[test]
                fn prop(xs in proptest::collection::vec(-10f32..10.0, 0..200)) {
                    if $cond {
                        $crate::frame::gelu_exact::test::test_gelu_exact::<$ker>(&*xs).unwrap()
                    }
                }
            }

            #[test]
            fn known_values() {
                if $cond {
                    $crate::frame::gelu_exact::test::test_known_values::<$ker>().unwrap()
                }
            }

            #[test]
            fn sign_on_tails() {
                if $cond {
                    $crate::frame::gelu::test::test_gelu_sign::<$ker, $t>().unwrap()
                }
            }

            #[test]
            fn magnitude_on_tails() {
                if $cond {
                    $crate::frame::gelu::test::test_gelu_magnitude::<$ker, $t>().unwrap()
                }
            }
        };
    }

    /// Against Abramowitz & Stegun 7.1.26 in f64.
    pub fn test_gelu_exact<K: ElementWiseKer<f32>>(values: &[f32]) -> TestCaseResult {
        test::test_element_wise::<K, f32, _>(values, |x| {
            let a = (x as f64 / 2f64.sqrt()).abs();
            let p = [
                0.0000430638,
                0.0002765672,
                0.0001520143,
                0.0092705272,
                0.0422820123,
                0.0705230784,
                1.0,
            ]
            .into_iter()
            .fold(0f64, |p, c| p * a + c);
            let erf = (1.0 - p.powi(-16)).copysign(x as f64);
            (0.5 * x as f64 * (1.0 + erf)) as f32
        })
    }

    /// Against values of the function itself.
    pub fn test_known_values<K: ElementWiseKer<f32>>() -> TestCaseResult {
        const VALUES: [(f32, f32); 10] = [
            (-6.0, -5.9195e-9),
            (-3.0, -0.0040496940),
            (-1.0, -0.15865525),
            (-0.5, -0.15426877),
            (0.0, 0.0),
            (0.5, 0.34573123),
            (1.0, 0.84134475),
            (3.0, 2.9959503),
            (6.0, 6.0),
            (f32::INFINITY, f32::INFINITY),
        ];
        let mut found = VALUES.map(|v| v.0);
        unsafe { K::ew() }.run(&mut found);
        for (found, (x, expected)) in found.iter().zip(VALUES) {
            let close = *found == expected || (found - expected).abs() < 1e-6;
            proptest::prop_assert!(close, "{x}: {found} for {expected}");
        }
        Ok(())
    }

    /// Against the function written out around the `erf` kernel `E`, bit for bit, over a sweep of
    /// every exponent and both signs.
    pub fn test_bits_of_erf<K: ElementWiseKer<f32>, E: ElementWiseKer<f32>>() {
        let values: Vec<f32> =
            (0..=u32::MAX).step_by(4099).map(f32::from_bits).filter(|x| !x.is_nan()).collect();
        let mut found = values.clone();
        unsafe { K::ew() }.run(&mut found);
        let mut erf: Vec<f32> =
            values.iter().map(|x| x * std::f32::consts::FRAC_1_SQRT_2).collect();
        unsafe { E::ew() }.run(&mut erf);
        for ((x, found), erf) in values.iter().zip(&found).zip(&erf) {
            let expected = (x * 0.5) * (erf + 1.0);
            assert_eq!(found.to_bits(), expected.to_bits(), "{x}: {found} for {expected}");
        }
    }
}
