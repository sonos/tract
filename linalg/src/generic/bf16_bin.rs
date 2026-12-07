//! bf16 binary routines: each element widens to f32, the operation runs in f32, and the result
//! rounds back to bf16 to nearest even, as `bf16`'s own operators do. Written as bit work the
//! compiler vectorizes, rather than through `bf16`'s conversions, which it does not.
use tract_data::internal::bf16;

#[inline(always)]
fn widen(x: bf16) -> f32 {
    f32::from_bits((x.to_bits() as u32) << 16)
}

/// Round to nearest even, NaN kept quiet, like `bf16::from_f32`.
#[inline(always)]
fn narrow(x: f32) -> bf16 {
    let bits = x.to_bits();
    let rounded = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    let nan = ((bits >> 16) | 0x40) as u16;
    bf16::from_bits(if x.is_nan() { nan } else { rounded })
}

macro_rules! bf16_unicast {
    ($ker:ident, $op:ident, |$a:ident, $b:ident| $e:expr) => {
        routine_unicast_rust!(generic;
            bf16,
            $ker,
            16,
            16,
            fn run(a: &mut [bf16], b: &[bf16]) {
                debug_assert!(a.len() == b.len());
                debug_assert!(a.len() % Self::nr() == 0);
                a.iter_mut().zip(b.iter()).for_each(|(x, y)| {
                    let ($a, $b) = (widen(*x), widen(*y));
                    *x = narrow($e)
                })
            },
            op($op)
        );
    };
}

macro_rules! bf16_by_scalar {
    ($ker:ident, $op:ident, |$a:ident, $b:ident| $e:expr) => {
        routine_by_scalar_rust!(generic;
            bf16,
            $ker,
            16,
            16,
            fn run(x: &mut [bf16], s: bf16) {
                debug_assert!(x.len() % Self::nr() == 0);
                let $b = widen(s);
                x.iter_mut().for_each(|x| {
                    let $a = widen(*x);
                    *x = narrow($e)
                })
            },
            op($op),
            bin
        );
    };
}

bf16_unicast!(BUnicastMul16, Mul, |a, b| a * b);
bf16_unicast!(BUnicastAdd16, Add, |a, b| a + b);
bf16_unicast!(BUnicastSub16, Sub, |a, b| a - b);
bf16_unicast!(BUnicastSubF16, SubF, |a, b| b - a);
bf16_unicast!(BUnicastDiv16, Div, |a, b| a / b);
bf16_unicast!(BUnicastDivF16, DivF, |a, b| b / a);
bf16_unicast!(BUnicastMin16, Min, |a, b| a.min(b));
bf16_unicast!(BUnicastMax16, Max, |a, b| a.max(b));

bf16_by_scalar!(BMulByScalar16, Mul, |a, b| a * b);
bf16_by_scalar!(BAddByScalar16, Add, |a, b| a + b);
bf16_by_scalar!(BSubByScalar16, Sub, |a, b| a - b);
bf16_by_scalar!(BSubFByScalar16, SubF, |a, b| b - a);
bf16_by_scalar!(BDivByScalar16, Div, |a, b| a / b);
bf16_by_scalar!(BDivFByScalar16, DivF, |a, b| b / a);
bf16_by_scalar!(BMinByScalar16, Min, |a, b| a.min(b));
bf16_by_scalar!(BMaxByScalar16, Max, |a, b| a.max(b));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_matches_bf16_from_f32() {
        let specials = [0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, 1e-40];
        let samples = (0..1u32 << 20).map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b9)));
        for x in specials.into_iter().chain(samples) {
            let ours = narrow(x);
            let theirs = bf16::from_f32(x);
            if x.is_nan() {
                assert!(ours.is_nan(), "{x:e}");
            } else {
                assert_eq!(ours.to_bits(), theirs.to_bits(), "{x:e}");
            }
            assert_eq!(widen(theirs).to_bits(), theirs.to_f32().to_bits());
        }
    }
}
