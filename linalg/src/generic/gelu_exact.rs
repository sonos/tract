/// `(x / 2) * (1 + erf(x / sqrt(2)))` over the whole blocks of `N` values of a slice, `erf` being
/// computed as the kernels of [`ERF_F32`](crate::routines::ERF_F32) do.
///
/// `mul_add` is a step of its polynomial and `mul_add_one` the last one, which adds 1: each is
/// fused or not as in the `erf` kernel of the same target, so that the bits are the same.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub(crate) fn gelu_exact<const N: usize>(
    values: &mut [f32],
    mul_add: impl Fn(f32, f32, f32) -> f32 + Copy,
    mul_add_one: impl Fn(f32, f32, f32) -> f32 + Copy,
) {
    const P: [f32; 6] =
        [0.0000430638, 0.0002765672, 0.0001520143, 0.0092705272, 0.0422820123, 0.0705230784];
    for block in values.as_chunks_mut::<N>().0 {
        for x in block {
            let scaled = *x * std::f32::consts::FRAC_1_SQRT_2;
            let abs = scaled.abs();
            let mut p = P[0];
            for c in &P[1..] {
                p = mul_add(p, abs, *c);
            }
            p = mul_add_one(p, abs, 1.0);
            for _ in 0..4 {
                p *= p;
            }
            let erf = (1.0 - 1.0 / p).copysign(scaled);
            *x = (*x * 0.5) * (erf + 1.0);
        }
    }
}

routine_ew_rust!(generic;
    f32,
    generic_gelu_exact_f32_32n,
    32,
    1,
    fn run(x: &mut [f32], _: ()) {
        gelu_exact::<32>(x, |a, b, c| a * b + c, |a, b, c| a * b + c)
    },
    func(GeluExact)
);

#[cfg(test)]
#[test]
fn generic_gelu_exact_has_the_bits_of_erf() {
    use crate::frame::gelu_exact::test::test_bits_of_erf;
    test_bits_of_erf::<generic_gelu_exact_f32_32n, crate::generic::erf::generic_erf_f32_4n>();
}
