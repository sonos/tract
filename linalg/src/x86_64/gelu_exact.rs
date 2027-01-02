routine_ew_rust!(x86_64;
    f32,
    x86_64_fma_gelu_exact_f32_32n,
    32,
    1,
    fn run(x: &mut [f32], _: ()) {
        #[target_feature(enable = "avx,fma")]
        fn run(x: &mut [f32]) {
            crate::generic::gelu_exact::gelu_exact::<32>(x, f32::mul_add, f32::mul_add)
        }
        unsafe { run(x) }
    },
    func(GeluExact),
    isa(X86_64Fma)
);

routine_ew_rust!(x86_64;
    f32,
    x86_64_avx512_gelu_exact_f32_64n,
    64,
    1,
    fn run(x: &mut [f32], _: ()) {
        #[target_feature(enable = "avx512f")]
        fn run(x: &mut [f32]) {
            crate::generic::gelu_exact::gelu_exact::<64>(x, f32::mul_add, |a, b, c| a * b + c)
        }
        unsafe { run(x) }
    },
    func(GeluExact),
    isa(X86_64Avx512f)
);

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::frame::gelu_exact::test::test_bits_of_erf;
    use crate::x86_64::erf::*;

    #[test]
    fn fma_has_the_bits_of_erf() {
        if is_x86_feature_detected!("fma") {
            test_bits_of_erf::<x86_64_fma_gelu_exact_f32_32n, x86_64_fma_erf_f32_32n>();
        }
    }

    #[test]
    fn avx512_has_the_bits_of_erf() {
        if is_x86_feature_detected!("avx512f") {
            test_bits_of_erf::<x86_64_avx512_gelu_exact_f32_64n, x86_64_avx512_erf_f32_64n>();
        }
    }
}
