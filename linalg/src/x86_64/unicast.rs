/// An f32 kernel of eight lanes that reads and writes at any alignment.
macro_rules! avx_unicast_f32 {
    ($ker:ident, $op:ident, |$a:ident, $b:ident| $expr:expr) => {
        routine_unicast_rust!(x86_64;
            f32,
            $ker,
            8,
            1,
            fn run(a: &mut [f32], b: &[f32]) {
                #[target_feature(enable = "avx")]
                unsafe fn run_avx(a: &mut [f32], b: &[f32]) {
                    a.iter_mut().zip(b).for_each(|($a, $b)| *$a = $expr)
                }
                debug_assert!(a.len() == b.len());
                debug_assert!(a.len() % Self::nr() == 0);
                unsafe { run_avx(a, b) }
            },
            op($op),
            isa(X86_64Avx)
        );
    };
}

avx_unicast_f32!(x86_64_avx_f32_unicast_add_8n, Add, |a, b| *a + *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_mul_8n, Mul, |a, b| *a * *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_sub_8n, Sub, |a, b| *a - *b);
avx_unicast_f32!(x86_64_avx_f32_unicast_subf_8n, SubF, |a, b| *b - *a);

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::frame::unicast::Unicast;
    use crate::frame::unicast::UnicastImpl;
    use crate::isa::Isa;
    use crate::isa::IsaReq;
    use tract_data::internal::TractResult;

    #[test]
    fn operands_may_be_aligned_differently() -> TractResult<()> {
        if !IsaReq::ANY.needing(&[Isa::X86_64Avx]).satisfied_by(crate::isa::native()) {
            return Ok(());
        }
        // SAFETY: the host has AVX.
        let mul = unsafe { UnicastImpl::<x86_64_avx_f32_unicast_mul_8n, f32>::new() };
        let b: Vec<f32> = (0..32).map(|i| i as f32).collect();
        for (from_a, from_b) in [(0, 1), (1, 0), (3, 6), (7, 7)] {
            let mut a = [2f32; 32];
            mul.run(&mut a[from_a..][..20], &b[from_b..][..20])?;
            let expected = (0..32).map(|i| {
                let inside = (from_a..from_a + 20).contains(&i);
                if inside { 2. * (i - from_a + from_b) as f32 } else { 2. }
            });
            assert!(a.iter().copied().eq(expected), "from {from_a} and {from_b}");
        }
        Ok(())
    }
}
