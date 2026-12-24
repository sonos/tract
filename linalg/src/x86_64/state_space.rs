#[cfg(target_arch = "x86_64")]
use crate::generic::state_space::selective_step;

/// [`crate::routines::SelectiveStepF32`] compiled for AVX2.
///
/// # Safety
/// As [`crate::routines::SelectiveStepF32`], on a machine with AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn selective_step_avx2(
    state: &mut [f32],
    decay: f32,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    output: &mut [f32],
) {
    selective_step(state, decay, x, b, c, output)
}

/// [`crate::routines::SelectiveStepF32`] compiled for AVX-512.
///
/// # Safety
/// As [`crate::routines::SelectiveStepF32`], on a machine with AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn selective_step_avx512(
    state: &mut [f32],
    decay: f32,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    output: &mut [f32],
) {
    selective_step(state, decay, x, b, c, output)
}

submit_routine!(x86_64; SELECTIVE_STEP_F32, "x86_64_avx2_selective_step_f32", selective_step_avx2, isa(X86_64Avx2));
submit_routine!(x86_64; SELECTIVE_STEP_F32, "x86_64_avx512_selective_step_f32", selective_step_avx512, isa(X86_64Avx512f));

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use crate::routines::SelectiveStepF32;

    fn check(kernel: SelectiveStepF32) {
        for (p, n) in [(1, 1), (3, 15), (4, 16), (5, 37), (64, 128)] {
            let items = |len: usize, k: usize| {
                (0..len).map(|i| ((i * k) % 17) as f32 / 7. - 1.).collect::<Vec<_>>()
            };
            let (x, b, c) = (items(p, 3), items(n, 5), items(n, 11));
            let (mut state, mut output) = (items(p * n, 7), vec![0.; p]);
            let (mut expected_state, mut expected) = (state.clone(), output.clone());
            super::selective_step(&mut expected_state, 0.9, &x, &b, &c, &mut expected);
            // SAFETY: the caller checked the instruction set, the lengths agree.
            unsafe { kernel(&mut state, 0.9, &x, &b, &c, &mut output) };
            assert_eq!((state, output), (expected_state, expected), "p={p} n={n}");
        }
    }

    #[test]
    fn avx2_matches_portable() {
        if is_x86_feature_detected!("avx2") {
            check(super::selective_step_avx2);
        }
    }

    #[test]
    fn avx512_matches_portable() {
        if is_x86_feature_detected!("avx512f") {
            check(super::selective_step_avx512);
        }
    }
}
