//! The inner loop of selective state-space models.

/// [`crate::routines::SelectiveStepF32`] in portable code, also compiled under each x86 feature
/// set.
#[inline(always)]
pub fn selective_step(
    state: &mut [f32],
    decay: f32,
    x: &[f32],
    b: &[f32],
    c: &[f32],
    output: &mut [f32],
) {
    // As many partial sums, for the compiler to add vectors.
    const LANES: usize = 16;
    let (b_blocks, b_rest) = b.as_chunks::<LANES>();
    let (c_blocks, c_rest) = c.as_chunks::<LANES>();
    for ((row, &x), output) in state.chunks_exact_mut(b.len()).zip(x).zip(output) {
        let mut sums = [0f32; LANES];
        let (blocks, rest) = row.as_chunks_mut::<LANES>();
        for ((row, b), c) in blocks.iter_mut().zip(b_blocks).zip(c_blocks) {
            for i in 0..LANES {
                row[i] = row[i] * decay + x * b[i];
            }
            for i in 0..LANES {
                sums[i] += row[i] * c[i];
            }
        }
        let mut sum = sums.iter().sum::<f32>();
        for ((state, b), c) in rest.iter_mut().zip(b_rest).zip(c_rest) {
            *state = *state * decay + x * b;
            sum += *state * c;
        }
        *output = sum;
    }
}
