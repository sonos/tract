//! The portable strided accumulation.

/// See [`crate::routines::AccumulateStrided`].
///
/// # Safety
/// As [`crate::routines::AccumulateStrided`].
pub unsafe fn accumulate_strided<T: Copy + std::ops::Add<Output = T>>(
    output: *mut T,
    output_stride: isize,
    input: *const T,
    input_stride: isize,
    len: usize,
) {
    unsafe {
        if input_stride == 1 {
            let input = std::slice::from_raw_parts(input, len);
            if output_stride == 1 {
                let output = std::slice::from_raw_parts_mut(output, len);
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = *output + input;
                }
                return;
            }
            if len == 0 {
                return;
            }
            let stride = output_stride as usize;
            let output = std::slice::from_raw_parts_mut(output, (len - 1) * stride + 1);
            let blocks = (len - 1) / 8;
            let (input_head, input_tail) = input.split_at(blocks * 8);
            let (output_head, output_tail) = output.split_at_mut(blocks * 8 * stride);
            for (output, input) in
                output_head.chunks_exact_mut(8 * stride).zip(input_head.chunks_exact(8))
            {
                for i in 0..8 {
                    output[i * stride] = output[i * stride] + input[i];
                }
            }
            for (output, &input) in output_tail.iter_mut().step_by(stride).zip(input_tail) {
                *output = *output + input;
            }
            return;
        }
        let mut k = 0;
        let mut left = output;
        let mut right = input;
        while k + 8 < len {
            let l: [T; 8] = std::array::from_fn(|j| *left.offset(j as isize * output_stride));
            let r: [T; 8] = std::array::from_fn(|j| *right.offset(j as isize * input_stride));
            for j in 0..8 {
                *left.offset(j as isize * output_stride) = l[j] + r[j];
            }
            k += 8;
            left = left.offset(8 * output_stride);
            right = right.offset(8 * input_stride);
        }
        for k in k..len {
            let o = output.offset(k as isize * output_stride);
            *o = *o + *input.offset(k as isize * input_stride);
        }
    }
}
