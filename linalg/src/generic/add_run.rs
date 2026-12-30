//! The portable strided adds.

/// See [`crate::routines::AddContiguous`].
///
/// # Safety
/// As [`crate::routines::AddContiguous`].
pub unsafe fn add_contiguous<T: Copy + std::ops::Add<Output = T>>(
    output: *mut T,
    input: *const T,
    len: usize,
) {
    let (output, input) = unsafe {
        (std::slice::from_raw_parts_mut(output, len), std::slice::from_raw_parts(input, len))
    };
    for (output, &input) in output.iter_mut().zip(input) {
        *output = *output + input;
    }
}

/// See [`crate::routines::AddStride2`].
///
/// # Safety
/// As [`crate::routines::AddStride2`].
pub unsafe fn add_stride2<T: Copy + std::ops::Add<Output = T>>(
    output: *mut T,
    input: *const T,
    len: usize,
) {
    unsafe { add_output_strided(output, 2, input, len) }
}

/// # Safety
/// As [`crate::routines::AddStrided`], with a contiguous input.
#[inline(always)]
unsafe fn add_output_strided<T: Copy + std::ops::Add<Output = T>>(
    output: *mut T,
    stride: usize,
    input: *const T,
    len: usize,
) {
    if len == 0 {
        return;
    }
    let input = unsafe { std::slice::from_raw_parts(input, len) };
    let output = unsafe { std::slice::from_raw_parts_mut(output, (len - 1) * stride + 1) };
    let blocks = (len - 1) / 8;
    let (input_head, input_tail) = input.split_at(blocks * 8);
    let (output_head, output_tail) = output.split_at_mut(blocks * 8 * stride);
    for (output, input) in
        output_head.chunks_exact_mut(8 * stride).zip(input_head.as_chunks::<8>().0)
    {
        for i in 0..8 {
            output[i * stride] = output[i * stride] + input[i];
        }
    }
    for (output, &input) in output_tail.iter_mut().step_by(stride).zip(input_tail) {
        *output = *output + input;
    }
}

/// See [`crate::routines::AddStrided`].
///
/// # Safety
/// As [`crate::routines::AddStrided`].
pub unsafe fn add_strided<T: Copy + std::ops::Add<Output = T>>(
    output: *mut T,
    output_stride: isize,
    input: *const T,
    input_stride: isize,
    len: usize,
) {
    unsafe {
        if input_stride == 1 && output_stride > 0 {
            return add_output_strided(output, output_stride as usize, input, len);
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
