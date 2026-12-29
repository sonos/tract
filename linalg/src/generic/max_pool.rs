/// Output points `from..width` of one row of [`crate::routines::MaxPool2x2ValidF32`], point by
/// point with `f32::max`, which is also how every vector kernel finishes its rows.
///
/// # Safety
/// Both input rows must be readable for `width + 1` points and the output writable for `width`.
pub unsafe fn max_pool_2x2_row_tail_f32(
    row0: *const f32,
    row1: *const f32,
    dst: *mut f32,
    from: usize,
    width: usize,
) {
    unsafe {
        for x in from..width {
            *dst.add(x) =
                (*row0.add(x)).max(*row0.add(x + 1)).max(*row1.add(x)).max(*row1.add(x + 1));
        }
    }
}

/// [`crate::routines::MaxPool2x2ValidF32`] point by point.
///
/// # Safety
/// As [`crate::routines::MaxPool2x2ValidF32`].
pub unsafe fn max_pool_2x2_valid_f32(
    input: *const f32,
    output: *mut f32,
    rows: usize,
    width: usize,
    in_stride: isize,
    out_stride: isize,
) {
    unsafe {
        for y in 0..rows {
            let row0 = input.offset(y as isize * in_stride);
            let row1 = row0.offset(in_stride);
            max_pool_2x2_row_tail_f32(row0, row1, output.offset(y as isize * out_stride), 0, width);
        }
    }
}

submit_routine!(
    MaxPool2x2ValidF32,
    MaxPool2x2Valid,
    "generic_max_pool_2x2_valid_f32",
    max_pool_2x2_valid_f32
);

#[cfg(test)]
pub(crate) mod tests {
    /// Checks a [`crate::routines::MaxPool2x2ValidF32`] against the max of every window, on
    /// strided rows of every width from 0 to 39. Which zero wins between two signed zeros is the
    /// instruction's choice, so values compare equal rather than bit for bit.
    pub(crate) fn check_valid_f32(kernel: crate::routines::MaxPool2x2ValidF32) {
        for width in 0..40 {
            for rows in [1, 2, 5] {
                let in_stride = width + 3;
                let out_stride = width + 2;
                let input: Vec<f32> = (0..(rows + 1) * in_stride)
                    .map(|i| match i % 17 {
                        3 => 0.0,
                        4 => -0.0,
                        _ => ((i * 7919) % 1013) as f32 / 37.0 - 13.0,
                    })
                    .collect();
                let mut output = vec![f32::NAN; rows * out_stride];
                unsafe {
                    kernel(
                        input.as_ptr(),
                        output.as_mut_ptr(),
                        rows,
                        width,
                        in_stride as isize,
                        out_stride as isize,
                    )
                };
                for y in 0..rows {
                    for x in 0..width {
                        let at = |dy: usize, dx: usize| input[(y + dy) * in_stride + x + dx];
                        let expected = at(0, 0).max(at(0, 1)).max(at(1, 0)).max(at(1, 1));
                        assert_eq!(
                            output[y * out_stride + x],
                            expected,
                            "{rows}x{width} y{y} x{x}"
                        );
                    }
                    assert!(
                        output[y * out_stride + width..][..out_stride - width]
                            .iter()
                            .all(|v| v.is_nan())
                    );
                }
            }
        }
    }

    #[test]
    fn generic_valid_f32() {
        check_valid_f32(super::max_pool_2x2_valid_f32);
    }
}
