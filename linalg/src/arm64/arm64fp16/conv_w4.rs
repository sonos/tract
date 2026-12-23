use tract_data::half::f16;

/// Four channels of an f16 convolution along W, as [`ConvW4F16`] describes, accumulating in f16.
/// Eight output points go to a vector and thirty-two to a pass; input strides 1 and 2 are loaded
/// with `ld1` and `ld2`, any other stride and the last few points of a run are computed one point
/// at a time.
///
/// # Safety
/// As [`ConvW4F16`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn conv_w4_f16(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: &[f16; 4],
    len: usize,
    in_stride: isize,
    oc_stride: isize,
    end: *const f16,
) {
    unsafe {
        let from = match in_stride {
            1 => strided::<1>(input, output, taps, offsets, bias, len, oc_stride, end),
            2 => strided::<2>(input, output, taps, offsets, bias, len, oc_stride, end),
            _ => 0,
        };
        scalar(input, output, taps, offsets, bias, from, len, in_stride, oc_stride);
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "fp16")]
unsafe fn strided<const S: usize>(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: &[f16; 4],
    len: usize,
    oc_stride: isize,
    end: *const f16,
) -> usize {
    let n = offsets.len();
    if n == 0 {
        return 0;
    }
    let max_off = *offsets.iter().max().unwrap();
    let mut stack = [std::mem::MaybeUninit::<f16>::uninit(); 4 * 576];
    let mut heap = vec![];
    let by_tap: &mut [std::mem::MaybeUninit<f16>] = if n <= 576 {
        &mut stack[..4 * n]
    } else {
        heap.resize(4 * n, std::mem::MaybeUninit::uninit());
        &mut heap[..]
    };
    for t in 0..n {
        for o in 0..4 {
            by_tap[4 * t + o].write(taps[o * n + t]);
        }
    }
    let offptr = offsets.as_ptr();
    let wptr = by_tap.as_ptr() as *const f16;
    let bptr = bias.as_ptr();
    let oc_bytes = oc_stride * 2;
    let mut i = 0;
    while i + 32 <= len {
        let last_read = unsafe { input.offset((i * S) as isize + max_off + (32 * S - 1) as isize) };
        if last_read >= end {
            break;
        }
        unsafe {
            block32::<S>(
                input.offset((i * S) as isize),
                offptr,
                wptr,
                n,
                output.offset(i as isize),
                oc_bytes,
                bptr,
            );
        }
        i += 32;
    }
    while i + 8 <= len {
        let last_read = unsafe { input.offset((i * S) as isize + max_off + (8 * S - 1) as isize) };
        if last_read >= end {
            break;
        }
        unsafe {
            block8::<S>(
                input.offset((i * S) as isize),
                offptr,
                wptr,
                n,
                output.offset(i as isize),
                oc_bytes,
                bptr,
            );
        }
        i += 8;
    }
    i
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "fp16")]
unsafe fn block32<const S: usize>(
    ip: *const f16,
    offptr: *const isize,
    wptr: *const f16,
    n_taps: usize,
    out: *mut f16,
    oc_bytes: isize,
    bias: *const f16,
) {
    unsafe {
        let n = n_taps;
        if S == 1 {
            std::arch::asm!(
                "movi v0.8h, #0",
                "movi v1.8h, #0",
                "movi v2.8h, #0",
                "movi v3.8h, #0",
                "movi v4.8h, #0",
                "movi v5.8h, #0",
                "movi v6.8h, #0",
                "movi v7.8h, #0",
                "movi v8.8h, #0",
                "movi v9.8h, #0",
                "movi v10.8h, #0",
                "movi v11.8h, #0",
                "movi v12.8h, #0",
                "movi v13.8h, #0",
                "movi v14.8h, #0",
                "movi v15.8h, #0",
                "2:",
                "ldr x6, [{offptr}], #8",
                "add x6, {ip}, x6, lsl #1",
                "ld1 {{v24.4h}}, [{wptr}], #8",
                "ld1 {{v16.8h, v17.8h, v18.8h, v19.8h}}, [x6]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fmla v0.8h, v16.8h, v20.8h",
                "fmla v1.8h, v17.8h, v20.8h",
                "fmla v2.8h, v18.8h, v20.8h",
                "fmla v3.8h, v19.8h, v20.8h",
                "fmla v4.8h, v16.8h, v21.8h",
                "fmla v5.8h, v17.8h, v21.8h",
                "fmla v6.8h, v18.8h, v21.8h",
                "fmla v7.8h, v19.8h, v21.8h",
                "fmla v8.8h, v16.8h, v22.8h",
                "fmla v9.8h, v17.8h, v22.8h",
                "fmla v10.8h, v18.8h, v22.8h",
                "fmla v11.8h, v19.8h, v22.8h",
                "fmla v12.8h, v16.8h, v23.8h",
                "fmla v13.8h, v17.8h, v23.8h",
                "fmla v14.8h, v18.8h, v23.8h",
                "fmla v15.8h, v19.8h, v23.8h",
                "subs {n}, {n}, #1",
                "bne 2b",
                "ld1 {{v24.4h}}, [{bias}]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fadd v0.8h, v0.8h, v20.8h",
                "fadd v1.8h, v1.8h, v20.8h",
                "fadd v2.8h, v2.8h, v20.8h",
                "fadd v3.8h, v3.8h, v20.8h",
                "fadd v4.8h, v4.8h, v21.8h",
                "fadd v5.8h, v5.8h, v21.8h",
                "fadd v6.8h, v6.8h, v21.8h",
                "fadd v7.8h, v7.8h, v21.8h",
                "fadd v8.8h, v8.8h, v22.8h",
                "fadd v9.8h, v9.8h, v22.8h",
                "fadd v10.8h, v10.8h, v22.8h",
                "fadd v11.8h, v11.8h, v22.8h",
                "fadd v12.8h, v12.8h, v23.8h",
                "fadd v13.8h, v13.8h, v23.8h",
                "fadd v14.8h, v14.8h, v23.8h",
                "fadd v15.8h, v15.8h, v23.8h",
                "st1 {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{out}]",
                "add x7, {out}, {ocb}",
                "st1 {{v4.8h, v5.8h, v6.8h, v7.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v8.8h, v9.8h, v10.8h, v11.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v12.8h, v13.8h, v14.8h, v15.8h}}, [x7]",
                bias = in(reg) bias,
                ip = in(reg) ip,
                offptr = inout(reg) offptr => _,
                wptr = inout(reg) wptr => _,
                n = inout(reg) n => _,
                out = in(reg) out,
                ocb = in(reg) oc_bytes,
                out("x6") _, out("x7") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _,
            );
        } else {
            std::arch::asm!(
                "movi v0.8h, #0",
                "movi v1.8h, #0",
                "movi v2.8h, #0",
                "movi v3.8h, #0",
                "movi v4.8h, #0",
                "movi v5.8h, #0",
                "movi v6.8h, #0",
                "movi v7.8h, #0",
                "movi v8.8h, #0",
                "movi v9.8h, #0",
                "movi v10.8h, #0",
                "movi v11.8h, #0",
                "movi v12.8h, #0",
                "movi v13.8h, #0",
                "movi v14.8h, #0",
                "movi v15.8h, #0",
                "2:",
                "ldr x6, [{offptr}], #8",
                "add x6, {ip}, x6, lsl #1",
                "ld1 {{v24.4h}}, [{wptr}], #8",
                "ld2 {{v26.8h, v27.8h}}, [x6], #32",
                "mov v16.16b, v26.16b",
                "ld2 {{v26.8h, v27.8h}}, [x6], #32",
                "mov v17.16b, v26.16b",
                "ld2 {{v26.8h, v27.8h}}, [x6], #32",
                "mov v18.16b, v26.16b",
                "ld2 {{v26.8h, v27.8h}}, [x6], #32",
                "mov v19.16b, v26.16b",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fmla v0.8h, v16.8h, v20.8h",
                "fmla v1.8h, v17.8h, v20.8h",
                "fmla v2.8h, v18.8h, v20.8h",
                "fmla v3.8h, v19.8h, v20.8h",
                "fmla v4.8h, v16.8h, v21.8h",
                "fmla v5.8h, v17.8h, v21.8h",
                "fmla v6.8h, v18.8h, v21.8h",
                "fmla v7.8h, v19.8h, v21.8h",
                "fmla v8.8h, v16.8h, v22.8h",
                "fmla v9.8h, v17.8h, v22.8h",
                "fmla v10.8h, v18.8h, v22.8h",
                "fmla v11.8h, v19.8h, v22.8h",
                "fmla v12.8h, v16.8h, v23.8h",
                "fmla v13.8h, v17.8h, v23.8h",
                "fmla v14.8h, v18.8h, v23.8h",
                "fmla v15.8h, v19.8h, v23.8h",
                "subs {n}, {n}, #1",
                "bne 2b",
                "ld1 {{v24.4h}}, [{bias}]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fadd v0.8h, v0.8h, v20.8h",
                "fadd v1.8h, v1.8h, v20.8h",
                "fadd v2.8h, v2.8h, v20.8h",
                "fadd v3.8h, v3.8h, v20.8h",
                "fadd v4.8h, v4.8h, v21.8h",
                "fadd v5.8h, v5.8h, v21.8h",
                "fadd v6.8h, v6.8h, v21.8h",
                "fadd v7.8h, v7.8h, v21.8h",
                "fadd v8.8h, v8.8h, v22.8h",
                "fadd v9.8h, v9.8h, v22.8h",
                "fadd v10.8h, v10.8h, v22.8h",
                "fadd v11.8h, v11.8h, v22.8h",
                "fadd v12.8h, v12.8h, v23.8h",
                "fadd v13.8h, v13.8h, v23.8h",
                "fadd v14.8h, v14.8h, v23.8h",
                "fadd v15.8h, v15.8h, v23.8h",
                "st1 {{v0.8h, v1.8h, v2.8h, v3.8h}}, [{out}]",
                "add x7, {out}, {ocb}",
                "st1 {{v4.8h, v5.8h, v6.8h, v7.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v8.8h, v9.8h, v10.8h, v11.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v12.8h, v13.8h, v14.8h, v15.8h}}, [x7]",
                bias = in(reg) bias,
                ip = in(reg) ip,
                offptr = inout(reg) offptr => _,
                wptr = inout(reg) wptr => _,
                n = inout(reg) n => _,
                out = in(reg) out,
                ocb = in(reg) oc_bytes,
                out("x6") _, out("x7") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v26") _, out("v27") _,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "fp16")]
unsafe fn block8<const S: usize>(
    ip: *const f16,
    offptr: *const isize,
    wptr: *const f16,
    n_taps: usize,
    out: *mut f16,
    oc_bytes: isize,
    bias: *const f16,
) {
    unsafe {
        let n = n_taps;
        if S == 1 {
            std::arch::asm!(
                "movi v0.8h, #0",
                "movi v1.8h, #0",
                "movi v2.8h, #0",
                "movi v3.8h, #0",
                "2:",
                "ldr x6, [{offptr}], #8",
                "add x6, {ip}, x6, lsl #1",
                "ld1 {{v24.4h}}, [{wptr}], #8",
                "ld1 {{v16.8h}}, [x6]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fmla v0.8h, v16.8h, v20.8h",
                "fmla v1.8h, v16.8h, v21.8h",
                "fmla v2.8h, v16.8h, v22.8h",
                "fmla v3.8h, v16.8h, v23.8h",
                "subs {n}, {n}, #1",
                "bne 2b",
                "ld1 {{v24.4h}}, [{bias}]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fadd v0.8h, v0.8h, v20.8h",
                "fadd v1.8h, v1.8h, v21.8h",
                "fadd v2.8h, v2.8h, v22.8h",
                "fadd v3.8h, v3.8h, v23.8h",
                "st1 {{v0.8h}}, [{out}]",
                "add x7, {out}, {ocb}",
                "st1 {{v1.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v2.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v3.8h}}, [x7]",
                bias = in(reg) bias,
                ip = in(reg) ip,
                offptr = inout(reg) offptr => _,
                wptr = inout(reg) wptr => _,
                n = inout(reg) n => _,
                out = in(reg) out,
                ocb = in(reg) oc_bytes,
                out("x6") _, out("x7") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v16") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _,
            );
        } else {
            std::arch::asm!(
                "movi v0.8h, #0",
                "movi v1.8h, #0",
                "movi v2.8h, #0",
                "movi v3.8h, #0",
                "2:",
                "ldr x6, [{offptr}], #8",
                "add x6, {ip}, x6, lsl #1",
                "ld1 {{v24.4h}}, [{wptr}], #8",
                "ld2 {{v25.8h, v26.8h}}, [x6]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fmla v0.8h, v25.8h, v20.8h",
                "fmla v1.8h, v25.8h, v21.8h",
                "fmla v2.8h, v25.8h, v22.8h",
                "fmla v3.8h, v25.8h, v23.8h",
                "subs {n}, {n}, #1",
                "bne 2b",
                "ld1 {{v24.4h}}, [{bias}]",
                "dup v20.8h, v24.h[0]",
                "dup v21.8h, v24.h[1]",
                "dup v22.8h, v24.h[2]",
                "dup v23.8h, v24.h[3]",
                "fadd v0.8h, v0.8h, v20.8h",
                "fadd v1.8h, v1.8h, v21.8h",
                "fadd v2.8h, v2.8h, v22.8h",
                "fadd v3.8h, v3.8h, v23.8h",
                "st1 {{v0.8h}}, [{out}]",
                "add x7, {out}, {ocb}",
                "st1 {{v1.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v2.8h}}, [x7]",
                "add x7, x7, {ocb}",
                "st1 {{v3.8h}}, [x7]",
                bias = in(reg) bias,
                ip = in(reg) ip,
                offptr = inout(reg) offptr => _,
                wptr = inout(reg) wptr => _,
                n = inout(reg) n => _,
                out = in(reg) out,
                ocb = in(reg) oc_bytes,
                out("x6") _, out("x7") _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "fp16")]
unsafe fn scalar(
    input: *const f16,
    output: *mut f16,
    taps: &[f16],
    offsets: &[isize],
    bias: &[f16; 4],
    from: usize,
    len: usize,
    in_stride: isize,
    oc_stride: isize,
) {
    let n = offsets.len();
    unsafe {
        for i in from..len {
            let base = input.offset((i as isize) * in_stride);
            for o in 0..4 {
                let mut sum = f16::ZERO;
                for (t, &off) in taps[o * n..(o + 1) * n].iter().zip(offsets) {
                    sum = crate::arm64::fma_f16(*t, *base.offset(off), sum);
                }
                *output.offset(o as isize * oc_stride + i as isize) = sum + bias[o];
            }
        }
    }
}

bail_stub!(aarch64; pub unsafe fn conv_w4_f16(
    *const f16, *mut f16, &[f16], &[isize], &[f16; 4], usize, isize, isize, *const f16
));

submit_routine!(aarch64; ConvW4F16, ConvW4, "arm64fp16_conv_w4_f16", conv_w4_f16);

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn check(in_stride: isize, len: usize, channels: usize, kernel: usize) {
        let row = 64 + len * in_stride as usize;
        let offsets: Vec<isize> =
            (0..channels).flat_map(|c| (0..kernel).map(move |k| (c * row + k) as isize)).collect();
        let n = offsets.len();
        let extent = offsets[n - 1] as usize + len.saturating_sub(1) * in_stride as usize + 1;
        let input: Vec<f16> =
            (0..extent).map(|i| f16::from_f32(((i * 7919 % 211) as f32 - 105.) / 50.)).collect();
        let taps: Vec<f16> =
            (0..4 * n).map(|t| f16::from_f32(((t * 104729 % 97) as f32 - 48.) / 30.)).collect();
        let bias =
            [f16::from_f32(0.5), f16::from_f32(-1.25), f16::from_f32(2.0), f16::from_f32(0.0)];
        let sentinel = f16::from_f32(-1234.5);
        let oc_stride = len + 5;
        let mut output = vec![sentinel; 4 * oc_stride];
        unsafe {
            conv_w4_f16(
                input.as_ptr(),
                output.as_mut_ptr(),
                &taps,
                &offsets,
                &bias,
                len,
                in_stride,
                oc_stride as isize,
                input.as_ptr().add(extent),
            )
        };
        for o in 0..4 {
            for i in 0..oc_stride {
                let got = output[o * oc_stride + i];
                if i >= len {
                    assert_eq!(got, sentinel, "wrote past the run: o={o} i={i}");
                    continue;
                }
                let want = (0..n).fold(f16::ZERO, |sum, t| {
                    sum + taps[o * n + t] * input[(offsets[t] + (i as isize) * in_stride) as usize]
                }) + bias[o];
                let tol = 4e-2 * (1. + want.to_f32().abs());
                assert!(
                    (got.to_f32() - want.to_f32()).abs() <= tol,
                    "stride {in_stride} len {len} o={o} i={i}: got {got:?}, want {want:?}"
                );
            }
        }
    }

    #[test]
    fn matches_reference() {
        if !crate::isa::IsaReq::ANY
            .needing(&[crate::isa::Isa::Aarch64Fp16])
            .satisfied_by(crate::isa::native())
        {
            return;
        }
        for in_stride in 1..=5 {
            for len in 0..80 {
                check(in_stride, len, 3, 3);
                check(in_stride, len, 1, 2);
            }
            check(in_stride, 40, 5, 9);
        }
    }
}
