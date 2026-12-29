#[cfg(target_arch = "aarch64")]
use tract_data::internal::f16;

// gelu(x) = relu(x) - |x| * sigmoid(-|u|) with the tanh-form argument u. |x| is clamped to 4.5,
// 2^w is split into a round-to-nearest exponent (shifted into the exponent bits through a magic
// addition) and a quadratic on the fraction scaled by 1024, and sigmoid is
// 1024 * 2^w / (1024 + 1024 * 2^w), reciprocated by one Newton step.
macro_rules! gelu_f16_quad {
    () => {
        concat!(
            "fabs v14.8h, v8.8h\n",
            "fabs v15.8h, v9.8h\n",
            "fabs v16.8h, v10.8h\n",
            "fabs v17.8h, v11.8h\n",
            "fabs v18.8h, v12.8h\n",
            "fabs v19.8h, v13.8h\n",
            "fmin v14.8h, v14.8h, v7.8h\n",
            "fmin v15.8h, v15.8h, v7.8h\n",
            "fmin v16.8h, v16.8h, v7.8h\n",
            "fmin v17.8h, v17.8h, v7.8h\n",
            "fmin v18.8h, v18.8h, v7.8h\n",
            "fmin v19.8h, v19.8h, v7.8h\n",
            "fmul v20.8h, v14.8h, v14.8h\n",
            "fmul v21.8h, v15.8h, v15.8h\n",
            "fmul v22.8h, v16.8h, v16.8h\n",
            "fmul v23.8h, v17.8h, v17.8h\n",
            "fmul v24.8h, v18.8h, v18.8h\n",
            "fmul v25.8h, v19.8h, v19.8h\n",
            "fmul v20.8h, v20.8h, v1.8h\n",
            "fmul v21.8h, v21.8h, v1.8h\n",
            "fmul v22.8h, v22.8h, v1.8h\n",
            "fmul v23.8h, v23.8h, v1.8h\n",
            "fmul v24.8h, v24.8h, v1.8h\n",
            "fmul v25.8h, v25.8h, v1.8h\n",
            "fadd v20.8h, v20.8h, v0.8h\n",
            "fadd v21.8h, v21.8h, v0.8h\n",
            "fadd v22.8h, v22.8h, v0.8h\n",
            "fadd v23.8h, v23.8h, v0.8h\n",
            "fadd v24.8h, v24.8h, v0.8h\n",
            "fadd v25.8h, v25.8h, v0.8h\n",
            "fmul v14.8h, v14.8h, v20.8h\n",
            "fmul v15.8h, v15.8h, v21.8h\n",
            "fmul v16.8h, v16.8h, v22.8h\n",
            "fmul v17.8h, v17.8h, v23.8h\n",
            "fmul v18.8h, v18.8h, v24.8h\n",
            "fmul v19.8h, v19.8h, v25.8h\n",
            "fadd v26.8h, v14.8h, v6.8h\n",
            "fadd v27.8h, v15.8h, v6.8h\n",
            "fadd v28.8h, v16.8h, v6.8h\n",
            "fadd v29.8h, v17.8h, v6.8h\n",
            "fadd v30.8h, v18.8h, v6.8h\n",
            "fadd v31.8h, v19.8h, v6.8h\n",
            "fsub v20.8h, v26.8h, v6.8h\n",
            "fsub v21.8h, v27.8h, v6.8h\n",
            "fsub v22.8h, v28.8h, v6.8h\n",
            "fsub v23.8h, v29.8h, v6.8h\n",
            "fsub v24.8h, v30.8h, v6.8h\n",
            "fsub v25.8h, v31.8h, v6.8h\n",
            "fsub v14.8h, v14.8h, v20.8h\n",
            "fsub v15.8h, v15.8h, v21.8h\n",
            "fsub v16.8h, v16.8h, v22.8h\n",
            "fsub v17.8h, v17.8h, v23.8h\n",
            "fsub v18.8h, v18.8h, v24.8h\n",
            "fsub v19.8h, v19.8h, v25.8h\n",
            "shl v26.8h, v26.8h, #10\n",
            "shl v27.8h, v27.8h, #10\n",
            "shl v28.8h, v28.8h, #10\n",
            "shl v29.8h, v29.8h, #10\n",
            "shl v30.8h, v30.8h, #10\n",
            "shl v31.8h, v31.8h, #10\n",
            "fmul v20.8h, v14.8h, v4.8h\n",
            "fmul v21.8h, v15.8h, v4.8h\n",
            "fmul v22.8h, v16.8h, v4.8h\n",
            "fmul v23.8h, v17.8h, v4.8h\n",
            "fmul v24.8h, v18.8h, v4.8h\n",
            "fmul v25.8h, v19.8h, v4.8h\n",
            "fadd v20.8h, v20.8h, v3.8h\n",
            "fadd v21.8h, v21.8h, v3.8h\n",
            "fadd v22.8h, v22.8h, v3.8h\n",
            "fadd v23.8h, v23.8h, v3.8h\n",
            "fadd v24.8h, v24.8h, v3.8h\n",
            "fadd v25.8h, v25.8h, v3.8h\n",
            "fmul v20.8h, v20.8h, v14.8h\n",
            "fmul v21.8h, v21.8h, v15.8h\n",
            "fmul v22.8h, v22.8h, v16.8h\n",
            "fmul v23.8h, v23.8h, v17.8h\n",
            "fmul v24.8h, v24.8h, v18.8h\n",
            "fmul v25.8h, v25.8h, v19.8h\n",
            "fadd v20.8h, v20.8h, v2.8h\n",
            "fadd v21.8h, v21.8h, v2.8h\n",
            "fadd v22.8h, v22.8h, v2.8h\n",
            "fadd v23.8h, v23.8h, v2.8h\n",
            "fadd v24.8h, v24.8h, v2.8h\n",
            "fadd v25.8h, v25.8h, v2.8h\n",
            "add v20.8h, v20.8h, v26.8h\n",
            "add v21.8h, v21.8h, v27.8h\n",
            "add v22.8h, v22.8h, v28.8h\n",
            "add v23.8h, v23.8h, v29.8h\n",
            "add v24.8h, v24.8h, v30.8h\n",
            "add v25.8h, v25.8h, v31.8h\n",
            "fadd v14.8h, v20.8h, v5.8h\n",
            "fadd v15.8h, v21.8h, v5.8h\n",
            "fadd v16.8h, v22.8h, v5.8h\n",
            "fadd v17.8h, v23.8h, v5.8h\n",
            "fadd v18.8h, v24.8h, v5.8h\n",
            "fadd v19.8h, v25.8h, v5.8h\n",
            "frecpe v26.8h, v14.8h\n",
            "frecpe v27.8h, v15.8h\n",
            "frecpe v28.8h, v16.8h\n",
            "frecpe v29.8h, v17.8h\n",
            "frecpe v30.8h, v18.8h\n",
            "frecpe v31.8h, v19.8h\n",
            "frecps v14.8h, v14.8h, v26.8h\n",
            "frecps v15.8h, v15.8h, v27.8h\n",
            "frecps v16.8h, v16.8h, v28.8h\n",
            "frecps v17.8h, v17.8h, v29.8h\n",
            "frecps v18.8h, v18.8h, v30.8h\n",
            "frecps v19.8h, v19.8h, v31.8h\n",
            "fmul v26.8h, v26.8h, v14.8h\n",
            "fmul v27.8h, v27.8h, v15.8h\n",
            "fmul v28.8h, v28.8h, v16.8h\n",
            "fmul v29.8h, v29.8h, v17.8h\n",
            "fmul v30.8h, v30.8h, v18.8h\n",
            "fmul v31.8h, v31.8h, v19.8h\n",
            "fabs v14.8h, v8.8h\n",
            "fabs v15.8h, v9.8h\n",
            "fabs v16.8h, v10.8h\n",
            "fabs v17.8h, v11.8h\n",
            "fabs v18.8h, v12.8h\n",
            "fabs v19.8h, v13.8h\n",
            "fmin v14.8h, v14.8h, v7.8h\n",
            "fmin v15.8h, v15.8h, v7.8h\n",
            "fmin v16.8h, v16.8h, v7.8h\n",
            "fmin v17.8h, v17.8h, v7.8h\n",
            "fmin v18.8h, v18.8h, v7.8h\n",
            "fmin v19.8h, v19.8h, v7.8h\n",
            "fmul v14.8h, v14.8h, v20.8h\n",
            "fmul v15.8h, v15.8h, v21.8h\n",
            "fmul v16.8h, v16.8h, v22.8h\n",
            "fmul v17.8h, v17.8h, v23.8h\n",
            "fmul v18.8h, v18.8h, v24.8h\n",
            "fmul v19.8h, v19.8h, v25.8h\n",
            "fmul v14.8h, v14.8h, v26.8h\n",
            "fmul v15.8h, v15.8h, v27.8h\n",
            "fmul v16.8h, v16.8h, v28.8h\n",
            "fmul v17.8h, v17.8h, v29.8h\n",
            "fmul v18.8h, v18.8h, v30.8h\n",
            "fmul v19.8h, v19.8h, v31.8h\n",
            "movi v26.8h, #0\n",
            "fmax v20.8h, v8.8h, v26.8h\n",
            "fmax v21.8h, v9.8h, v26.8h\n",
            "fmax v22.8h, v10.8h, v26.8h\n",
            "fmax v23.8h, v11.8h, v26.8h\n",
            "fmax v24.8h, v12.8h, v26.8h\n",
            "fmax v25.8h, v13.8h, v26.8h\n",
            "fsub v20.8h, v20.8h, v14.8h\n",
            "fsub v21.8h, v21.8h, v15.8h\n",
            "fsub v22.8h, v22.8h, v16.8h\n",
            "fsub v23.8h, v23.8h, v17.8h\n",
            "fsub v24.8h, v24.8h, v18.8h\n",
            "fsub v25.8h, v25.8h, v19.8h",
        )
    };
}

macro_rules! gelu_f16_lane {
    ($p:literal, $a:literal, $b:literal, $d:literal) => {
        concat!(
            "fabs ",
            $a,
            ".8h, ",
            $p,
            ".8h\n",
            "fmin ",
            $a,
            ".8h, ",
            $a,
            ".8h, v7.8h\n",
            "fmul ",
            $b,
            ".8h, ",
            $a,
            ".8h, ",
            $a,
            ".8h\n",
            "fmul ",
            $b,
            ".8h, ",
            $b,
            ".8h, v1.8h\n",
            "fadd ",
            $b,
            ".8h, ",
            $b,
            ".8h, v0.8h\n",
            "fmul ",
            $a,
            ".8h, ",
            $a,
            ".8h, ",
            $b,
            ".8h\n",
            "fadd ",
            $d,
            ".8h, ",
            $a,
            ".8h, v6.8h\n",
            "fsub ",
            $b,
            ".8h, ",
            $d,
            ".8h, v6.8h\n",
            "fsub ",
            $a,
            ".8h, ",
            $a,
            ".8h, ",
            $b,
            ".8h\n",
            "shl ",
            $d,
            ".8h, ",
            $d,
            ".8h, #10\n",
            "fmul ",
            $b,
            ".8h, ",
            $a,
            ".8h, v4.8h\n",
            "fadd ",
            $b,
            ".8h, ",
            $b,
            ".8h, v3.8h\n",
            "fmul ",
            $b,
            ".8h, ",
            $b,
            ".8h, ",
            $a,
            ".8h\n",
            "fadd ",
            $b,
            ".8h, ",
            $b,
            ".8h, v2.8h\n",
            "add ",
            $b,
            ".8h, ",
            $b,
            ".8h, ",
            $d,
            ".8h\n",
            "fadd ",
            $a,
            ".8h, ",
            $b,
            ".8h, v5.8h\n",
            "frecpe ",
            $d,
            ".8h, ",
            $a,
            ".8h\n",
            "frecps ",
            $a,
            ".8h, ",
            $a,
            ".8h, ",
            $d,
            ".8h\n",
            "fmul ",
            $d,
            ".8h, ",
            $d,
            ".8h, ",
            $a,
            ".8h\n",
            "fabs ",
            $a,
            ".8h, ",
            $p,
            ".8h\n",
            "fmin ",
            $a,
            ".8h, ",
            $a,
            ".8h, v7.8h\n",
            "fmul ",
            $a,
            ".8h, ",
            $a,
            ".8h, ",
            $b,
            ".8h\n",
            "fmul ",
            $a,
            ".8h, ",
            $a,
            ".8h, ",
            $d,
            ".8h\n",
            "movi ",
            $b,
            ".8h, #0\n",
            "fmax ",
            $b,
            ".8h, ",
            $p,
            ".8h, ",
            $b,
            ".8h\n",
            "fsub ",
            $b,
            ".8h, ",
            $b,
            ".8h, ",
            $a,
            ".8h\n",
        )
    };
}

routine_ew_rust!(aarch64;
    f16,
    arm64fp16_gelu_f16_8n,
    8,
    8,
    #[inline(never)]
    fn run(buf: &mut [f16], _: ()) {
        assert!(buf.len() % 8 == 0);
        #[target_feature(enable = "fp16")]
        unsafe fn run(buf: &mut [f16]) {
            let coeffs: [u16; 8] = [
                0xc09b, 0xae97, 0x6400, 0x61a1, 0x5ba1, 0x6400, 0x6800, 0x4480,
            ];
            unsafe {
                std::arch::asm!(concat!("
                    ld1r {{v0.8h}}, [{coef}], #2
                    ld1r {{v1.8h}}, [{coef}], #2
                    ld1r {{v2.8h}}, [{coef}], #2
                    ld1r {{v3.8h}}, [{coef}], #2
                    ld1r {{v4.8h}}, [{coef}], #2
                    ld1r {{v5.8h}}, [{coef}], #2
                    ld1r {{v6.8h}}, [{coef}], #2
                    ld1r {{v7.8h}}, [{coef}], #2
                    cmp {len}, #48
                    blt 3f
                    2:
                    ldp q8, q9, [{ptr}]
                    ldp q10, q11, [{ptr}, #32]
                    ldp q12, q13, [{ptr}, #64]
                    ",
                    gelu_f16_quad!(),
                    "
                    stp q20, q21, [{ptr}]
                    stp q22, q23, [{ptr}, #32]
                    stp q24, q25, [{ptr}, #64]
                    add {ptr}, {ptr}, #96
                    sub {len}, {len}, #48
                    cmp {len}, #48
                    bge 2b
                    3:
                    cbz {len}, 5f
                    4:
                    ldr q8, [{ptr}]
                    ",
                    gelu_f16_lane!("v8", "v9", "v10", "v11"),
                    "
                    str q10, [{ptr}], #16
                    subs {len}, {len}, #8
                    bne 4b
                    5:
                "),
                coef = inout(reg) coeffs.as_ptr() => _,
                ptr = inout(reg) buf.as_mut_ptr() => _,
                len = inout(reg) buf.len() => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v25") _,
                out("v26") _,
                out("v27") _,
                out("v28") _,
                out("v29") _,
                out("v30") _,
                out("v31") _,
                );
            }
        }
        unsafe { run(buf) }
    },
    func(Gelu),
    isa(Aarch64Fp16)
);

#[cfg(all(test, target_arch = "aarch64"))]
mod test {
    use super::arm64fp16_gelu_f16_8n;
    use crate::frame::element_wise::ElementWiseKer;
    use tract_data::internal::f16;

    fn reference(x: f64) -> f64 {
        0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
    }

    #[test]
    fn matches_the_f64_reference_on_every_finite_f16() {
        if !crate::isa::IsaReq::ANY
            .needing(&[crate::isa::Isa::Aarch64Fp16])
            .satisfied_by(crate::isa::native())
        {
            return;
        }
        let mut xs: Vec<f16> =
            (0..=u16::MAX).map(f16::from_bits).filter(|x| x.is_finite()).collect();
        xs.truncate(xs.len() / 8 * 8);
        let mut ys = xs.clone();
        // SAFETY: the test returns early on hosts without fp16 arithmetic.
        unsafe { <arm64fp16_gelu_f16_8n as ElementWiseKer<f16>>::run(&mut ys, ()) };
        for (x, y) in xs.iter().zip(&ys) {
            let want = reference(x.to_f64());
            let err = (y.to_f64() - want).abs();
            assert!(err <= 6e-3 * want.abs() + 2e-5, "gelu({x}) = {y}, expected {want}");
        }
    }
}
