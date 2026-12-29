#[cfg(target_arch = "aarch64")]
use tract_data::internal::f16;

routine_ew_rust!(aarch64;
    f16,
    arm64fp16_hardswish_f16_16n,
    16,
    8,
    #[inline(never)]
    fn run(buf: &mut [f16], _: ()) {
        assert!(buf.len() % 16 == 0);
        assert!(buf.len() > 0);
        #[target_feature(enable = "fp16")]
        unsafe fn run(buf: &mut [f16]) {
            unsafe {
                let len = buf.len();
                let ptr = buf.as_ptr();
                std::arch::asm!("
                    dup v0.8h, {three:v}.h[0]
                    dup v1.8h, {six:v}.h[0]
                    dup v2.8h, {inv6:v}.h[0]
                    movi v3.8h, #0
                    2:
                        ldp q4, q5, [{ptr}]

                        fadd v6.8h, v4.8h, v0.8h
                        fadd v7.8h, v5.8h, v0.8h

                        fmin v6.8h, v6.8h, v1.8h
                        fmin v7.8h, v7.8h, v1.8h

                        fmax v6.8h, v6.8h, v3.8h
                        fmax v7.8h, v7.8h, v3.8h

                        fmul v6.8h, v6.8h, v2.8h
                        fmul v7.8h, v7.8h, v2.8h

                        fmul v6.8h, v6.8h, v4.8h
                        fmul v7.8h, v7.8h, v5.8h

                        stp q6, q7, [{ptr}], #32
                        subs {len}, {len}, 16
                        bne 2b
                ",
                three = in(vreg) f16::from_f32(3.0).to_bits(),
                six = in(vreg) f16::from_f32(6.0).to_bits(),
                inv6 = in(vreg) f16::from_f32(1.0 / 6.0).to_bits(),
                len = inout(reg) len => _,
                ptr = inout(reg) ptr => _,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                out("v3") _,
                out("q4") _,
                out("q5") _,
                out("q6") _,
                out("q7") _,
                );
            }
        }
        unsafe { run(buf) }
    },
    func(Hardswish),
    isa(Aarch64Fp16)
);
