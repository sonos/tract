use crate::pack::Packing;
#[allow(unused_imports)]
use tract_data::internal::*;

panel_extractor!(aarch64; kernel_packed_32_q40_to_f32 as packed_32_q40_to_f32(
    Box::new(super::q40p32z16se()),
    f32::packing(32).align(16)
));

// Same dequant into the 128-byte aligned f32 packing the Apple AMX kernels read.
panel_extractor!(aarch64; kernel_packed_32_q40_to_f32 as packed_32_q40_to_f32_a128(
    Box::new(super::q40p32z16se()),
    f32::packing(32).align(128)
));

#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q40_to_f32(input: *const u8, output: *mut u8, k: usize) {
    unsafe {
        if k == 0 {
            return;
        }
        let lookup_table: [u8; 16] = [
            0xc8, 0xc7, 0xc6, 0xc5, 0xc4, 0xc2, 0xc0, 0xbc, 0x00, 0x3c, 0x40, 0x42, 0x44, 0x45,
            0x46, 0x47,
        ];
        std::arch::asm!("
    ld1      {{v13.16b}}, [{lookup_table}]
    movi     v15.16b, 15
    eor      v12.16b, v12.16b, v12.16b

    2:
        add     {scales}, {i}, 512  // scales at end: 32 (cols) * 32 (rows) / 2 (half byte)
        ld1     {{v0.8h-v3.8h}}, [{scales}]

        fcvtl   v16.4s, v0.4h
        fcvtl2  v17.4s, v0.8h
        fcvtl   v18.4s, v1.4h
        fcvtl2  v19.4s, v1.8h
        fcvtl   v20.4s, v2.4h
        fcvtl2  v21.4s, v2.8h
        fcvtl   v22.4s, v3.4h
        fcvtl2  v23.4s, v3.8h

        mov     {k2}, 32
    3:
        ld1     {{ v9.16b }}, [{i}], #16

        and     v0.16b, v9.16b, v15.16b
        ushr    v4.16b, v9.16b, 4

        tbl     v0.16b, {{ v13.16b }}, v0.16b
        tbl     v4.16b, {{ v13.16b }}, v4.16b

        zip2    v2.16b, v12.16b, v0.16b
        zip2    v6.16b, v12.16b, v4.16b

        zip1    v0.16b, v12.16b, v0.16b
        zip1    v4.16b, v12.16b, v4.16b

        fcvtl2  v1.4s, v0.8h
        fcvtl   v0.4s, v0.4h
        fcvtl2  v3.4s, v2.8h
        fcvtl   v2.4s, v2.4h
        fcvtl2  v5.4s, v4.8h
        fcvtl   v4.4s, v4.4h
        fcvtl2  v7.4s, v6.8h
        fcvtl   v6.4s, v6.4h

        fmul    v0.4s, v0.4s, v16.4s
        fmul    v1.4s, v1.4s, v17.4s
        fmul    v2.4s, v2.4s, v18.4s
        fmul    v3.4s, v3.4s, v19.4s
        fmul    v4.4s, v4.4s, v20.4s
        fmul    v5.4s, v5.4s, v21.4s
        fmul    v6.4s, v6.4s, v22.4s
        fmul    v7.4s, v7.4s, v23.4s

        st1     {{v0.16b-v3.16b}}, [{o}], #64
        st1     {{v4.16b-v7.16b}}, [{o}], #64

        subs    {k2}, {k2}, #1
        bne     3b

        add     {i}, {i}, 64 // skip scales
        subs    {k}, {k}, 32
        bne     2b
            ",
        lookup_table = in(reg) &lookup_table,
        k = inout(reg) k => _,
        k2 = out(reg) _,
        scales = out(reg) _,
        i = inout(reg) input => _,
        o = inout(reg) output => _,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v12") _, out("v13") _, out("v14") _, out("v15") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        );
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q40_to_f32(*const u8, *mut u8, usize));

panel_extractor!(aarch64; kernel_packed_32_q4k_to_f32 as packed_32_q4k_to_f32(
    Box::new(super::q4kp32z16()),
    f32::packing(32).align(16)
));

// Same dequant into the 128-byte aligned f32 packing the Apple AMX kernels read, so they
// reach the zipped Q4_K panels without the portable ggml extractor.
panel_extractor!(aarch64; kernel_packed_32_q4k_to_f32 as packed_32_q4k_to_f32_a128(
    Box::new(super::q4kp32z16()),
    f32::packing(32).align(128)
));

// NEON dequant of a zipped (r=32, zip=16) Q4_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * q - dmin * m` in the same order as `dequant_q4_k`.
#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q4k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let mask = vdupq_n_u8(0x0F);
        let bytes_to_f32 = |p: *const u8| {
            let w = vmovl_u8(vld1_u8(p));
            [vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), vcvtq_f32_u32(vmovl_high_u16(w))]
        };
        let mut i = input;
        let mut o = output as *mut f32;
        for _ in 0..k / 256 {
            let mut d = [0f32; 64];
            for (r, v) in d.iter_mut().enumerate() {
                *v = (i as *const f16).add(r).read_unaligned().to_f32();
            }
            i = i.add(128);
            for _ in 0..8 {
                let mut scale = [vdupq_n_f32(0.); 8];
                let mut min = [vdupq_n_f32(0.); 8];
                for g in 0..4 {
                    let sc = bytes_to_f32(i.add(8 * g));
                    let m = bytes_to_f32(i.add(32 + 8 * g));
                    for h in 0..2 {
                        let q = 2 * g + h;
                        scale[q] = vmulq_f32(vld1q_f32(d.as_ptr().add(4 * q)), sc[h]);
                        min[q] = vmulq_f32(vld1q_f32(d.as_ptr().add(32 + 4 * q)), m[h]);
                    }
                }
                i = i.add(64);
                for _ in 0..32 {
                    let codes = vld1q_u8(i);
                    for (half, nibbles) in
                        [vandq_u8(codes, mask), vshrq_n_u8(codes, 4)].into_iter().enumerate()
                    {
                        let lo = vmovl_u8(vget_low_u8(nibbles));
                        let hi = vmovl_high_u8(nibbles);
                        let quads = [
                            vmovl_u16(vget_low_u16(lo)),
                            vmovl_high_u16(lo),
                            vmovl_u16(vget_low_u16(hi)),
                            vmovl_high_u16(hi),
                        ];
                        for (t, quad) in quads.into_iter().enumerate() {
                            let q = 4 * half + t;
                            let v = vmulq_f32(scale[q], vcvtq_f32_u32(quad));
                            vst1q_f32(o, vsubq_f32(v, min[q]));
                            o = o.add(4);
                        }
                    }
                    i = i.add(16);
                }
            }
        }
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q4k_to_f32(*const u8, *mut u8, usize));

panel_extractor!(aarch64; kernel_packed_32_q6k_to_f32 as packed_32_q6k_to_f32(
    Box::new(super::q6kp32z16()),
    f32::packing(32).align(16)
));

// Same dequant into the 128-byte aligned f32 packing the Apple AMX kernels read.
panel_extractor!(aarch64; kernel_packed_32_q6k_to_f32 as packed_32_q6k_to_f32_a128(
    Box::new(super::q6kp32z16()),
    f32::packing(32).align(128)
));

// NEON dequant of a zipped (r=32, zip=16) Q6_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * (q - 32)` in the same order as `dequant_q6_k`.
#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q6k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let nibble = vdupq_n_u8(0x0F);
        let crumb = vdupq_n_u8(0x03);
        let thirty_two = vdupq_n_s8(32);
        let mut i = input;
        let mut o = output as *mut f32;
        for _ in 0..k / 256 {
            let mut d = [0f32; 32];
            for (r, v) in d.iter_mut().enumerate() {
                *v = (i as *const f16).add(r).read_unaligned().to_f32();
            }
            i = i.add(64);
            for _ in 0..16 {
                let scale: [float32x4_t; 8] = std::array::from_fn(|t| {
                    let sc = vmovl_s8(vld1_s8(i.add(8 * (t / 2)) as *const i8));
                    let sc =
                        if t % 2 == 0 { vmovl_s16(vget_low_s16(sc)) } else { vmovl_high_s16(sc) };
                    vmulq_f32(vld1q_f32(d.as_ptr().add(4 * t)), vcvtq_f32_s32(sc))
                });
                i = i.add(32);
                for _ in 0..16 {
                    let codes = vld1q_u8(i);
                    let crumbs = vld1_u8(i.add(16));
                    let c01 = vcombine_u8(crumbs, vshr_n_u8(crumbs, 2));
                    let c23 = vshrq_n_u8(c01, 4);
                    let lo = vsliq_n_u8(vandq_u8(codes, nibble), vandq_u8(c01, crumb), 4);
                    let hi = vsliq_n_u8(vshrq_n_u8(codes, 4), vandq_u8(c23, crumb), 4);
                    for (half, levels) in [lo, hi].into_iter().enumerate() {
                        let q = vsubq_s8(vreinterpretq_s8_u8(levels), thirty_two);
                        let low = vmovl_s8(vget_low_s8(q));
                        let high = vmovl_high_s8(q);
                        let quads = [
                            vmovl_s16(vget_low_s16(low)),
                            vmovl_high_s16(low),
                            vmovl_s16(vget_low_s16(high)),
                            vmovl_high_s16(high),
                        ];
                        for (t, quad) in quads.into_iter().enumerate() {
                            vst1q_f32(o, vmulq_f32(scale[4 * half + t], vcvtq_f32_s32(quad)));
                            o = o.add(4);
                        }
                    }
                    i = i.add(24);
                }
            }
        }
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q6k_to_f32(*const u8, *mut u8, usize));

panel_extractor!(aarch64; kernel_packed_32_q80_to_f32 as packed_32_q80_to_f32(
    Box::new(super::q80p32()),
    f32::packing(32).align(16)
));

// Same dequant into the 128-byte aligned f32 packing the Apple AMX kernels read.
panel_extractor!(aarch64; kernel_packed_32_q80_to_f32 as packed_32_q80_to_f32_a128(
    Box::new(super::q80p32()),
    f32::packing(32).align(128)
));

// NEON dequant of a zipped (r=32) Q8_0 panel into an f32 packing(32) panel. Lanes compute
// `q * d` as `dequant_q8_0` does.
#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q80_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(k % 32 == 0);
        let mut i = input;
        let mut o = output as *mut f32;
        for _ in 0..k / 32 {
            let mut d = [0f32; 32];
            for (r, v) in d.iter_mut().enumerate() {
                *v = (i as *const f16).add(r).read_unaligned().to_f32();
            }
            i = i.add(64);
            for _ in 0..32 {
                for half in 0..2 {
                    let q = vld1q_s8(i.add(16 * half) as *const i8);
                    let low = vmovl_s8(vget_low_s8(q));
                    let high = vmovl_high_s8(q);
                    let quads = [
                        vmovl_s16(vget_low_s16(low)),
                        vmovl_high_s16(low),
                        vmovl_s16(vget_low_s16(high)),
                        vmovl_high_s16(high),
                    ];
                    for (t, quad) in quads.into_iter().enumerate() {
                        let d = vld1q_f32(d.as_ptr().add(16 * half + 4 * t));
                        vst1q_f32(o, vmulq_f32(vcvtq_f32_s32(quad), d));
                        o = o.add(4);
                    }
                }
                i = i.add(32);
            }
        }
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q80_to_f32(*const u8, *mut u8, usize));

panel_extractor!(aarch64; kernel_packed_32_q5k_to_f32 as packed_32_q5k_to_f32(
    Box::new(super::q5kp32z16()),
    f32::packing(32).align(16)
));

// Same dequant into the 128-byte aligned f32 packing the Apple AMX kernels read.
panel_extractor!(aarch64; kernel_packed_32_q5k_to_f32 as packed_32_q5k_to_f32_a128(
    Box::new(super::q5kp32z16()),
    f32::packing(32).align(128)
));

// NEON dequant of a zipped (r=32, zip=16) Q5_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * q - dmin * m` in the same order as `dequant_q5_k`.
#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q5k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let mask = vdupq_n_u8(0x0F);
        let spread = vcombine_u8(vdup_n_u8(0), vdup_n_u8(1));
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201));
        let bytes_to_f32 = |p: *const u8| {
            let w = vmovl_u8(vld1_u8(p));
            [vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), vcvtq_f32_u32(vmovl_high_u16(w))]
        };
        let mut i = input;
        let mut o = output as *mut f32;
        for _ in 0..k / 256 {
            let mut d = [0f32; 64];
            for (r, v) in d.iter_mut().enumerate() {
                *v = (i as *const f16).add(r).read_unaligned().to_f32();
            }
            i = i.add(128);
            for _ in 0..8 {
                let mut scale = [vdupq_n_f32(0.); 8];
                let mut min = [vdupq_n_f32(0.); 8];
                for g in 0..4 {
                    let sc = bytes_to_f32(i.add(8 * g));
                    let m = bytes_to_f32(i.add(32 + 8 * g));
                    for h in 0..2 {
                        let q = 2 * g + h;
                        scale[q] = vmulq_f32(vld1q_f32(d.as_ptr().add(4 * q)), sc[h]);
                        min[q] = vmulq_f32(vld1q_f32(d.as_ptr().add(32 + 4 * q)), m[h]);
                    }
                }
                i = i.add(64);
                for _ in 0..32 {
                    let codes = vld1q_u8(i);
                    let fifth = (i.add(16) as *const u32).read_unaligned();
                    let high = [fifth, fifth >> 16].map(|m| {
                        let spread = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(m)), spread);
                        vshlq_n_u8(vshrq_n_u8(vtstq_u8(spread, bits), 7), 4)
                    });
                    let levels = [
                        vorrq_u8(vandq_u8(codes, mask), high[0]),
                        vorrq_u8(vshrq_n_u8(codes, 4), high[1]),
                    ];
                    for (half, nibbles) in levels.into_iter().enumerate() {
                        let lo = vmovl_u8(vget_low_u8(nibbles));
                        let hi = vmovl_high_u8(nibbles);
                        let quads = [
                            vmovl_u16(vget_low_u16(lo)),
                            vmovl_high_u16(lo),
                            vmovl_u16(vget_low_u16(hi)),
                            vmovl_high_u16(hi),
                        ];
                        for (t, quad) in quads.into_iter().enumerate() {
                            let q = 4 * half + t;
                            let v = vmulq_f32(scale[q], vcvtq_f32_u32(quad));
                            vst1q_f32(o, vsubq_f32(v, min[q]));
                            o = o.add(4);
                        }
                    }
                    i = i.add(20);
                }
            }
        }
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q5k_to_f32(*const u8, *mut u8, usize));

panel_extractor!(aarch64; kernel_packed_32_q20t_to_f32 as packed_32_q20t_to_f32(
    Box::new(super::q20tp32()),
    f32::packing(32).align(16)
));

// Same unpack into the 128-byte aligned f32 packing the Apple AMX kernels read.
panel_extractor!(aarch64; kernel_packed_32_q20t_to_f32 as packed_32_q20t_to_f32_a128(
    Box::new(super::q20tp32()),
    f32::packing(32).align(128)
));

// NEON unpack of a ternary (Q2_0_T) r=32, zip=0 panel into an f32 packing(32) panel.
// Per 32-block: 32 f16 row-scales then 32 k-positions, each with 32 rows of 2-bit codes
// (8 bytes). Row `r` of a position is `(byte[r/4] >> 2*(r%4)) & 3`: a table lookup spreads
// each byte over four lanes and a per-lane shift picks the code, then `(code - 1) * scale`.
#[cfg(target_arch = "aarch64")]
unsafe fn kernel_packed_32_q20t_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::aarch64::*;
    unsafe {
        debug_assert!(k % 32 == 0);
        let spread_lo = vld1q_u8([0u8, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3].as_ptr());
        let spread_hi = vld1q_u8([4u8, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7].as_ptr());
        let shifts =
            vld1q_s8([0i8, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6].as_ptr());
        let three = vdupq_n_u8(3);
        let one = vdupq_n_s8(1);
        let mut i = input;
        let mut o = output as *mut f32;
        for _ in 0..k / 32 {
            let mut scales = [0f32; 32];
            for (r, s) in scales.iter_mut().enumerate() {
                *s = (i as *const f16).add(r).read_unaligned().to_f32();
            }
            let scales: [float32x4_t; 8] =
                std::array::from_fn(|q| vld1q_f32(scales.as_ptr().add(4 * q)));
            i = i.add(64);
            for _ in 0..32 {
                let bytes = vld1_u8(i);
                let bytes = vcombine_u8(bytes, bytes);
                for (half, spread) in [spread_lo, spread_hi].into_iter().enumerate() {
                    let codes = vandq_u8(vshlq_u8(vqtbl1q_u8(bytes, spread), shifts), three);
                    let codes = vsubq_s8(vreinterpretq_s8_u8(codes), one);
                    let lo = vmovl_s8(vget_low_s8(codes));
                    let hi = vmovl_high_s8(codes);
                    let quads = [
                        vmovl_s16(vget_low_s16(lo)),
                        vmovl_high_s16(lo),
                        vmovl_s16(vget_low_s16(hi)),
                        vmovl_high_s16(hi),
                    ];
                    for (q, quad) in quads.into_iter().enumerate() {
                        vst1q_f32(o, vmulq_f32(vcvtq_f32_s32(quad), scales[4 * half + q]));
                        o = o.add(4);
                    }
                }
                i = i.add(8);
            }
        }
    }
}

bail_stub!(aarch64; unsafe fn kernel_packed_32_q20t_to_f32(*const u8, *mut u8, usize));
