use crate::pack::{PackedFormat, Packing};
use tract_data::internal::*;

panel_extractor!(x86_64; kernel_packed_32_q40_to_f32 as packed_32_q40_to_f32(
    Box::new(super::mmm::pq40_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

panel_extractor!(x86_64; kernel_packed_32_q4k_to_f32 as packed_32_q4k_to_f32(
    Box::new(super::mmm::pq4k_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

panel_extractor!(x86_64; kernel_packed_32_q5k_to_f32 as packed_32_q5k_to_f32(
    Box::new(super::mmm::pq5k_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

panel_extractor!(x86_64; kernel_packed_32_q6k_to_f32 as packed_32_q6k_to_f32(
    Box::new(super::mmm::pq6k_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

panel_extractor!(x86_64; kernel_packed_32_q20t_to_f32 as packed_32_q20t_to_f32(
    Box::new(super::mmm::pq20t_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

// AVX2 unpack of a ternary (Q2_0_T) r=32, zip=0 panel into an f32 packing(32) panel.
// Per 32-block: 32 f16 row-scales then 32 k-positions, each with 32 rows of 2-bit codes
// (8 bytes). For a position, lane `row` wants `(byte[row/4] >> 2*(row%4)) & 3` which the
// per-lane variable shift (vpsrlvd) computes directly after spreading each byte across
// four lanes; then `(code - 1) * scale`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn kernel_packed_32_q20t_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::x86_64::*;
    unsafe {
        if k == 0 {
            return;
        }
        debug_assert!(k % 32 == 0);
        let shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        let three = _mm256_set1_epi32(3);
        let one = _mm256_set1_epi32(1);
        // For group g (rows 8g..8g+7): spread bytes 2g, 2g+1 across 4 lanes each.
        let m = |b: i8| b;
        let masks = [
            _mm_setr_epi8(
                m(0),
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
            ),
            _mm_setr_epi8(
                m(2),
                2,
                2,
                2,
                3,
                3,
                3,
                3,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
            ),
            _mm_setr_epi8(
                m(4),
                4,
                4,
                4,
                5,
                5,
                5,
                5,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
            ),
            _mm_setr_epi8(
                m(6),
                6,
                6,
                6,
                7,
                7,
                7,
                7,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
                -128,
            ),
        ];
        let mut inp = input;
        let mut out = output as *mut f32;
        let mut kk = k;
        while kk > 0 {
            // 32 f16 row scales -> 4 ymm of 8 f32
            let scales = [
                _mm256_cvtph_ps(_mm_loadu_si128(inp as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(inp.add(16) as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(inp.add(32) as *const __m128i)),
                _mm256_cvtph_ps(_mm_loadu_si128(inp.add(48) as *const __m128i)),
            ];
            let mut w = inp.add(64);
            for _ in 0..32 {
                let codes = _mm_loadl_epi64(w as *const __m128i);
                for g in 0..4 {
                    let sh = _mm_shuffle_epi8(codes, masks[g]);
                    let mut v = _mm256_cvtepu8_epi32(sh);
                    v = _mm256_srlv_epi32(v, shift);
                    v = _mm256_and_si256(v, three);
                    v = _mm256_sub_epi32(v, one);
                    let f = _mm256_cvtepi32_ps(v);
                    let r = _mm256_mul_ps(f, scales[g]);
                    _mm256_storeu_ps(out.add(g * 8), r);
                }
                out = out.add(32);
                w = w.add(8);
            }
            inp = inp.add(320); // 32 * block_bytes(=10)
            kk -= 32;
        }
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q20t_to_f32(*const u8, *mut u8, usize));

// AVX2 dequant of a zipped (r=32, zip=16) Q4_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * q - dmin * m` in the same order as `dequant_q4_k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn kernel_packed_32_q4k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::x86_64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let mask = _mm_set1_epi8(0x0F);
        let bytes_to_f32 = |p: *const u8| {
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)))
        };
        let mut inp = input;
        let mut out = output as *mut f32;
        for _ in 0..k / 256 {
            let half = |p: *const u8| _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            let d = [half(inp), half(inp.add(16)), half(inp.add(32)), half(inp.add(48))];
            let dmin =
                [half(inp.add(64)), half(inp.add(80)), half(inp.add(96)), half(inp.add(112))];
            let mut sub = inp.add(128);
            for _ in 0..8 {
                let scale: [__m256; 4] =
                    std::array::from_fn(|t| _mm256_mul_ps(d[t], bytes_to_f32(sub.add(8 * t))));
                let min: [__m256; 4] = std::array::from_fn(|t| {
                    _mm256_mul_ps(dmin[t], bytes_to_f32(sub.add(32 + 8 * t)))
                });
                let mut step = sub.add(64);
                for _ in 0..32 {
                    let codes = _mm_loadu_si128(step as *const __m128i);
                    let lo = _mm_and_si128(codes, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(codes, 4), mask);
                    let q = [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)];
                    for t in 0..4 {
                        let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q[t]));
                        let r = _mm256_sub_ps(_mm256_mul_ps(scale[t], v), min[t]);
                        _mm256_storeu_ps(out.add(8 * t), r);
                    }
                    out = out.add(32);
                    step = step.add(16);
                }
                sub = sub.add(64 + 32 * 16);
            }
            inp = sub;
        }
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q4k_to_f32(*const u8, *mut u8, usize));

// AVX2 dequant of a zipped (r=32, zip=16) Q6_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * (q - 32)` in the same order as `dequant_q6_k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn kernel_packed_32_q6k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::x86_64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let nibble = _mm_set1_epi8(0x0F);
        let crumb = _mm_set1_epi8(0x03);
        let thirty_two = _mm_set1_epi8(32);
        let mut inp = input;
        let mut out = output as *mut f32;
        for _ in 0..k / 256 {
            let half = |p: *const u8| _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            let d = [half(inp), half(inp.add(16)), half(inp.add(32)), half(inp.add(48))];
            let mut sub = inp.add(64);
            for _ in 0..16 {
                let scale: [__m256; 4] = std::array::from_fn(|t| {
                    let sc =
                        _mm256_cvtepi8_epi32(_mm_loadl_epi64(sub.add(8 * t) as *const __m128i));
                    _mm256_mul_ps(d[t], _mm256_cvtepi32_ps(sc))
                });
                let mut step = sub.add(32);
                for _ in 0..16 {
                    let codes = _mm_loadu_si128(step as *const __m128i);
                    let lo = _mm_and_si128(codes, nibble);
                    let hi = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble);
                    let crumbs = _mm_loadl_epi64(step.add(16) as *const __m128i);
                    let c: [__m128i; 4] = std::array::from_fn(|t| {
                        _mm_and_si128(_mm_srl_epi16(crumbs, _mm_cvtsi32_si128(2 * t as i32)), crumb)
                    });
                    let high01 = _mm_slli_epi16(_mm_unpacklo_epi64(c[0], c[1]), 4);
                    let high23 = _mm_slli_epi16(_mm_unpacklo_epi64(c[2], c[3]), 4);
                    let q01 = _mm_sub_epi8(_mm_or_si128(lo, high01), thirty_two);
                    let q23 = _mm_sub_epi8(_mm_or_si128(hi, high23), thirty_two);
                    let q = [q01, _mm_srli_si128(q01, 8), q23, _mm_srli_si128(q23, 8)];
                    for t in 0..4 {
                        let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q[t]));
                        _mm256_storeu_ps(out.add(8 * t), _mm256_mul_ps(scale[t], v));
                    }
                    out = out.add(32);
                    step = step.add(24);
                }
                sub = sub.add(32 + 16 * 24);
            }
            inp = sub;
        }
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q6k_to_f32(*const u8, *mut u8, usize));

panel_extractor!(x86_64; kernel_packed_32_q80_to_f32 as packed_32_q80_to_f32(
    Box::new(super::mmm::pq80_r32()),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

// AVX2 dequant of a zipped (r=32) Q8_0 panel into an f32 packing(32) panel. Lanes compute
// `q * d` as `dequant_q8_0` does.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn kernel_packed_32_q80_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::x86_64::*;
    unsafe {
        debug_assert!(k % 32 == 0);
        let mut inp = input;
        let mut out = output as *mut f32;
        for _ in 0..k / 32 {
            let d: [__m256; 4] = std::array::from_fn(|t| {
                _mm256_cvtph_ps(_mm_loadu_si128(inp.add(16 * t) as *const __m128i))
            });
            inp = inp.add(64);
            for _ in 0..32 {
                for (t, d) in d.iter().enumerate() {
                    let q = _mm256_cvtepi8_epi32(_mm_loadl_epi64(inp.add(8 * t) as *const __m128i));
                    _mm256_storeu_ps(out.add(8 * t), _mm256_mul_ps(_mm256_cvtepi32_ps(q), *d));
                }
                out = out.add(32);
                inp = inp.add(32);
            }
        }
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q80_to_f32(*const u8, *mut u8, usize));

// AVX2 dequant of a zipped (r=32, zip=16) Q5_K panel into an f32 packing(32) panel. Lanes
// compute `(d * sc) * q - dmin * m` in the same order as `dequant_q5_k`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn kernel_packed_32_q5k_to_f32(input: *const u8, output: *mut u8, k: usize) {
    use std::arch::x86_64::*;
    unsafe {
        debug_assert!(k % 256 == 0);
        let mask = _mm_set1_epi8(0x0F);
        let spread = [
            _mm_set_epi64x(0x0101010101010101, 0),
            _mm_set_epi64x(0x0303030303030303, 0x0202020202020202),
        ];
        let bits = _mm_set1_epi64x(0x8040201008040201u64 as i64);
        let sixteen = _mm_set1_epi8(0x10);
        let bytes_to_f32 = |p: *const u8| {
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)))
        };
        let mut inp = input;
        let mut out = output as *mut f32;
        for _ in 0..k / 256 {
            let half = |p: *const u8| _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i));
            let d = [half(inp), half(inp.add(16)), half(inp.add(32)), half(inp.add(48))];
            let dmin =
                [half(inp.add(64)), half(inp.add(80)), half(inp.add(96)), half(inp.add(112))];
            let mut sub = inp.add(128);
            for _ in 0..8 {
                let scale: [__m256; 4] =
                    std::array::from_fn(|t| _mm256_mul_ps(d[t], bytes_to_f32(sub.add(8 * t))));
                let min: [__m256; 4] = std::array::from_fn(|t| {
                    _mm256_mul_ps(dmin[t], bytes_to_f32(sub.add(32 + 8 * t)))
                });
                let mut step = sub.add(64);
                for _ in 0..32 {
                    let codes = _mm_loadu_si128(step as *const __m128i);
                    let fifth = _mm_set1_epi32((step.add(16) as *const i32).read_unaligned());
                    let high = spread.map(|s| {
                        let b = _mm_and_si128(_mm_shuffle_epi8(fifth, s), bits);
                        _mm_and_si128(_mm_cmpeq_epi8(b, bits), sixteen)
                    });
                    let lo = _mm_or_si128(_mm_and_si128(codes, mask), high[0]);
                    let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(codes, 4), mask), high[1]);
                    let q = [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)];
                    for t in 0..4 {
                        let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q[t]));
                        let r = _mm256_sub_ps(_mm256_mul_ps(scale[t], v), min[t]);
                        _mm256_storeu_ps(out.add(8 * t), r);
                    }
                    out = out.add(32);
                    step = step.add(20);
                }
                sub = sub.add(64 + 32 * 20);
            }
            inp = sub;
        }
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q5k_to_f32(*const u8, *mut u8, usize));

panel_extractor!(x86_64; kernel_packed_32_f16_to_f32 as packed_32_f16_to_f32(
    Box::new(PackedFormat::new(f16::datum_type(), 32, 32)),
    f32::packing(32).align(256)
) isa(X86_64Avx2, X86_64F16c));

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_packed_32_q40_to_f32(input: *const u8, output: *mut u8, k: usize) {
    unsafe {
        if k == 0 {
            return;
        }
        debug_assert!(k % 32 == 0);
        debug_assert!(output as usize % 32 == 0);
        std::arch::asm!("
    vbroadcastss    ymm14, dword ptr [{mask}]
    vbroadcastss    ymm13, dword ptr [{eight}]

    2:
        vmovaps         xmm4, [{i}]
        vmovaps         xmm5, [{i} + 16]
        vmovaps         xmm6, [{i} + 32]
        vmovaps         xmm7, [{i} + 48]
        vcvtph2ps       ymm4, xmm4
        vcvtph2ps       ymm5, xmm5
        vcvtph2ps       ymm6, xmm6
        vcvtph2ps       ymm7, xmm7
        add             {i}, 64

        mov {k2}, 32
    3:
        vmovaps         xmm8, [{i}]            // 32 nibbles
        vpand           xmm10, xmm8, xmm14     // 16 bytes
        vpmovzxbd       ymm9, xmm10            // 8 u32

        vpermilpd       xmm10, xmm10, 1        // swap 64bit halves
        vpmovzxbd       ymm10, xmm10           // 8 u32

        vpsrlw          xmm8, xmm8, 4
        vpand           xmm12, xmm8, xmm14      // 16 bytes
        vpmovzxbd       ymm11, xmm12            // 8 u32
        vpermilpd       xmm12, xmm12, 1         // swap 64bit halves
        vpmovzxbd       ymm12, xmm12            // 8 u32

        vpsubd          ymm9, ymm9, ymm13
        vpsubd          ymm10, ymm10, ymm13
        vpsubd          ymm11, ymm11, ymm13
        vpsubd          ymm12, ymm12, ymm13

        vcvtdq2ps       ymm9, ymm9
        vcvtdq2ps       ymm10, ymm10
        vcvtdq2ps       ymm11, ymm11
        vcvtdq2ps       ymm12, ymm12

        vmulps          ymm9, ymm9, ymm4
        vmulps          ymm10, ymm10, ymm5
        vmulps          ymm11, ymm11, ymm6
        vmulps          ymm12, ymm12, ymm7

        vmovaps         [{o}], ymm9
        vmovaps         [{o}+32], ymm10
        vmovaps         [{o}+64], ymm11
        vmovaps         [{o}+96], ymm12

        add             {i}, 16
        add             {o}, 128
        sub             {k2}, 1
        jnz             3b

        sub {k}, 32
        jnz 2b;
            ",
        mask = in(reg) &0x0F0F0F0F,
        eight = in(reg) &0x08,
        k = inout(reg) k => _,
        k2 = out(reg) _,
        i = inout(reg) input => _,
        o = inout(reg) output => _,
        out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
        out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
        out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _
        );
        std::arch::x86_64::_mm256_zeroupper();
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_q40_to_f32(*const u8, *mut u8, usize));

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_packed_32_f16_to_f32(input: *const u8, output: *mut u8, k: usize) {
    unsafe {
        if k == 0 {
            return;
        }
        debug_assert!(output as usize % 32 == 0);
        std::arch::asm!("
    2:
        vmovaps         xmm4, [{i}]
        vmovaps         xmm5, [{i} + 16]
        vmovaps         xmm6, [{i} + 32]
        vmovaps         xmm7, [{i} + 48]

        vcvtph2ps       ymm4, xmm4
        vcvtph2ps       ymm5, xmm5
        vcvtph2ps       ymm6, xmm6
        vcvtph2ps       ymm7, xmm7

        vmovaps         [{o}], ymm4
        vmovaps         [{o}+32], ymm5
        vmovaps         [{o}+64], ymm6
        vmovaps         [{o}+96], ymm7

        add             {i}, 64
        add             {o}, 128

        sub {k}, 1
        jnz 2b;
            ",
        k = inout(reg) k => _,
        i = inout(reg) input => _,
        o = inout(reg) output => _,
        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
        );
        std::arch::x86_64::_mm256_zeroupper();
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_f16_to_f32(*const u8, *mut u8, usize));

panel_extractor!(x86_64; kernel_packed_32_bf16_to_f32 as packed_32_bf16_to_f32(
    Box::new(PackedFormat::new(DatumType::BF16, 32, 32)),
    f32::packing(32).align(256)
) isa(X86_64Avx2));

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn kernel_packed_32_bf16_to_f32(input: *const u8, output: *mut u8, k: usize) {
    unsafe {
        if k == 0 {
            return;
        }
        debug_assert!(output as usize % 32 == 0);
        std::arch::asm!("
    2:
        vpmovzxwd       ymm4, [{i}]
        vpmovzxwd       ymm5, [{i} + 16]
        vpmovzxwd       ymm6, [{i} + 32]
        vpmovzxwd       ymm7, [{i} + 48]

        vpslld          ymm4, ymm4, 16
        vpslld          ymm5, ymm5, 16
        vpslld          ymm6, ymm6, 16
        vpslld          ymm7, ymm7, 16

        vmovaps         [{o}], ymm4
        vmovaps         [{o}+32], ymm5
        vmovaps         [{o}+64], ymm6
        vmovaps         [{o}+96], ymm7

        add             {i}, 64
        add             {o}, 128

        sub {k}, 1
        jnz 2b;
            ",
        k = inout(reg) k => _,
        i = inout(reg) input => _,
        o = inout(reg) output => _,
        out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
        );
        std::arch::x86_64::_mm256_zeroupper();
    }
}

bail_stub!(x86_64; unsafe fn kernel_packed_32_bf16_to_f32(*const u8, *mut u8, usize));
