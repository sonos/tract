// Build-time capability probe for the assembler, used by build.rs
// (assembler_supports_avx512bf16). If this file fails to assemble, build.rs
// leaves the `tract_avx512bf16` cfg unset. Not linked into anything.
.intel_syntax noprefix
.text
.globl tract_avx512bf16_probe
tract_avx512bf16_probe:
    vdpbf16ps zmm0, zmm1, zmm2
    ret
