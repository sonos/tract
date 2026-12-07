// Build-time capability probe for the assembler, used by build.rs
// (assembler_supports_arm64_bf16). If this file fails to assemble, build.rs skips the BFDOT
// kernels and leaves the `tract_arm64_bf16` cfg unset. Not linked into anything.
.arch armv8.2-a+bf16
.text
.globl tract_arm64_bf16_probe
tract_arm64_bf16_probe:
    bfdot v0.4s, v1.8h, v2.2h[0]
    ret
