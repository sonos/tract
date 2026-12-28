// Build-time capability probe for the assembler, used by build.rs
// (assembler_supports_i8mm). If this file fails to assemble, build.rs skips the
// SMMLA kernel and the `tract_arm64_i8mm` cfg. Not linked into anything.
.arch armv8.2-a+i8mm
.text
.globl tract_i8mm_probe
tract_i8mm_probe:
    smmla v0.4s, v1.16b, v2.16b
    ret
