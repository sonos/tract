pub mod mmm;
#[cfg(target_arch = "x86_64")]
pub mod ocr_winograd_avx2;

mod amd_avx512_linear;
mod amd_fma_linear;
mod intel_avx512_linear;
mod intel_avx512_mmv_linear;
mod intel_fma_linear;

/// Holds MXCSR at the mode the x86_64 matmul kernels run with (denormal inputs as zero, every
/// exception masked, round to nearest) and restores the previous value on drop. The kernels
/// skip their own `ldmxcsr` pair when they find this mode, so holding it across a loop of
/// kernel calls keeps the serializing writes out of the loop. Rust code in the scope runs in
/// this mode too: it must only prepare kernel inputs or move kernel outputs, which the
/// kernels read and write in this mode anyway.
#[cfg(target_arch = "x86_64")]
pub(crate) struct KernelMxcsr(Option<u32>);

#[cfg(target_arch = "x86_64")]
impl KernelMxcsr {
    const MODE: u32 = 0x1FC0;
    const EXCEPTION_FLAGS: u32 = 0x3F;

    pub(crate) fn enter() -> KernelMxcsr {
        let saved = read_mxcsr();
        if saved & !Self::EXCEPTION_FLAGS == Self::MODE {
            KernelMxcsr(None)
        } else {
            write_mxcsr(Self::MODE);
            KernelMxcsr(Some(saved))
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for KernelMxcsr {
    fn drop(&mut self) {
        if let Some(saved) = self.0 {
            write_mxcsr(saved);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn read_mxcsr() -> u32 {
    let mut value = 0u32;
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut value, options(nostack, preserves_flags));
    }
    value
}

#[cfg(target_arch = "x86_64")]
fn write_mxcsr(value: u32) {
    unsafe {
        std::arch::asm!("ldmxcsr [{}]", in(reg) &value, options(nostack, readonly, preserves_flags));
    }
}

/// CPU vendor, the axis (with the AVX-512-vs-FMA tier, read from the instruction set)
/// that selects a per-target `LinearCostModel`. `TRACT_X86_KIND=intel|amd|other`
/// overrides the CPUID probe (for forcing a cohort under emulation or in CI).
#[derive(PartialEq, Clone, Copy)]
pub(crate) enum Vendor {
    Intel,
    Amd,
    Other,
}

pub(crate) fn vendor() -> Vendor {
    if let Ok(k) = std::env::var("TRACT_X86_KIND") {
        return match k.as_str() {
            "intel" => Vendor::Intel,
            "amd" => Vendor::Amd,
            _ => Vendor::Other,
        };
    }
    cpuid_vendor()
}

#[cfg(target_arch = "x86_64")]
fn cpuid_vendor() -> Vendor {
    // `unsafe` is required on the MSRV (1.91); newer rustc deems it redundant.
    #[allow(unused_unsafe)]
    let id = unsafe { std::arch::x86_64::__cpuid(0) };
    let mut s = [0u8; 12];
    s[0..4].copy_from_slice(&id.ebx.to_le_bytes());
    s[4..8].copy_from_slice(&id.edx.to_le_bytes());
    s[8..12].copy_from_slice(&id.ecx.to_le_bytes());
    match &s {
        b"GenuineIntel" => Vendor::Intel,
        b"AuthenticAMD" => Vendor::Amd,
        _ => Vendor::Other,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn cpuid_vendor() -> Vendor {
    Vendor::Other
}

pub mod act;
pub mod act_f16;
pub mod act_f16_fp16;
pub mod add_run;

// CPUID probes, tile permission syscalls and uarch burst measurements: host machinery
// with no kernel to enumerate, and only ever consulted by `isa_set`.
#[cfg(target_arch = "x86_64")]
pub mod amx;
#[cfg(target_arch = "x86_64")]
pub mod amx_bf16;
#[cfg(target_arch = "x86_64")]
pub mod avxvnni;
pub mod by_scalar;
pub mod conv_w4;
pub mod depthwise;
pub mod erf;
pub mod exp;
#[cfg(tract_avx512vnni)]
pub mod fma_width;
pub mod ln;
pub mod max;
pub mod max_pool;
pub mod min;
#[cfg(target_arch = "x86_64")]
pub mod pack;
pub mod panel_extract;
pub mod quantize;
pub mod rms_norm;
pub mod softmax;
pub mod state_space;
pub mod unicast;

/// A CPUID feature probe, answering false in a build that does not target x86_64: the
/// kernels it gates are bail stubs there, so nothing may select them.
macro_rules! cpu_feature {
    ($id:ident = $feature:tt) => {
        #[cfg(target_arch = "x86_64")]
        const $id: fn() -> bool = || is_x86_feature_detected!($feature);
        #[cfg(not(target_arch = "x86_64"))]
        const $id: fn() -> bool = || false;
    };
}

cpu_feature!(AVX = "avx");
cpu_feature!(AVX2 = "avx2");
cpu_feature!(FMA = "fma");
cpu_feature!(AVX512F = "avx512f");
cpu_feature!(AVX512FP16 = "avx512fp16");
cpu_feature!(F16C = "f16c");

#[cfg(tract_avx512vnni)]
cpu_feature!(AVX512VNNI = "avx512vnni");
#[cfg(tract_avx512bf16)]
cpu_feature!(AVX512BF16 = "avx512bf16");

routine_ew_extern!(x86_64; Tanh, f32, fma_tanh_f32, 8, 8, isa(X86_64Avx2, X86_64Fma));
routine_ew_extern!(x86_64; Sigmoid, f32, fma_sigmoid_f32, 8, 8, isa(X86_64Avx2, X86_64Fma));
routine_ew_extern!(x86_64; Silu, f32, fma_silu_f32, 8, 8, isa(X86_64Avx2, X86_64Fma));

// AVX-without-FMA ports of the fma kernels above (each vfmadd132ps expanded
// to an in-place vmulps+vaddps pair) for CPUs outside the fma tier.
routine_ew_extern!(x86_64; Tanh, f32, avx_tanh_f32, 8, 8, isa(X86_64Avx));
routine_ew_extern!(x86_64; Sigmoid, f32, avx_sigmoid_f32, 8, 8, isa(X86_64Avx));

// AVX-512 (zmm, 16-wide) variants. The assembly lives in x86_64/avx512/; the
// main loop handles 64 lanes (4 zmm) per iteration with a 16-lane tail, so
// nr()=16 (any multiple of 16 is safe).
routine_ew_extern!(x86_64; Tanh, f32, avx512_tanh_f32, 16, 16, isa(X86_64Avx512f));
routine_ew_extern!(x86_64; Sigmoid, f32, avx512_sigmoid_f32, 16, 16, isa(X86_64Avx512f));
routine_ew_extern!(x86_64; Silu, f32, avx512_silu_f32, 16, 16, isa(X86_64Avx512f));

// Correct, and slower than the f32 round-trip above on every AVX-512_FP16 part measured, so it
// is declared to keep its tests running and never preferred. A part where fp16 mul and max
// saturate their ports would want the boost dropped.
/// What CPUID says this core has, in the shared vocabulary.
pub fn isa_set() -> crate::isa::IsaSet {
    use crate::isa::{Isa, IsaSet};
    let mut set = IsaSet::of_arch(crate::isa::Arch::X86_64);
    for (isa, probe) in [
        (Isa::X86_64Avx, AVX),
        (Isa::X86_64Avx2, AVX2),
        (Isa::X86_64Fma, FMA),
        (Isa::X86_64F16c, F16C),
        (Isa::X86_64Avx512f, AVX512F),
        (Isa::X86_64Avx512Fp16, AVX512FP16),
    ] {
        if probe() {
            set = set.with(isa);
        }
    }
    #[cfg(tract_avx512vnni)]
    if AVX512VNNI() {
        set = set.with(Isa::X86_64Avx512Vnni);
    }
    #[cfg(tract_avx512bf16)]
    if AVX512BF16() {
        set = set.with(Isa::X86_64Avx512Bf16);
    }
    #[cfg(tract_avxvnni)]
    if avxvnni::has_avxvnni() {
        set = set.with(Isa::X86_64AvxVnni);
    }
    #[cfg(tract_amx_int8)]
    if amx::has_amx_int8() {
        set = set.with(Isa::X86_64AmxInt8);
    }
    #[cfg(tract_amx_bf16)]
    if amx_bf16::has_amx_bf16() {
        set = set.with(Isa::X86_64AmxBf16);
    }
    set
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn isa_set_reports_avx512bf16_from_cpuid() {
        let reported = super::isa_set().has(crate::isa::Isa::X86_64Avx512Bf16);
        assert_eq!(reported, cfg!(tract_avx512bf16) && is_x86_feature_detected!("avx512bf16"));
    }

    #[test]
    fn kernels_and_scope_restore_caller_mxcsr() {
        use super::KernelMxcsr;
        use super::mmm::fma_mmm_f32_8x8;
        use crate::frame::mmm::FusedKerSpec;
        use crate::frame::mmm::MatMatMulKer;
        if !fma_mmm_f32_8x8.runnable() {
            return;
        }
        let specs = [FusedKerSpec::<f32>::Clear, FusedKerSpec::Done];
        let outer = super::read_mxcsr();
        let caller = 0x9F80;
        super::write_mxcsr(caller);
        let after_kernel = unsafe { fma_mmm_f32_8x8.kernel(&specs) };
        let mxcsr_after_kernel = super::read_mxcsr();
        let (in_scope, after_scoped_kernel) = {
            let _scope = KernelMxcsr::enter();
            let in_scope = super::read_mxcsr();
            unsafe { fma_mmm_f32_8x8.kernel(&specs) };
            (in_scope, super::read_mxcsr())
        };
        let after_scope = super::read_mxcsr();
        super::write_mxcsr(outer);
        assert_eq!(after_kernel, 0);
        assert_eq!(mxcsr_after_kernel, caller);
        assert_eq!(in_scope, KernelMxcsr::MODE);
        assert_eq!(after_scoped_kernel & !KernelMxcsr::EXCEPTION_FLAGS, KernelMxcsr::MODE);
        assert_eq!(after_scope, caller);
    }
}
