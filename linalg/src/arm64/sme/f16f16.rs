use crate::DatumType;
use crate::isa::Isa;
use crate::isa::IsaSet;
use crate::mmm::*;
use crate::mmm_tiers::MmmTier;
use tract_data::prelude::f16;

// CAN_FUSE: everything except the integer-only quantization ops.
const CAN_FUSE: fn(&FusedSpec) -> bool = |f| {
    !matches!(
        f,
        FusedSpec::LeakyRelu(_)
            | FusedSpec::QScale(_, _, _)
            | FusedSpec::RoundingShiftRight(_, _)
            | FusedSpec::ShiftLeft(_)
    )
};

MMMExternKernel!(aarch64;
    sme_mmm_f16_32x32<f16>(32, 32)@(128, 128)
    isa(Aarch64SmeF16F16)
    can_fuse(CAN_FUSE)
    row_major_store(true)
);

MMMExternKernel!(aarch64;
    sme_mmv_f16_64x1<f16>(64, 1)@(128, 128)
    isa(Aarch64Sme2, Aarch64SmeF16F16)
    can_fuse(CAN_FUSE)
);

#[cfg(target_os = "macos")]
pub fn has_sme_f16f16() -> bool {
    !crate::knobs::TRACT_SME_DISABLE.get()
        && crate::cache::sysctl_usize("hw.optional.arm.FEAT_SME_F16F16").is_some()
        && super::has_sme()
}

#[cfg(target_os = "linux")]
pub fn has_sme_f16f16() -> bool {
    // HWCAP2_SME_F16F16 = 1 << 42 on aarch64 (kernel ABI).
    const HWCAP2_SME_F16F16: u64 = 1 << 42;
    const AT_HWCAP2: u64 = 26;
    unsafe extern "C" {
        fn getauxval(t: u64) -> u64;
    }
    let feat = unsafe { getauxval(AT_HWCAP2) & HWCAP2_SME_F16F16 != 0 };
    !crate::knobs::TRACT_SME_DISABLE.get() && feat && super::has_sme()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn has_sme_f16f16() -> bool {
    false
}

/// The f16-accumulating SME kernels, for an f16 matmul whose accumulator may be f16 and only when
/// `TRACT_SME_F16_ACCUMULATE` grants it: the GEMV for a single column, the 32x32 tile from 32
/// columns, narrower ones staying on the f16 kernels of the tiers below. The accumulator rounds
/// to f16 after every K step, so accuracy degrades more on long reductions than an f32
/// accumulator's single final rounding.
fn preferred(
    isa: &IsaSet,
    dt: DatumType,
    query: &Query,
    _suitable: &[Suitable],
) -> Option<&'static str> {
    if dt != DatumType::F16 || !crate::knobs::TRACT_SME_F16_ACCUMULATE.get() {
        return None;
    }
    match query.n {
        Some(1) => isa.has(Isa::Aarch64Sme2).then_some(sme_mmv_f16_64x1.name.as_str()),
        Some(n) if n < 32 => None,
        _ => Some(sme_mmm_f16_32x32.name.as_str()),
    }
}

inventory::submit! {
    MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 10,
        name: "sme-f16f16",
        applies: |isa| isa.has(Isa::Aarch64SmeF16F16),
        preferred,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_data::internal::*;

    fn pick(n: usize, accumulators: TVec<DatumType>) -> String {
        let query = Query {
            weight: DatumType::F16.into(),
            activation: DatumType::F16,
            accumulators,
            store: Some(DatumType::F16),
            allow_extractor: true,
            m: Some(4096),
            k: Some(4096),
            n: Some(n),
        };
        crate::MmmDispatch::native().pick(&query).unwrap().0.name().to_string()
    }

    /// The f16-accumulating kernels need the knob and an accumulator that may be f16: without
    /// either, the f32-accumulating SME tile keeps the f16 matmul.
    #[test]
    fn f16_kernels_need_the_knob_and_an_f16_accumulator() {
        if !crate::isa::native().has(Isa::Aarch64SmeF16F16) {
            return;
        }
        let both = || tvec!(DatumType::F16, DatumType::F32);
        let (gemm, gemv) = (sme_mmm_f16_32x32.name.as_str(), sme_mmv_f16_64x1.name.as_str());
        for n in [1usize, 8, 31, 32, 512] {
            assert_ne!(pick(n, both()), gemm);
            assert_ne!(pick(n, both()), gemv);
        }
        let granted =
            tract_data::knobs::KnobScope::new([("TRACT_SME_F16_ACCUMULATE", "1")]).unwrap();
        granted.enter(|| {
            assert_eq!(pick(1, both()), gemv);
            assert_ne!(pick(8, both()), gemm);
            assert_ne!(pick(31, both()), gemm);
            assert_eq!(pick(32, both()), gemm);
            assert_eq!(pick(512, both()), gemm);
            for n in [1usize, 32, 512] {
                let name = pick(n, tvec!(DatumType::F32));
                assert!(name != gemm && name != gemv, "n={n} picked {name}");
            }
        });
    }
}
