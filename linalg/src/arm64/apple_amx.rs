use crate::mmm::*;
use tract_data::prelude::*;

use super::{
    arm64fp16_mmm_f16_16x8_gen, arm64simd_mmm_f32_8x8_gen, arm64simd_mmm_f32_32x1_gen,
    arm64simd_mmm_f32_64x1_gen,
};

const CAN_FUSE: fn(&FusedSpec) -> bool = |f| !matches!(f, &FusedSpec::LeakyRelu(_));

MMMExternKernel!(aarch64; apple_amx_mmm_f32_32x32<f32>(32, 32)@(128, 128) isa(Aarch64AppleAmx) can_fuse(CAN_FUSE) row_major_store(true));
// The f32 tile built with a packing 1 for bf16: PackedAmxWidening panels into matfp's bf16 -> f32
// mode, which Apple chips have from M2, the first with FEAT_BF16. Packing 0 is the f32 tile, never
// preferred over it.
#[cfg(tract_arm64_bf16)]
MMMExternKernel!(aarch64; apple_amx_bf16_mmm_f32_32x32<f32>(32, 32)@(128, 128) isa(Aarch64AppleAmx, Aarch64Bf16) can_fuse(CAN_FUSE)
    packing[1] = bf16bf16 => |k| k.with_packing(crate::pack::PackedAmxWidening::bf16(32), crate::pack::PackedAmxWidening::bf16(32));
    boost(|| crate::isa::NEVER_PREFERRED)
    store(bf16)
    row_major_store(true));
MMMExternKernel!(aarch64; apple_amx_mmm_f32_32x1<f32>(32, 1)@(128, 128) isa(Aarch64AppleAmx) can_fuse(CAN_FUSE));
MMMExternKernel!(aarch64; apple_amx_mmm_f16_64x32<f16>(64, 32)@(128, 128) isa(Aarch64AppleAmx) can_fuse(CAN_FUSE) row_major_store(true));
MMMExternKernel!(aarch64; apple_amx_mmm_f16_64x1<f16>(64, 1)@(128, 128) isa(Aarch64AppleAmx) can_fuse(CAN_FUSE));

/// The AMX tile is 32x32, and it only pays once both M and N fill one: below that the tile
/// padding and the AMX dispatch cost more than the NEON kernel's whole call. The f16 side keeps
/// a low-M NEON route on the same reasoning, at a threshold its own kernels' 16-row tile sets.
/// The f16 NEON 16x8 kernel stays ahead of the AMX 64x32 tile below its 16-row tile, and on a
/// short K once M fills the AMX tile: there the AMX dispatch is paid per tile while K gives it
/// too little arithmetic to amortise it. Below the tile's 32 columns AMX pays its column padding
/// back only with enough rows: from 64 rows on 24 columns or a long K, and from 256 rows unless N
/// is exactly what the NEON 8-column tile fills and the product is small.
fn f16_neon_ahead(query: &Query) -> bool {
    let Some(m) = query.m else { return query.n.is_some_and(|n| n < 32) };
    if m <= 16 {
        return true;
    }
    match query.n {
        Some(n) if n < 32 => {
            let k = query.k.unwrap_or(0);
            let amx = match m {
                256.. => !(8..12).contains(&n) || m * k >= 512 * 1024,
                64.. => n >= 24 || (n >= 12 && k >= 2048),
                _ => false,
            };
            !amx
        }
        _ => m >= 64 && query.k.is_some_and(|k| k <= 96),
    }
}

fn preferred(
    _isa: &crate::isa::IsaSet,
    dt: crate::DatumType,
    query: &Query,
    _suitable: &[Suitable],
) -> Option<&'static str> {
    #[cfg(tract_arm64_bf16)]
    if dt == crate::DatumType::F32
        && query.weight == crate::WeightType::Plain(crate::DatumType::BF16)
        && query.activation == crate::DatumType::BF16
    {
        return (query.n != Some(1)).then(|| apple_amx_bf16_mmm_f32_32x32.name.as_str());
    }
    match (dt, query.n) {
        // The AMX 32x1 is dominated by the NEON 64x1, but the 64-row tile only pays
        // once `m` can fill it: below that the kernel computes rows whose results are
        // discarded, and the 32-row NEON mat-vec is ahead.
        (crate::DatumType::F32, Some(1)) => Some(if query.m.is_some_and(|m| m < 64) {
            arm64simd_mmm_f32_32x1_gen.name.as_str()
        } else {
            arm64simd_mmm_f32_64x1_gen.name.as_str()
        }),
        (crate::DatumType::F32, _) => {
            let big_enough = query.m.is_some_and(|m| m >= 32) && query.n.is_some_and(|n| n >= 32);
            Some(if big_enough {
                apple_amx_mmm_f32_32x32.name.as_str()
            } else {
                arm64simd_mmm_f32_8x8_gen.name.as_str()
            })
        }
        (crate::DatumType::F16, Some(1)) => Some(apple_amx_mmm_f16_64x1.name.as_str()),
        (crate::DatumType::F16, _) => Some(if f16_neon_ahead(query) {
            arm64fp16_mmm_f16_16x8_gen.name.as_str()
        } else {
            apple_amx_mmm_f16_64x32.name.as_str()
        }),
        _ => None,
    }
}

inventory::submit! {
    crate::mmm_tiers::MmmTier {
        arch: Some(crate::isa::Arch::Aarch64),
        precedence: 3,
        name: "apple-amx",
        applies: |isa| isa.has(crate::isa::Isa::Aarch64AppleAmx),
        preferred,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neon(m: usize, k: usize, n: usize) -> bool {
        f16_neon_ahead(&Query::plain(DatumType::F16, Some(m), Some(k), Some(n)))
    }

    #[test]
    fn f16_small_n_goes_to_amx_once_rows_pay_for_it() {
        assert!(!neon(768, 2304, 4));
        assert!(!neon(768, 2304, 8));
        assert!(!neon(768, 2304, 24));
        assert!(!neon(64, 512, 24));
        assert!(!neon(256, 256, 16));
    }

    #[test]
    fn f16_small_n_stays_on_neon_where_its_tile_fills() {
        assert!(neon(16, 4096, 24));
        assert!(neon(32, 2048, 24));
        assert!(neon(64, 2048, 8));
        assert!(neon(256, 256, 8));
        assert!(neon(1690, 256, 8));
    }

    #[test]
    fn f16_wide_n_keeps_the_short_k_rule() {
        assert!(neon(128, 64, 64));
        assert!(!neon(128, 128, 64));
    }
}
