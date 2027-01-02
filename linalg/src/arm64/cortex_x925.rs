use crate::mmm::Query;

pub(super) const PART: &str = "0xd85";

/// True when every CPU in the process's initial Linux affinity is an Arm Cortex-X925.
pub(super) fn is_host() -> bool {
    let (Ok(status), Ok(cpuinfo)) =
        (std::fs::read_to_string("/proc/self/status"), std::fs::read_to_string("/proc/cpuinfo"))
    else {
        return false;
    };
    is_x925_affinity(&status, &cpuinfo)
}

fn is_x925_affinity(status: &str, cpuinfo: &str) -> bool {
    let Some(allowed) = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
    else {
        return false;
    };
    let parts: std::collections::HashMap<usize, (&str, &str)> = cpuinfo
        .split("\n\n")
        .filter_map(|block| {
            let field = |key| {
                block
                    .lines()
                    .filter_map(|line| line.split_once(':'))
                    .find_map(|(k, v)| (k.trim() == key).then_some(v.trim()))
            };
            Some((
                field("processor")?.parse().ok()?,
                (field("CPU implementer")?, field("CPU part")?),
            ))
        })
        .collect();
    allowed.trim().split(',').all(|range| {
        let (start, end) = range.split_once('-').unwrap_or((range, range));
        let (Ok(start), Ok(end)) = (start.parse::<usize>(), end.parse::<usize>()) else {
            return false;
        };
        start <= end
            && end - start < parts.len()
            && (start..=end).all(|cpu| parts.get(&cpu) == Some(&("0x41", PART)))
    })
}

/// Select the larger NEON tile only for known, plain FP32 products in the tuned shape range.
pub(super) fn prefers_12x8(query: &Query) -> bool {
    matches!(query.weight, crate::WeightType::Plain(crate::DatumType::F32))
        && query.activation == crate::DatumType::F32
        && matches!(
            (query.m, query.k, query.n),
            (Some(384..=3072), Some(384..=3072), Some(n)) if (16..=512).contains(&n) && n.is_multiple_of(8)
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DatumType;

    const CPUINFO: &str = "processor : 0\nCPU implementer : 0x41\nCPU part : 0xd85\n\nprocessor : 1\nCPU implementer : 0x41\nCPU part : 0xd85\n\nprocessor : 2\nCPU implementer : 0x41\nCPU part : 0xd87\n\nprocessor : 3\nCPU implementer : 0x42\nCPU part : 0xd85\n";

    #[test]
    fn affinity_must_only_include_x925_cores() {
        for allowed in ["0", "1", "0-1", "0,1"] {
            assert!(is_x925_affinity(&format!("Cpus_allowed_list:\t{allowed}"), CPUINFO));
        }
        for allowed in ["0-2", "2", "3", "0,3", "4", "", "1-0", "0,", "0-9999", "invalid"] {
            assert!(!is_x925_affinity(&format!("Cpus_allowed_list:\t{allowed}"), CPUINFO));
        }
        assert!(!is_x925_affinity("", CPUINFO));
        assert!(!is_x925_affinity("Cpus_allowed_list:\t0", "processor: 0\nCPU part: 0xd85"));
    }

    #[test]
    fn measured_shapes_prefer_12x8() {
        for (m, k, n) in [
            (384, 384, 16),
            (384, 384, 64),
            (384, 1536, 64),
            (1536, 384, 64),
            (768, 768, 16),
            (768, 768, 64),
            (768, 768, 128),
            (768, 768, 512),
            (768, 3072, 128),
            (3072, 768, 128),
            (512, 512, 64),
        ] {
            assert!(prefers_12x8(&Query::plain(DatumType::F32, Some(m), Some(k), Some(n))));
        }
    }

    #[test]
    fn dispatch_requires_x925_and_a_suitable_kernel() {
        use crate::arm64::Kind;
        use crate::arm64::neon_mmm_f32_for_kind;
        use crate::isa::Arch;
        use crate::isa::IsaSet;
        let dispatch = crate::MmmDispatch::for_isa(IsaSet::of_arch(Arch::Aarch64));
        let large = Query::plain(DatumType::F32, Some(384), Some(384), Some(64));
        let small = Query::plain(DatumType::F32, Some(64), Some(64), Some(64));
        let large_suitable = dispatch.suitable(&large);
        let small_suitable = dispatch.suitable(&small);
        assert_eq!(
            neon_mmm_f32_for_kind(Kind::CortexX925, &large_suitable, &large),
            Some("arm64simd_mmm_f32_12x8_gen")
        );
        for kind in [Kind::Generic, Kind::Neoverse, Kind::AppleM] {
            assert_eq!(
                neon_mmm_f32_for_kind(kind, &large_suitable, &large),
                Some("arm64simd_mmm_f32_8x8_gen")
            );
        }
        assert_eq!(
            neon_mmm_f32_for_kind(Kind::CortexX925, &small_suitable, &small),
            Some("arm64simd_mmm_f32_8x8_gen")
        );
        assert_eq!(
            neon_mmm_f32_for_kind(Kind::CortexX925, &[], &large),
            Some("arm64simd_mmm_f32_8x8_gen")
        );
    }

    #[test]
    fn small_unknown_unaligned_and_non_fp32_shapes_keep_the_baseline() {
        for (m, k, n) in [
            (Some(32), Some(16), Some(16)),
            (Some(64), Some(64), Some(64)),
            (None, Some(384), Some(16)),
            (Some(384), None, Some(16)),
            (Some(384), Some(384), None),
            (Some(384), Some(384), Some(1)),
            (Some(384), Some(384), Some(8)),
            (Some(384), Some(384), Some(17)),
            (Some(384), Some(384), Some(520)),
            (Some(3073), Some(384), Some(16)),
        ] {
            assert!(!prefers_12x8(&Query::plain(DatumType::F32, m, k, n)));
        }
        let query = Query::plain(DatumType::F16, Some(384), Some(384), Some(16));
        assert!(!prefers_12x8(&query));
    }
}
