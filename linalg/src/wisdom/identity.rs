//! Canonical machine identity. The fingerprint is FNV-1a 64 over these bytes.
//!
//! Hostname, user, power source, and instantaneous frequency are not fields.
//! The readable CPU name is for display only and is not part of the bytes.
//! A change to this encoding has to bump [`FORMAT_HEADER`](super::FORMAT_HEADER)'s
//! version: old files would otherwise keep a fingerprint that no longer matches.

use std::fmt::Write as _;

use super::PROBE_VERSION;

/// FNV-1a 64-bit, the public domain parameters.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 14_695_981_039_346_656_037u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0xf) as usize] as char);
    }
    out
}

/// Lowercase even-length hex. Uppercase and odd lengths are rejected so one
/// identity has one spelling.
pub fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0
        || !text.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 2);
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let hi = hex_val(bytes[i])?;
        let lo = hex_val(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Some(out)
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// One homogeneous group of cores inside a shared L2. OS cpu ids never appear.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CoreProfile {
    pub perf: u32,
    pub smt: u32,
    /// Cores in this L2 group that the OS said share it. `0` when that was not reported.
    pub l2_sharers: u32,
    /// Cores of this class inside the group.
    pub count: u32,
}

impl CoreProfile {
    fn canonical(self) -> String {
        format!("p{}/smt{}/l2s{}*{}", self.perf, self.smt, self.l2_sharers, self.count)
    }
}

/// CPU quota applied to this process, kept distinct from "no quota" and from
/// "the limit could not be read". Quota and period are both part of the key:
/// the same fraction over a different period is a different machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cgroup {
    /// Not a cgroup platform.
    Absent,
    /// The platform has cgroups and this process has no finite CPU quota.
    None,
    /// The platform has cgroups and the limit could not be read.
    Unknown,
    /// Root-to-leaf finite quotas. Each entry is `(quota_us, period_us)`.
    Limits(Vec<(u64, u64)>),
}

impl Cgroup {
    fn canonical(&self) -> String {
        match self {
            Cgroup::Absent => "absent".to_string(),
            Cgroup::None => "none".to_string(),
            Cgroup::Unknown => "unknown".to_string(),
            Cgroup::Limits(limits) => limits
                .iter()
                .map(|(quota, period)| format!("quota={quota},period={period}"))
                .collect::<Vec<_>>()
                .join(";"),
        }
    }
}

/// Detected cache sizes in bytes. `0` is a detected unknown, which is a
/// different value from a missing field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheProfile {
    pub l1d: u64,
    pub l1_ways: u64,
    pub l2: u64,
    pub l2_sharers: u64,
    pub llc: u64,
}

impl CacheProfile {
    pub(crate) fn canonical(self) -> String {
        format!(
            "l1d={},l1ways={},l2={},l2sharers={},llc={}",
            self.l1d, self.l1_ways, self.l2, self.l2_sharers, self.llc
        )
    }
}

/// Why [`MachineId::detect`] will not hand out a persistent-cache key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetectError {
    /// No stable processor id.
    Cpu,
    /// No core profile the workers can run on.
    Topology,
    /// Linux affinity could not be read, so the visible machine is unknown.
    Affinity,
    /// Kernel release could not be read.
    Kernel,
    /// The instruction-set name could not be formed.
    Isa,
}

impl std::fmt::Display for DetectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            DetectError::Cpu => "processor id is unknown",
            DetectError::Topology => "core topology is unknown",
            DetectError::Affinity => "cpu affinity is unknown",
            DetectError::Kernel => "kernel release is unknown",
            DetectError::Isa => "instruction set is unknown",
        })
    }
}

impl std::error::Error for DetectError {}

/// The fields that decide whether a wisdom file belongs to this process.
///
/// `cpu_name` is shown in the file and is not hashed. Two values that differ
/// only by OS cpu numbering, or by the order cores were enumerated, hash equal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MachineId {
    pub arch: String,
    pub os: String,
    pub kernel: String,
    /// `None` when native-versus-translated cannot be asked. `Some` is part of the key.
    pub translated: Option<bool>,
    /// Stable processor id. Not the marketing string.
    pub cpu: String,
    pub cpu_name: String,
    pub profiles: Vec<CoreProfile>,
    pub cgroup: Cgroup,
    pub cache: CacheProfile,
    /// Comma-separated feature names, already in canonical order.
    pub isa: String,
}

impl MachineId {
    /// This process's identity. Fails when a required input is missing, in
    /// which case the persistent cache is unavailable.
    pub fn detect() -> Result<MachineId, DetectError> {
        super::host::detect()
    }

    /// Length-prefixed UTF-8 pairs, keys sorted lexicographically.
    /// Integers are canonical decimals. Core profiles are sorted by value and
    /// identical profiles are kept, one per cache group.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut pairs: Vec<(String, String)> = vec![
            ("arch".to_string(), self.arch.clone()),
            ("cache".to_string(), self.cache.canonical()),
            ("cgroup".to_string(), self.cgroup.canonical()),
            ("cpu".to_string(), self.cpu.clone()),
            ("isa".to_string(), self.isa.clone()),
            ("kernel".to_string(), self.kernel.clone()),
            ("os".to_string(), self.os.clone()),
            ("topology".to_string(), self.topology_canonical()),
        ];
        if let Some(translated) = self.translated {
            pairs.push((
                "translated".to_string(),
                if translated { "true" } else { "false" }.to_string(),
            ));
        }
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = Vec::new();
        for (key, value) in pairs {
            push_str(&mut out, &key);
            push_str(&mut out, &value);
        }
        out
    }

    /// Sixteen lowercase hex digits.
    pub fn fingerprint(&self) -> String {
        format!("{:016x}", fnv1a64(&self.canonical_bytes()))
    }

    pub fn probe_version(&self) -> u32 {
        PROBE_VERSION
    }

    fn topology_canonical(&self) -> String {
        let mut profiles = self.profiles.clone();
        profiles.sort();
        let mut out = String::new();
        for (i, profile) in profiles.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", profile.canonical());
        }
        out
    }
}

fn push_str(out: &mut Vec<u8>, text: &str) {
    let bytes = text.as_bytes();
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// One logical CPU as the OS described it. `id` is a grouping key only and is
/// not written into the fingerprint.
#[derive(Clone, Debug)]
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub struct CpuObs {
    pub id: usize,
    pub package: u32,
    pub core: u32,
    pub capacity: u64,
    /// Thread siblings, including this cpu.
    pub smt: Vec<usize>,
    /// CPUs that share this cpu's L2, including this cpu. Empty when unreported.
    pub l2: Vec<usize>,
}

/// Effective topology of `allowed`. Cpu ids and enumeration order do not
/// change the result. A different P/E mix, SMT width, or L2 grouping does.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub fn profiles_from_cpus(all: &[CpuObs], allowed: &[usize]) -> Vec<CoreProfile> {
    let allowed: std::collections::BTreeSet<usize> = allowed.iter().copied().collect();
    let by_id: std::collections::BTreeMap<usize, &CpuObs> =
        all.iter().map(|cpu| (cpu.id, cpu)).collect();
    let mut capacities: Vec<u64> =
        allowed.iter().filter_map(|id| by_id.get(id).map(|cpu| cpu.capacity)).collect();
    capacities.sort_unstable();
    capacities.dedup();
    capacities.reverse();
    let perf_of = |capacity: u64| -> u32 {
        capacities.iter().position(|&c| c == capacity).unwrap_or(0) as u32
    };

    // Group key is the hardware L2 set, used only inside this function.
    #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct Phys {
        group: Vec<usize>,
        l2_known: bool,
        perf: u32,
        smt: u32,
    }
    let mut physical: Vec<Phys> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for id in &allowed {
        let Some(cpu) = by_id.get(id) else { continue };
        if !seen.insert((cpu.package, cpu.core)) {
            continue;
        }
        let smt = cpu.smt.iter().filter(|sibling| allowed.contains(sibling)).count().max(1) as u32;
        let l2_known = !cpu.l2.is_empty();
        let group = if l2_known { sort_unique(&cpu.l2) } else { vec![*id] };
        physical.push(Phys { group, l2_known, perf: perf_of(cpu.capacity), smt });
    }

    // One profile per L2 group and member class. Identical groups stay repeated.
    let mut groups: Vec<Vec<usize>> = physical.iter().map(|p| p.group.clone()).collect();
    groups.sort();
    groups.dedup();
    let mut profiles = Vec::new();
    for group in groups {
        let members: Vec<&Phys> = physical.iter().filter(|p| p.group == group).collect();
        let l2_sharers = if members.iter().all(|p| p.l2_known) { members.len() as u32 } else { 0 };
        let mut classes: Vec<(u32, u32)> = members.iter().map(|p| (p.perf, p.smt)).collect();
        classes.sort();
        classes.dedup();
        for (perf, smt) in classes {
            let count = members.iter().filter(|p| p.perf == perf && p.smt == smt).count() as u32;
            profiles.push(CoreProfile { perf, smt, l2_sharers, count });
        }
    }
    profiles.sort();
    profiles
}

fn sort_unique(ids: &[usize]) -> Vec<usize> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    ids.dedup();
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden() -> MachineId {
        MachineId {
            arch: "aarch64".to_string(),
            os: "linux".to_string(),
            kernel: "6.8.0".to_string(),
            translated: Some(false),
            cpu: "family=6,model=183,stepping=1".to_string(),
            cpu_name: "Example CPU".to_string(),
            profiles: vec![
                CoreProfile { perf: 0, smt: 2, l2_sharers: 4, count: 4 },
                CoreProfile { perf: 1, smt: 2, l2_sharers: 4, count: 2 },
            ],
            cgroup: Cgroup::Limits(vec![(100_000, 100_000)]),
            cache: CacheProfile { l1d: 131_072, l1_ways: 8, l2: 16_777_216, l2_sharers: 4, llc: 0 },
            isa: "aarch64,dotprod,fp16".to_string(),
        }
    }

    #[test]
    fn hex_round_trip_rejects_uppercase_and_odd_length() {
        let bytes = b"tract";
        let hex = hex_encode(bytes);
        assert_eq!(hex_decode(&hex).as_deref(), Some(bytes.as_slice()));
        assert!(hex_decode("ABC").is_none());
        assert!(hex_decode("abc").is_none());
    }

    #[test]
    fn golden_bytes_and_fingerprint_are_fixed() {
        const HEX: &str = "04000000617263680700000061617263683634050000006361636865310000006c31643d3133313037322c6c31776179733d382c6c323d31363737373231362c6c32736861726572733d342c6c6c633d30060000006367726f75701a00000071756f74613d3130303030302c706572696f643d313030303030030000006370751d00000066616d696c793d362c6d6f64656c3d3138332c7374657070696e673d310300000069736114000000616172636836342c646f7470726f642c66703136060000006b65726e656c05000000362e382e30020000006f73050000006c696e757808000000746f706f6c6f67791d00000070302f736d74322f6c3273342a342c70312f736d74322f6c3273342a320a0000007472616e736c617465640500000066616c7365";
        let id = golden();
        assert_eq!(hex_encode(&id.canonical_bytes()), HEX);
        assert_eq!(id.fingerprint(), "9afe7fe6bf4c1c58");
        assert_eq!(id.canonical_bytes().len(), 294);
    }

    #[test]
    fn display_name_and_profile_order_are_not_part_of_the_key() {
        let mut renamed = golden();
        renamed.cpu_name = "other name".to_string();
        assert_eq!(renamed.fingerprint(), golden().fingerprint());
        let mut flipped = golden();
        flipped.profiles.reverse();
        assert_eq!(flipped.canonical_bytes(), golden().canonical_bytes());
    }

    #[test]
    fn quota_period_and_core_mix_change_the_fingerprint() {
        let base = golden();
        let mut period = golden();
        period.cgroup = Cgroup::Limits(vec![(100_000, 200_000)]);
        assert_ne!(period.fingerprint(), base.fingerprint());
        let mut none = golden();
        none.cgroup = Cgroup::None;
        let mut unknown = golden();
        unknown.cgroup = Cgroup::Unknown;
        let mut absent = golden();
        absent.cgroup = Cgroup::Absent;
        assert_ne!(none.fingerprint(), unknown.fingerprint());
        assert_ne!(none.fingerprint(), absent.fingerprint());
        let mut mixed = golden();
        mixed.profiles = vec![CoreProfile { perf: 0, smt: 2, l2_sharers: 4, count: 6 }];
        assert_ne!(mixed.fingerprint(), base.fingerprint());
        let mut smt = golden();
        smt.profiles[0].smt = 1;
        assert_ne!(smt.fingerprint(), base.fingerprint());
        let mut l2 = golden();
        l2.profiles[0].l2_sharers = 2;
        assert_ne!(l2.fingerprint(), base.fingerprint());
    }

    fn obs(id: usize, core: u32, capacity: u64, smt: &[usize], l2: &[usize]) -> CpuObs {
        CpuObs { id, package: 0, core, capacity, smt: smt.to_vec(), l2: l2.to_vec() }
    }

    #[test]
    fn cpu_ids_and_enumeration_order_do_not_change_the_profile() {
        let a = obs(0, 0, 100, &[0], &[0, 1]);
        let b = obs(1, 1, 100, &[1], &[0, 1]);
        let forward = profiles_from_cpus(&[a.clone(), b.clone()], &[0, 1]);
        let backward = profiles_from_cpus(&[b.clone(), a.clone()], &[1, 0]);
        assert_eq!(forward, backward);
        let renumbered_a = obs(5, 0, 100, &[5], &[5, 7]);
        let renumbered_b = obs(7, 1, 100, &[7], &[5, 7]);
        assert_eq!(profiles_from_cpus(&[renumbered_a, renumbered_b], &[5, 7]), forward);
    }

    #[test]
    fn affinity_pe_smt_and_cache_grouping_change_the_profile() {
        let p0 = obs(0, 0, 100, &[0], &[0, 1]);
        let p1 = obs(1, 1, 100, &[1], &[0, 1]);
        let e0 = obs(2, 2, 40, &[2], &[2]);
        let both = profiles_from_cpus(&[p0.clone(), p1.clone(), e0.clone()], &[0, 1, 2]);
        let only_p = profiles_from_cpus(&[p0.clone(), p1.clone(), e0.clone()], &[0, 1]);
        assert_ne!(both, only_p);
        let one = profiles_from_cpus(&[p0.clone(), p1.clone()], &[0]);
        let two = profiles_from_cpus(&[p0.clone(), p1.clone()], &[0, 1]);
        assert_ne!(one, two);
        let smt_a = obs(0, 0, 100, &[0, 1], &[0, 1]);
        let smt_b = obs(1, 0, 100, &[0, 1], &[0, 1]);
        let with_smt = profiles_from_cpus(&[smt_a, smt_b], &[0, 1]);
        assert_eq!(with_smt, vec![CoreProfile { perf: 0, smt: 2, l2_sharers: 1, count: 1 }]);
        let private_a = obs(0, 0, 100, &[0], &[0]);
        let private_b = obs(1, 1, 100, &[1], &[1]);
        let shared = profiles_from_cpus(&[p0, p1], &[0, 1]);
        let private = profiles_from_cpus(&[private_a, private_b], &[0, 1]);
        assert_ne!(shared, private);
    }

    #[test]
    fn identical_cache_groups_keep_their_multiplicity() {
        let a = obs(0, 0, 100, &[0], &[0]);
        let b = obs(1, 1, 100, &[1], &[1]);
        let profiles = profiles_from_cpus(&[a, b], &[0, 1]);
        assert_eq!(
            profiles,
            vec![
                CoreProfile { perf: 0, smt: 1, l2_sharers: 1, count: 1 },
                CoreProfile { perf: 0, smt: 1, l2_sharers: 1, count: 1 },
            ]
        );
    }
}
