//! Best-effort runtime CPU data-cache geometry detection.
//!
//! Cache blocking (panel-block sizing in `mmm`, im2col lowering thresholds, …)
//! is only correct when the block budget is derived from the *actual* cache the
//! code runs on, not a hard-coded constant. This module centralises that
//! detection so every heuristic reads the same memoised numbers instead of each
//! re-implementing a platform probe.
//!
//! All sizes are **bytes**, with `0` meaning "could not detect on this platform"
//! — callers must treat `0` as unknown and fall back conservatively (never
//! over-block a cache you cannot see). The raw fields stay honest; the
//! `*_or_default` helpers apply an architecture-based guess for callers that
//! prefer a number to a zero.
//!
//! Detection is done once, lazily, and cached for the process lifetime.

use std::sync::OnceLock;

/// Detected data-cache sizes in bytes. `0` == unknown on this platform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheInfo {
    /// L1 data cache (per core), bytes. `0` if unknown.
    pub l1_data: usize,
    /// L1 data cache associativity (ways). `0` if unknown.
    pub l1_data_ways: usize,
    /// L2 cache (per perf-core / cluster), bytes. `0` if unknown.
    pub l2: usize,
    /// L3 / last-level cache, bytes. `0` if unknown.
    pub l3: usize,
    /// How many physical cores share one L2 (1 == private per core, as on most
    /// server/mobile Arm and x86). Greater than 1 on cluster-shared-L2 parts
    /// (Cortex-A9/A53). `0` if the topology could not be read — callers treat
    /// that as private. SMT siblings do not count: they already share the core's
    /// L2, so a 2-thread core with a private L2 reports 1, not 2.
    pub l2_sharers: usize,
}

impl CacheInfo {
    /// L1 data cache, or an architecture-based guess when undetected
    /// (64 KiB on arm64, 32 KiB elsewhere — matches common silicon).
    pub fn l1_data_or_default(&self) -> usize {
        if self.l1_data > 0 {
            self.l1_data
        } else if cfg!(target_arch = "aarch64") {
            64 * 1024
        } else {
            32 * 1024
        }
    }

    /// L2 cache, or a conservative 256 KiB guess when undetected.
    pub fn l2_or_default(&self) -> usize {
        if self.l2 > 0 { self.l2 } else { 256 * 1024 }
    }

    /// Physical cores sharing one L2, at least 1 — unknown topology (`0`) reads
    /// as private, the regression-safe assumption (no shared-cache division).
    pub fn l2_sharers_or_one(&self) -> usize {
        self.l2_sharers.max(1)
    }
}

/// Memoised cache geometry for the current machine. Detected once on first call.
///
/// The OS report wins. On x86-64, a level the OS leaves unknown (a container
/// without sysfs cache topology, Windows without `wmic`) is filled from the CPU's
/// own CPUID cache descriptors, whatever the vendor.
pub fn cache_info() -> CacheInfo {
    static CACHE: OnceLock<CacheInfo> = OnceLock::new();
    *CACHE.get_or_init(|| {
        #[allow(unused_mut)]
        let mut ci = detect();
        #[cfg(target_arch = "x86_64")]
        if ci.l1_data == 0 || ci.l2 == 0 || ci.l3 == 0 {
            fill_missing_caches(&mut ci, cpuid::cache_info());
        }
        ci
    })
}

/// Where the last-level cache used for the outer GEMM blocking tier comes from,
/// which implies how aggressively a single thread may budget it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LlcKind {
    /// Architectural cluster L3 (or an operator-provided size) — effectively
    /// private to the CPU, so a single thread can assume most of it.
    Dedicated,
    /// System-Level Cache: an interconnect cache shared with the GPU/NPU/display
    /// (e.g. Qualcomm LLCC, Apple SLC). Contended — budget it conservatively.
    SystemLevel,
}

/// Size (bytes) and kind of the last-level cache to size the outer GEMM blocking
/// tier against, or `None` when nothing usefully larger than L2 is known.
///
/// Resolution order (first hit wins):
///  1. `TRACT_LLC_BYTES` env override (e.g. `"8M"`, `"33554432"`) — for embedders
///     who know their SoC's LLC/SLC when the OS doesn't expose it. Marked
///     [`LlcKind::SystemLevel`] iff `TRACT_LLC_CONTENDED` is set, else `Dedicated`.
///  2. architecturally-detected L3 ([`CacheInfo::l3`]) when it exceeds L2 — `Dedicated`.
///  3. a System-Level Cache discovered via the Linux devicetree (`cache-level == 3`
///     with a `cache-size`, outside `/cpus`) — `SystemLevel`.
///
/// The per-CPU `cpu/cache/index*` topology the L3 probe reads does **not** list an
/// SLC (it's a separate interconnect IP), which is why an SLC needs a distinct
/// source. Prior art — runtime cache sizing: Eigen `queryCacheSizes` (CPUID/sysctl),
/// glibc `sysconf(_SC_LEVELx_CACHE_SIZE)`, ACPI PPTT, hwloc. SLC exposure: Qualcomm
/// LLCC (`drivers/soc/qcom/llcc-qcom.c`, devicetree `qcom,llcc`) and the generic
/// devicetree cache bindings.
pub fn last_level_cache() -> Option<(usize, LlcKind)> {
    // Memoised for the process lifetime: this sits on the per-matmul block-sizing
    // path, and the inputs (env overrides + the devicetree SLC probe) are static.
    // Recomputing per call cost an env lock + a full recursive devicetree walk on
    // every GEMM — catastrophic on Arm SoCs with a large devicetree (orders of
    // magnitude slowdown), negligible elsewhere. Detect once, like `cache_info`.
    static LLC: OnceLock<Option<(usize, LlcKind)>> = OnceLock::new();
    *LLC.get_or_init(|| {
        let ci = cache_info();
        let override_bytes = env_llc_override();
        // Lazy: the devicetree walk only runs when neither an env override nor an
        // architectural L3 (> L2) would already win below, so a normal-L3 part
        // never pays for the recursive filesystem probe.
        let slc =
            if override_bytes.is_some() || ci.l3 > ci.l2 { 0 } else { system_level_cache_bytes() };
        resolve_llc(override_bytes, crate::knobs::TRACT_LLC_CONTENDED.get(), ci.l2, ci.l3, slc)
    })
}

/// Pure resolution of [`last_level_cache`] (factored out so it is testable without
/// touching process-global env / hardware).
fn resolve_llc(
    override_bytes: Option<usize>,
    override_contended: bool,
    l2: usize,
    l3: usize,
    slc: usize,
) -> Option<(usize, LlcKind)> {
    if let Some(b) = override_bytes.filter(|b| *b > 0) {
        let kind = if override_contended { LlcKind::SystemLevel } else { LlcKind::Dedicated };
        return Some((b, kind));
    }
    if l3 > l2 {
        return Some((l3, LlcKind::Dedicated));
    }
    if slc > l2 && slc > 0 {
        return Some((slc, LlcKind::SystemLevel));
    }
    None
}

fn env_llc_override() -> Option<usize> {
    let b = parse_cache_size(&crate::knobs::TRACT_LLC_BYTES.get());
    (b > 0).then_some(b)
}

/// Best-effort System-Level Cache size (bytes) from the Linux devicetree: the
/// largest node carrying `cache-level == 3` *and* a `cache-size`, outside the
/// `/cpus` subtree (so it is an interconnect cache, not a CPU cache the L3 probe
/// already saw). Returns `0` when unavailable — e.g. SLCs whose size is fixed in
/// the controller (Qualcomm LLCC) carry no `cache-size` here, so those still rely
/// on the `TRACT_LLC_BYTES` override.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn system_level_cache_bytes() -> usize {
    use std::path::Path;
    fn be_u32(p: &Path) -> Option<u32> {
        let b = std::fs::read(p).ok()?;
        (b.len() >= 4).then(|| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn walk(dir: &Path, depth: usize, best: &mut usize) {
        if depth == 0 {
            return;
        }
        if be_u32(&dir.join("cache-level")) == Some(3) {
            let sz = be_u32(&dir.join("cache-size")).unwrap_or(0) as usize;
            *best = (*best).max(sz);
        }
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            // CPU caches are handled by the architectural L3 probe; skip them.
            if p.is_dir() && p.file_name().and_then(|n| n.to_str()) != Some("cpus") {
                walk(&p, depth - 1, best);
            }
        }
    }
    let mut best = 0;
    for root in ["/proc/device-tree", "/sys/firmware/devicetree/base"] {
        let p = Path::new(root);
        if p.exists() {
            walk(p, 4, &mut best);
            if best > 0 {
                break;
            }
        }
    }
    best
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn system_level_cache_bytes() -> usize {
    0
}

/// Parse a Linux `/sys` cache `size` string (e.g. `"256K"`, `"8M"`, `"512"`).
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn parse_cache_size(s: &str) -> usize {
    let s = s.trim();
    let (num, mult) = if let Some(n) = s.strip_suffix(['K', 'k']) {
        (n, 1024)
    } else if let Some(n) = s.strip_suffix(['M', 'm']) {
        (n, 1024 * 1024)
    } else {
        (s, 1)
    };
    num.trim().parse::<usize>().unwrap_or(0) * mult
}

/// Read a scalar `hw.*` sysctl by name via the libc FFI (no subprocess).
/// macOS returns these as a little-endian integer (4 or 8 bytes); a zeroed
/// 8-byte buffer reads either width correctly on little-endian Apple silicon
/// and Intel. `0` and a failed lookup are both "absent".
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn sysctl_usize(name: &str) -> Option<usize> {
    use std::ffi::CString;
    use std::os::raw::c_char;
    use std::os::raw::c_int;
    use std::os::raw::c_void;
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let cname = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut u64 as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || val == 0 { None } else { Some(val as usize) }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn detect() -> CacheInfo {
    CacheInfo {
        // perflevel0 is the performance cluster on hybrid Apple Silicon.
        l1_data: sysctl_usize("hw.perflevel0.l1dcachesize")
            .or_else(|| sysctl_usize("hw.l1dcachesize"))
            .unwrap_or(0),
        l1_data_ways: 0,
        l2: sysctl_usize("hw.perflevel0.l2cachesize")
            .or_else(|| sysctl_usize("hw.l2cachesize"))
            .unwrap_or(0),
        l3: sysctl_usize("hw.perflevel0.l3cachesize")
            .or_else(|| sysctl_usize("hw.l3cachesize"))
            .unwrap_or(0),
        // Per-cluster, and the degree is `hw.perflevel0.cpusperl2`, which the
        // matrix-pipe policy reads. Blocking still treats this L2 as private:
        // sizing the panel block for a shared L2 is a different decision from
        // counting matrix pipes.
        l2_sharers: 0,
    }
}

/// Count the CPUs named by a Linux cpu-list string (`"0-3"`, `"0,8"`,
/// `"0-3,8-11"`). Malformed fields are skipped, so a garbled file counts 0.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn count_cpu_list(s: &str) -> usize {
    s.split(',')
        .filter_map(|part| {
            let part = part.trim();
            if part.is_empty() {
                return None;
            }
            match part.split_once('-') {
                Some((a, b)) => {
                    let a: usize = a.trim().parse().ok()?;
                    let b: usize = b.trim().parse().ok()?;
                    (b >= a).then_some(b - a + 1)
                }
                None => part.parse::<usize>().ok().map(|_| 1),
            }
        })
        .sum()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn detect() -> CacheInfo {
    // Walk /sys/.../cache/indexN, keying off the reported level+type rather than
    // assuming a fixed index layout (it varies: SMT, unified vs split L2, …).
    let read = |p: String| std::fs::read_to_string(p).ok();
    let mut ci = CacheInfo::default();
    // SMT siblings share the core's L2 already; only cores beyond that set count
    // as L2-sharing. Absent topology ⇒ assume no SMT (1).
    let smt = read("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list".to_string())
        .map(|s| count_cpu_list(&s))
        .filter(|&n| n > 0)
        .unwrap_or(1);
    for idx in 0..16 {
        let base = format!("/sys/devices/system/cpu/cpu0/cache/index{idx}/");
        let Some(level) = read(format!("{base}level")) else {
            continue;
        };
        let level: usize = level.trim().parse().unwrap_or(0);
        let ctype = read(format!("{base}type")).unwrap_or_default().trim().to_ascii_lowercase();
        let size = read(format!("{base}size")).map(|s| parse_cache_size(&s)).unwrap_or(0);
        if size == 0 {
            continue;
        }
        match level {
            1 if ctype == "data" || ctype == "unified" => {
                if ci.l1_data == 0 {
                    ci.l1_data = size;
                    ci.l1_data_ways = read(format!("{base}ways_of_associativity"))
                        .and_then(|s| s.trim().parse().ok())
                        .unwrap_or(0);
                }
            }
            2 if ci.l2 == 0 => {
                ci.l2 = size;
                let cpus =
                    read(format!("{base}shared_cpu_list")).map(|s| count_cpu_list(&s)).unwrap_or(0);
                ci.l2_sharers = (cpus / smt).max(1);
            }
            3 if ci.l3 == 0 => ci.l3 = size,
            _ => {}
        }
    }
    ci
}

#[cfg(target_arch = "x86_64")]
fn fill_missing_caches(ci: &mut CacheInfo, fallback: CacheInfo) {
    if ci.l1_data == 0 {
        ci.l1_data = fallback.l1_data;
        ci.l1_data_ways = fallback.l1_data_ways;
    }
    if ci.l2 == 0 {
        ci.l2 = fallback.l2;
        ci.l2_sharers = fallback.l2_sharers;
    }
    if ci.l3 == 0 {
        ci.l3 = fallback.l3;
    }
}

#[cfg(target_arch = "x86_64")]
mod cpuid {
    use super::CacheInfo;
    use crate::ace::detect::imp::cpuid;

    const TOPOEXT: u32 = 1 << 22;

    /// Cache geometry of the calling core from whichever CPUID descriptors the CPU
    /// implements, vendor-independent: the cache topology leaf `0x8000_001D`
    /// (AMD, Hygon; gated on TOPOEXT), the deterministic cache parameters leaf `4`
    /// (Intel, Zhaoxin, most hypervisors), then the legacy extended leaves
    /// `0x8000_0005`/`0x8000_0006`. Earlier sources win per level; a level no leaf
    /// describes stays 0.
    pub(super) fn cache_info() -> CacheInfo {
        let max_basic = cpuid(0, 0).eax;
        let max_ext = cpuid(0x8000_0000, 0).eax;
        let topoext = max_ext >= 0x8000_001d && cpuid(0x8000_0001, 0).ecx & TOPOEXT != 0;
        let smt = threads_per_core(max_basic, max_ext, topoext);
        let mut ci = CacheInfo::default();
        if topoext {
            add_descriptors(&mut ci, 0x8000_001d, smt);
        }
        if max_basic >= 4 {
            add_descriptors(&mut ci, 4, smt);
        }
        if max_ext >= 0x8000_0006 {
            add_legacy(&mut ci, cpuid(0x8000_0005, 0).ecx, cpuid(0x8000_0006, 0));
        }
        ci
    }

    /// Logical processors per core, from the SMT level of the extended topology
    /// leaves (`0x1F`, `0xB`), else AMD's `0x8000_001E`; 1 when nothing says.
    fn threads_per_core(max_basic: u32, max_ext: u32, topoext: bool) -> usize {
        [0x1f, 0x0b]
            .into_iter()
            .filter(|&leaf| max_basic >= leaf)
            .find_map(|leaf| {
                let r = cpuid(leaf, 0);
                let threads = (r.ebx & 0xffff) as usize;
                (((r.ecx >> 8) & 0xff) == 1 && threads != 0).then_some(threads)
            })
            .or_else(|| {
                (topoext && max_ext >= 0x8000_001e)
                    .then(|| (((cpuid(0x8000_001e, 0).ebx >> 8) & 0xff) + 1) as usize)
            })
            .unwrap_or(1)
    }

    fn add_descriptors(ci: &mut CacheInfo, leaf: u32, smt: usize) {
        for index in 0..16 {
            let r = cpuid(leaf, index);
            if r.eax & 0x1f == 0 {
                break;
            }
            add_descriptor(ci, r.eax, r.ebx, r.ecx, smt);
        }
    }

    /// Decodes one leaf-`4` / leaf-`0x8000_001D` descriptor (both share this layout)
    /// into the first unknown matching level of `ci`. Instruction caches are skipped.
    pub(super) fn add_descriptor(ci: &mut CacheInfo, eax: u32, ebx: u32, ecx: u32, smt: usize) {
        let kind = eax & 0x1f;
        if !matches!(kind, 1 | 3) {
            return;
        }
        let level = (eax >> 5) & 7;
        let ways = ((ebx >> 22) + 1) as usize;
        let line = ((ebx & 0xfff) + 1) as usize;
        let partitions = (((ebx >> 12) & 0x3ff) + 1) as usize;
        let Some(bytes) = ways
            .checked_mul(line)
            .and_then(|b| b.checked_mul(partitions))
            .and_then(|b| b.checked_mul((ecx as usize).saturating_add(1)))
        else {
            return;
        };
        match level {
            1 if ci.l1_data == 0 => {
                ci.l1_data = bytes;
                ci.l1_data_ways = ways;
            }
            2 if ci.l2 == 0 => {
                ci.l2 = bytes;
                let logical_sharers = (((eax >> 14) & 0xfff) + 1) as usize;
                ci.l2_sharers = logical_sharers.div_ceil(smt.max(1));
            }
            3 if ci.l3 == 0 => ci.l3 = bytes,
            _ => {}
        }
    }

    /// Decodes the legacy L1D (`0x8000_0005` ECX, AMD only) and L2/L3
    /// (`0x8000_0006` ECX/EDX; Intel fills L2 only) size fields into unknown levels.
    /// These leaves carry no sharing information, so `l2_sharers` stays unknown.
    pub(super) fn add_legacy(
        ci: &mut CacheInfo,
        l1_ecx: u32,
        l2_l3: std::arch::x86_64::CpuidResult,
    ) {
        let l1 = (l1_ecx >> 24) as usize * 1024;
        if ci.l1_data == 0 && l1 != 0 {
            ci.l1_data = l1;
            let ways = (l1_ecx >> 16) & 0xff;
            ci.l1_data_ways = if ways == 0xff { 0 } else { ways as usize };
        }
        let l2 = (l2_l3.ecx >> 16) as usize * 1024;
        if ci.l2 == 0 && l2 != 0 {
            ci.l2 = l2;
        }
        let l3 = (l2_l3.edx >> 18) as usize * 512 * 1024;
        if ci.l3 == 0 && l3 != 0 {
            ci.l3 = l3;
        }
    }
}

#[cfg(target_os = "windows")]
fn detect() -> CacheInfo {
    // wmic only reports L2/L3 (in KiB) and is deprecated on Win11; it is the
    // dependency-free option. L1 is left unknown (→ l1_data_or_default).
    // A future GetLogicalProcessorInformationEx probe would also yield L1.
    let mut ci = CacheInfo::default();
    if let Ok(out) = std::process::Command::new("wmic")
        .args(["cpu", "get", "L2CacheSize,L3CacheSize", "/format:value"])
        .output()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let line = line.trim();
            if let Some(v) = line.strip_prefix("L2CacheSize=") {
                if let Ok(kb) = v.trim().parse::<usize>() {
                    ci.l2 = kb * 1024;
                }
            } else if let Some(v) = line.strip_prefix("L3CacheSize=") {
                if let Ok(kb) = v.trim().parse::<usize>() {
                    ci.l3 = kb * 1024;
                }
            }
        }
    }
    ci
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    target_os = "windows"
)))]
fn detect() -> CacheInfo {
    // WASM, BSDs, etc.: no portable probe — report unknown, callers fall back.
    CacheInfo::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llc_resolution_priority() {
        // override wins over everything; contended flag selects the kind.
        assert_eq!(
            resolve_llc(Some(8 << 20), false, 1 << 20, 4 << 20, 0),
            Some((8 << 20, LlcKind::Dedicated))
        );
        assert_eq!(
            resolve_llc(Some(8 << 20), true, 1 << 20, 0, 0),
            Some((8 << 20, LlcKind::SystemLevel))
        );
        // no override: architectural L3 (> L2) is Dedicated.
        assert_eq!(
            resolve_llc(None, false, 1 << 20, 4 << 20, 0),
            Some((4 << 20, LlcKind::Dedicated))
        );
        // no L3, but an SLC > L2 is reported: SystemLevel (contended).
        assert_eq!(
            resolve_llc(None, false, 512 << 10, 0, 4 << 20),
            Some((4 << 20, LlcKind::SystemLevel))
        );
        // nothing larger than L2 known ⇒ no outer tier (regression-safe).
        assert_eq!(resolve_llc(None, false, 1 << 20, 0, 0), None);
        assert_eq!(resolve_llc(None, false, 1 << 20, 1 << 20, 512 << 10), None);
        // a zero/garbage override is ignored, falling through to detection.
        assert_eq!(
            resolve_llc(Some(0), false, 1 << 20, 4 << 20, 0),
            Some((4 << 20, LlcKind::Dedicated))
        );
    }

    #[test]
    fn slc_probe_never_panics() {
        // On the test host this is typically 0 (no devicetree SLC); just exercise it.
        let _ = system_level_cache_bytes();
        let _ = last_level_cache();
    }

    #[test]
    fn parse_cache_size_units() {
        assert_eq!(parse_cache_size("512"), 512);
        assert_eq!(parse_cache_size("256K"), 256 * 1024);
        assert_eq!(parse_cache_size("8M"), 8 * 1024 * 1024);
        assert_eq!(parse_cache_size(" 1024k "), 1024 * 1024);
        assert_eq!(parse_cache_size("garbage"), 0);
    }

    #[test]
    fn cpu_list_counts() {
        assert_eq!(count_cpu_list("0"), 1);
        assert_eq!(count_cpu_list("0-15"), 16);
        assert_eq!(count_cpu_list("0,8"), 2);
        assert_eq!(count_cpu_list("0-3,8-11"), 8);
        assert_eq!(count_cpu_list(""), 0);
        assert_eq!(count_cpu_list("garbage"), 0);
    }

    #[test]
    fn defaults_are_nonzero() {
        let unknown = CacheInfo::default();
        assert!(unknown.l1_data_or_default() >= 32 * 1024);
        assert_eq!(unknown.l2_or_default(), 256 * 1024);
    }

    #[test]
    fn detected_values_are_sane_when_present() {
        // Detection must never panic and must be self-consistent: any level it
        // *does* report should be a plausible power-of-two-ish cache size, and
        // L1 <= L2 <= L3 when all are known.
        let ci = cache_info();
        for (name, v) in [("l1d", ci.l1_data), ("l2", ci.l2), ("l3", ci.l3)] {
            assert!(v == 0 || (1024..=512 * 1024 * 1024).contains(&v), "{name} implausible: {v}");
        }
        if ci.l1_data > 0 && ci.l2 > 0 {
            assert!(ci.l1_data <= ci.l2, "L1 {} > L2 {}", ci.l1_data, ci.l2);
        }
        if ci.l2 > 0 && ci.l3 > 0 {
            assert!(ci.l2 <= ci.l3, "L2 {} > L3 {}", ci.l2, ci.l3);
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn decode(descriptors: &[(u32, u32, u32)], smt: usize) -> CacheInfo {
        let mut ci = CacheInfo::default();
        for &(eax, ebx, ecx) in descriptors {
            super::cpuid::add_descriptor(&mut ci, eax, ebx, ecx, smt);
        }
        ci
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cpuid_leaf4_decodes_intel_geometry() {
        let xeon = [
            (0x0c00_0121, 0x02c0_003f, 0x3f),
            (0x0c00_0122, 0x01c0_003f, 0x3f),
            (0x0c00_0143, 0x03c0_003f, 0x7ff),
            (0x0c00_c163, 0x04c0_003f, 0x33fff),
        ];
        let ci = decode(&xeon, 1);
        assert_eq!(ci.l1_data, 48 << 10);
        assert_eq!(ci.l1_data_ways, 12);
        assert_eq!(ci.l2, 2 << 20);
        assert_eq!(ci.l2_sharers, 1);
        assert_eq!(ci.l3, 266240 << 10);
        let hyperthreaded_l2 = decode(&[(0x4143, 0x03c0_003f, 0x7ff)], 2);
        assert_eq!(hyperthreaded_l2.l2_sharers, 1);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cpuid_8000001d_decodes_amd_geometry() {
        let zen = [
            (0x4121, 0x01c0_003f, 0x3f),
            (0x4122, 0x01c0_003f, 0x3f),
            (0x4143, 0x01c0_003f, 0x7ff),
            (0x3c163, 0x03c0_003f, 0x7fff),
        ];
        let ci = decode(&zen, 2);
        assert_eq!(ci.l1_data, 32 << 10);
        assert_eq!(ci.l1_data_ways, 8);
        assert_eq!(ci.l2, 1 << 20);
        assert_eq!(ci.l2_sharers, 1);
        assert_eq!(ci.l3, 32 << 20);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cpuid_legacy_leaves_fill_only_unknown_levels() {
        use std::arch::x86_64::CpuidResult;
        let k10_l2_l3 = CpuidResult { eax: 0, ebx: 0, ecx: 512 << 16, edx: 12 << 18 };
        let mut ci = CacheInfo::default();
        super::cpuid::add_legacy(&mut ci, (64 << 24) | (2 << 16), k10_l2_l3);
        assert_eq!((ci.l1_data, ci.l1_data_ways), (64 << 10, 2));
        assert_eq!((ci.l2, ci.l2_sharers), (512 << 10, 0));
        assert_eq!(ci.l3, 6 << 20);
        let xeon_l2 = CpuidResult { eax: 0, ebx: 0, ecx: 0x0800_7040, edx: 0 };
        let mut ci = decode(&[(0x0c00_0121, 0x02c0_003f, 0x3f)], 1);
        super::cpuid::add_legacy(&mut ci, 0, xeon_l2);
        assert_eq!((ci.l1_data, ci.l1_data_ways), (48 << 10, 12));
        assert_eq!(ci.l2, 2 << 20);
        assert_eq!(ci.l3, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cpuid_fallback_never_overrides_os_report() {
        let cpuid = CacheInfo {
            l1_data: 32 << 10,
            l1_data_ways: 8,
            l2: 1 << 20,
            l3: 32 << 20,
            l2_sharers: 2,
        };
        let mut os = CacheInfo { l2: 512 << 10, l2_sharers: 1, ..CacheInfo::default() };
        super::fill_missing_caches(&mut os, cpuid);
        assert_eq!((os.l1_data, os.l1_data_ways), (32 << 10, 8));
        assert_eq!((os.l2, os.l2_sharers), (512 << 10, 1));
        assert_eq!(os.l3, 32 << 20);
    }
}
