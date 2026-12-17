//! Live inputs for [`MachineId`](super::MachineId). Affinity, cgroup files, and
//! the LLC knob are read on every call. Instruction-set detection and the
//! hardware cache geometry stay on their process-lifetime probes: those values
//! do not move for the life of the process.

use std::fs;
use std::path::Path;

use super::identity::CacheProfile;
use super::identity::Cgroup;
use super::identity::CoreProfile;
#[cfg(any(target_os = "linux", target_os = "android"))]
use super::identity::CpuObs;
use super::identity::DetectError;
use super::identity::MachineId;
#[cfg(any(target_os = "linux", target_os = "android"))]
use super::identity::profiles_from_cpus;

pub(crate) fn detect() -> Result<MachineId, DetectError> {
    let kernel = kernel_release().ok_or(DetectError::Kernel)?;
    let (cpu, cpu_name) = cpu_id().ok_or(DetectError::Cpu)?;
    let profiles = core_profiles().ok_or(DetectError::Topology)?;
    if profiles.is_empty() {
        return Err(DetectError::Topology);
    }
    let isa = isa_names().ok_or(DetectError::Isa)?;
    let cache = cache_profile();
    Ok(MachineId {
        arch: std::env::consts::ARCH.to_string(),
        os: std::env::consts::OS.to_string(),
        kernel,
        translated: translated(),
        cpu,
        cpu_name,
        profiles,
        cgroup: cgroup(),
        cache,
        isa,
    })
}

fn isa_names() -> Option<String> {
    let mut names: Vec<&str> = crate::isa::native().iter().map(|isa| isa.name()).collect();
    if names.is_empty() {
        return None;
    }
    names.sort_unstable();
    Some(names.join(","))
}

fn cache_profile() -> CacheProfile {
    let info = crate::cache::cache_info();
    let override_llc = parse_size(&crate::knobs::TRACT_LLC_BYTES.get());
    CacheProfile {
        l1d: info.l1_data as u64,
        l1_ways: info.l1_data_ways as u64,
        l2: info.l2 as u64,
        l2_sharers: info.l2_sharers as u64,
        llc: override_llc.unwrap_or(info.l3 as u64),
    }
}

fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let (num, mult) = if let Some(n) = text.strip_suffix(['K', 'k']) {
        (n, 1024u64)
    } else if let Some(n) = text.strip_suffix(['M', 'm']) {
        (n, 1024 * 1024)
    } else {
        (text, 1)
    };
    let n: u64 = num.trim().parse().ok()?;
    Some(n.saturating_mul(mult))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn kernel_release() -> Option<String> {
    sysctl_string("kern.osrelease")
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn kernel_release() -> Option<String> {
    read_trim("/proc/sys/kernel/osrelease")
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
fn kernel_release() -> Option<String> {
    None
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn translated() -> Option<bool> {
    // `0` is native and is a real answer, so a missing sysctl is the only `None`.
    sysctl_u64("sysctl.proc_translated").map(|v| v != 0)
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn translated() -> Option<bool> {
    None
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn cpu_id() -> Option<(String, String)> {
    let family = sysctl_u64("hw.cpufamily")?;
    let subtype = sysctl_u64("hw.cpusubtype")?;
    let ident = format!("family={family},subtype={subtype}");
    let name = sysctl_string("machdep.cpu.brand_string").unwrap_or_else(|| ident.clone());
    Some((ident, name))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn cpu_id() -> Option<(String, String)> {
    cpu_ident_from(&fs::read_to_string("/proc/cpuinfo").ok()?)
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
fn cpu_id() -> Option<(String, String)> {
    let ident = std::env::consts::ARCH.to_string();
    Some((ident.clone(), ident))
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn cpu_ident_from(text: &str) -> Option<(String, String)> {
    let mut vendor = None;
    let mut family = None;
    let mut model = None;
    let mut stepping = None;
    let mut implementer = None;
    let mut part = None;
    let mut variant = None;
    let mut revision = None;
    let mut display = None;
    for line in text.lines() {
        if line.trim().is_empty() && (vendor.is_some() || implementer.is_some()) {
            break;
        }
        let Some((key, value)) = line.split_once(':') else { continue };
        let key = key.trim();
        let value = value.trim();
        match key {
            "vendor_id" => vendor = Some(value.to_string()),
            "cpu family" => family = Some(value.to_string()),
            "model" => model = Some(value.to_string()),
            "model name" => display = Some(value.to_string()),
            "stepping" => stepping = Some(value.to_string()),
            "CPU implementer" => implementer = Some(value.to_string()),
            "CPU part" => part = Some(value.to_string()),
            "CPU variant" => variant = Some(value.to_string()),
            "CPU revision" => revision = Some(value.to_string()),
            _ => {}
        }
    }
    if let (Some(vendor), Some(family), Some(model), Some(stepping)) =
        (vendor, family, model, stepping)
    {
        let ident = format!("vendor={vendor},family={family},model={model},stepping={stepping}");
        return Some((ident.clone(), display.unwrap_or(ident)));
    }
    if let (Some(implementer), Some(part)) = (implementer, part) {
        let ident = format!(
            "implementer={implementer},part={part},variant={},revision={}",
            variant.unwrap_or_else(|| "0".to_string()),
            revision.unwrap_or_else(|| "0".to_string())
        );
        return Some((ident.clone(), display.unwrap_or(ident)));
    }
    None
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn core_profiles() -> Option<Vec<CoreProfile>> {
    let topology = crate::topology::topology()?;
    let mut profiles = Vec::new();
    for (perf, level) in topology.levels.iter().enumerate() {
        if level.physical_cpus == 0 {
            continue;
        }
        match level.cpus_per_l2 {
            Some(per) if per > 0 => {
                let per = per.min(level.physical_cpus);
                let full = level.physical_cpus / per;
                let rem = level.physical_cpus % per;
                for _ in 0..full {
                    profiles.push(CoreProfile {
                        perf: perf as u32,
                        smt: 1,
                        l2_sharers: per as u32,
                        count: per as u32,
                    });
                }
                if rem > 0 {
                    profiles.push(CoreProfile {
                        perf: perf as u32,
                        smt: 1,
                        l2_sharers: rem as u32,
                        count: rem as u32,
                    });
                }
            }
            _ => profiles.push(CoreProfile {
                perf: perf as u32,
                smt: 1,
                l2_sharers: 0,
                count: level.physical_cpus as u32,
            }),
        }
    }
    Some(profiles).filter(|p| !p.is_empty())
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn core_profiles() -> Option<Vec<CoreProfile>> {
    let allowed = affinity()?;
    let observed: Vec<CpuObs> = allowed.iter().copied().map(observe_cpu).collect();
    let profiles = profiles_from_cpus(&observed, &allowed);
    Some(profiles).filter(|p| !p.is_empty())
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
fn core_profiles() -> Option<Vec<CoreProfile>> {
    let n = std::thread::available_parallelism().ok()?.get() as u32;
    Some(vec![CoreProfile { perf: 0, smt: 1, l2_sharers: 0, count: n }])
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn affinity() -> Option<Vec<usize>> {
    const BYTES: usize = 128;
    let mut mask = [0u8; BYTES];
    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
    }
    if unsafe { sched_getaffinity(0, BYTES, mask.as_mut_ptr()) } != 0 {
        return None;
    }
    let cpus: Vec<usize> =
        (0..BYTES * 8).filter(|&cpu| mask[cpu / 8] & (1u8 << (cpu % 8)) != 0).collect();
    (!cpus.is_empty()).then_some(cpus)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn observe_cpu(id: usize) -> CpuObs {
    let base = format!("/sys/devices/system/cpu/cpu{id}");
    let core = read_u32(&format!("{base}/topology/core_id")).unwrap_or(id as u32);
    let package = read_u32(&format!("{base}/topology/physical_package_id")).unwrap_or(0);
    let capacity = read_u64(&format!("{base}/cpu_capacity")).unwrap_or(0);
    let smt =
        read_cpu_list(&format!("{base}/topology/thread_siblings_list")).unwrap_or_else(|| vec![id]);
    let l2 = l2_shared(&base).unwrap_or_default();
    CpuObs { id, package, core, capacity, smt, l2 }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn l2_shared(base: &str) -> Option<Vec<usize>> {
    for index in 0..8 {
        let dir = format!("{base}/cache/index{index}");
        if !Path::new(&dir).exists() {
            break;
        }
        let level = read_trim(&format!("{dir}/level"));
        let kind = read_trim(&format!("{dir}/type")).unwrap_or_default();
        if level.as_deref() == Some("2") && (kind == "Data" || kind == "Unified") {
            return read_cpu_list(&format!("{dir}/shared_cpu_list"));
        }
    }
    None
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn cgroup() -> Cgroup {
    Cgroup::Absent
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn cgroup() -> Cgroup {
    let Ok(text) = fs::read_to_string("/proc/self/cgroup") else { return Cgroup::Unknown };
    if Path::new("/sys/fs/cgroup/cgroup.controllers").exists() {
        return cgroup_from(&text, Path::new("/sys/fs/cgroup"), false);
    }
    if Path::new("/sys/fs/cgroup/cpu").exists() {
        return cgroup_from(&text, Path::new("/sys/fs/cgroup/cpu"), true);
    }
    Cgroup::Unknown
}

/// Quotas under `root`, from the cgroup path named in a `/proc/self/cgroup` body.
/// `v1` selects `cpu.cfs_quota_us` instead of `cpu.max`.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn cgroup_from(proc_text: &str, root: &Path, v1: bool) -> Cgroup {
    if !root.is_dir() {
        return Cgroup::Unknown;
    }
    let Some(path) = cgroup_path(proc_text) else { return Cgroup::Unknown };
    let mut limits = Vec::new();
    let mut malformed = false;
    for rel in cgroup_chain(&path) {
        match read_quota(root, &rel, v1) {
            QuotaRead::Limit(quota, period) => limits.push((quota, period)),
            QuotaRead::Unlimited | QuotaRead::Missing => {}
            QuotaRead::Malformed => malformed = true,
        }
    }
    if malformed {
        Cgroup::Unknown
    } else if limits.is_empty() {
        Cgroup::None
    } else {
        Cgroup::Limits(limits)
    }
}

enum QuotaRead {
    Missing,
    Unlimited,
    Malformed,
    Limit(u64, u64),
}

fn read_quota(root: &Path, rel: &str, v1: bool) -> QuotaRead {
    let dir = if rel.is_empty() { root.to_path_buf() } else { root.join(rel) };
    if v1 {
        let quota_path = dir.join("cpu.cfs_quota_us");
        if !quota_path.exists() {
            return QuotaRead::Missing;
        }
        let Some(quota) = read_trim(&quota_path).and_then(|s| s.parse::<i64>().ok()) else {
            return QuotaRead::Malformed;
        };
        if quota < 0 {
            return QuotaRead::Unlimited;
        }
        let Some(period) = read_trim(dir.join("cpu.cfs_period_us")).and_then(|s| s.parse().ok())
        else {
            return QuotaRead::Malformed;
        };
        return QuotaRead::Limit(quota as u64, period);
    }
    let path = dir.join("cpu.max");
    if !path.exists() {
        return QuotaRead::Missing;
    }
    let Some(text) = read_trim(&path) else { return QuotaRead::Malformed };
    let mut parts = text.split_whitespace();
    let quota = parts.next().unwrap_or("");
    let period = parts.next().unwrap_or("");
    if quota == "max" {
        return QuotaRead::Unlimited;
    }
    match (quota.parse::<u64>(), period.parse::<u64>()) {
        (Ok(quota), Ok(period)) => QuotaRead::Limit(quota, period),
        _ => QuotaRead::Malformed,
    }
}

fn cgroup_path(text: &str) -> Option<String> {
    let mut v1 = None;
    for line in text.lines() {
        let mut parts = line.splitn(3, ':');
        let id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?;
        if id == "0" && controllers.is_empty() {
            return Some(path.to_string());
        }
        if controllers.split(',').any(|c| c == "cpu") {
            v1 = Some(path.to_string());
        }
    }
    v1
}

/// Root first, leaf last. `/` is the empty relative path.
fn cgroup_chain(path: &str) -> Vec<String> {
    let path = path.trim().trim_end_matches('/');
    if path.is_empty() || path == "/" {
        return vec![String::new()];
    }
    let mut acc = vec![String::new()];
    let mut built = String::new();
    for seg in path.trim_start_matches('/').split('/') {
        if seg.is_empty() {
            continue;
        }
        if !built.is_empty() {
            built.push('/');
        }
        built.push_str(seg);
        acc.push(built.clone());
    }
    acc
}

fn read_trim(path: impl AsRef<Path>) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let text = text.trim().to_string();
    (!text.is_empty()).then_some(text)
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn read_u32(path: &str) -> Option<u32> {
    read_trim(path)?.parse().ok()
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn read_u64(path: &str) -> Option<u64> {
    read_trim(path)?.parse().ok()
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn read_cpu_list(path: &str) -> Option<Vec<usize>> {
    let text = read_trim(path)?;
    let mut out = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((lo, hi)) = part.split_once('-') {
            let lo: usize = lo.trim().parse().ok()?;
            let hi: usize = hi.trim().parse().ok()?;
            if hi < lo || hi - lo > 4096 {
                return None;
            }
            out.extend(lo..=hi);
        } else {
            out.push(part.parse().ok()?);
        }
    }
    Some(out)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn sysctl_u64(name: &str) -> Option<u64> {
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
    (rc == 0).then_some(val)
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn sysctl_string(name: &str) -> Option<String> {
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
    let mut buf = vec![0u8; 256];
    let mut len = buf.len();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr() as *mut c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return None;
    }
    let n = len.min(buf.len());
    let end = buf[..n].iter().position(|&b| b == 0).unwrap_or(n);
    let text = std::str::from_utf8(&buf[..end]).ok()?.trim().to_string();
    (!text.is_empty()).then_some(text)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::super::identity::Cgroup;
    use super::super::identity::MachineId;
    use super::*;

    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "linux", target_os = "android"))]
    #[test]
    fn this_host_has_the_inputs_the_key_needs() {
        let id = MachineId::detect().expect("this host produces a wisdom identity");
        assert_eq!(id.fingerprint().len(), 16);
        assert_eq!(id.arch, std::env::consts::ARCH);
        assert!(!id.kernel.is_empty());
        assert!(!id.cpu.is_empty());
        assert!(!id.cpu_name.is_empty());
        assert!(!id.profiles.is_empty());
        assert!(id.profiles.iter().all(|p| p.count > 0));
        assert!(id.isa.split(',').any(|name| !name.is_empty()));
        let _ = id.cache.llc;
        assert_eq!(MachineId::detect().unwrap().canonical_bytes(), id.canonical_bytes());
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        assert!(matches!(id.cgroup, Cgroup::Absent));
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert!(!matches!(id.cgroup, Cgroup::Absent));
    }

    #[test]
    fn arm_and_x86_cpuinfo_keep_a_stable_id() {
        let arm = "\
processor : 0
CPU implementer : 0x61
CPU variant : 0x0
CPU part : 0xd81
CPU revision : 1
";
        let (ident, _) = cpu_ident_from(arm).unwrap();
        assert_eq!(ident, "implementer=0x61,part=0xd81,variant=0x0,revision=1");
        let x86 = "\
vendor_id : GenuineIntel
cpu family : 6
model : 183
model name : Example
stepping : 1
";
        let (ident, name) = cpu_ident_from(x86).unwrap();
        assert_eq!(ident, "vendor=GenuineIntel,family=6,model=183,stepping=1");
        assert_eq!(name, "Example");
    }

    #[test]
    fn a_different_cgroup_period_is_a_different_machine() {
        let dir = std::env::temp_dir().join(format!("tract-wisdom-cgroup-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("leaf")).unwrap();
        let write = |period: &str| {
            fs::write(dir.join("leaf/cpu.max"), format!("100000 {period}\n")).unwrap();
            cgroup_from("0::/leaf\n", &dir, false)
        };
        let short = write("100000");
        let long = write("200000");
        assert_eq!(short, Cgroup::Limits(vec![(100_000, 100_000)]));
        assert_eq!(long, Cgroup::Limits(vec![(100_000, 200_000)]));
        assert_ne!(short, long);
        let mut base = MachineId::detect().unwrap();
        base.cgroup = short;
        let mut other = base.clone();
        other.cgroup = long;
        assert_ne!(base.fingerprint(), other.fingerprint());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unlimited_and_unreadable_cgroups_differ() {
        let dir =
            std::env::temp_dir().join(format!("tract-wisdom-cgroup-none-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("cpu.max"), "max 100000\n").unwrap();
        assert_eq!(cgroup_from("0::/\n", &dir, false), Cgroup::None);
        fs::write(dir.join("cpu.max"), "nope\n").unwrap();
        assert_eq!(cgroup_from("0::/\n", &dir, false), Cgroup::Unknown);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn changing_affinity_changes_the_fingerprint() {
        unsafe extern "C" {
            fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u8) -> i32;
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
        }
        const BYTES: usize = 128;
        let mut saved = [0u8; BYTES];
        if unsafe { sched_getaffinity(0, BYTES, saved.as_mut_ptr()) } != 0 {
            return;
        }
        struct Restore([u8; BYTES]);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe extern "C" {
                    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
                }
                unsafe {
                    sched_setaffinity(0, BYTES, self.0.as_ptr());
                }
            }
        }
        let saved = Restore(saved);
        let cpus: Vec<usize> =
            (0..BYTES * 8).filter(|&cpu| saved.0[cpu / 8] & (1u8 << (cpu % 8)) != 0).collect();
        if cpus.len() < 2 {
            return;
        }
        let before = MachineId::detect().unwrap().fingerprint();
        let mut one = [0u8; BYTES];
        let cpu = cpus[0];
        one[cpu / 8] |= 1u8 << (cpu % 8);
        assert_eq!(unsafe { sched_setaffinity(0, BYTES, one.as_ptr()) }, 0);
        let after = MachineId::detect().unwrap().fingerprint();
        assert_ne!(before, after);
    }
}
