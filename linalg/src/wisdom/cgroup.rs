//! CPU quota that is part of the machine key. A different period is a
//! different machine. Missing, unlimited, and unreadable quotas stay distinct.

use std::fs;
use std::path::Path;

use super::identity::Cgroup;

/// Quota applied to this process. Absent on platforms without cgroups.
pub fn current() -> Cgroup {
    current_quota()
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn current_quota() -> Cgroup {
    Cgroup::Absent
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn current_quota() -> Cgroup {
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

#[cfg(test)]
mod tests {
    use std::fs;

    use super::super::identity::Cgroup;
    use super::cgroup_from;

    #[test]
    fn a_different_cgroup_period_is_a_different_quota() {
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
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn this_process_reports_a_quota_state() {
        let state = super::current();
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        assert_eq!(state, Cgroup::Absent);
        #[cfg(any(target_os = "linux", target_os = "android"))]
        assert_ne!(state, Cgroup::Absent);
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "linux",
            target_os = "android"
        )))]
        assert_eq!(state, Cgroup::Absent);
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
}
