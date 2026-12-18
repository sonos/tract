//! Launch and streaming probes. Inference does not call this module.
//!
//! A battery supply refuses the whole run before any sample or write.

/// (Q3 − Q1) / median above this omits the field. The design's pilot hypothesis.
const SPREAD_LIMIT: f64 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Stats {
    pub median: f64,
    pub spread: f64,
}

/// Median and (Q3 − Q1) / median. Non-finite and non-positive samples are dropped.
fn summarize(values: &[f64]) -> Option<Stats> {
    let mut kept: Vec<f64> = values.iter().copied().filter(|n| n.is_finite() && *n > 0.0).collect();
    if kept.is_empty() {
        return None;
    }
    kept.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = quantile(&kept, 0.5);
    if median <= 0.0 {
        return None;
    }
    let spread = (quantile(&kept, 0.75) - quantile(&kept, 0.25)) / median;
    Some(Stats { median, spread })
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let x = p * (sorted.len() - 1) as f64;
    let lo = x.floor() as usize;
    let hi = x.ceil() as usize;
    let t = x - lo as f64;
    sorted[lo] * (1.0 - t) + sorted[hi] * t
}

fn gate(stats: Stats, min: f64, max: f64) -> Option<f64> {
    if stats.spread <= SPREAD_LIMIT && stats.median >= min && stats.median <= max {
        Some(stats.median)
    } else {
        None
    }
}

/// Median of samples that stay inside the spread limit and the accepted range.
pub fn accepted_sample(values: &[f64], min: f64, max: f64) -> Option<f64> {
    gate(summarize(values)?, min, max)
}

/// Power source of this process. Calibration refuses [`Power::Battery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Power {
    Ac,
    Battery,
    /// No battery was found, or the supply could not be read.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorKind {
    Rayon,
    Spin,
}

/// `1,4,8` in canonical decimals. Leading zeros, duplicates, and zero are rejected.
pub fn parse_width_list(text: &str) -> Option<Vec<usize>> {
    if text.trim().is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() || (part.len() > 1 && part.starts_with('0')) {
            return None;
        }
        let n: usize = part.parse().ok()?;
        if n == 0 || out.contains(&n) {
            return None;
        }
        out.push(n);
    }
    Some(out)
}

/// `1`, powers of two below the machine, the performance-core count, and every core.
pub fn default_widths() -> Vec<usize> {
    let physical = crate::topology::topology().map(|t| t.physical_cpus()).unwrap_or(1).max(1);
    let perf = crate::topology::topology()
        .and_then(|t| t.performance())
        .map(|level| level.physical_cpus)
        .unwrap_or(physical)
        .max(1);
    let mut widths = vec![1usize];
    let mut power = 2usize;
    while power < physical {
        widths.push(power);
        power = power.saturating_mul(2);
    }
    if !widths.contains(&perf) {
        widths.push(perf);
    }
    if !widths.contains(&physical) {
        widths.push(physical);
    }
    widths.sort_unstable();
    widths.dedup();
    widths
}

#[cfg_attr(not(any(target_os = "macos", target_os = "ios")), allow(dead_code))]
fn power_from_pmset(text: &str) -> Power {
    let first = text.lines().next().unwrap_or("");
    if first.contains("Battery Power") {
        Power::Battery
    } else if first.contains("AC Power") {
        Power::Ac
    } else {
        Power::Unknown
    }
}

/// `(type, status)` pairs from sysfs. A discharging battery refuses calibration.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn power_from_supplies(supplies: &[(&str, &str)]) -> Power {
    let mut saw_battery = false;
    let mut discharging = false;
    for (kind, status) in supplies {
        if kind.eq_ignore_ascii_case("Battery") {
            saw_battery = true;
            if status.eq_ignore_ascii_case("Discharging") {
                discharging = true;
            }
        }
    }
    if discharging {
        Power::Battery
    } else if saw_battery {
        Power::Ac
    } else {
        Power::Unknown
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn current_power() -> Power {
    pmset_text().map(|text| power_from_pmset(&text)).unwrap_or(Power::Unknown)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn current_power() -> Power {
    power_from_sysfs()
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
pub fn current_power() -> Power {
    Power::Unknown
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn pmset_text() -> Option<String> {
    let out = std::process::Command::new("pmset").args(["-g", "batt"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn power_from_sysfs() -> Power {
    let root = std::path::Path::new("/sys/class/power_supply");
    let Ok(entries) = std::fs::read_dir(root) else {
        return Power::Unknown;
    };
    let mut pairs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let kind = std::fs::read_to_string(path.join("type")).unwrap_or_default();
        let status = std::fs::read_to_string(path.join("status")).unwrap_or_default();
        pairs.push((kind.trim().to_string(), status.trim().to_string()));
    }
    let borrowed: Vec<(&str, &str)> = pairs.iter().map(|(k, s)| (k.as_str(), s.as_str())).collect();
    power_from_supplies(&borrowed)
}

#[cfg(test)]
mod tests {
    use super::gate;
    use super::power_from_pmset;
    use super::power_from_supplies;
    use super::summarize;
    use super::*;

    #[test]
    fn median_and_spread_use_the_middle_half() {
        let stats = summarize(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).unwrap();
        assert_eq!(stats.median, 4.0);
        assert!((stats.spread - 0.75).abs() < 1e-9);
        assert!(summarize(&[f64::NAN, 0.0, -1.0]).is_none());
        let flat = summarize(&[10.0, 10.0, 10.0, 10.0]).unwrap();
        assert_eq!(flat.spread, 0.0);
        assert_eq!(gate(flat, 1.0, 50_000_000.0), Some(10.0));
        assert!(gate(stats, 1.0, 50_000_000.0).is_none());
        assert_eq!(accepted_sample(&[10.0, 10.0, 10.0, 10.0], 1.0, 50_000_000.0), Some(10.0));
    }

    #[test]
    fn width_list_rejects_padding_and_duplicates() {
        assert_eq!(parse_width_list("1,4,8"), Some(vec![1, 4, 8]));
        assert_eq!(parse_width_list("01"), None);
        assert_eq!(parse_width_list("0"), None);
        assert_eq!(parse_width_list("4,4"), None);
        assert_eq!(parse_width_list(""), None);
    }

    #[test]
    fn default_grid_includes_one_and_stays_sorted() {
        let widths = default_widths();
        assert_eq!(widths.first().copied(), Some(1));
        let mut sorted = widths.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(widths, sorted);
    }

    #[test]
    fn power_text_distinguishes_battery_from_ac() {
        assert_eq!(power_from_pmset("Now drawing from 'Battery Power'\n"), Power::Battery);
        assert_eq!(
            power_from_pmset("Now drawing from 'AC Power'\n -InternalBattery 100%; charging\n"),
            Power::Ac
        );
        assert_eq!(power_from_supplies(&[("Battery", "Discharging")]), Power::Battery);
        assert_eq!(power_from_supplies(&[("Battery", "Charging")]), Power::Ac);
        assert_eq!(power_from_supplies(&[("Mains", "online")]), Power::Unknown);
    }
}
