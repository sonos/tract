//! Launch and streaming probes. Inference does not call this module.
//!
//! `launch_ns.hot` is the cost of one region of `t` tasks, not a per-thread delta.
//! `launch_ns.cold` is that region after [`RAYON_COLD_IDLE`]; worker park state is
//! not visible, so cold means "after this wait". A battery supply refuses the
//! whole run before any sample or write.

use std::time::Duration;
#[cfg(feature = "multithread-mm")]
use std::time::Instant;

use super::file::StoreError;
#[cfg(feature = "multithread-mm")]
use super::file::Wisdom;
#[cfg(feature = "multithread-mm")]
use super::file::load;
use super::file::store;
#[cfg(feature = "multithread-mm")]
use super::format::EPOCH_ZERO;
use super::format::SectionUpdate;
use super::identity::DetectError;
use super::identity::MachineId;

/// Repetitions per field for an automatic attempt. The design's pilot hypothesis.
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
pub(crate) const REPEATS: usize = 7;

/// Repetitions per field for `tract wisdom calibrate`.
///
/// Seven samples left a 4-thread hot launch at spread 0.253, just over the
/// 0.25 cutoff, so the explicit run takes more of them.
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
pub const EXPLICIT_REPEATS: usize = 31;

/// Wait before each cold sample. Cold is defined as "after this idle".
/// The design's pilot hypothesis, not an acceptance freeze.
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const RAYON_COLD_IDLE: Duration = Duration::from_millis(20);

/// Regions averaged into one automatic hot-launch sample.
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
pub(crate) const HOT_REGIONS: usize = 64;

/// Regions averaged into one explicit hot-launch sample.
///
/// Sixty-four regions were still noisy enough to drop every hot launch on this
/// machine. A longer average is what the explicit command times.
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
pub const EXPLICIT_HOT_REGIONS: usize = 4096;

#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const STREAM_MIN_NS: f64 = 1e-4;
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const STREAM_MAX_NS: f64 = 100.0;
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const DRAM_STEP: f64 = 1.5;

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

/// DRAM ns/byte when the big buffer is slower than the in-cache control by [`DRAM_STEP`].
pub fn dram_from_pair(cache_ns_per_byte: f64, big_ns_per_byte: f64) -> Option<f64> {
    if cache_ns_per_byte > 0.0 && big_ns_per_byte >= cache_ns_per_byte * DRAM_STEP {
        Some(big_ns_per_byte)
    } else {
        None
    }
}

/// Median stream cost when the samples stay inside the spread limit and range.
pub fn accepted_stream(samples: &[f64]) -> Option<f64> {
    accepted_sample(samples, STREAM_MIN_NS, STREAM_MAX_NS)
}

/// Hot and cold launch samples for one rayon width. Does not write the cache.
#[cfg(feature = "multithread-mm")]
pub fn sample_launch(
    threads: usize,
    repeats: usize,
    hot_regions: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    if threads == 0 {
        return None;
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()?;
    let slots: Vec<AtomicU64> = (0..threads).map(|_| AtomicU64::new(0)).collect();
    let mut generation = 1u64;
    let mut once = |idle: bool| -> Option<f64> {
        if idle {
            std::thread::sleep(RAYON_COLD_IDLE);
        }
        let reps = if idle { 1 } else { hot_regions.max(1) };
        let mut ns = 0.0;
        for _ in 0..reps {
            generation = generation.wrapping_add(1);
            let generation = generation;
            let start = Instant::now();
            pool.scope(|scope| {
                for slot in &slots {
                    scope.spawn(move |_| {
                        slot.store(generation, Ordering::Release);
                    });
                }
            });
            ns += start.elapsed().as_secs_f64() * 1e9;
            if slots.iter().any(|slot| slot.load(Ordering::Acquire) != generation) {
                return None;
            }
        }
        Some(ns / reps as f64)
    };
    let _ = once(false);
    let mut hot = Vec::new();
    let mut cold = Vec::new();
    for _ in 0..repeats {
        if let Some(sample) = once(false) {
            hot.push(sample);
        }
        if let Some(sample) = once(true) {
            cold.push(sample);
        }
    }
    Some((hot, cold))
}

/// Streaming samples in ns/byte for one buffer. Does not write the cache.
#[cfg(feature = "multithread-mm")]
pub fn sample_stream(threads: usize, bytes: u64, repeats: usize) -> Option<Vec<f64>> {
    if threads == 0 || bytes < 4096 {
        return None;
    }
    let bytes = bytes.min(64 * 1024 * 1024) as usize;
    let mut buf = vec![1u8; bytes];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()?;
    let mut samples = Vec::new();
    for _ in 0..repeats {
        let ns = time_stream(&pool, threads, &mut buf);
        samples.push(ns / (2.0 * bytes as f64));
    }
    Some(samples)
}

/// Steady-state L2 time at one thread divided by the time at `threads`.
/// Does not write the cache. One thread has no ratio.
#[cfg(feature = "multithread-mm")]
pub fn sample_scaling(threads: usize, repeats: usize) -> Option<Vec<f64>> {
    if threads < 2 {
        return None;
    }
    let bytes = cache_bytes(|c| c.l2) / 2;
    if bytes < 4096 {
        return None;
    }
    let bytes = (bytes as usize).min(64 * 1024 * 1024);
    let mut buf = vec![1u8; bytes];
    let parallel = rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()?;
    let single = rayon::ThreadPoolBuilder::new().num_threads(1).build().ok()?;
    let _ = time_stream(&single, 1, &mut buf);
    let _ = time_stream(&parallel, threads, &mut buf);
    let mut samples = Vec::new();
    for _ in 0..repeats {
        let one = time_stream(&single, 1, &mut buf);
        let many = time_stream(&parallel, threads, &mut buf);
        if one.is_finite() && many.is_finite() && many > 0.0 {
            samples.push(one / many);
        }
    }
    Some(samples)
}

/// Median scaling when the samples stay inside the spread limit and show a speedup.
/// The stored ratio is capped at the thread count.
pub fn accepted_scaling(samples: &[f64], threads: usize) -> Option<f64> {
    let stats = summarize(samples)?;
    if stats.spread <= SPREAD_LIMIT && stats.median > 1.0 {
        Some(stats.median.min(threads as f64))
    } else {
        None
    }
}

#[cfg(feature = "multithread-mm")]
fn time_stream(pool: &rayon::ThreadPool, threads: usize, buf: &mut [u8]) -> f64 {
    use rayon::prelude::*;
    let mut once = || {
        pool.install(|| {
            let chunk = (buf.len() / threads).max(1);
            buf.par_chunks_mut(chunk).for_each(touch);
        });
    };
    let start = Instant::now();
    once();
    let one = start.elapsed();
    let reps = (Duration::from_millis(2).as_nanos() / one.as_nanos().max(1)).clamp(1, 1000);
    let start = Instant::now();
    for _ in 0..reps {
        once();
    }
    start.elapsed().as_secs_f64() * 1e9 / reps as f64
}

#[cfg(feature = "multithread-mm")]
fn touch(buf: &mut [u8]) {
    let mut acc = 0u64;
    for byte in buf.iter_mut() {
        *byte = byte.wrapping_add(1);
        acc = acc.wrapping_add(*byte as u64);
    }
    std::hint::black_box(acc);
}

/// Whole explicit calibration. Exceeding it publishes nothing and writes no rejection.
/// An automatic attempt uses a shorter limit on the request.
pub const CALIBRATE_BUDGET: Duration = Duration::from_secs(120);

#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const LAUNCH_MIN_NS: f64 = 20.0;
#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
const LAUNCH_MAX_NS: f64 = 50_000_000.0;

#[derive(Clone, Debug, PartialEq)]
pub struct CalibrateRequest {
    pub kind: ExecutorKind,
    pub widths: Vec<usize>,
    pub force: bool,
    pub power: Power,
    /// Stop and publish nothing once this much time has passed.
    pub budget: Duration,
    /// When false, `machine.params` is not measured. Explicit calibrate sets this.
    /// An automatic attempt sets it only for a section it has just claimed.
    pub include_machine: bool,
    /// Samples kept for the spread of each field.
    pub repeats: usize,
    /// Regions averaged into one hot-launch sample. Cold still times one region.
    pub hot_regions: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldNote {
    pub section: String,
    pub key: String,
    pub value: Option<f64>,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibrateReport {
    pub fingerprint: String,
    pub stored: bool,
    pub elapsed: Duration,
    pub peak_bytes: usize,
    pub notes: Vec<FieldNote>,
}

#[derive(Debug, PartialEq)]
pub enum ProbeError {
    Battery,
    Widths,
    /// This binary has no spin-pool executor.
    NoSpin,
    /// Rayon pools were not compiled in.
    NoPool,
    Identity(DetectError),
    Changed,
    Budget,
    Store(StoreError),
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProbeError::Battery => f.write_str("wisdom calibration is refused on battery"),
            ProbeError::Widths => f.write_str("wisdom calibration needs at least one thread count"),
            ProbeError::NoSpin => {
                f.write_str("this build has no spin pool; calibrate rayon instead")
            }
            ProbeError::NoPool => f.write_str("tract is compiled without multithread support"),
            ProbeError::Identity(err) => write!(f, "{err}"),
            ProbeError::Changed => {
                f.write_str("machine identity changed during calibration; nothing was stored")
            }
            ProbeError::Budget => {
                f.write_str("wisdom calibration ran out of time; nothing was stored")
            }
            ProbeError::Store(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ProbeError {}

/// Measure and, when the samples pass, store them. A battery, a spin request,
/// or a budget overrun writes nothing. The limit is [`CalibrateRequest::budget`].
pub fn calibrate(request: CalibrateRequest) -> Result<CalibrateReport, ProbeError> {
    if request.power == Power::Battery {
        return Err(ProbeError::Battery);
    }
    if request.kind == ExecutorKind::Spin {
        return Err(ProbeError::NoSpin);
    }
    if request.widths.contains(&0) || (request.widths.is_empty() && !request.include_machine) {
        return Err(ProbeError::Widths);
    }
    #[cfg(feature = "multithread-mm")]
    {
        calibrate_rayon(request)
    }
    #[cfg(not(feature = "multithread-mm"))]
    {
        let _ = request;
        Err(ProbeError::NoPool)
    }
}

#[cfg_attr(not(feature = "multithread-mm"), allow(dead_code))]
pub(crate) fn commit_updates(
    start: &MachineId,
    end: &MachineId,
    epoch: &str,
    updates: &[SectionUpdate],
) -> Result<(), ProbeError> {
    if start.canonical_bytes() != end.canonical_bytes() {
        return Err(ProbeError::Changed);
    }
    if updates.is_empty() {
        return Ok(());
    }
    store(start, epoch, updates, Duration::from_millis(500)).map_err(ProbeError::Store)
}

#[cfg(feature = "multithread-mm")]
fn usable(doc: &Wisdom, section: &str, keys: &[&str]) -> bool {
    keys.iter().any(|key| doc.measure(section, key).is_some())
}

#[cfg(feature = "multithread-mm")]
fn rayon_section(threads: usize) -> String {
    format!("executor.rayon.{threads}")
}

#[cfg(feature = "multithread-mm")]
fn note(section: &str, key: &str, value: Option<f64>, detail: &str) -> FieldNote {
    FieldNote {
        section: section.to_string(),
        key: key.to_string(),
        value,
        detail: detail.to_string(),
    }
}

#[cfg(feature = "multithread-mm")]
fn budget(started: &Instant, limit: Duration) -> Result<(), ProbeError> {
    if started.elapsed() > limit { Err(ProbeError::Budget) } else { Ok(()) }
}

#[cfg(feature = "multithread-mm")]
fn cache_bytes(pick: impl FnOnce(&crate::cache::CacheInfo) -> usize) -> u64 {
    pick(&crate::cache::cache_info()) as u64
}

#[cfg(feature = "multithread-mm")]
fn section_update(name: &str, values: &[(String, f64)], spreads: &[f64]) -> SectionUpdate {
    let spread = spreads.iter().copied().filter(|n| n.is_finite()).reduce(f64::max);
    SectionUpdate {
        name: name.to_string(),
        rejected: false,
        spread,
        values: values.to_vec(),
        texts: Vec::new(),
    }
}

#[cfg(feature = "multithread-mm")]
fn push_accepted(
    values: &mut Vec<(String, f64)>,
    notes: &mut Vec<FieldNote>,
    section: &str,
    key: &str,
    sample: Option<f64>,
) {
    if let Some(value) = sample {
        values.push((key.to_string(), value));
        notes.push(note(section, key, Some(value), "accepted"));
    } else {
        notes.push(note(section, key, None, "omitted"));
    }
}

#[cfg(feature = "multithread-mm")]
fn calibrate_rayon(request: CalibrateRequest) -> Result<CalibrateReport, ProbeError> {
    let started = Instant::now();
    let mut peak_bytes = 0usize;
    let start_id = MachineId::detect().map_err(ProbeError::Identity)?;
    let existing = load(&start_id).map_err(StoreError::Load).map_err(ProbeError::Store)?;
    let epoch =
        existing.as_ref().map(|doc| doc.epoch.clone()).unwrap_or_else(|| EPOCH_ZERO.to_string());
    let mut notes = Vec::new();
    let mut updates = Vec::new();

    if request.include_machine {
        let mut machine_values = Vec::new();
        let machine_kept = existing.as_ref().is_some_and(|doc| {
            !request.force
                && usable(
                    doc,
                    "machine.params",
                    &["stream_ns_per_byte.l2", "stream_ns_per_byte.llc"],
                )
        });
        if machine_kept {
            notes.push(note("machine.params", "", None, "kept"));
        } else {
            budget(&started, request.budget)?;
            let l2 = cache_bytes(|c| c.l2);
            peak_bytes = peak_bytes.max(l2.min(64 * 1024 * 1024) as usize);
            let l2_sample = sample_stream(1, l2 / 2, request.repeats)
                .and_then(|samples| accepted_stream(&samples));
            budget(&started, request.budget)?;
            push_accepted(
                &mut machine_values,
                &mut notes,
                "machine.params",
                "stream_ns_per_byte.l2",
                l2_sample,
            );
            let llc = cache_bytes(|c| c.l3);
            if llc == 0 {
                notes.push(note("machine.params", "stream_ns_per_byte.llc", None, "llc unknown"));
            } else {
                budget(&started, request.budget)?;
                peak_bytes = peak_bytes.max((llc / 2).min(64 * 1024 * 1024) as usize);
                let llc_sample = sample_stream(1, llc / 2, request.repeats)
                    .and_then(|samples| accepted_stream(&samples));
                budget(&started, request.budget)?;
                push_accepted(
                    &mut machine_values,
                    &mut notes,
                    "machine.params",
                    "stream_ns_per_byte.llc",
                    llc_sample,
                );
            }
        }
        if !machine_values.is_empty() {
            updates.push(section_update("machine.params", &machine_values, &[]));
        }
    }

    for threads in &request.widths {
        let section = rayon_section(*threads);
        if existing.as_ref().is_some_and(|doc| {
            !request.force
                && usable(
                    doc,
                    &section,
                    &["launch_ns.hot", "launch_ns.cold", "stream_ns_per_byte.dram", "scaling"],
                )
        }) {
            notes.push(note(&section, "", None, "kept"));
            continue;
        }
        budget(&started, request.budget)?;
        let Some((hot, cold)) = sample_launch(*threads, request.repeats, request.hot_regions)
        else {
            return Err(ProbeError::NoPool);
        };
        budget(&started, request.budget)?;
        let mut values = Vec::new();
        push_accepted(
            &mut values,
            &mut notes,
            &section,
            "launch_ns.hot",
            accepted_sample(&hot, LAUNCH_MIN_NS, LAUNCH_MAX_NS),
        );
        push_accepted(
            &mut values,
            &mut notes,
            &section,
            "launch_ns.cold",
            accepted_sample(&cold, LAUNCH_MIN_NS, LAUNCH_MAX_NS),
        );
        budget(&started, request.budget)?;
        if *threads < 2 {
            notes.push(note(&section, "scaling", None, "one thread"));
        } else {
            let scaling = sample_scaling(*threads, request.repeats)
                .and_then(|samples| accepted_scaling(&samples, *threads));
            budget(&started, request.budget)?;
            push_accepted(&mut values, &mut notes, &section, "scaling", scaling);
        }
        budget(&started, request.budget)?;
        let l2 = cache_bytes(|c| c.l2);
        let llc = cache_bytes(|c| c.l3);
        let cache_bytes_n = if l2 >= 8192 { l2 / 2 } else { 256 * 1024 };
        let big = if llc > 0 {
            (llc.saturating_mul(4)).clamp(8 * 1024 * 1024, 64 * 1024 * 1024)
        } else {
            32 * 1024 * 1024
        };
        peak_bytes = peak_bytes.max(big.min(64 * 1024 * 1024) as usize);
        let cache = sample_stream(*threads, cache_bytes_n, request.repeats)
            .and_then(|s| accepted_stream(&s));
        budget(&started, request.budget)?;
        let large = sample_stream(*threads, big, request.repeats).and_then(|s| accepted_stream(&s));
        budget(&started, request.budget)?;
        match (cache, large) {
            (Some(cache), Some(large)) if dram_from_pair(cache, large).is_some() => {
                push_accepted(
                    &mut values,
                    &mut notes,
                    &section,
                    "stream_ns_per_byte.dram",
                    Some(large),
                );
            }
            _ => notes.push(note(&section, "stream_ns_per_byte.dram", None, "no cache transition")),
        }
        if !values.is_empty() {
            updates.push(section_update(&section, &values, &[]));
        }
    }

    budget(&started, request.budget)?;
    let end_id = MachineId::detect().map_err(ProbeError::Identity)?;
    let stored = !updates.is_empty();
    commit_updates(&start_id, &end_id, &epoch, &updates)?;
    Ok(CalibrateReport {
        fingerprint: start_id.fingerprint(),
        stored,
        elapsed: started.elapsed(),
        peak_bytes,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::super::file::load;
    use super::super::format::EPOCH_ZERO;
    use super::super::format::SectionUpdate;
    use super::super::identity::MachineId;
    use super::commit_updates;
    use super::dram_from_pair;
    use super::gate;
    use super::power_from_pmset;
    use super::power_from_supplies;
    use super::summarize;
    #[cfg(feature = "multithread-mm")]
    use super::time_stream;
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
    fn dram_needs_a_step_above_the_cache_control() {
        assert_eq!(dram_from_pair(0.01, 0.02), Some(0.02));
        assert_eq!(dram_from_pair(0.01, 0.012), None);
    }

    #[test]
    fn scaling_needs_a_speedup_and_caps_at_the_thread_count() {
        assert_eq!(accepted_scaling(&[2.0, 2.0, 2.0, 2.0], 4), Some(2.0));
        assert_eq!(accepted_scaling(&[8.0, 8.0, 8.0, 8.0], 4), Some(4.0));
        assert_eq!(accepted_scaling(&[1.0, 1.0, 1.0, 1.0], 4), None);
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn stream_probe_writes_every_byte() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut buf = vec![1u8; 4096];
        let ns = time_stream(&pool, 1, &mut buf);
        assert!(ns.is_finite() && ns > 0.0);
        assert!(buf.iter().all(|byte| *byte != 1));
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

    #[test]
    fn spin_and_bad_widths_write_nothing() {
        let spin = calibrate(CalibrateRequest {
            kind: ExecutorKind::Spin,
            widths: vec![1],
            force: true,
            power: Power::Unknown,
            budget: CALIBRATE_BUDGET,
            include_machine: true,
            repeats: REPEATS,
            hot_regions: HOT_REGIONS,
        });
        assert_eq!(spin, Err(ProbeError::NoSpin));
        let empty = calibrate(CalibrateRequest {
            kind: ExecutorKind::Rayon,
            widths: vec![],
            force: true,
            power: Power::Ac,
            budget: CALIBRATE_BUDGET,
            include_machine: false,
            repeats: REPEATS,
            hot_regions: HOT_REGIONS,
        });
        assert_eq!(empty, Err(ProbeError::Widths));
        let zero = calibrate(CalibrateRequest {
            kind: ExecutorKind::Rayon,
            widths: vec![0],
            force: true,
            power: Power::Ac,
            budget: CALIBRATE_BUDGET,
            include_machine: true,
            repeats: REPEATS,
            hot_regions: HOT_REGIONS,
        });
        assert_eq!(zero, Err(ProbeError::Widths));
    }

    #[cfg(not(feature = "multithread-mm"))]
    #[test]
    fn rayon_without_a_pool_writes_nothing() {
        let err = calibrate(CalibrateRequest {
            kind: ExecutorKind::Rayon,
            widths: vec![1],
            force: true,
            power: Power::Unknown,
            budget: CALIBRATE_BUDGET,
            include_machine: true,
            repeats: REPEATS,
            hot_regions: HOT_REGIONS,
        });
        assert_eq!(err, Err(ProbeError::NoPool));
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn an_elapsed_limit_is_a_budget_error_before_any_sample() {
        let started =
            std::time::Instant::now().checked_sub(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(
            super::budget(&started, std::time::Duration::from_secs(2)),
            Err(ProbeError::Budget)
        );
        assert!(super::budget(&std::time::Instant::now(), CALIBRATE_BUDGET).is_ok());
    }

    #[test]
    fn battery_writes_nothing() {
        let root = temp_dir();
        scoped(&root, || {
            let err = calibrate(CalibrateRequest {
                kind: ExecutorKind::Rayon,
                widths: vec![1],
                force: true,
                power: Power::Battery,
                budget: CALIBRATE_BUDGET,
                include_machine: true,
                repeats: REPEATS,
                hot_regions: HOT_REGIONS,
            });
            assert_eq!(err, Err(ProbeError::Battery));
            assert!(root.read_dir().unwrap().next().is_none());
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_changed_identity_does_not_store() {
        let root = temp_dir();
        scoped(&root, || {
            let id = MachineId::detect().expect("host");
            let mut other = id.clone();
            other.kernel.push('x');
            let update = SectionUpdate {
                name: "executor.rayon.1".to_string(),
                rejected: false,
                spread: Some(0.01),
                values: vec![("launch_ns.hot".to_string(), 1000.0)],
                texts: Vec::new(),
            };
            assert_eq!(
                commit_updates(&id, &other, EPOCH_ZERO, std::slice::from_ref(&update)),
                Err(ProbeError::Changed)
            );
            assert!(load(&id).unwrap().is_none());
            commit_updates(&id, &id, EPOCH_ZERO, std::slice::from_ref(&update)).unwrap();
            let doc = load(&id).unwrap().unwrap();
            assert_eq!(doc.measure("executor.rayon.1", "launch_ns.hot"), Some(1000.0));
            let view = doc
                .sections()
                .into_iter()
                .find(|section| section.name == "executor.rayon.1")
                .unwrap();
            assert_eq!(view.values, vec![("launch_ns.hot".to_string(), Some(1000.0))]);
            assert!(!view.rejected);
            assert!(!view.unavailable);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    fn temp_dir() -> PathBuf {
        use std::sync::atomic::AtomicU64;
        use std::sync::atomic::Ordering;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tract-wisdom-probe-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn scoped(path: &std::path::Path, body: impl FnOnce()) {
        let scope =
            tract_data::knobs::KnobScope::for_tests([("TRACT_WISDOM_DIR", path.to_str().unwrap())])
                .unwrap();
        scope.enter(body);
    }
}
