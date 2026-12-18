//! One automatic calibration attempt when a private rayon pool is created.
//!
//! `TRACT_WISDOM_AUTO` defaults off, so pool creation does not calibrate.
//! `TRACT_DISABLE_WISDOM` suppresses the attempt. A rejection is left alone
//! unless `TRACT_WISDOM_RECALIBRATE` is also set. Each section is claimed once
//! per process and epoch, and the claim is recorded before the file lock.
//! The two-second cap is the design's hypothesis, not a measured freeze.
//! Threading thresholds are not read or written here.

use std::collections::HashSet;
use std::sync::LazyLock;
use std::sync::Mutex;
use std::time::Duration;

use super::enabled;
use super::file::Wisdom;
use super::file::load;
use super::format::EPOCH_ZERO;
use super::identity::MachineId;
use super::probes::CalibrateRequest;
use super::probes::ExecutorKind;
use super::probes::HOT_REGIONS;
use super::probes::Power;
use super::probes::REPEATS;
use super::probes::calibrate;
use super::probes::current_power;

/// Automatic attempt cap. The design's pilot hypothesis, not an acceptance freeze.
const AUTO_BUDGET: Duration = Duration::from_secs(2);

const MACHINE: &str = "machine.params";
const MACHINE_KEYS: &[&str] = &["stream_ns_per_byte.l2", "stream_ns_per_byte.llc"];
const EXECUTOR_KEYS: &[&str] =
    &["launch_ns.hot", "launch_ns.cold", "stream_ns_per_byte.dram", "scaling"];

/// Sections this pool should try. A missing file tries both. One usable measure
/// keeps the whole section. A rejection is retried only when `recalibrate` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AutoPlan {
    pub measure_machine: bool,
    pub measure_executor: bool,
}

pub(crate) fn auto_plan(doc: Option<&Wisdom>, threads: usize, recalibrate: bool) -> AutoPlan {
    let executor = format!("executor.rayon.{threads}");
    AutoPlan {
        measure_machine: needs_attempt(doc, MACHINE, MACHINE_KEYS, recalibrate),
        measure_executor: needs_attempt(doc, &executor, EXECUTOR_KEYS, recalibrate),
    }
}

fn needs_attempt(doc: Option<&Wisdom>, section: &str, keys: &[&str], recalibrate: bool) -> bool {
    let Some(doc) = doc else {
        return true;
    };
    if recalibrate {
        return true;
    }
    if doc.section_rejected(section) {
        return false;
    }
    !keys.iter().any(|key| doc.measure(section, key).is_some())
}

static ATTEMPTS: LazyLock<Mutex<HashSet<(String, String)>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

fn attempts() -> std::sync::MutexGuard<'static, HashSet<(String, String)>> {
    ATTEMPTS.lock().unwrap_or_else(|err| err.into_inner())
}

/// `true` the first time this process claims `epoch` + `key`.
pub(crate) fn claim_attempt(epoch: &str, key: &str) -> bool {
    attempts().insert((epoch.to_string(), key.to_string()))
}

#[cfg(test)]
pub(crate) fn reset_attempts() {
    attempts().clear();
}

/// Fill a missing rayon entry for `threads`, when automatic calibration is on.
pub fn consider_auto_rayon(threads: usize) {
    consider_auto_rayon_with_power(threads, current_power());
}

/// Same as [`consider_auto_rayon`], with the power source supplied by the caller.
/// Tests pass [`Power::Battery`] so a missing-section plan cannot time the machine.
pub(crate) fn consider_auto_rayon_with_power(threads: usize, power: Power) {
    if threads == 0 || !crate::knobs::TRACT_WISDOM_AUTO.get() || !enabled() {
        return;
    }
    let Ok(id) = MachineId::detect() else {
        if claim_attempt("unavailable", "identity") {
            log::debug!("wisdom auto skipped: no machine identity");
        }
        return;
    };
    let loaded = match load(&id) {
        Ok(doc) => doc,
        Err(err) => {
            log::debug!("wisdom auto skipped: {err}");
            return;
        }
    };
    let epoch =
        loaded.as_ref().map(|doc| doc.epoch.clone()).unwrap_or_else(|| EPOCH_ZERO.to_string());
    let recalibrate = crate::knobs::TRACT_WISDOM_RECALIBRATE.get();
    let plan = auto_plan(loaded.as_ref(), threads, recalibrate);
    let executor = format!("executor.rayon.{threads}");
    let measure_machine = plan.measure_machine && claim_attempt(&epoch, MACHINE);
    let measure_executor = plan.measure_executor && claim_attempt(&epoch, &executor);
    if !measure_machine && !measure_executor {
        return;
    }
    let widths = if measure_executor { vec![threads] } else { Vec::new() };
    match calibrate(CalibrateRequest {
        kind: ExecutorKind::Rayon,
        widths,
        force: recalibrate,
        power,
        budget: AUTO_BUDGET,
        include_machine: measure_machine,
        repeats: REPEATS,
        hot_regions: HOT_REGIONS,
    }) {
        Ok(report) => log::debug!(
            "wisdom auto executor.rayon.{threads} stored={} elapsed_ms={}",
            report.stored,
            report.elapsed.as_secs_f64() * 1e3
        ),
        Err(err) => log::debug!("wisdom auto executor.rayon.{threads} skipped: {err}"),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use tract_data::knobs::KnobScope;

    use super::super::file::load;
    use super::super::file::store;
    use super::super::format::EPOCH_ZERO;
    use super::super::format::SectionUpdate;
    use super::super::identity::MachineId;
    use super::super::probes::Power;
    use super::auto_plan;
    use super::claim_attempt;
    use super::consider_auto_rayon_with_power;
    use super::reset_attempts;

    static GATE: Mutex<()> = Mutex::new(());

    fn with_attempts(body: impl FnOnce()) {
        let _guard = GATE.lock().unwrap_or_else(|err| err.into_inner());
        reset_attempts();
        body();
    }

    #[test]
    fn a_missing_file_plans_both_sections_and_one_measure_keeps_the_section() {
        assert_eq!(
            auto_plan(None, 4, false),
            super::AutoPlan { measure_machine: true, measure_executor: true }
        );
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_section("machine.params", &[("stream_ns_per_byte.l2", 0.2)]);
            let doc = load(&MachineId::detect().unwrap()).unwrap().unwrap();
            let plan = auto_plan(Some(&doc), 4, false);
            assert!(!plan.measure_machine);
            assert!(plan.measure_executor);
            write_section("executor.rayon.4", &[("launch_ns.hot", 40.0)]);
            let doc = load(&MachineId::detect().unwrap()).unwrap().unwrap();
            assert_eq!(
                auto_plan(Some(&doc), 4, false),
                super::AutoPlan { measure_machine: false, measure_executor: false }
            );
            assert_eq!(
                auto_plan(Some(&doc), 8, false),
                super::AutoPlan { measure_machine: false, measure_executor: true }
            );
            assert_eq!(
                auto_plan(Some(&doc), 4, true),
                super::AutoPlan { measure_machine: true, measure_executor: true }
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_rejection_is_left_alone_unless_recalibrate_is_set() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_rejected("machine.params");
            write_rejected("executor.rayon.2");
            let doc = load(&MachineId::detect().unwrap()).unwrap().unwrap();
            assert_eq!(
                auto_plan(Some(&doc), 2, false),
                super::AutoPlan { measure_machine: false, measure_executor: false }
            );
            assert_eq!(
                auto_plan(Some(&doc), 2, true),
                super::AutoPlan { measure_machine: true, measure_executor: true }
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn one_claim_per_epoch_and_section() {
        with_attempts(|| {
            assert!(claim_attempt("epoch-a", "machine.params"));
            assert!(!claim_attempt("epoch-a", "machine.params"));
            assert!(claim_attempt("epoch-b", "machine.params"));
            assert!(claim_attempt("epoch-a", "executor.rayon.4"));
        });
    }

    #[test]
    fn auto_off_or_disabled_writes_nothing_and_does_not_claim() {
        with_attempts(|| {
            let root = temp_dir();
            scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
                consider_auto_rayon_with_power(4, Power::Battery);
                assert!(root.read_dir().unwrap().next().is_none());
                assert!(claim_attempt(EPOCH_ZERO, "machine.params"));
            });
            reset_attempts();
            scoped(
                &[
                    ("TRACT_WISDOM_DIR", root.to_str().unwrap()),
                    ("TRACT_WISDOM_AUTO", "true"),
                    ("TRACT_DISABLE_WISDOM", "true"),
                ],
                || {
                    consider_auto_rayon_with_power(4, Power::Battery);
                    assert!(root.read_dir().unwrap().next().is_none());
                    assert!(claim_attempt(EPOCH_ZERO, "machine.params"));
                },
            );
            let _ = std::fs::remove_dir_all(&root);
        });
    }

    #[test]
    fn battery_consumes_the_attempt_and_writes_nothing() {
        with_attempts(|| {
            let root = temp_dir();
            scoped(
                &[("TRACT_WISDOM_DIR", root.to_str().unwrap()), ("TRACT_WISDOM_AUTO", "true")],
                || {
                    consider_auto_rayon_with_power(4, Power::Battery);
                    consider_auto_rayon_with_power(4, Power::Battery);
                    assert!(root.read_dir().unwrap().next().is_none());
                    assert!(!claim_attempt(EPOCH_ZERO, "machine.params"));
                    assert!(!claim_attempt(EPOCH_ZERO, "executor.rayon.4"));
                },
            );
            let _ = std::fs::remove_dir_all(&root);
        });
    }

    #[test]
    fn a_usable_entry_is_not_claimed_until_recalibrate() {
        with_attempts(|| {
            let root = temp_dir();
            scoped(
                &[("TRACT_WISDOM_DIR", root.to_str().unwrap()), ("TRACT_WISDOM_AUTO", "true")],
                || {
                    write_section("machine.params", &[("stream_ns_per_byte.l2", 0.2)]);
                    write_section("executor.rayon.3", &[("launch_ns.cold", 80.0)]);
                    consider_auto_rayon_with_power(3, Power::Battery);
                    assert!(claim_attempt(EPOCH_ZERO, "machine.params"));
                    assert!(claim_attempt(EPOCH_ZERO, "executor.rayon.3"));
                    let kept = load(&MachineId::detect().unwrap()).unwrap().unwrap();
                    assert_eq!(kept.measure("machine.params", "stream_ns_per_byte.l2"), Some(0.2));
                    assert_eq!(kept.measure("executor.rayon.3", "launch_ns.cold"), Some(80.0));
                },
            );
            reset_attempts();
            scoped(
                &[
                    ("TRACT_WISDOM_DIR", root.to_str().unwrap()),
                    ("TRACT_WISDOM_AUTO", "true"),
                    ("TRACT_WISDOM_RECALIBRATE", "true"),
                ],
                || {
                    consider_auto_rayon_with_power(3, Power::Battery);
                    assert!(!claim_attempt(EPOCH_ZERO, "machine.params"));
                    assert!(!claim_attempt(EPOCH_ZERO, "executor.rayon.3"));
                    let kept = load(&MachineId::detect().unwrap()).unwrap().unwrap();
                    assert_eq!(kept.measure("machine.params", "stream_ns_per_byte.l2"), Some(0.2));
                },
            );
            let _ = std::fs::remove_dir_all(&root);
        });
    }

    fn write_section(name: &str, values: &[(&str, f64)]) {
        publish(SectionUpdate {
            name: name.to_string(),
            rejected: false,
            spread: Some(0.0),
            values: values.iter().map(|(key, value)| (key.to_string(), *value)).collect(),
            texts: Vec::new(),
        });
    }

    fn write_rejected(name: &str) {
        publish(SectionUpdate {
            name: name.to_string(),
            rejected: true,
            spread: None,
            values: Vec::new(),
            texts: Vec::new(),
        });
    }

    fn publish(update: SectionUpdate) {
        let id = MachineId::detect().expect("host");
        let existing = load(&id).unwrap();
        let epoch = existing.map(|doc| doc.epoch).unwrap_or_else(|| EPOCH_ZERO.to_string());
        store(&id, &epoch, &[update], Duration::from_millis(500)).unwrap();
    }

    fn temp_dir() -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tract-wisdom-auto-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn scoped(values: &[(&str, &str)], body: impl FnOnce()) {
        let scope = KnobScope::for_tests(values.iter().copied()).unwrap();
        scope.enter(body);
    }
}
