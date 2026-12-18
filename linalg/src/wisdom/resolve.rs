//! Resolve one rayon's pool costs when the pool is built.
//!
//! Threading still uses its compiled thresholds. The loop cost model that would
//! read these numbers is not in this tree. A missing measure stays unset: there
//! is no fabricated launch time, and a width that was not stored is not interpolated.

use tract_data::knobs::KnobSource;

use super::enabled;
use super::file::Wisdom;
use super::file::load;
use super::identity::MachineId;

/// Where one resolved number came from. A cohort table is a later layer, between
/// wisdom and the compiled fallback, and is not consulted yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostLayer {
    Knob(KnobSource),
    Wisdom,
    /// No knob and no stored measure. The value is unset.
    Default,
}

impl std::fmt::Display for CostLayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CostLayer::Knob(source) => write!(f, "knob:{source}"),
            CostLayer::Wisdom => f.write_str("wisdom"),
            CostLayer::Default => f.write_str("default"),
        }
    }
}

/// One cost and the layer that supplied it. `None` means the layer has no number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedCost {
    pub value: Option<f64>,
    pub layer: CostLayer,
}

impl ResolvedCost {
    fn unset() -> ResolvedCost {
        ResolvedCost { value: None, layer: CostLayer::Default }
    }

    fn wisdom(value: f64) -> ResolvedCost {
        ResolvedCost { value: Some(value), layer: CostLayer::Wisdom }
    }
}

/// Costs recorded for one rayon pool. Already-built executors keep this snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct ParallelCosts {
    pub threads: usize,
    pub launch_hot_ns: ResolvedCost,
    pub launch_cold_ns: ResolvedCost,
    pub stream_l2_ns_per_byte: ResolvedCost,
    pub stream_llc_ns_per_byte: ResolvedCost,
    pub stream_dram_ns_per_byte: ResolvedCost,
}

impl ParallelCosts {
    /// Stable field order for the debug log and `dump --audit-json`.
    pub fn fields(&self) -> [(&str, ResolvedCost); 5] {
        [
            ("launch_ns.hot", self.launch_hot_ns),
            ("launch_ns.cold", self.launch_cold_ns),
            ("stream_ns_per_byte.l2", self.stream_l2_ns_per_byte),
            ("stream_ns_per_byte.llc", self.stream_llc_ns_per_byte),
            ("stream_ns_per_byte.dram", self.stream_dram_ns_per_byte),
        ]
    }

    fn debug_line(&self) -> String {
        let body = self
            .fields()
            .into_iter()
            .map(|(name, cost)| {
                let value = match cost.value {
                    Some(value) => value.to_string(),
                    None => "unset".to_string(),
                };
                format!("{name}={value} ({})", cost.layer)
            })
            .collect::<Vec<_>>()
            .join(" ");
        format!("executor.rayon.{} {body}", self.threads)
    }
}

/// Launch and streaming costs for a private rayon pool of `threads` workers.
///
/// A set [`crate::knobs::TRACT_LOOP_LAUNCH_NS`] supplies `launch_ns.hot` for every
/// pool. Otherwise a stored measure for `executor.rayon.<threads>` is used.
/// `TRACT_DISABLE_WISDOM` skips the file. Rayon's global pool has no section and
/// does not call this.
pub fn resolve_rayon(threads: usize) -> ParallelCosts {
    let snapshot = wisdom_snapshot();
    let section = format!("executor.rayon.{threads}");
    let launch_hot_ns = match launch_override() {
        Some((source, ns)) => {
            ResolvedCost { value: Some(ns as f64), layer: CostLayer::Knob(source) }
        }
        None => from_wisdom(snapshot.as_ref(), &section, "launch_ns.hot"),
    };
    let costs = ParallelCosts {
        threads,
        launch_hot_ns,
        launch_cold_ns: from_wisdom(snapshot.as_ref(), &section, "launch_ns.cold"),
        stream_l2_ns_per_byte: from_wisdom(
            snapshot.as_ref(),
            "machine.params",
            "stream_ns_per_byte.l2",
        ),
        stream_llc_ns_per_byte: from_wisdom(
            snapshot.as_ref(),
            "machine.params",
            "stream_ns_per_byte.llc",
        ),
        stream_dram_ns_per_byte: from_wisdom(
            snapshot.as_ref(),
            &section,
            "stream_ns_per_byte.dram",
        ),
    };
    log::debug!("wisdom {}", costs.debug_line());
    costs
}

fn launch_override() -> Option<(KnobSource, usize)> {
    let knob = &crate::knobs::TRACT_LOOP_LAUNCH_NS;
    let source = knob.source();
    if source == KnobSource::Default {
        return None;
    }
    knob.get().map(|ns| (source, ns))
}

fn wisdom_snapshot() -> Option<Wisdom> {
    if !enabled() {
        return None;
    }
    let id = MachineId::detect().ok()?;
    match load(&id) {
        Ok(doc) => doc,
        Err(err) => {
            log::debug!("wisdom file was not used: {err}");
            None
        }
    }
}

fn from_wisdom(doc: Option<&Wisdom>, section: &str, key: &str) -> ResolvedCost {
    match doc.and_then(|doc| doc.measure(section, key)) {
        Some(value) => ResolvedCost::wisdom(value),
        None => ResolvedCost::unset(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use tract_data::knobs::KnobScope;
    use tract_data::knobs::KnobSource;

    use super::super::file::store;
    use super::super::format::EPOCH_ZERO;
    use super::super::format::SectionUpdate;
    use super::super::identity::MachineId;
    use super::CostLayer;
    use super::resolve_rayon;

    #[test]
    fn a_set_knob_wins_and_does_not_hide_other_wisdom_fields() {
        let root = temp_dir();
        scoped(
            &[("TRACT_WISDOM_DIR", root.to_str().unwrap()), ("TRACT_LOOP_LAUNCH_NS", "1000")],
            || {
                write_rayon(4, &[("launch_ns.hot", 50.0), ("launch_ns.cold", 80.0)]);
                let costs = resolve_rayon(4);
                assert_eq!(costs.launch_hot_ns.value, Some(1000.0));
                assert_eq!(costs.launch_hot_ns.layer, CostLayer::Knob(KnobSource::Scope));
                assert_eq!(costs.launch_cold_ns.value, Some(80.0));
                assert_eq!(costs.launch_cold_ns.layer, CostLayer::Wisdom);
            },
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wisdom_is_per_width_and_disable_skips_the_file() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_rayon(4, &[("launch_ns.hot", 50.0), ("stream_ns_per_byte.dram", 0.2)]);
            write_machine(&[("stream_ns_per_byte.l2", 0.01), ("stream_ns_per_byte.llc", 0.02)]);
            let hit = resolve_rayon(4);
            assert_eq!(hit.launch_hot_ns.layer, CostLayer::Wisdom);
            assert_eq!(hit.launch_hot_ns.value, Some(50.0));
            assert_eq!(hit.launch_cold_ns.layer, CostLayer::Default);
            assert_eq!(hit.stream_dram_ns_per_byte.value, Some(0.2));
            assert_eq!(hit.stream_l2_ns_per_byte.value, Some(0.01));
            assert_eq!(hit.stream_llc_ns_per_byte.value, Some(0.02));
            let miss = resolve_rayon(8);
            assert_eq!(miss.launch_hot_ns.layer, CostLayer::Default);
            assert_eq!(miss.launch_hot_ns.value, None);
            assert_eq!(miss.stream_l2_ns_per_byte.value, Some(0.01));
            assert_eq!(miss.stream_dram_ns_per_byte.layer, CostLayer::Default);
        });
        scoped(
            &[("TRACT_WISDOM_DIR", root.to_str().unwrap()), ("TRACT_DISABLE_WISDOM", "true")],
            || {
                let costs = resolve_rayon(4);
                assert!(costs.fields().iter().all(|(_, cost)| cost.layer == CostLayer::Default));
            },
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_rejection_and_a_missing_file_stay_unset() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            let absent = resolve_rayon(1);
            assert_eq!(absent.launch_hot_ns.layer, CostLayer::Default);
            let id = MachineId::detect().expect("host");
            store(
                &id,
                EPOCH_ZERO,
                &[SectionUpdate {
                    name: "executor.rayon.1".to_string(),
                    rejected: true,
                    spread: None,
                    values: vec![],
                }],
                Duration::from_millis(500),
            )
            .unwrap();
            let rejected = resolve_rayon(1);
            assert_eq!(rejected.launch_hot_ns.value, None);
            assert_eq!(rejected.launch_hot_ns.layer, CostLayer::Default);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn a_pool_keeps_the_snapshot_it_resolved() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_rayon(2, &[("launch_ns.hot", 40.0)]);
            let executor = crate::multithread::Executor::multithread(2);
            let costs = executor.parallel_costs().expect("pool costs");
            assert_eq!(costs.threads, executor_threads(&executor));
            assert_eq!(costs.launch_hot_ns.value, Some(40.0));
            assert_eq!(costs.launch_hot_ns.layer, CostLayer::Wisdom);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "multithread-mm")]
    fn executor_threads(executor: &crate::multithread::Executor) -> usize {
        match executor {
            crate::multithread::Executor::MultiThread { pool, .. } => pool.current_num_threads(),
            _ => 0,
        }
    }

    fn write_rayon(threads: usize, values: &[(&str, f64)]) {
        write_section(&format!("executor.rayon.{threads}"), values);
    }

    fn write_machine(values: &[(&str, f64)]) {
        write_section("machine.params", values);
    }

    fn write_section(name: &str, values: &[(&str, f64)]) {
        let id = MachineId::detect().expect("host");
        let existing = super::super::file::load(&id).unwrap();
        let epoch = existing.map(|doc| doc.epoch).unwrap_or_else(|| EPOCH_ZERO.to_string());
        store(
            &id,
            &epoch,
            &[SectionUpdate {
                name: name.to_string(),
                rejected: false,
                spread: Some(0.0),
                values: values.iter().map(|(key, value)| (key.to_string(), *value)).collect(),
            }],
            Duration::from_millis(500),
        )
        .unwrap();
    }

    fn temp_dir() -> PathBuf {
        use std::sync::atomic::AtomicU64;
        use std::sync::atomic::Ordering;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "tract-wisdom-resolve-{}-{}",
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
