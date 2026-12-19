//! Resolve one rayon's pool costs when the pool is built.
//!
//! The row-parallel element gate reads [`ParallelCosts::row_split_threshold`]
//! when a hot launch, an L2 stream, and a scaling ratio were stored. Every other
//! threshold stays on its compiled constant. A missing measure stays unset: there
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
    /// Steady-state time at one thread divided by the time at [`Self::threads`].
    pub scaling: ResolvedCost,
}

impl ParallelCosts {
    /// Stable field order for the debug log and `dump --audit-json`.
    pub fn fields(&self) -> [(&str, ResolvedCost); 6] {
        [
            ("launch_ns.hot", self.launch_hot_ns),
            ("launch_ns.cold", self.launch_cold_ns),
            ("stream_ns_per_byte.l2", self.stream_l2_ns_per_byte),
            ("stream_ns_per_byte.llc", self.stream_llc_ns_per_byte),
            ("stream_ns_per_byte.dram", self.stream_dram_ns_per_byte),
            ("scaling", self.scaling),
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

    /// Split point for [`crate::multithread::par_chunks_mut`].
    ///
    /// `None` when this pool has no hot launch, no L2 stream, or no scaling ratio.
    /// The returned number is half the element count where threading pays for one
    /// launch, because that gate stays serial until the work reaches twice the
    /// threshold. The stream unit is nanoseconds per byte of traffic, and one f32
    /// reads 4 bytes and writes 4. Speedup is the measured ratio, capped at the
    /// pool's thread count.
    pub fn row_split_threshold(&self) -> Option<usize> {
        element_split_threshold(
            self.launch_hot_ns.value?,
            self.stream_l2_ns_per_byte.value?,
            self.threads,
            self.scaling.value?,
        )
    }
}

/// `par_chunks_mut` threshold for a read-plus-write of f32.
///
/// Threading starts at `launch_ns / (8 * stream_ns_per_byte * (1 - 1/scaling))`.
/// `scaling` is the steady-state speedup and is capped at `threads`. The returned
/// value is half of that count. A ratio of one or less does not thread.
pub fn element_split_threshold(
    launch_ns: f64,
    stream_ns_per_byte: f64,
    threads: usize,
    scaling: f64,
) -> Option<usize> {
    if threads < 2
        || !launch_ns.is_finite()
        || launch_ns <= 0.0
        || !stream_ns_per_byte.is_finite()
        || stream_ns_per_byte <= 0.0
        || !scaling.is_finite()
        || scaling <= 1.0
    {
        return None;
    }
    let speedup = scaling.min(threads as f64);
    let payback = 1.0 - 1.0 / speedup;
    let crossover = launch_ns / (8.0 * stream_ns_per_byte * payback);
    let threshold = (crossover / 2.0).round();
    if !(1.0..1.0e12).contains(&threshold) {
        return None;
    }
    Some(threshold as usize)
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
        scaling: from_wisdom(snapshot.as_ref(), &section, "scaling"),
    };
    if let Some(threshold) = costs.row_split_threshold() {
        log::debug!(
            "wisdom element threshold {threshold} (parallel from {} elements)",
            threshold.saturating_mul(2)
        );
    }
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
                    texts: Vec::new(),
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

    #[test]
    fn the_corrected_split_opens_at_half_the_one_launch_breakeven() {
        let linear =
            super::element_split_threshold(7671.234375, 0.051793962717056274, 4, 4.0).unwrap();
        assert_eq!(linear, 12343);
        assert_eq!(linear * 2, 24686);
        let measured =
            super::element_split_threshold(7671.234375, 0.051793962717056274, 4, 2.0).unwrap();
        assert_eq!(measured, 18514);
        assert_eq!(measured * 2, 37028);
        assert_eq!(
            super::element_split_threshold(7671.234375, 0.051793962717056274, 4, 100.0),
            Some(linear)
        );
        assert!(super::element_split_threshold(7671.0, 0.05, 1, 4.0).is_none());
        assert!(super::element_split_threshold(7671.0, 0.0, 4, 4.0).is_none());
        assert!(super::element_split_threshold(7671.0, 0.05, 4, 1.0).is_none());
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn a_pool_splits_rows_from_its_own_launch_and_l2_stream() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_machine(&[("stream_ns_per_byte.l2", 0.051793962717056274)]);
            write_rayon(4, &[("launch_ns.hot", 7671.234375), ("scaling", 4.0)]);
            assert_eq!(
                crate::multithread::current_threading_element_threshold(),
                crate::multithread::DEFAULT_THREADING_ELEMENT_THRESHOLD
            );
            let executor = crate::multithread::Executor::multithread(4);
            crate::multithread::multithread_tract_scope(executor, || {
                let threshold = crate::multithread::current_threading_element_threshold();
                assert_eq!(threshold, 12343);
                let calls = AtomicUsize::new(0);
                let mut below = vec![0u8; threshold * 2 - 1];
                let below_len = below.len();
                crate::multithread::par_chunks_mut(&mut below, 1, below_len, |_, chunk| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    chunk.fill(1);
                    Ok(())
                })
                .unwrap();
                assert_eq!(calls.load(Ordering::Relaxed), 1);
                calls.store(0, Ordering::Relaxed);
                let mut above = vec![0u8; threshold * 2];
                let above_len = above.len();
                crate::multithread::par_chunks_mut(&mut above, 1, above_len, |_, chunk| {
                    calls.fetch_add(1, Ordering::Relaxed);
                    chunk.fill(1);
                    Ok(())
                })
                .unwrap();
                assert!(calls.load(Ordering::Relaxed) > 1);
            });
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn a_launch_and_l2_without_scaling_keeps_the_compiled_gate() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_machine(&[("stream_ns_per_byte.l2", 0.051793962717056274)]);
            write_rayon(4, &[("launch_ns.hot", 7671.234375)]);
            let executor = crate::multithread::Executor::multithread(4);
            crate::multithread::multithread_tract_scope(executor, || {
                assert_eq!(
                    crate::multithread::current_threading_element_threshold(),
                    crate::multithread::DEFAULT_THREADING_ELEMENT_THRESHOLD
                );
            });
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn a_launch_without_an_l2_stream_keeps_the_compiled_gate() {
        let root = temp_dir();
        scoped(&[("TRACT_WISDOM_DIR", root.to_str().unwrap())], || {
            write_rayon(4, &[("launch_ns.hot", 7671.234375)]);
            let executor = crate::multithread::Executor::multithread(4);
            crate::multithread::multithread_tract_scope(executor, || {
                assert_eq!(
                    crate::multithread::current_threading_element_threshold(),
                    crate::multithread::DEFAULT_THREADING_ELEMENT_THRESHOLD
                );
            });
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
                texts: Vec::new(),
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
