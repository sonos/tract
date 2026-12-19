//! Store a raced matmul kernel for pinned model shapes.
//!
//! A winner is stored only when it beats the compiled pick at that executor
//! width. A missing case, a tie, or a kernel that cannot run the fused op
//! leaves the compiled pick. A run that reaches the time limit still stores
//! the sections that already finished.

use std::time::Duration;
#[cfg(feature = "multithread-mm")]
use std::time::Instant;

#[cfg(feature = "multithread-mm")]
use super::file::load;
#[cfg(feature = "multithread-mm")]
use super::format::EPOCH_ZERO;
#[cfg(feature = "multithread-mm")]
use super::format::SectionUpdate;
#[cfg(feature = "multithread-mm")]
use super::format::mmm_section_name;
#[cfg(feature = "multithread-mm")]
use super::identity::MachineId;
use super::mmm_race::MmmRaceCase;
#[cfg(feature = "multithread-mm")]
use super::mmm_race::RaceOutcome;
#[cfg(feature = "multithread-mm")]
use super::mmm_race::Raced;
#[cfg(feature = "multithread-mm")]
use super::mmm_race::race_mmm_case;
use super::probes::CalibrateReport;
use super::probes::ExecutorKind;
#[cfg(feature = "multithread-mm")]
use super::probes::FieldNote;
use super::probes::Power;
use super::probes::ProbeError;
#[cfg(feature = "multithread-mm")]
use super::probes::commit_updates;
#[cfg(feature = "multithread-mm")]
use crate::multithread::Executor;
#[cfg(feature = "multithread-mm")]
use crate::multithread::set_default_executor;

/// Whole explicit matmul race. Sections that finished before this stay stored.
pub const MMM_CALIBRATE_BUDGET: Duration = Duration::from_secs(15 * 60);

pub struct MmmCalibrateRequest {
    pub kind: ExecutorKind,
    pub widths: Vec<usize>,
    pub force: bool,
    pub power: Power,
    pub budget: Duration,
    pub cases: Vec<MmmRaceCase>,
}

pub fn calibrate_mmm(request: MmmCalibrateRequest) -> Result<CalibrateReport, ProbeError> {
    if request.power == Power::Battery {
        return Err(ProbeError::Battery);
    }
    if request.kind == ExecutorKind::Spin {
        return Err(ProbeError::NoSpin);
    }
    if request.widths.contains(&0) || request.widths.is_empty() {
        return Err(ProbeError::Widths);
    }
    #[cfg(feature = "multithread-mm")]
    {
        calibrate_mmm_rayon(request)
    }
    #[cfg(not(feature = "multithread-mm"))]
    {
        let _ = request;
        Err(ProbeError::NoPool)
    }
}

#[cfg(feature = "multithread-mm")]
fn calibrate_mmm_rayon(request: MmmCalibrateRequest) -> Result<CalibrateReport, ProbeError> {
    let started = Instant::now();
    let start_id = MachineId::detect().map_err(ProbeError::Identity)?;
    let existing =
        load(&start_id).map_err(super::file::StoreError::Load).map_err(ProbeError::Store)?;
    let epoch =
        existing.as_ref().map(|doc| doc.epoch.clone()).unwrap_or_else(|| EPOCH_ZERO.to_string());
    let mut notes = Vec::new();
    let mut updates = Vec::new();
    let previous = current_executor();
    let deadline = started + request.budget;

    for threads in width_order(&request.widths) {
        if Instant::now() >= deadline {
            return publish(previous, &start_id, &epoch, &updates, notes, started, true);
        }
        set_width(threads);
        for case in &request.cases {
            if Instant::now() >= deadline {
                return publish(previous, &start_id, &epoch, &updates, notes, started, true);
            }
            let Some(section) = mmm_section_name("f32", case.m, case.k, case.n, threads) else {
                continue;
            };
            let kept = existing
                .as_ref()
                .is_some_and(|doc| !request.force && doc.text(&section, "kernel").is_some());
            if kept {
                record(&mut notes, &section, "kernel", "kept");
                continue;
            }
            match race_mmm_case(case, deadline) {
                Ok(Raced::Stop) => {
                    return publish(previous, &start_id, &epoch, &updates, notes, started, true);
                }
                Ok(Raced::Done(RaceOutcome::KeepCompiled { compiled_ns, best, best_ns })) => {
                    record(
                        &mut notes,
                        &section,
                        "",
                        &format!(
                            "compiled {} {compiled_ns:.0} ns, best {best} {best_ns:.0} ns",
                            case.compiled
                        ),
                    );
                }
                Ok(Raced::Done(RaceOutcome::Store { kernel, compiled_ns, winner_ns })) => {
                    record(
                        &mut notes,
                        &section,
                        "kernel",
                        &format!(
                            "{kernel} {winner_ns:.0} ns beats {} {compiled_ns:.0} ns",
                            case.compiled
                        ),
                    );
                    updates.push(SectionUpdate {
                        name: section,
                        rejected: false,
                        spread: None,
                        values: Vec::new(),
                        texts: vec![("kernel".to_string(), kernel)],
                    });
                }
                Err(err) => {
                    record(&mut notes, &section, "", &format!("omitted {err}"));
                }
            }
        }
    }

    publish(previous, &start_id, &epoch, &updates, notes, started, false)
}

#[cfg(feature = "multithread-mm")]
fn publish(
    previous: Executor,
    start_id: &MachineId,
    epoch: &str,
    updates: &[SectionUpdate],
    mut notes: Vec<FieldNote>,
    started: Instant,
    stopped: bool,
) -> Result<CalibrateReport, ProbeError> {
    set_default_executor(previous);
    if stopped {
        notes.push(note("", "", "stopped at budget; sections finished before the cap were stored"));
    }
    let end_id = MachineId::detect().map_err(ProbeError::Identity)?;
    commit_updates(start_id, &end_id, epoch, updates)?;
    Ok(CalibrateReport {
        fingerprint: start_id.fingerprint(),
        stored: !updates.is_empty(),
        elapsed: started.elapsed(),
        peak_bytes: 0,
        notes,
    })
}

#[cfg(feature = "multithread-mm")]
fn width_order(widths: &[usize]) -> Vec<usize> {
    let mut widths = widths.to_vec();
    widths.sort_unstable();
    widths.dedup();
    let physical = widths.last().copied();
    let perf = crate::topology::topology()
        .and_then(|topology| topology.performance())
        .map(|level| level.physical_cpus);
    let mut ordered = Vec::with_capacity(widths.len());
    for prefer in [perf, physical].into_iter().flatten() {
        if widths.contains(&prefer) && !ordered.contains(&prefer) {
            ordered.push(prefer);
        }
    }
    for width in widths {
        if !ordered.contains(&width) {
            ordered.push(width);
        }
    }
    ordered
}

#[cfg(feature = "multithread-mm")]
fn record(notes: &mut Vec<FieldNote>, section: &str, key: &str, detail: &str) {
    eprintln!("mmm [{section}] {detail}");
    let _ = std::io::Write::flush(&mut std::io::stderr());
    notes.push(note(section, key, detail));
}

#[cfg(feature = "multithread-mm")]
fn current_executor() -> Executor {
    crate::multithread::current_tract_executor()
}

#[cfg(feature = "multithread-mm")]
fn set_width(threads: usize) {
    if threads <= 1 {
        set_default_executor(Executor::SingleThread);
    } else {
        set_default_executor(Executor::multithread(threads));
    }
}

#[cfg(feature = "multithread-mm")]
fn note(section: &str, key: &str, detail: &str) -> FieldNote {
    FieldNote {
        section: section.to_string(),
        key: key.to_string(),
        value: None,
        detail: detail.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::MmmCalibrateRequest;
    use super::calibrate_mmm;
    use crate::wisdom::ExecutorKind;
    use crate::wisdom::MmmRaceCase;
    use crate::wisdom::Power;
    use crate::wisdom::ProbeError;

    fn request(kind: ExecutorKind, widths: Vec<usize>, power: Power) -> MmmCalibrateRequest {
        MmmCalibrateRequest {
            kind,
            widths,
            force: false,
            power,
            budget: Duration::from_secs(1),
            cases: vec![MmmRaceCase {
                m: 32,
                k: 32,
                n: 32,
                compiled: "sme_mmm_f32_32x32".to_string(),
                a_strided: false,
                m_axis: 0,
                n_axis: 1,
                fuse: Vec::new(),
            }],
        }
    }

    #[test]
    fn battery_refuses_a_matmul_race() {
        let err = calibrate_mmm(request(ExecutorKind::Rayon, vec![1], Power::Battery)).unwrap_err();
        assert_eq!(err, ProbeError::Battery);
    }

    #[test]
    fn spin_refuses_a_matmul_race() {
        let err = calibrate_mmm(request(ExecutorKind::Spin, vec![1], Power::Ac)).unwrap_err();
        assert_eq!(err, ProbeError::NoSpin);
    }

    #[test]
    fn empty_widths_refuse_a_matmul_race() {
        let err = calibrate_mmm(request(ExecutorKind::Rayon, Vec::new(), Power::Ac)).unwrap_err();
        assert_eq!(err, ProbeError::Widths);
    }

    #[cfg(not(feature = "multithread-mm"))]
    #[test]
    fn a_build_without_a_pool_refuses_a_matmul_race() {
        let err = calibrate_mmm(request(ExecutorKind::Rayon, vec![1], Power::Ac)).unwrap_err();
        assert_eq!(err, ProbeError::NoPool);
    }
}
