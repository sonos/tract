//! Race fused matmul kernels for pinned model shapes.
//!
//! A winner is stored only when it beats the compiled pick at that executor
//! width. A missing case, a tie, or a kernel that cannot run the fused op
//! leaves the compiled pick. A run that reaches the time limit still stores
//! the sections that already finished.

use std::time::Duration;
use std::time::Instant;

use tract_data::internal::*;
use tract_data::prelude::DatumType;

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
use super::probes::CalibrateReport;
use super::probes::ExecutorKind;
#[cfg(feature = "multithread-mm")]
use super::probes::FieldNote;
use super::probes::Power;
use super::probes::ProbeError;
#[cfg(feature = "multithread-mm")]
use super::probes::commit_updates;
use crate::BinOp;
use crate::mmm::AsInputValue;
use crate::mmm::FusedSpec;
use crate::mmm::MatMatMul;
use crate::mmm::ScratchSpace;
#[cfg(feature = "multithread-mm")]
use crate::multithread::Executor;
#[cfg(feature = "multithread-mm")]
use crate::multithread::set_default_executor;

/// Whole explicit matmul race. Sections that finished before this stay stored.
pub const MMM_CALIBRATE_BUDGET: Duration = Duration::from_secs(15 * 60);

const WIN_MARGIN: f64 = 0.05;
/// A short sample slower than this multiple of the compiled kernel is not timed fully.
const SCREEN_KEEP: f64 = 1.5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MmmFuse {
    Row(BinOp),
    Col(BinOp),
    Scalar(BinOp),
    AddUnicast,
}

#[derive(Clone, Debug)]
pub struct MmmRaceCase {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub compiled: String,
    pub a_strided: bool,
    pub m_axis: usize,
    pub n_axis: usize,
    pub fuse: Vec<MmmFuse>,
}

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
            match race_case(case, deadline) {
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

enum RaceOutcome {
    KeepCompiled { compiled_ns: f64, best: String, best_ns: f64 },
    Store { kernel: String, compiled_ns: f64, winner_ns: f64 },
}

enum Raced {
    Done(RaceOutcome),
    Stop,
}

fn race_case(case: &MmmRaceCase, deadline: Instant) -> TractResult<Raced> {
    if case.m == 0 || case.k == 0 || case.n <= 1 {
        bail!("shape is not a raced matmul");
    }
    if Instant::now() >= deadline {
        return Ok(Raced::Stop);
    }
    let compiled = kernel_named(&case.compiled)?;
    let compiled_pack = packing_for(compiled, case.a_strided)?;
    let compiled_ns = time_kernel(case, compiled, compiled_pack, false)?;
    let mut best_name = case.compiled.clone();
    let mut best_ns = compiled_ns;
    let mut winner = None;

    for ker in crate::MmmDispatch::native().runnable() {
        if Instant::now() >= deadline {
            break;
        }
        let name = ker.name();
        if name == case.compiled {
            continue;
        }
        if ker.arch().is_none()
            || ker.emulated()
            || ker.boost() == crate::isa::NEVER_PREFERRED
            || ker.internal_type() != DatumType::F32
        {
            continue;
        }
        let Ok(packing) = packing_for(ker.as_ref(), case.a_strided) else {
            continue;
        };
        let pack_a = case.a_strided && !packing_is_strided(ker.as_ref(), packing);
        let Ok(ns) = time_candidate(case, ker.as_ref(), packing, pack_a, compiled_ns, deadline)
        else {
            continue;
        };
        let Some(ns) = ns else { continue };
        if ns < best_ns {
            best_ns = ns;
            best_name = name.to_string();
        }
        if ns < compiled_ns * (1.0 - WIN_MARGIN)
            && winner.as_ref().is_none_or(|(_, win_ns)| ns < *win_ns)
        {
            winner = Some((name.to_string(), ns));
        }
    }

    if let Some((kernel, winner_ns)) = winner {
        let compiled_out = run_once(case, compiled, compiled_pack, false)?;
        let pack = packing_for(kernel_named(&kernel)?, case.a_strided)?;
        let pack_a = case.a_strided && !packing_is_strided(kernel_named(&kernel)?, pack);
        let other = run_once(case, kernel_named(&kernel)?, pack, pack_a)?;
        check_close(&compiled_out, &other)?;
        Ok(Raced::Done(RaceOutcome::Store { kernel, compiled_ns, winner_ns }))
    } else {
        Ok(Raced::Done(RaceOutcome::KeepCompiled { compiled_ns, best: best_name, best_ns }))
    }
}

fn kernel_named(name: &str) -> TractResult<&'static dyn MatMatMul> {
    crate::MmmDispatch::native()
        .runnable()
        .iter()
        .find(|ker| ker.name() == name)
        .map(|ker| ker.as_ref())
        .ok_or_else(|| format_err!("kernel {name} is not runnable"))
}

fn packing_for(ker: &dyn MatMatMul, a_strided: bool) -> TractResult<usize> {
    if a_strided
        && let Some(ix) = ker.packings().iter().position(|(a, b)| {
            format!("{a:?}").contains("Strided")
                && matches!(b.precursor(), crate::WeightType::Plain(DatumType::F32))
        })
    {
        return Ok(ix);
    }
    ker.packings()
        .iter()
        .position(|(a, b)| {
            matches!(a.precursor(), crate::WeightType::Plain(DatumType::F32))
                && matches!(b.precursor(), crate::WeightType::Plain(DatumType::F32))
                && !format!("{a:?}").contains("Strided")
        })
        .ok_or_else(|| format_err!("{} has no f32 packing", ker.name()))
}

fn packing_is_strided(ker: &dyn MatMatMul, packing: usize) -> bool {
    ker.packings().get(packing).is_some_and(|(a, _)| format!("{a:?}").contains("Strided"))
}

fn time_kernel(
    case: &MmmRaceCase,
    ker: &dyn MatMatMul,
    packing: usize,
    pack_a: bool,
) -> TractResult<f64> {
    let prepared = Prepared::new(case, ker, packing)?;
    let mut c = Tensor::zero::<f32>(&c_shape(case))?;
    let mut scratch = unsafe { ker.allocate_scratch_space() };
    run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch)?;
    Ok(median_ns(
        || run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch).unwrap(),
        0.1,
        7,
        0.1,
    ))
}

/// `Ok(None)` when a short sample is already too slow to beat the compiled kernel.
fn time_candidate(
    case: &MmmRaceCase,
    ker: &dyn MatMatMul,
    packing: usize,
    pack_a: bool,
    compiled_ns: f64,
    deadline: Instant,
) -> TractResult<Option<f64>> {
    let prepared = Prepared::new(case, ker, packing)?;
    let mut c = Tensor::zero::<f32>(&c_shape(case))?;
    let mut scratch = unsafe { ker.allocate_scratch_space() };
    run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch)?;
    if Instant::now() >= deadline {
        return Ok(None);
    }
    let screen = screen_ns(|| {
        run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch).unwrap();
    });
    if screen > compiled_ns * SCREEN_KEEP || Instant::now() >= deadline {
        return Ok(None);
    }
    Ok(Some(median_ns(
        || run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch).unwrap(),
        0.1,
        7,
        0.1,
    )))
}

fn screen_ns(mut f: impl FnMut()) -> f64 {
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < 0.05 {
        f();
    }
    let mut best = f64::MAX;
    for _ in 0..2 {
        let start = Instant::now();
        let mut n = 0u32;
        while start.elapsed().as_secs_f64() < 0.05 {
            f();
            n += 1;
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / n.max(1) as f64);
    }
    best
}

fn median_ns(mut f: impl FnMut(), warm_s: f64, samples: usize, sample_s: f64) -> f64 {
    let warm = Instant::now();
    while warm.elapsed().as_secs_f64() < warm_s {
        f();
    }
    let mut taken = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        let mut n = 0u32;
        while start.elapsed().as_secs_f64() < sample_s {
            f();
            n += 1;
        }
        taken.push(start.elapsed().as_secs_f64() * 1e9 / n.max(1) as f64);
    }
    taken.sort_by(|a, b| a.total_cmp(b));
    taken[taken.len() / 2]
}

fn run_once(
    case: &MmmRaceCase,
    ker: &dyn MatMatMul,
    packing: usize,
    pack_a: bool,
) -> TractResult<Tensor> {
    let prepared = Prepared::new(case, ker, packing)?;
    let mut c = Tensor::zero::<f32>(&c_shape(case))?;
    let mut scratch = unsafe { ker.allocate_scratch_space() };
    run_prepared(case, ker, packing, &prepared, pack_a, &mut c, &mut *scratch)?;
    Ok(c)
}

struct Prepared {
    a: Tensor,
    pa: Box<dyn crate::mmm::MMMInputValue>,
    pb: Box<dyn crate::mmm::MMMInputValue>,
    row: Tensor,
    col_mul: Tensor,
    col_add: Tensor,
    scalar: Tensor,
    unicast: Tensor,
}

impl Prepared {
    fn new(case: &MmmRaceCase, ker: &dyn MatMatMul, packing: usize) -> TractResult<Self> {
        let a = if case.a_strided {
            filled(&[case.k, case.m], 0.01)?
        } else {
            filled(&[case.m, case.k], 0.01)?
        };
        let b = filled(&[case.k, case.n], 0.02)?;
        let (k_axis, mn_axis) = if case.a_strided { (0, 1) } else { (1, 0) };
        let pa = ker.packings()[packing].0.prepare_one(&a, k_axis, mn_axis)?;
        let pb = ker.packings()[packing].1.prepare_one(&b, 0, 1)?;
        Ok(Self {
            a,
            pa,
            pb,
            row: filled(&[case.m], 0.03)?,
            col_mul: filled(&[case.n], 0.5)?,
            col_add: filled(&[case.n], 0.1)?,
            scalar: Tensor::zero::<f32>(&[])?,
            unicast: filled(&c_shape(case), 0.04)?,
        })
    }
}

fn run_prepared(
    case: &MmmRaceCase,
    ker: &dyn MatMatMul,
    packing: usize,
    prepared: &Prepared,
    pack_a: bool,
    c: &mut Tensor,
    scratch: &mut dyn ScratchSpace,
) -> TractResult<()> {
    let packed_a;
    let a = if pack_a {
        let (k_axis, mn_axis) = if case.a_strided { (0, 1) } else { (1, 0) };
        packed_a = ker.packings()[packing].0.prepare_one(&prepared.a, k_axis, mn_axis)?;
        &*packed_a
    } else {
        &*prepared.pa
    };
    unsafe {
        let store = ker.c_view(Some(case.m_axis), Some(case.n_axis)).wrap(&mut c.view_mut());
        let mut specs = Vec::with_capacity(case.fuse.len() + 2);
        specs.push(FusedSpec::AddMatMul {
            a: AsInputValue::Borrowed(a),
            b: AsInputValue::Borrowed(&*prepared.pb),
            packing,
        });
        for fuse in &case.fuse {
            specs.push(match fuse {
                MmmFuse::Row(op) => FusedSpec::BinPerRow(prepared.row.view(), *op),
                MmmFuse::Col(op) => {
                    let tensor =
                        if *op == BinOp::Mul { &prepared.col_mul } else { &prepared.col_add };
                    FusedSpec::BinPerCol(tensor.view(), *op)
                }
                MmmFuse::Scalar(op) => FusedSpec::BinScalar(&prepared.scalar, *op),
                MmmFuse::AddUnicast => FusedSpec::AddUnicast(
                    ker.c_view(Some(case.m_axis), Some(case.n_axis))
                        .wrap_read(&prepared.unicast.view()),
                ),
            });
        }
        specs.push(FusedSpec::Store(store));
        ker.run_with_scratch_space(case.m, case.n, scratch, &specs)
    }
}

fn c_shape(case: &MmmRaceCase) -> [usize; 2] {
    if case.m_axis == 0 { [case.m, case.n] } else { [case.n, case.m] }
}

fn filled(shape: &[usize], scale: f32) -> TractResult<Tensor> {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * scale - 0.2).collect();
    Tensor::from_shape(shape, &data)
}

fn check_close(a: &Tensor, b: &Tensor) -> TractResult<()> {
    let a = a.to_plain_array_view::<f32>()?;
    let b = b.to_plain_array_view::<f32>()?;
    let mut worst = 0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        worst = worst.max((x - y).abs());
    }
    if worst > 1e-3 {
        bail!("raced kernels differ by {worst}");
    }
    Ok(())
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
    use super::*;

    #[test]
    fn a_tiny_race_keeps_a_runnable_compiled_pick() {
        let case = MmmRaceCase {
            m: 32,
            k: 32,
            n: 32,
            compiled: crate::MmmDispatch::native()
                .preferred_kernel(DatumType::F32, Some(32), Some(32), Some(32))
                .map(|mmm| mmm.name().to_string())
                .unwrap_or_else(|| "sme_mmm_f32_32x32".to_string()),
            a_strided: false,
            m_axis: 0,
            n_axis: 1,
            fuse: Vec::new(),
        };
        if kernel_named(&case.compiled).is_err() {
            return;
        }
        let outcome = race_case(&case, Instant::now() + Duration::from_secs(120)).expect("race");
        match outcome {
            Raced::Stop => panic!("race stopped before any kernel"),
            Raced::Done(RaceOutcome::KeepCompiled { compiled_ns, best, best_ns }) => {
                assert!(kernel_named(&best).is_ok());
                assert!(compiled_ns.is_finite() && best_ns.is_finite());
            }
            Raced::Done(RaceOutcome::Store { kernel, compiled_ns, winner_ns }) => {
                assert!(kernel_named(&kernel).is_ok());
                assert!(compiled_ns.is_finite() && winner_ns.is_finite());
            }
        }
    }

    #[test]
    fn an_expired_deadline_does_not_race() {
        let case = MmmRaceCase {
            m: 32,
            k: 32,
            n: 32,
            compiled: "sme_mmm_f32_32x32".to_string(),
            a_strided: false,
            m_axis: 0,
            n_axis: 1,
            fuse: Vec::new(),
        };
        let outcome = race_case(&case, Instant::now() - Duration::from_secs(1)).expect("race");
        assert!(matches!(outcome, Raced::Stop));
    }
}
