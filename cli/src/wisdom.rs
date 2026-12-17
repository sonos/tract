//! `tract wisdom` shows, measures, or clears the machine-cost cache.
//! Optimize-time matmul selection reads a stored kernel for the matching shape
//! and executor width. Launch and streaming commands do not change that pick.

use std::time::Duration;

use clap::Args;
use clap::FromArgMatches;
use clap::Subcommand;
use tract_core::internal::*;
use tract_core::ops::matmul::optimized::OptMatMul;
use tract_core::ops::matmul::optimized::ProtoFusedSpec;
use tract_hir::infer::InferenceModelExt;
use tract_linalg::wisdom::CALIBRATE_BUDGET;
use tract_linalg::wisdom::CalibrateRequest;
use tract_linalg::wisdom::EXPLICIT_HOT_REGIONS;
use tract_linalg::wisdom::EXPLICIT_REPEATS;
use tract_linalg::wisdom::ExecutorKind;
use tract_linalg::wisdom::MMM_CALIBRATE_BUDGET;
use tract_linalg::wisdom::MachineId;
use tract_linalg::wisdom::MmmCalibrateRequest;
use tract_linalg::wisdom::MmmFuse;
use tract_linalg::wisdom::MmmRaceCase;
use tract_linalg::wisdom::SectionView;
use tract_linalg::wisdom::cache_file;
use tract_linalg::wisdom::calibrate;
use tract_linalg::wisdom::calibrate_mmm;
use tract_linalg::wisdom::clear;
use tract_linalg::wisdom::current_power;
use tract_linalg::wisdom::default_widths;
use tract_linalg::wisdom::enabled;
use tract_linalg::wisdom::load;
use tract_linalg::wisdom::parse_width_list;

#[derive(Subcommand)]
enum Cmd {
    /// Print this machine's wisdom file.
    Show,
    /// Measure launch and streaming costs. Accepted samples are stored.
    Calibrate(CalibrateArgs),
    /// Replace the wisdom file with an empty one and a new epoch.
    Clear,
}

#[derive(Args)]
struct CalibrateArgs {
    /// Thread counts as canonical decimals, for example `1,4,8`.
    #[arg(short = 't', long = "threads", value_name = "LIST")]
    threads: Option<String>,
    /// Executor to measure. This build can measure `rayon` only.
    #[arg(long, default_value = "rayon", value_parser = ["rayon", "spin"])]
    executor: String,
    /// Replace a section that already has a usable measure.
    #[arg(long, action = clap::ArgAction::SetTrue)]
    force: bool,
    /// Race fused matmul kernels from this model. A kernel is stored only when
    /// it beats the compiled pick at that thread count.
    #[arg(long, value_name = "MODEL")]
    mmm: Option<String>,
}

pub(crate) fn command() -> clap::Command {
    Cmd::augment_subcommands(
        clap::Command::new("wisdom")
            .about("Show, measure, or clear the machine-cost cache")
            .subcommand_required(true),
    )
}

pub(crate) fn handle(matches: &clap::ArgMatches) -> TractResult<()> {
    match Cmd::from_arg_matches(matches)? {
        Cmd::Show => show(),
        Cmd::Calibrate(args) => calibrate_cli(args),
        Cmd::Clear => clear_cache(),
    }
}

fn show() -> TractResult<()> {
    let id = MachineId::detect().map_err(|err| anyhow!("{err}"))?;
    println!("fingerprint: {}", id.fingerprint());
    println!("cpu: {}", id.cpu_name);
    match cache_file(&id) {
        Ok(path) => println!("path: {}", path.display()),
        Err(err) => println!("path: none ({err})"),
    }
    if enabled() {
        println!("runtime resolution is enabled");
    } else {
        println!("runtime resolution is disabled");
    }
    match load(&id) {
        Ok(None) => {
            println!("file: none");
            println!("epoch: none");
            Ok(())
        }
        Ok(Some(doc)) => {
            println!("file: present");
            println!("epoch: {}", doc.epoch);
            for section in doc.sections() {
                print_section(&section);
            }
            Ok(())
        }
        Err(err) => bail!("{err}"),
    }
}

fn print_section(section: &SectionView) {
    if section.unavailable {
        println!("[{}] unavailable", section.name);
        return;
    }
    if section.rejected {
        println!("[{}] rejected", section.name);
    } else if let Some(spread) = section.spread {
        println!("[{}] spread={spread}", section.name);
    } else {
        println!("[{}]", section.name);
    }
    for (key, value) in &section.values {
        match value {
            Some(value) => println!("  {key} = {value}"),
            None => println!("  {key} = unusable"),
        }
    }
    for (key, value) in &section.texts {
        match value {
            Some(value) => println!("  {key} = {value}"),
            None => println!("  {key} = unusable"),
        }
    }
    for (key, value) in &section.unknown {
        println!("  {key} = {value}");
    }
}

fn calibrate_cli(args: CalibrateArgs) -> TractResult<()> {
    let kind = match args.executor.as_str() {
        "rayon" => ExecutorKind::Rayon,
        "spin" => ExecutorKind::Spin,
        other => bail!("unknown executor {other:?}"),
    };
    let widths = match args.threads {
        Some(text) => {
            parse_width_list(&text).ok_or_else(|| anyhow!("invalid thread list {text:?}"))?
        }
        None => default_widths(),
    };
    if let Some(model) = args.mmm {
        return calibrate_mmm_cli(kind, widths, args.force, &model);
    }
    let report = calibrate(CalibrateRequest {
        kind,
        widths,
        force: args.force,
        power: current_power(),
        budget: CALIBRATE_BUDGET,
        include_machine: true,
        repeats: EXPLICIT_REPEATS,
        hot_regions: EXPLICIT_HOT_REGIONS,
    })
    .map_err(|err| anyhow!("{err}"))?;
    println!("fingerprint: {}", report.fingerprint);
    println!("stored: {}", report.stored);
    println!("elapsed_ms: {}", report.elapsed.as_secs_f64() * 1e3);
    println!("peak_bytes: {}", report.peak_bytes);
    for note in &report.notes {
        if note.key.is_empty() {
            println!("[{}] {}", note.section, note.detail);
            continue;
        }
        match note.value {
            Some(value) => println!("[{}] {} = {value} ({})", note.section, note.key, note.detail),
            None => println!("[{}] {} ({})", note.section, note.key, note.detail),
        }
    }
    Ok(())
}

fn calibrate_mmm_cli(
    kind: ExecutorKind,
    widths: Vec<usize>,
    force: bool,
    model: &str,
) -> TractResult<()> {
    let cases = compiled_cases(model)?;
    if cases.is_empty() {
        bail!("no pinned f32 matmul was found in {model}");
    }
    let report = calibrate_mmm(MmmCalibrateRequest {
        kind,
        widths,
        force,
        power: current_power(),
        budget: MMM_CALIBRATE_BUDGET,
        cases,
    })
    .map_err(|err| anyhow!("{err}"))?;
    println!("fingerprint: {}", report.fingerprint);
    println!("stored: {}", report.stored);
    println!("elapsed_ms: {}", report.elapsed.as_secs_f64() * 1e3);
    for note in &report.notes {
        if note.key.is_empty() {
            println!("[{}] {}", note.section, note.detail);
            continue;
        }
        println!("[{}] {} ({})", note.section, note.key, note.detail);
    }
    Ok(())
}

fn compiled_cases(path: &str) -> TractResult<Vec<MmmRaceCase>> {
    let scope = tract_data::knobs::KnobScope::for_tests([("TRACT_DISABLE_WISDOM", "true")])?;
    scope.enter(|| compiled_cases_now(path))
}

fn compiled_cases_now(path: &str) -> TractResult<Vec<MmmRaceCase>> {
    #[cfg(not(feature = "onnx"))]
    {
        let _ = path;
        bail!("this build cannot load an ONNX model");
    }
    #[cfg(feature = "onnx")]
    {
        let inference = tract_onnx::onnx().model_for_path(path)?;
        let typed = inference.into_typed()?;
        let model = typed.into_optimized()?;
        let mut cases = Vec::new();
        for node in &model.nodes {
            let Some(op) = node.op_as::<OptMatMul>() else {
                continue;
            };
            let Some(case) = case_from_op(op)? else {
                continue;
            };
            if cases
                .iter()
                .any(|seen: &MmmRaceCase| seen.m == case.m && seen.k == case.k && seen.n == case.n)
            {
                continue;
            }
            cases.push(case);
        }
        Ok(cases)
    }
}

fn case_from_op(op: &OptMatMul) -> TractResult<Option<MmmRaceCase>> {
    let Some(m) = op.m().to_usize().ok() else {
        return Ok(None);
    };
    let Some(n) = op.n().to_usize().ok() else {
        return Ok(None);
    };
    let Some(k) = op.guess_k().and_then(|k| k.to_usize().ok()) else {
        return Ok(None);
    };
    if n <= 1 || op.mmm.is_empty() {
        return Ok(None);
    }
    let mode = op.mmm.len() - 1;
    let mmm = &op.mmm[mode];
    if mmm.internal_type() != DatumType::F32 {
        return Ok(None);
    }
    let Some(ProtoFusedSpec::AddMatMul { packings, .. }) = op.micro_ops.first() else {
        return Ok(None);
    };
    let packing = packings.get(mode).map(|(ix, _)| *ix).unwrap_or(0);
    let a_strided =
        mmm.packings().get(packing).is_some_and(|(a, _)| format!("{a:?}").contains("Strided"));
    let mut fuse = Vec::new();
    for spec in op.micro_ops.iter().skip(1) {
        match spec {
            ProtoFusedSpec::BinPerRow(_, op, _) => fuse.push(MmmFuse::Row(*op)),
            ProtoFusedSpec::BinPerCol(_, op, _) => fuse.push(MmmFuse::Col(*op)),
            ProtoFusedSpec::BinScalar(_, op) => fuse.push(MmmFuse::Scalar(*op)),
            ProtoFusedSpec::AddUnicast(_, _, _) => fuse.push(MmmFuse::AddUnicast),
            ProtoFusedSpec::Store(_) => {}
            _ => return Ok(None),
        }
    }
    let c_m = op.c_m_axis.unwrap_or(0);
    let c_n = op.c_n_axis.unwrap_or(1);
    let (m_axis, n_axis) = if c_m <= c_n { (0, 1) } else { (1, 0) };
    Ok(Some(MmmRaceCase {
        m,
        k,
        n,
        compiled: mmm.name().to_string(),
        a_strided,
        m_axis,
        n_axis,
        fuse,
    }))
}

fn clear_cache() -> TractResult<()> {
    let id = MachineId::detect().map_err(|err| anyhow!("{err}"))?;
    let epoch = clear(&id, Duration::from_millis(500)).map_err(|err| anyhow!("{err}"))?;
    println!("cleared");
    println!("fingerprint: {}", id.fingerprint());
    println!("epoch: {epoch}");
    Ok(())
}
