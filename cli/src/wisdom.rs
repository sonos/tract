//! `tract wisdom` shows, measures, or clears the machine-cost cache.
//! Inference does not read the file. These commands do not change executor behaviour.

use std::time::Duration;

use clap::Args;
use clap::FromArgMatches;
use clap::Subcommand;
use tract_core::internal::*;
use tract_linalg::wisdom::CALIBRATE_BUDGET;
use tract_linalg::wisdom::CalibrateRequest;
use tract_linalg::wisdom::EXPLICIT_HOT_REGIONS;
use tract_linalg::wisdom::EXPLICIT_REPEATS;
use tract_linalg::wisdom::ExecutorKind;
use tract_linalg::wisdom::MachineId;
use tract_linalg::wisdom::SectionView;
use tract_linalg::wisdom::cache_file;
use tract_linalg::wisdom::calibrate;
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

fn clear_cache() -> TractResult<()> {
    let id = MachineId::detect().map_err(|err| anyhow!("{err}"))?;
    let epoch = clear(&id, Duration::from_millis(500)).map_err(|err| anyhow!("{err}"))?;
    println!("cleared");
    println!("fingerprint: {}", id.fingerprint());
    println!("epoch: {epoch}");
    Ok(())
}
