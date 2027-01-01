//! The bench-suite orchestrator (`tract bench-suite`). Reads a TOML manifest of
//! benches and, for each one, spawns a fresh `tract` child in `--emit-jsonl` mode
//! so every measurement gets the cold process the memory readings need. Each
//! child's stdout is pure JSONL (logs go to stderr): the orchestrator parses every
//! line, treats anything that is not a metric object as a hard failure, prefixes
//! the metric names and writes them to the metrics file. This replaces the shell
//! bundle (model fetch, governor pinning, scraping) with one cross-built binary.

use crate::bench_common::higher_better;
use clap::{Args, FromArgMatches};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use tract_hir::internal::*;

#[derive(Deserialize)]
struct Manifest {
    /// HTTPS prefix the model files are fetched from (public-read bucket).
    base_url: String,
    /// Failure retries, keyed by device (`--device`), for every threaded run on that device:
    /// for a board that crashes now and then under multi-core load, whatever the bench. A
    /// bench's own `failure_retries` applies when larger.
    #[serde(default)]
    threaded_failure_retries: BTreeMap<String, usize>,
    #[serde(default, rename = "bench")]
    benches: Vec<Bench>,
}

impl Manifest {
    /// Failure retries of one run of `bench` on `device`, `threads` as the run passes it.
    fn failure_retries(
        &self,
        bench: &Bench,
        device: Option<&str>,
        threads: Option<usize>,
    ) -> usize {
        let threaded = threads
            .and(device)
            .and_then(|d| self.threaded_failure_retries.get(d))
            .copied()
            .unwrap_or(0);
        bench.failure_retries.max(threaded)
    }
}

#[derive(Deserialize)]
struct Bench {
    kind: Kind,
    name: String,
    /// Series label of the plain CPU run. Set on the plain net benches, which every board
    /// and the wasm build run; unset on the large-model benches, which only sweep `runtimes`.
    #[serde(default)]
    variant: Option<String>,
    /// Model path relative to the cache dir (and to `base_url` when fetched).
    model: String,
    /// Archive to fetch and unpack that yields `model`, for models shipped inside
    /// a tarball. When unset, `model` is fetched as a plain file.
    #[serde(default)]
    archive: Option<String>,
    /// Extra tract arguments (input facts, `--pulse`, loader flags, ...). Either a TOML
    /// array (`["-i", "264,40"]`) or a plain string that is split on whitespace
    /// (`"-i 264,40 --pulse 24"`), so a working argument line can be pasted as-is.
    #[serde(default, deserialize_with = "de_args")]
    args: Vec<String>,
    /// Runtimes to sweep, one run per available runtime. Empty: the plain CPU run alone.
    /// With a `variant`, `cpu` is the plain CPU run labelled `variant` and any other
    /// runtime is labelled `{variant}_{runtime}`; without, each run is labelled by its
    /// runtime name.
    #[serde(default)]
    runtimes: Vec<RuntimeKind>,
    /// Runtimes of `runtimes` this bench runs on only where a `nightly_only` bench does.
    #[serde(default)]
    nightly_only_runtimes: Vec<RuntimeKind>,
    /// CPU thread counts to additionally sweep, on the runtime-less / cpu path
    /// only. Additive: the base single-thread series is always kept so its
    /// history continues; each entry adds an independent series. `0` means "guess
    /// physical cores" and is labelled `_mt`; any other `n` is labelled `_t{n}`.
    /// Requires a `multithread-mm` build; skipped with a warning otherwise.
    #[serde(default)]
    threads: Vec<usize>,
    /// Median-of-N on the PR path, for a bench whose single shot lands off the
    /// nightly reference's own median often enough to flag on its own. Raises the
    /// suite's `--samples` for this bench alone; the nightly reference, already
    /// sampling more than this, is unaffected. A bench listed here is also left out
    /// of the second pass, whose keep-best would undo the median.
    #[serde(default)]
    samples: Option<usize>,
    /// Re-runs, each in a fresh child, of a run that fails (crash, non-zero exit,
    /// timeout, no metrics) before it counts as failed: for a bench known to crash
    /// now and then on some board. A run that fails every attempt is reported with
    /// the last error.
    #[serde(default)]
    failure_retries: usize,
    /// Device keys (`--device`) this bench never runs on, e.g. a model too large for the box.
    #[serde(default)]
    skip_devices: Vec<String>,
    /// Knobs set in the environment of this bench's native child runs, e.g.
    /// `{ TRACT_CUDA_ALLOW_TF32 = "true" }`.
    #[serde(default)]
    knobs: BTreeMap<String, String>,
    /// Run only in reference mode (`--samples`), smoke, or when picked by `--select` or
    /// `--only`: a bench too slow for every PR push.
    #[serde(default)]
    nightly_only: bool,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Net,
    Llm,
}

impl Kind {
    fn label(&self) -> &'static str {
        match self {
            Kind::Net => "net",
            Kind::Llm => "llm",
        }
    }
    fn subcommand(&self) -> &'static str {
        match self {
            Kind::Net => "bench",
            Kind::Llm => "llm-bench",
        }
    }
}

/// A wgpu-linked build with a GPU adapter to run on. A software adapter (lavapipe) counts:
/// CI asserts the adapter separately, before the bench.
fn wgpu_adapter_available() -> bool {
    #[cfg(all(not(target_family = "wasm"), feature = "wgpu"))]
    return tract_wgpu::try_wgpu_context().is_ok();
    #[allow(unreachable_code)]
    false
}

#[derive(Deserialize, Clone, Copy, PartialEq, Debug, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
enum RuntimeKind {
    Cpu,
    Metal,
    Cuda,
    Wgpu,
}

impl RuntimeKind {
    fn label(&self) -> &'static str {
        match self {
            RuntimeKind::Cpu => "cpu",
            RuntimeKind::Metal => "metal",
            RuntimeKind::Cuda => "cuda",
            RuntimeKind::Wgpu => "wgpu",
        }
    }

    fn available(&self) -> bool {
        match self {
            RuntimeKind::Cpu => true,
            RuntimeKind::Metal => cfg!(target_os = "macos"),
            RuntimeKind::Cuda => Command::new("nvidia-smi")
                .arg("-L")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false),
            RuntimeKind::Wgpu => wgpu_adapter_available(),
        }
    }

    /// `(global, subcommand)` flags. `--timeout` is a whole-process watchdog
    /// (load+optimize+run). The child never fetches: `stage` hands it bytes the parent
    /// already downloaded (a memfd on Linux, a local file elsewhere), so the window
    /// covers compute only and does not have to clear a cold download. The slowest
    /// healthy GPU case measures ~42s, so 180 keeps 4x margin while bounding a wedged
    /// transform at 3min instead of 10.
    fn flags(&self) -> (&'static [&'static str], &'static [&'static str]) {
        match self {
            RuntimeKind::Cpu => (&["--timeout", "180"], &[]),
            RuntimeKind::Metal => (&["--metal", "--timeout", "180"], &["--warmup-loops", "1"]),
            RuntimeKind::Cuda => (&["--cuda", "--timeout", "180"], &["--warmup-loops", "1"]),
            RuntimeKind::Wgpu => {
                (&["--runtime", "wgpu", "--timeout", "180"], &["--warmup-loops", "1"])
            }
        }
    }
}

#[derive(Deserialize)]
struct MetricLine {
    metric: String,
    value: f64,
}

/// Accept `args` as either a string (split on whitespace) or an array of strings.
fn de_args<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Args {
        Line(String),
        List(Vec<String>),
    }
    Ok(match Args::deserialize(d)? {
        Args::Line(s) => s.split_whitespace().map(String::from).collect(),
        Args::List(v) => v,
    })
}

/// One (bench, runtime/variant) run kept whole — its prefixed metrics plus the
/// coordinates needed to re-run it in the second pass.
struct RunResult {
    bench_idx: usize,
    runtime: Option<RuntimeKind>,
    variant: String,
    threads: Option<usize>,
    metrics: Vec<(String, f64)>,
}

tract_core::declare_knob!(
    global TRACT_BENCH_BASE_URL,
    Option<String>,
    None,
    "Override the manifest's model base URL (e.g. a private mirror), resolved out of band."
);

#[derive(Args, Debug)]
pub(crate) struct BenchSuiteParams {
    /// Bench manifest (default: benches.toml)
    #[arg(long)]
    manifest: Option<String>,
    /// Model cache dir (default: $CACHEDIR or ~/.cache/tract-test-assets)
    #[arg(long)]
    cache_dir: Option<String>,
    /// Metrics output file (default: metrics); '-' emits JSONL on stdout
    #[arg(long)]
    output: Option<String>,
    /// Only run benches whose name contains SUBSTR
    #[arg(long)]
    filter: Option<String>,
    /// Only run benches whose name matches one of these glob patterns (comma list, `*`
    /// matches any run of characters, case-insensitive). Also runs the `nightly_only`
    /// benches it matches outside reference mode. Fails if nothing matches.
    #[arg(long, value_delimiter = ',')]
    select: Option<Vec<String>>,
    /// Only run these runs (comma list), each a run id: `kind.name.variant` with '-' as
    /// '_', i.e. a metric key without its metric segment (`net.mobilenet_v2_1.pass`), as
    /// `bench-report --reds` lists them.
    #[arg(long, value_delimiter = ',')]
    only: Option<Vec<String>>,
    /// Do not fetch models; use the cache as-is
    #[arg(long)]
    no_fetch: bool,
    /// Stream each model straight from base-url into tract (no on-disk cache); for read-only targets that pull from a model server.
    #[arg(long)]
    no_cache: bool,
    /// Skip CPU runs: drop the plain CPU runs and the cpu runtime of the rest. For GPU-only devices whose CPU is redundant with another arm64/x86 box.
    #[arg(long)]
    skip_cpu: bool,
    /// Only run on these runtimes (comma list); a plain CPU run counts as `cpu`. For a box whose runtimes are benched as separate legs.
    #[arg(long, value_delimiter = ',', conflicts_with = "skip_cpu")]
    runtimes: Option<Vec<RuntimeKind>>,
    /// Run only the plain CPU runs of the net benches, dropping their accelerator runs and every large-model bench (those without a `variant`). For small embedded CPU targets.
    #[arg(long)]
    skip_runtimes: bool,
    /// Load-and-run every bench once on all available runtimes (CPU + accelerators), ignoring per-bench runtime sweeps and timing. Collects failures without stopping and exits non-zero if any run fails. A correctness gate, not a benchmark.
    #[arg(long)]
    smoke: bool,
    /// Model base URL (sets the TRACT_BENCH_BASE_URL knob); overrides the manifest. Pass '${VAR}' to have a remote runner expand it from its own config, out of band.
    #[arg(long)]
    base_url: Option<String>,
    /// CPU scaling governor to pin before benching (sets the TRACT_BENCH_CPU_GOVERNOR knob), e.g. performance.
    #[arg(long)]
    cpu_governor: Option<String>,
    /// Pre-computed expectations file; re-run benches that would show a PR red
    #[arg(long)]
    expectations: Option<String>,
    /// Max re-runs of an out-of-threshold bench
    #[arg(long, default_value_t = 2)]
    retry_max: usize,
    /// Re-run survivors after the whole suite only when at most N remain red
    #[arg(long, default_value_t = 2)]
    second_pass_max: usize,
    /// Reference mode: run each bench N times and record the per-metric median, instead of the PR retry-until-good-enough. Used for the nightly reference.
    #[arg(long, default_value_t = 0)]
    samples: usize,
    /// Compute expectations inline from this bench-data checkout (alternative to --expectations)
    #[arg(long)]
    bench_data: Option<String>,
    /// Threshold config TOML (with --bench-data)
    #[arg(long)]
    thresholds: Option<String>,
    /// Target triple (with --bench-data)
    #[arg(long)]
    triple: Option<String>,
    /// Device key: picks the expectations (with --bench-data) and drops benches whose `skip_devices` lists it
    #[arg(long)]
    device: Option<String>,
    /// Override every thread-tagged bench's `threads` list with this ladder (comma
    /// list, 0 = physical cores), for the daily/on-demand scaling sweep. Benches
    /// without a `threads` entry stay single-thread. `1` is dropped: `--threads 1`
    /// routes to the global rayon pool, not a serial run — the no-threads base
    /// series already covers serial.
    #[arg(long, value_delimiter = ',')]
    threads_ladder: Option<Vec<usize>>,
    /// Run each bench in this wasm32-wasip1 tract build under `wasmtime` (on PATH) instead of a native child. Plain-CPU net benches only, single-threaded, evaltime only. Needs the model cache.
    #[arg(long)]
    wasm: Option<String>,
}

/// Guest path the model cache is preopened at in a wasm child.
const WASM_MODELS: &str = "/models";

/// The program each bench run spawns: this binary, or a wasm32-wasip1 tract under
/// wasmtime with the model cache preopened at [`WASM_MODELS`]. wasip1 has no threads,
/// so the wasm child gets neither the `--readings` heartbeat nor the in-process
/// `--timeout` watchdog; wasmtime's own `-W timeout` instruments the generated code and
/// would skew evaltime, so coreutils `timeout` bounds it from outside, with the same 124
/// exit.
enum Child {
    Native(PathBuf),
    Wasm { module: PathBuf, models: PathBuf },
}

impl Child {
    fn is_wasm(&self) -> bool {
        matches!(self, Child::Wasm { .. })
    }

    fn command(&self) -> Command {
        match self {
            Child::Native(exe) => Command::new(exe),
            Child::Wasm { module, models } => {
                let mut cmd = Command::new("timeout");
                cmd.args(["180", "wasmtime", "run", "--dir"]);
                cmd.arg(format!("{}::{WASM_MODELS}", models.display()));
                cmd.arg(module);
                cmd
            }
        }
    }
}

pub(crate) fn command() -> clap::Command {
    BenchSuiteParams::augment_args(
        clap::Command::new("bench-suite")
            .long_about("Run a TOML manifest of benches, one fresh child process each."),
    )
}

pub fn handle(matches: &clap::ArgMatches) -> TractResult<()> {
    let params = BenchSuiteParams::from_arg_matches(matches)?;
    let manifest_path = params.manifest.as_deref().unwrap_or("benches.toml");
    let manifest: Manifest = toml::from_str(
        &std::fs::read_to_string(manifest_path)
            .with_context(|| format!("reading manifest {manifest_path}"))?,
    )
    .with_context(|| format!("parsing manifest {manifest_path}"))?;

    let no_cache = params.no_cache;
    let cache_dir = PathBuf::from(
        params.cache_dir.clone().or_else(|| std::env::var("CACHEDIR").ok()).unwrap_or_else(|| {
            format!("{}/.cache/tract-test-assets", std::env::var("HOME").unwrap_or_default())
        }),
    );
    if !no_cache {
        std::fs::create_dir_all(&cache_dir)?;
        eprintln!("model cache: {}", cache_dir.display());
    }

    let output = params.output.as_deref().unwrap_or("metrics");
    // A --base-url / --cpu-governor flag sets its knob's override (highest priority). The flag is how
    // a remote (dinghy) run feeds these in: passed as `${VAR}`, expanded from the device config on the
    // dispatching host, so a private mirror URL never reaches the command line or the run log.
    for (flag, knob) in [
        (&params.base_url, &TRACT_BENCH_BASE_URL),
        (&params.cpu_governor, &TRACT_BENCH_CPU_GOVERNOR),
    ] {
        if let Some(v) = flag.as_deref().filter(|s| !s.is_empty()) {
            knob.set(Some(v.to_string()));
        }
    }
    let base_url = TRACT_BENCH_BASE_URL
        .get()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| manifest.base_url.clone());
    let child = match &params.wasm {
        Some(module) => {
            ensure!(!no_cache, "--wasm reads models from the cache, not from --no-cache");
            Child::Wasm { module: PathBuf::from(module), models: cache_dir.clone() }
        }
        None => Child::Native(std::env::current_exe()?),
    };
    let model_source = if child.is_wasm() {
        ModelSource::WasmPreopen
    } else if no_cache {
        ModelSource::Url(base_url.clone())
    } else {
        ModelSource::Cache(cache_dir.clone())
    };
    let no_fetch = params.no_fetch;
    let runtimes = match (&params.runtimes, params.skip_cpu) {
        (Some(r), _) => r.clone(),
        (None, true) => vec![RuntimeKind::Metal, RuntimeKind::Cuda, RuntimeKind::Wgpu],
        (None, false) => {
            vec![RuntimeKind::Cpu, RuntimeKind::Metal, RuntimeKind::Cuda, RuntimeKind::Wgpu]
        }
    };
    let skip_runtimes = params.skip_runtimes;
    let smoke = params.smoke;
    let filter = params.filter.as_deref();
    let select = params.select.as_deref();
    if let Some(pats) = select {
        ensure!(
            manifest.benches.iter().any(|b| pats.iter().any(|p| glob_match(p, &b.name))),
            "--select {} matches no bench in {manifest_path}",
            pats.join(",")
        );
    }
    let only = params.only.as_deref();
    let device = params.device.as_deref();
    let threads_ladder = params.threads_ladder.as_deref();

    let expectations = expectations(&params)?;
    let retry_max = params.retry_max;
    let second_pass_max = params.second_pass_max;
    let samples = params.samples;

    let _cpu_governor = CpuGovernor::pin(); // restored on drop, when the suite finishes
    let _gpu_clock = GpuClock::pin(); // reset on drop, when the suite finishes

    let start = Instant::now();
    let mut results: Vec<RunResult> = vec![];
    let mut failures: Vec<(String, String)> = vec![];

    for (bench_idx, bench) in manifest.benches.iter().enumerate() {
        if filter.is_some_and(|f| !bench.name.contains(f)) {
            continue;
        }
        if select.is_some_and(|pats| !pats.iter().any(|p| glob_match(p, &bench.name))) {
            continue;
        }
        let pr_mode = samples == 0 && !smoke && select.is_none() && only.is_none();
        if bench.nightly_only && pr_mode {
            continue;
        }
        let plain_only = skip_runtimes || child.is_wasm();
        if plain_only && bench.variant.is_none() {
            continue;
        }
        if device.is_some_and(|d| bench.skip_devices.iter().any(|s| s == d)) {
            continue;
        }

        // Smoke runs every bench on all available runtimes (the per-bench sweep
        // is a benchmarking economy, not a coverage statement): a CPU-only net
        // bench must still be exercised on an accelerator to catch backend bugs.
        // An accelerator-only bench is not pulled back to the CPU: those are the
        // models too large to run there in reasonable time.
        let gpu_only = !bench.runtimes.is_empty() && !bench.runtimes.contains(&RuntimeKind::Cpu);
        let base_runs: Vec<(Option<RuntimeKind>, String)> = if smoke {
            [RuntimeKind::Cpu, RuntimeKind::Metal, RuntimeKind::Cuda]
                .into_iter()
                .filter(|b| b.available())
                .filter(|b| runtimes.contains(b))
                .filter(|b| !(gpu_only && matches!(b, RuntimeKind::Cpu)))
                .filter(|b| !child.is_wasm() || matches!(b, RuntimeKind::Cpu))
                .map(|b| {
                    let label = match &bench.variant {
                        Some(v) => format!("{v}/{}", b.label()),
                        None => b.label().to_string(),
                    };
                    (Some(b), label)
                })
                .collect()
        } else {
            sweep(bench, &runtimes, pr_mode, plain_only, RuntimeKind::available)?
        };

        // Augment cpu-eligible runs with the requested thread sweep. The base run
        // (no `--threads`, `None`) is always kept; threaded runs are extra series.
        let mut runs: Vec<(Option<RuntimeKind>, String, Option<usize>)> = base_runs
            .into_iter()
            .flat_map(|(rt, variant)| {
                let mut out = vec![(rt, variant.clone(), None)];
                let eligible = !smoke
                    && !child.is_wasm()
                    && !bench.threads.is_empty()
                    && matches!(rt, None | Some(RuntimeKind::Cpu));
                if eligible {
                    if cfg!(feature = "multithread-mm") {
                        // The ladder (daily/on-demand sweep) overrides the manifest's
                        // per-bench guard point; `1` is dropped as a global-pool trap.
                        let sweep = threads_ladder.unwrap_or(&bench.threads);
                        for &n in sweep.iter().filter(|&&n| n != 1) {
                            let suffix = if n == 0 { "mt".into() } else { format!("t{n}") };
                            out.push((rt, format!("{variant}_{suffix}"), Some(n)));
                        }
                    } else {
                        eprintln!(
                            "  .. {} threaded variants skipped (built without multithread-mm)",
                            bench.name
                        );
                    }
                }
                out
            })
            .collect();
        if let Some(only) = only {
            runs.retain(|(_, variant, _)| only.contains(&run_id(bench, variant)));
        }
        if runs.is_empty() {
            continue;
        }

        if !no_cache && !no_fetch {
            if let Err(e) = fetch(&base_url, &cache_dir, bench) {
                eprintln!("  !! {}: fetch failed: {e:#}", bench.name);
                continue;
            }
        }

        let staged = match stage(&model_source, bench) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  !! {}: staging failed: {e:#}", bench.name);
                continue;
            }
        };

        for (runtime, variant, threads) in runs {
            eprintln!("  {} {}", bench.name, variant);
            let run = || {
                retry_failed(manifest.failure_retries(bench, device, threads), || {
                    run_one(
                        &child,
                        &staged.arg,
                        staged.format,
                        bench,
                        runtime,
                        &variant,
                        threads,
                        smoke,
                    )
                })
            };
            let bench_samples = bench.samples.unwrap_or(1).max(samples);
            let outcome = if smoke {
                run()
            } else if bench_samples > 1 {
                bench_median(run, bench_samples)
            } else {
                bench_run(run, &expectations, retry_max)
            };
            match outcome {
                Ok(m) => {
                    results.push(RunResult { bench_idx, runtime, variant, threads, metrics: m })
                }
                Err(e) => {
                    eprintln!("  !! {} {} failed: {e:#}", bench.name, variant);
                    failures.push((format!("{} [{variant}]", bench.name), format!("{e:#}")));
                }
            }
        }
    }

    if smoke {
        eprintln!("smoke: {} run(s) ok, {} failed", results.len(), failures.len());
        ensure!(
            failures.is_empty(),
            "smoke: {} run(s) failed to load/run:\n  {}",
            failures.len(),
            failures
                .iter()
                .map(|(run, reason)| format!("{run}: {reason}"))
                .collect::<Vec<_>>()
                .join("\n  ")
        );
        return Ok(());
    }

    second_pass(
        &child,
        &model_source,
        &manifest,
        device,
        &expectations,
        retry_max,
        second_pass_max,
        samples,
        &mut results,
    );

    let mut metrics: Vec<(String, f64)> = results.into_iter().flat_map(|r| r.metrics).collect();
    metrics.push(("bundle.bench_runtime".to_string(), start.elapsed().as_secs() as f64));
    write_metrics(output, &metrics)?;
    eprintln!("wrote {} metrics to {output}", metrics.len());
    write_failures(output, &failures)?;
    // A run that died -- notably a `--timeout` watchdog kill (exit 124) on a wedged
    // transform -- used to be collected here and never looked at, so a hung bench
    // reported success and cost only wall clock. The metrics are written first, so the
    // cases that did run still land and the report still has something to compare.
    ensure!(
        failures.is_empty(),
        "{} bench run(s) failed:\n  {}",
        failures.len(),
        failures
            .iter()
            .map(|(run, reason)| format!("{run}: {reason}"))
            .collect::<Vec<_>>()
            .join("\n  ")
    );
    Ok(())
}

/// Origin of a model's bytes: a file under the local cache dir, or a URL under
/// `base_url`, for read-only targets that keep no disk cache.
enum ModelSource {
    Cache(PathBuf),
    Url(String),
    /// The cache, read by a wasm child through its [`WASM_MODELS`] preopen.
    WasmPreopen,
}

/// A model staged for the child to load. On Linux `arg` is `/proc/self/fd/N` for an
/// anonymous memfd holding the bytes (kept resident by `_hold`); elsewhere it is the
/// plain path/URL. `format` is the `-f` hint, since an fd path has no extension to
/// guess from.
struct Staged {
    _hold: Option<std::fs::File>,
    arg: String,
    format: Option<&'static str>,
}

/// Land the model bytes in RAM and return what the child loads. On Linux the fetch —
/// file read or http GET — happens here, into a memfd the child inherits, so it is
/// untimed and the child's load reads from RAM whatever the origin: the fix that keeps
/// `time_to_*` a fetch-free, file-vs-http-independent signal. Elsewhere a cached model is
/// read through once here, untimed, so the child's load hits the page cache rather than
/// the disk; a URL passes through.
fn stage(source: &ModelSource, bench: &Bench) -> TractResult<Staged> {
    let format = format_hint(&bench.model);
    if let ModelSource::WasmPreopen = source {
        return Ok(Staged { _hold: None, arg: format!("{WASM_MODELS}/{}", bench.model), format });
    }
    #[cfg(target_os = "linux")]
    {
        let (hold, arg) = match source {
            ModelSource::Cache(dir) => {
                memfd_load(&bench.name, std::fs::File::open(dir.join(&bench.model))?)?
            }
            ModelSource::Url(base) => {
                let url = format!("{}/{}", base.trim_end_matches('/'), bench.model);
                let resp = crate::params::http_client()?.get(&url).send()?;
                ensure!(resp.status().is_success(), "GET {url} -> {}", resp.status());
                memfd_load(&bench.name, resp)?
            }
            ModelSource::WasmPreopen => unreachable!(),
        };
        Ok(Staged { _hold: Some(hold), arg, format })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let arg = match source {
            ModelSource::Cache(dir) => {
                let path = dir.join(&bench.model);
                std::io::copy(&mut std::fs::File::open(&path)?, &mut std::io::sink())?;
                path.to_string_lossy().into_owned()
            }
            ModelSource::Url(base) => format!("{}/{}", base.trim_end_matches('/'), bench.model),
            ModelSource::WasmPreopen => unreachable!(),
        };
        Ok(Staged { _hold: None, arg, format })
    }
}

/// Copy `reader` into a fresh anonymous memfd; return the open file (keep it alive to
/// hold the RAM) and its `/proc/self/fd/N` path. `MemfdFlags::empty()` leaves the fd
/// inheritable (no CLOEXEC), so the spawned child can reopen it by that path.
#[cfg(target_os = "linux")]
fn memfd_load(name: &str, mut reader: impl std::io::Read) -> TractResult<(std::fs::File, String)> {
    use std::os::fd::AsRawFd;
    let fd = rustix::fs::memfd_create(name, rustix::fs::MemfdFlags::empty())?;
    let mut file = std::fs::File::from(fd);
    std::io::copy(&mut reader, &mut file)?;
    let arg = format!("/proc/self/fd/{}", file.as_raw_fd());
    Ok((file, arg))
}

/// The `-f` format hint for a model the child loads by fd path (no filename to guess
/// from). `None` lets the child fall back to its `tf` default (the `.pb` nets).
fn format_hint(model: &str) -> Option<&'static str> {
    let m = model.to_ascii_lowercase();
    if m.ends_with(".onnx") {
        Some("onnx")
    } else if m.ends_with(".tflite") {
        Some("tflite")
    } else if m.ends_with(".tgz") || m.ends_with(".tar") || m.ends_with(".tar.gz") {
        Some("nnef")
    } else {
        None
    }
}

/// Spawn one child `tract` for a single (bench, runtime) and collect its metrics.
/// The child runs in `--emit-jsonl` mode, so its stdout must be pure JSONL; any
/// line that is not a metric object, a non-zero exit, or an empty result is an
/// error for this run (the caller logs it and moves on).
#[allow(clippy::too_many_arguments)]
fn run_one(
    child: &Child,
    model_arg: &str,
    format: Option<&str>,
    bench: &Bench,
    runtime: Option<RuntimeKind>,
    variant: &str,
    threads: Option<usize>,
    smoke: bool,
) -> TractResult<Vec<(String, f64)>> {
    let (global_flags, sub_flags) = runtime.map(|b| b.flags()).unwrap_or((&[], &[]));

    // Smoke: a single load-optimize-run, success measured by exit status only.
    // Nets go through `run` (one shot); LLMs keep `llm-bench` (it concretises the
    // symbolic sequence dims the plain runner would choke on). Only the backend is
    // selected — the bench watchdog `--timeout` is dropped so a slow-but-healthy run
    // (e.g. an 8B LLM on CPU) is not killed; the CI job bounds the wall time instead.
    if smoke {
        let mut cmd = child.command();
        cmd.arg(model_arg);
        if let Some(f) = format {
            cmd.args(["-f", f]);
        }
        cmd.args(&bench.args);
        cmd.envs(&bench.knobs);
        match runtime {
            Some(RuntimeKind::Cuda) => _ = cmd.arg("--cuda"),
            Some(RuntimeKind::Metal) => _ = cmd.arg("--metal"),
            Some(RuntimeKind::Wgpu) => _ = cmd.args(["--runtime", "wgpu"]),
            _ => {}
        }
        if bench.kind == Kind::Llm {
            cmd.arg("--llm");
            cmd.args(["-O", "llm-bench"]);
        } else {
            cmd.args(["-O", "run", "--allow-random-input"]);
        }
        cmd.stdout(Stdio::null()).stderr(Stdio::inherit());
        let status = cmd.status().context("spawning child tract")?;
        ensure!(status.success(), "child exited with {status}");
        return Ok(vec![]);
    }

    let mut cmd = child.command();
    cmd.arg(model_arg);
    if let Some(f) = format {
        cmd.args(["-f", f]);
    }
    cmd.args(&bench.args);
    if !child.is_wasm() {
        cmd.envs(&bench.knobs);
        cmd.args(global_flags);
        cmd.args(["--readings", "--readings-heartbeat", "1000"]);
    }
    if let Some(n) = threads {
        cmd.args(["--threads", &n.to_string()]);
    }
    cmd.arg("--emit-jsonl");
    if bench.kind == Kind::Llm {
        cmd.arg("--llm");
    }
    cmd.args(["-O", bench.kind.subcommand()]);
    if bench.kind == Kind::Net {
        cmd.arg("--allow-random-input");
    }
    cmd.args(sub_flags);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let mut process = cmd.spawn().context("spawning child tract")?;
    let mut stdout = process.stdout.take().context("child stdout")?;
    let stderr = process.stderr.take().context("child stderr")?;
    let tee = std::thread::spawn(move || tee_stderr(stderr));
    let collect = std::thread::spawn(move || {
        let mut buf = vec![];
        let _ = stdout.read_to_end(&mut buf);
        buf
    });
    let status = wait_with_deadline(&mut process, CHILD_DEADLINE)?;
    let stdout = collect.join().unwrap_or_default();
    let tail = tee.join().unwrap_or_default();
    let Some(status) = status else {
        bail!("child killed after {}s, still running past its --timeout", CHILD_DEADLINE.as_secs())
    };
    if !status.success() {
        match failure_reason(&tail) {
            Some(reason) => bail!("child exited with {status}: {reason}"),
            None => bail!("child exited with {status}"),
        }
    }
    let stdout = String::from_utf8_lossy(&stdout);

    let mut metrics = vec![];
    for line in stdout.lines().filter(|l| !l.trim().is_empty()) {
        let parsed: MetricLine = serde_json::from_str(line)
            .with_context(|| format!("child wrote non-JSON on stdout: {line:?}"))?;
        let key = format!("{}.{}.{}.{}", bench.kind.label(), bench.name, parsed.metric, variant)
            .replace('-', "_");
        metrics.push((key, parsed.value));
    }
    ensure!(!metrics.is_empty(), "child produced no metrics");
    Ok(metrics)
}

/// Wall-clock bound on a bench child, enforced from the parent. The child's own `--timeout`
/// watchdog exits through the process's exit handlers, and a GPU driver can block those
/// forever (NVIDIA's Vulkan teardown waits on a shader compile that never returns), so only a
/// kill from outside is guaranteed to end the run. Kept above the 180s `--timeout` so a
/// watchdog that works still reports its own exit code.
const CHILD_DEADLINE: std::time::Duration = std::time::Duration::from_secs(240);

/// Wait for `process` to exit, or SIGKILL it once `deadline` has elapsed and return `None`.
fn wait_with_deadline(
    process: &mut std::process::Child,
    deadline: std::time::Duration,
) -> TractResult<Option<std::process::ExitStatus>> {
    let start = Instant::now();
    loop {
        if let Some(status) = process.try_wait().context("waiting for child tract")? {
            return Ok(Some(status));
        }
        if start.elapsed() >= deadline {
            process.kill().context("killing child tract")?;
            process.wait().context("reaping child tract")?;
            return Ok(None);
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Copy a child's stderr to ours line by line, as it comes, and return its last lines.
fn tee_stderr(stderr: impl std::io::Read) -> Vec<String> {
    use std::io::BufRead;
    const KEPT: usize = 40;
    let mut tail = std::collections::VecDeque::with_capacity(KEPT);
    let mut reader = std::io::BufReader::new(stderr);
    let mut line = vec![];
    while reader.read_until(b'\n', &mut line).unwrap_or(0) > 0 {
        let _ = std::io::stderr().write_all(&line);
        if tail.len() == KEPT {
            tail.pop_front();
        }
        tail.push_back(String::from_utf8_lossy(&line).trim_end().to_string());
        line.clear();
    }
    tail.into()
}

/// Why a failed child failed, from its stderr tail: a panic's message, else its last logged
/// error with the innermost cause of its `Caused by:` chain, else its last line. ANSI colours
/// stripped, cut to 300 characters.
fn failure_reason(tail: &[String]) -> Option<String> {
    let plain: Vec<String> = tail
        .iter()
        .map(|l| {
            let mut out = String::new();
            let mut chars = l.chars();
            while let Some(c) = chars.next() {
                if c == '\u{1b}' {
                    chars.by_ref().find(|c| c.is_ascii_alphabetic());
                } else {
                    out.push(c);
                }
            }
            out.trim().to_string()
        })
        .filter(|l| !l.is_empty())
        .collect();
    let panic =
        plain.iter().rposition(|l| l.contains("panicked at")).and_then(|i| plain.get(i + 1));
    let error = plain.iter().rposition(|l| l.contains(" ERROR ")).map(|i| {
        let line = &plain[i];
        let message = line.find("] ").map_or(line.as_str(), |j| &line[j + 2..]);
        let causes = plain[i + 1..]
            .iter()
            .skip_while(|l| *l != "Caused by:")
            .skip(1)
            .take_while(|l| *l != "Stack backtrace:");
        let numbered = causes
            .clone()
            .filter_map(|l| l.split_once(": ").filter(|(n, _)| n.parse::<usize>().is_ok()))
            .map(|(_, c)| c)
            .last();
        // anyhow does not number a cause that is alone.
        let cause = numbered.or_else(|| causes.map(String::as_str).next());
        match cause {
            Some(cause) => format!("{message}: {cause}"),
            None => message.to_string(),
        }
    });
    let reason = panic.cloned().or(error).or(plain.last().cloned())?;
    Some(reason.chars().take(300).collect())
}

/// Case-insensitive glob match where `*` matches any run of characters.
fn glob_match(pattern: &str, name: &str) -> bool {
    let (pattern, name) = (pattern.to_lowercase(), name.to_lowercase());
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = name.strip_prefix(first) else { return false };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else { return rest.is_empty() };
    for part in parts {
        match rest.find(part) {
            Some(i) => rest = &rest[i + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}

/// The (runtime, label) runs of `bench` outside smoke mode: its `runtimes` (the plain CPU run
/// when empty) kept to `runtimes`, minus its `nightly_only_runtimes` in PR mode, minus all
/// but the plain CPU run with `plain_only`, minus the runtimes `available` rejects. The
/// plain CPU run has no runtime and is labelled `variant`; with a `variant`, another
/// runtime is labelled `{variant}_{runtime}`, and without one, by the runtime name.
fn sweep(
    bench: &Bench,
    runtimes: &[RuntimeKind],
    pr_mode: bool,
    plain_only: bool,
    available: impl Fn(&RuntimeKind) -> bool,
) -> TractResult<Vec<(Option<RuntimeKind>, String)>> {
    let swept: &[RuntimeKind] =
        if bench.runtimes.is_empty() { &[RuntimeKind::Cpu] } else { &bench.runtimes };
    swept
        .iter()
        .copied()
        .filter(|b| runtimes.contains(b))
        .filter(|b| !(pr_mode && bench.nightly_only_runtimes.contains(b)))
        .filter(|b| !plain_only || matches!(b, RuntimeKind::Cpu))
        .filter(|b| available(b))
        .map(|b| match (&bench.variant, b) {
            (Some(v), RuntimeKind::Cpu) => Ok((None, v.clone())),
            (Some(v), b) => Ok((Some(b), format!("{v}_{}", b.label()))),
            (None, b) if !bench.runtimes.is_empty() => Ok((Some(b), b.label().to_string())),
            (None, _) => bail!("{}: no variant and no runtimes", bench.name),
        })
        .collect()
}

/// The id of one (bench, variant) run, as its metric keys carry it: see
/// [`crate::bench_common::run_id_of`].
fn run_id(bench: &Bench, variant: &str) -> String {
    format!("{}.{}.{}", bench.kind.label(), bench.name, variant).replace('-', "_")
}

/// Call `run` until it succeeds, at most `1 + retries` times; the last error otherwise.
fn retry_failed(
    retries: usize,
    run: impl Fn() -> TractResult<Vec<(String, f64)>>,
) -> TractResult<Vec<(String, f64)>> {
    let mut outcome = run();
    for attempt in 1..=retries {
        let Err(e) = &outcome else { break };
        eprintln!("    failed, re-run {attempt}/{retries}: {e:#}");
        outcome = run();
    }
    outcome
}

/// Run a single bench, then with expectations re-run it (a fresh child each time)
/// while it stays out of threshold — same bar as the report's reds — keeping the
/// per-metric best, up to `retry_max` re-runs. Without expectations: single shot.
fn bench_run(
    run: impl Fn() -> TractResult<Vec<(String, f64)>>,
    expectations: &HashMap<String, (f64, f64)>,
    retry_max: usize,
) -> TractResult<Vec<(String, f64)>> {
    let mut best: BTreeMap<String, f64> = run()?.into_iter().collect();
    if !expectations.is_empty() {
        for tries in 1..=retry_max {
            let off = offenders(&best, expectations);
            if off.is_empty() {
                break;
            }
            eprintln!("    retry {tries} (off expectation: {})", off.join(", "));
            match run() {
                Ok(cand) => merge_best(&mut best, cand),
                Err(e) => eprintln!("    retry {tries} failed: {e:#}"),
            }
        }
    }
    Ok(best.into_iter().collect())
}

/// After the whole suite has run, re-run the benches still over threshold. A brief
/// (dozens of seconds) disruption traps a bench *and* its adjacent inline retries in
/// the same window; re-running now, minutes removed from any mid-suite glitch, lets a
/// transient clear. Bounded by `second_pass_max`: more reds than that is a real
/// regression or a suite-long problem, not a transient, so they are left standing.
/// No-op without expectations.
///
/// PR mode keeps the per-metric best. Reference mode (`samples > 1`) guards the stored
/// nightly instead: a bench off-trend in either direction is re-measured as a fresh
/// median and each metric keeps the median nearer its expectation, so a real step on
/// main (which the re-run reproduces) lands while a one-window glitch does not.
#[allow(clippy::too_many_arguments)]
fn second_pass(
    child: &Child,
    source: &ModelSource,
    manifest: &Manifest,
    device: Option<&str>,
    expectations: &HashMap<String, (f64, f64)>,
    retry_max: usize,
    second_pass_max: usize,
    samples: usize,
    results: &mut [RunResult],
) {
    if expectations.is_empty() {
        return;
    }
    let reference = samples > 1;
    let red: Vec<usize> = results
        .iter()
        .enumerate()
        .filter(|(_, r)| reference || manifest.benches[r.bench_idx].samples.unwrap_or(1) <= 1)
        .filter(|(_, r)| {
            let m: BTreeMap<String, f64> = r.metrics.iter().cloned().collect();
            if reference { off_trend(&m, expectations) } else { out_of_threshold(&m, expectations) }
        })
        .map(|(i, _)| i)
        .collect();
    if red.is_empty() {
        return;
    }
    if red.len() > second_pass_max {
        eprintln!(
            "second pass skipped: {} reds (> {second_pass_max}) is not a transient disruption",
            red.len()
        );
        return;
    }
    for i in red {
        let (bench_idx, runtime, variant, threads) = (
            results[i].bench_idx,
            results[i].runtime,
            results[i].variant.clone(),
            results[i].threads,
        );
        let bench = &manifest.benches[bench_idx];
        eprintln!("  second pass: {} {}", bench.name, variant);
        let staged = match stage(source, bench) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("  !! second pass {} {} staging failed: {e:#}", bench.name, variant);
                continue;
            }
        };
        let run = || {
            retry_failed(manifest.failure_retries(bench, device, threads), || {
                run_one(child, &staged.arg, staged.format, bench, runtime, &variant, threads, false)
            })
        };
        let outcome = if reference {
            bench_median(run, bench.samples.unwrap_or(1).max(samples))
        } else {
            bench_run(run, expectations, retry_max)
        };
        match outcome {
            Ok(cand) => {
                let mut kept: BTreeMap<String, f64> =
                    std::mem::take(&mut results[i].metrics).into_iter().collect();
                if reference {
                    merge_nearest(&mut kept, cand, expectations);
                } else {
                    merge_best(&mut kept, cand);
                }
                results[i].metrics = kept.into_iter().collect();
            }
            Err(e) => eprintln!("  !! second pass {} {} failed: {e:#}", bench.name, variant),
        }
    }
}

/// Reference statistics: run the bench `samples` times (a fresh child each) and record
/// the per-metric median. A median drops a lone clock-glitch outlier (spuriously fast /
/// sub-floor time) that `bench_run`'s keep-best would instead latch onto — so the stored
/// nightly reference can't be poisoned by a single bad draw. Used for the reference run,
/// and on the PR path for the benches carrying a per-bench `samples`; every other PR
/// bench stays on `bench_run` (retry-until-good-enough).
fn bench_median(
    run: impl Fn() -> TractResult<Vec<(String, f64)>>,
    samples: usize,
) -> TractResult<Vec<(String, f64)>> {
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut ok = 0;
    let mut last_error = None;
    for i in 0..samples {
        match run() {
            Ok(m) => {
                ok += 1;
                for (k, v) in m {
                    acc.entry(k).or_default().push(v);
                }
            }
            Err(e) => {
                eprintln!("    sample {} failed: {e:#}", i + 1);
                last_error = Some(e);
            }
        }
    }
    if let (0, Some(e)) = (ok, last_error) {
        return Err(e.context(format!("all {samples} samples failed")));
    }
    Ok(acc.into_iter().map(|(k, v)| (k, median(&v))).collect())
}

/// Median of a non-empty slice (mean of the two middle values for an even count).
fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// True if some metric moved worse-than-expected (lower for throughput, higher
/// otherwise) by at least its threshold.
fn out_of_threshold(
    metrics: &BTreeMap<String, f64>,
    expectations: &HashMap<String, (f64, f64)>,
) -> bool {
    !offenders(metrics, expectations).is_empty()
}

/// Metrics worse than expectation, `name +NN%` (signed), worst first — for retry logs.
fn offenders(
    metrics: &BTreeMap<String, f64>,
    expectations: &HashMap<String, (f64, f64)>,
) -> Vec<String> {
    let mut hits: Vec<(f64, String)> = metrics
        .iter()
        .filter_map(|(name, &v)| {
            let &(expected, thr) = expectations.get(name)?;
            if expected <= 0.0 {
                return None;
            }
            let pct = (v - expected) / expected * 100.0;
            let worse = if higher_better(name) { -pct } else { pct };
            (worse >= thr).then(|| (worse, format!("{name} {pct:+.0}%")))
        })
        .collect();
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    hits.into_iter().map(|(_, s)| s).collect()
}

/// True if some metric moved away from its expectation, either way, by at least its
/// threshold.
fn off_trend(metrics: &BTreeMap<String, f64>, expectations: &HashMap<String, (f64, f64)>) -> bool {
    metrics.iter().any(|(name, &v)| {
        expectations.get(name).is_some_and(|&(expected, thr)| {
            expected > 0.0 && ((v - expected) / expected * 100.0).abs() >= thr
        })
    })
}

/// Fold `cand` into `kept`, keeping per metric the value nearer its expectation; metrics
/// without one keep their first value.
fn merge_nearest(
    kept: &mut BTreeMap<String, f64>,
    cand: Vec<(String, f64)>,
    expectations: &HashMap<String, (f64, f64)>,
) {
    for (k, v) in cand {
        let expected = expectations.get(&k).map(|e| e.0);
        kept.entry(k)
            .and_modify(|kv| {
                if expected.is_some_and(|e| (v - e).abs() < (*kv - e).abs()) {
                    *kv = v;
                }
            })
            .or_insert(v);
    }
}

/// Fold `cand` into `best`, keeping the better value per metric (max for throughput,
/// min otherwise).
fn merge_best(best: &mut BTreeMap<String, f64>, cand: Vec<(String, f64)>) {
    for (k, v) in cand {
        best.entry(k.clone())
            .and_modify(|bv| {
                if if higher_better(&k) { v > *bv } else { v < *bv } {
                    *bv = v;
                }
            })
            .or_insert(v);
    }
}

/// Resolve the expectations that drive retry: an explicit `--expectations` file, or
/// computed inline from bench-data history on the bench host (`--bench-data` plus
/// `--thresholds`/`--triple`/`--device`). Neither given: empty (single shot).
fn expectations(params: &BenchSuiteParams) -> TractResult<HashMap<String, (f64, f64)>> {
    if let Some(path) = params.expectations.as_deref() {
        return load_expectations(path);
    }
    let Some(bench_data) = params.bench_data.as_deref() else { return Ok(HashMap::new()) };
    let thresholds =
        params.thresholds.as_deref().context("--thresholds is required with --bench-data")?;
    let triple = params.triple.as_deref().context("--triple is required with --bench-data")?;
    let device = params.device.as_deref().context("--device is required with --bench-data")?;
    let rows = crate::bench_expectations::compute(bench_data, thresholds, triple, device)?;
    eprintln!("expectations: {} gated metrics from {bench_data}/{triple}/{device}", rows.len());
    Ok(rows.into_iter().map(|(m, e, t)| (m, (e, t))).collect())
}

/// Parse a `metric expected threshold` expectations file (keys underscored, as in
/// bench-data). Missing path or unreadable file yields an empty map (single-shot).
fn load_expectations(path: &str) -> TractResult<HashMap<String, (f64, f64)>> {
    let mut out = HashMap::new();
    let Ok(content) = std::fs::read_to_string(path) else { return Ok(out) };
    for line in content.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if let [name, expected, threshold] = p[..] {
            if let (Ok(e), Ok(t)) = (expected.parse(), threshold.parse()) {
                out.insert(name.replace('-', "_"), (e, t));
            }
        }
    }
    Ok(out)
}

/// Write metrics as `key value` lines to `path`, or as one JSON object per line to stdout
/// when `path` is `-`. The stdout form lets a run on a remote target return its metrics over
/// the captured stdout stream (stderr carries all progress), with no file to pull back.
fn write_metrics(path: &str, metrics: &[(String, f64)]) -> TractResult<()> {
    if path == "-" {
        let mut out = std::io::stdout().lock();
        for (k, v) in metrics {
            writeln!(out, "{}", serde_json::json!({ "metric": k, "value": v }))?;
        }
        return Ok(out.flush()?);
    }
    let mut file = std::fs::File::create(path)?;
    for (k, v) in metrics {
        writeln!(file, "{k} {v}")?;
    }
    Ok(())
}

/// Write the failed runs, each with why it failed, as JSON lines (`{"failure": run, "reason":
/// ...}`) to `<path>.failures`, or to stdout after the metrics when `path` is `-`. bench-report
/// lists them in the PR comment. A run with no failure removes a stale `<path>.failures`.
fn write_failures(path: &str, failures: &[(String, String)]) -> TractResult<()> {
    let lines: Vec<String> = failures
        .iter()
        .map(|(run, reason)| serde_json::json!({ "failure": run, "reason": reason }).to_string())
        .collect();
    if path == "-" {
        let mut out = std::io::stdout().lock();
        for line in &lines {
            writeln!(out, "{line}")?;
        }
        return Ok(out.flush()?);
    }
    let failures_path = format!("{path}.failures");
    if lines.is_empty() {
        let _ = std::fs::remove_file(&failures_path);
        return Ok(());
    }
    Ok(std::fs::write(failures_path, lines.join("\n") + "\n")?)
}

fn read_metrics(path: &str) -> TractResult<HashMap<String, f64>> {
    let mut m = HashMap::new();
    for line in std::fs::read_to_string(path)?.lines() {
        let mut it = line.split_whitespace();
        if let (Some(k), Some(Ok(v))) = (it.next(), it.next().map(str::parse::<f64>)) {
            m.insert(k.to_string(), v);
        }
    }
    ensure!(!m.is_empty(), "no `key value` metrics in {path}");
    Ok(m)
}

/// Compare two `bench-suite --output` metrics files, printing B's per-metric delta vs A.
#[derive(clap::Args)]
struct DiffArgs {
    /// Baseline metrics file (from `bench-suite --output`)
    #[arg(long)]
    a: String,
    /// Candidate metrics file
    #[arg(long)]
    b: String,
    /// Only compare metrics whose name contains this substring
    #[arg(long, default_value = "evaltime")]
    metric: String,
    /// Flag moves beyond this percent
    #[arg(long, default_value_t = 2.0)]
    threshold: f64,
}

pub fn diff_command() -> clap::Command {
    DiffArgs::augment_args(clap::Command::new("bench-diff").long_about(
        "Compare two bench-suite metrics files and print the per-metric delta of B vs A.",
    ))
}

/// Print B's per-metric delta vs A, worst-regression-first, filtered to names containing
/// `--metric` (default `evaltime`) and flagging moves beyond `--threshold` percent. A pure
/// two-file diff — no bench-data history, for local A/B on a machine CI does not bench.
pub fn diff(matches: &clap::ArgMatches) -> TractResult<()> {
    let args = DiffArgs::from_arg_matches(matches)?;
    let a = read_metrics(&args.a)?;
    let b = read_metrics(&args.b)?;
    let (needle, threshold) = (&args.metric, args.threshold);

    let mut rows: Vec<(f64, &str, f64, f64)> = a
        .iter()
        .filter(|(k, _)| k.contains(needle))
        .filter_map(|(k, &va)| {
            let vb = *b.get(k)?;
            let d = if va != 0.0 { (vb - va) / va * 100.0 } else { 0.0 };
            Some((d, k.as_str(), va, vb))
        })
        .collect();
    rows.sort_by(|x, y| y.0.total_cmp(&x.0));

    println!("# {needle}  A -> B   (+ = B slower)");
    let (mut reds, mut greens) = (0, 0);
    for (d, k, va, vb) in &rows {
        let mark = if *d > threshold {
            reds += 1;
            "🔴"
        } else if *d < -threshold {
            greens += 1;
            "🟢"
        } else {
            "  "
        };
        println!("{mark} {d:+7.1}%  {k:<55} {va:>11.4} -> {vb:.4}");
    }
    println!("\n{reds} regression(s) >{threshold}%, {greens} improvement(s) >{threshold}%");
    Ok(())
}

/// Fetch `bench`'s model into the cache dir if missing, unpacking the archive first
/// when the model ships inside one. A plain (non-archive) model already in cache is
/// kept only if its size matches the origin's `Content-Length`; a truncated or stale
/// copy is re-fetched. An origin that can't be reached leaves the cache trusted, so an
/// offline `--no-fetch`-adjacent run still works.
fn fetch(base_url: &str, cache_dir: &Path, bench: &Bench) -> TractResult<()> {
    if let Some(archive) = &bench.archive {
        if cache_dir.join(&bench.model).exists() {
            return Ok(());
        }
        let archive_path = cache_dir.join(archive);
        download(base_url, archive, &archive_path)?;
        let file = std::fs::File::open(&archive_path)?;
        tar::Archive::new(flate2::read::GzDecoder::new(file))
            .unpack(cache_dir)
            .with_context(|| format!("unpacking {}", archive_path.display()))?;
    } else {
        let dest = cache_dir.join(&bench.model);
        if dest.exists() {
            let local = dest.metadata()?.len();
            match remote_len(base_url, &bench.model) {
                Some(expected) if local != expected => eprintln!(
                    "  cached {} is {local} bytes, origin has {expected}; re-fetching",
                    bench.model
                ),
                _ => return Ok(()),
            }
        }
        download(base_url, &bench.model, &dest)?;
    }
    Ok(())
}

/// The origin's `Content-Length` for `name` (a HEAD), or `None` when it can't be
/// determined (offline, no such header) — the caller then trusts whatever is cached.
fn remote_len(base_url: &str, name: &str) -> Option<u64> {
    let url = format!("{}/{}", base_url.trim_end_matches('/'), name);
    let resp = crate::params::http_client().ok()?.head(&url).send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    // `content_length()` reports the (empty) HEAD body, not the header; read the header.
    resp.headers().get(reqwest::header::CONTENT_LENGTH)?.to_str().ok()?.parse().ok()
}

fn download(base_url: &str, name: &str, dest: &Path) -> TractResult<()> {
    let url = format!("{}/{}", base_url.trim_end_matches('/'), name);
    // Log the relative name only: the base URL may be a private mirror we keep out of logs.
    eprintln!("  fetching {name}");
    let mut resp = crate::params::http_client()?.get(&url).send()?;
    ensure!(resp.status().is_success(), "GET {url} -> {}", resp.status());
    let expected = resp.content_length();
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("part");
    let mut file = std::fs::File::create(&tmp)?;
    let written = std::io::copy(&mut resp, &mut file)?;
    file.sync_all()?;
    // A short body that arrives as a clean EOF must not be renamed into place as good,
    // or the cache-hit check above would trust the truncated file forever.
    if let Some(expected) = expected {
        ensure!(
            written == expected,
            "short download of {name}: {written} of {expected} bytes (kept {})",
            tmp.display()
        );
    }
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

tract_core::declare_knob!(
    global TRACT_BENCH_GPU_CLOCK,
    Option<String>,
    None,
    "GPU graphics clock (MHz) to lock before benching; unset locks the top supported clock."
);

/// Pins the GPU graphics clock for the run and resets it on drop. The cuda runner
/// free-boosts from idle, adding session-to-session variance to evaltime that the
/// in-run retry can't damp. Best-effort: needs privilege, no-op without nvidia-smi.
/// `TRACT_BENCH_GPU_CLOCK` (MHz) overrides the default (the top supported clock).
struct GpuClock {
    locked: bool,
}

impl GpuClock {
    fn pin() -> GpuClock {
        let query = || {
            let out = Command::new("nvidia-smi")
                .args(["--query-supported-clocks=graphics", "--format=csv,noheader,nounits"])
                .output()
                .ok()?;
            out.status.success().then(|| {
                String::from_utf8_lossy(&out.stdout).lines().next().map(|l| l.trim().to_string())
            })?
        };
        let clock = TRACT_BENCH_GPU_CLOCK.get().filter(|c| !c.is_empty()).or_else(query);
        let Some(clock) = clock.filter(|c| !c.is_empty()) else {
            return GpuClock { locked: false };
        };
        let nvidia = |args: &[String]| {
            Command::new("nvidia-smi")
                .args(args)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
        };
        let _ = nvidia(&["-pm".into(), "1".into()]);
        let locked =
            nvidia(&[format!("--lock-gpu-clocks={clock}")]).map(|s| s.success()).unwrap_or(false);
        if !locked {
            eprintln!("Warning: could not lock GPU clocks (need privilege?)");
        }
        GpuClock { locked }
    }
}

impl Drop for GpuClock {
    fn drop(&mut self) {
        if self.locked {
            let _ = Command::new("nvidia-smi")
                .arg("--reset-gpu-clocks")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

tract_core::declare_knob!(
    global TRACT_BENCH_CPU_GOVERNOR,
    Option<String>,
    None,
    "CPU scaling governor to pin on every CPU before benching (e.g. `performance`); unset leaves the host untouched."
);

/// Opt-in CPU determinism pin, the governor twin of [`GpuClock`]. When `TRACT_BENCH_CPU_GOVERNOR`
/// names a governor (e.g. `performance`), set it on every CPU (best effort; needs privilege); for
/// `userspace`, also pin each CPU to its top available frequency. Each cpufreq policy (CPUs sharing
/// one are pinned once) gets its previous governor back on drop, so the host idles as it did before. Unset/empty or non-Linux:
/// no change, so a runner that does not request it (the hosted boxes) is left untouched. A bench
/// target requests it out of band — via the dinghy device's `remote_shell_vars` — never in repo.
struct CpuGovernor {
    saved: Vec<(std::path::PathBuf, String)>,
}

impl CpuGovernor {
    fn pin() -> CpuGovernor {
        let mut saved = vec![];
        if !cfg!(target_os = "linux") {
            return CpuGovernor { saved };
        }
        let Some(governor) = TRACT_BENCH_CPU_GOVERNOR.get().filter(|g| !g.is_empty()) else {
            return CpuGovernor { saved };
        };
        let Ok(cpus) = std::fs::read_dir("/sys/devices/system/cpu") else {
            return CpuGovernor { saved };
        };
        let mut policies = std::collections::HashSet::new();
        for cpu in cpus.flatten() {
            let Ok(base) = cpu.path().join("cpufreq").canonicalize() else { continue };
            if !policies.insert(base.clone()) {
                continue;
            }
            let Ok(previous) = std::fs::read_to_string(base.join("scaling_governor")) else {
                continue;
            };
            if std::fs::write(base.join("scaling_governor"), &governor).is_err() {
                continue;
            }
            saved.push((base.join("scaling_governor"), previous.trim().to_string()));
            if governor == "userspace" {
                if let Ok(freqs) =
                    std::fs::read_to_string(base.join("scaling_available_frequencies"))
                {
                    if let Some(max) =
                        freqs.split_whitespace().filter_map(|f| f.parse::<u64>().ok()).max()
                    {
                        let _ = std::fs::write(base.join("scaling_setspeed"), max.to_string());
                    }
                }
            }
        }
        CpuGovernor { saved }
    }
}

impl Drop for CpuGovernor {
    fn drop(&mut self) {
        for (path, governor) in &self.saved {
            let _ = std::fs::write(path, governor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweep_labels() {
        use RuntimeKind::*;
        let bench = |toml: &str| -> Bench {
            let m: Manifest = toml::from_str(&format!(
                "base_url = \"\"\n[[bench]]\nkind = \"net\"\nname = \"n\"\nmodel = \"m\"\n{toml}"
            ))
            .unwrap();
            m.benches.into_iter().next().unwrap()
        };
        let all = [Cpu, Metal, Cuda, Wgpu];
        let labels = |b: &Bench, rt: &[RuntimeKind], pr: bool, plain: bool| {
            sweep(b, rt, pr, plain, |_| true)
                .unwrap()
                .into_iter()
                .map(|(r, l)| (r.map(|r| r.label()), l))
                .collect::<Vec<_>>()
        };
        let plain = bench("variant = \"pass\"");
        assert_eq!(labels(&plain, &all, true, false), [(None, "pass".to_string())]);
        assert!(labels(&plain, &[Cuda], true, false).is_empty());
        let both = bench("variant = \"pass\"\nruntimes = [\"cpu\", \"wgpu\"]");
        assert_eq!(
            labels(&both, &all, true, false),
            [(None, "pass".to_string()), (Some("wgpu"), "pass_wgpu".to_string())]
        );
        assert_eq!(labels(&both, &[Wgpu], true, false), [(Some("wgpu"), "pass_wgpu".to_string())]);
        assert_eq!(labels(&both, &all, true, true), [(None, "pass".to_string())]);
        let large = bench("runtimes = [\"cpu\", \"cuda\"]\nnightly_only_runtimes = [\"cuda\"]");
        assert_eq!(
            labels(&large, &all, false, false),
            [(Some("cpu"), "cpu".to_string()), (Some("cuda"), "cuda".to_string())]
        );
        assert_eq!(labels(&large, &all, true, false), [(Some("cpu"), "cpu".to_string())]);
        assert!(sweep(&bench(""), &all, true, false, |_| true).is_err());
    }

    #[test]
    fn threaded_failure_retries() {
        let m: Manifest = toml::from_str(
            "base_url = \"\"\nthreaded_failure_retries = { \"a53\" = 1 }\n\
             [[bench]]\nkind = \"net\"\nname = \"plain\"\nmodel = \"m\"\n\
             [[bench]]\nkind = \"net\"\nname = \"flaky\"\nmodel = \"m\"\nfailure_retries = 2\n",
        )
        .unwrap();
        let (plain, flaky) = (&m.benches[0], &m.benches[1]);
        assert_eq!(m.failure_retries(plain, Some("a53"), Some(0)), 1);
        assert_eq!(m.failure_retries(plain, Some("a53"), Some(4)), 1);
        assert_eq!(m.failure_retries(plain, Some("a53"), None), 0);
        assert_eq!(m.failure_retries(plain, Some("a55"), Some(0)), 0);
        assert_eq!(m.failure_retries(plain, None, Some(0)), 0);
        assert_eq!(m.failure_retries(flaky, Some("a53"), Some(0)), 2);
        assert_eq!(m.failure_retries(flaky, None, None), 2);
    }

    #[test]
    fn failure_reasons() {
        let lines = |t: &str| t.lines().map(String::from).collect::<Vec<_>>();
        let panic = lines(
            "\u{1b}[32m  start\u{1b}[0m\nthread 'main' (2267101) panicked at /x/wgpu_core.rs:1619:18:\nwgpu error: Out of Memory\nnote: run with `RUST_BACKTRACE=1`",
        );
        assert_eq!(failure_reason(&panic).unwrap(), "wgpu error: Out of Memory");
        let chain = lines(
            "[2026-10-27T09:36:21Z ERROR tract] Error at stage \"analyse\"\n\nCaused by:\n    0: ModelBuildingError\n    4: Impossible to unify Val(7) with Val(3).",
        );
        assert_eq!(
            failure_reason(&chain).unwrap(),
            "Error at stage \"analyse\": Impossible to unify Val(7) with Val(3)."
        );
        let single_cause = lines(
            "[2026-10-27T09:36:21Z ERROR tract] Evaluating #4 \"conv\" OptMatMul\n\nCaused by:\n    Kernel generic_f32_4x4 returned error 1\n\nStack backtrace:\n   0: anyhow::error::msg\n  24: _start",
        );
        assert_eq!(
            failure_reason(&single_cause).unwrap(),
            "Evaluating #4 \"conv\" OptMatMul: Kernel generic_f32_4x4 returned error 1"
        );
        assert_eq!(
            failure_reason(&lines("loading\nkilled by watchdog\n")).unwrap(),
            "killed by watchdog"
        );
        assert_eq!(failure_reason(&[]), None);
    }

    #[test]
    fn glob_matching() {
        assert!(glob_match("*ppocr*", "ppocrv6_tiny_det"));
        assert!(glob_match("ppocr*det", "PPOCRv6_tiny_det"));
        assert!(glob_match("ppocrv6_tiny_det", "ppocrv6_tiny_det"));
        assert!(!glob_match("ppocr", "ppocrv6_tiny_det"));
        assert!(!glob_match("*rec", "ppocrv6_tiny_det"));
        assert!(!glob_match("a*b*b", "ab"));
        assert!(glob_match("a*b*b", "abb"));
        assert!(glob_match("*", "anything"));
    }
}
