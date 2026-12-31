#![allow(clippy::len_zero)]
#![allow(clippy::redundant_closure_call)]
#![allow(clippy::collapsible_if)]
#[macro_use]
extern crate log;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
extern crate tract_metal;
#[cfg(all(not(target_family = "wasm"), feature = "wgpu"))]
extern crate tract_wgpu;

#[macro_use]
mod macros;
pub(crate) mod runtimes;

#[allow(unused_imports)]
use tract_itertools::Itertools;

use tract_core::internal::*;
use tract_hir::internal::*;

use nu_ansi_term::Color::*;
use tract_libcli::annotations::Annotations;
use tract_libcli::display_params::DisplayParams;
use tract_libcli::model::Model;
use tract_libcli::profile::BenchLimits;

use fs_err as fs;
use readings_probe::*;

mod bench;
#[cfg(feature = "bench-suite")]
mod bench_append;
#[cfg(feature = "bench-suite")]
mod bench_common;
#[cfg(feature = "bench-suite")]
mod bench_expectations;
#[cfg(feature = "bench-suite")]
mod bench_report;
#[cfg(feature = "bench-suite")]
mod bench_suite;
mod compare;
mod cost;
mod cost_model;
mod dump;
mod hwbench;
mod layout_report;
#[cfg(feature = "transformers")]
mod llm;
#[cfg(all(
    feature = "gpu",
    any(
        target_os = "macos",
        target_os = "ios",
        all(any(target_os = "linux", target_os = "windows"), feature = "cuda")
    )
))]
mod memory_arena;
mod params;
mod plan_options;
mod routines;
mod run;
mod selection;
mod streams;
mod tensor;
mod utils;

use params::*;
use tract_linalg::WeightType;
use tract_linalg::block_quant::Q4_0;
use tract_linalg::mmm::MatMatMul;

// Darwin's allocator does not have the glibc mmap/munmap-per-eval pathology this works
// around, and jemalloc measured slower there, so apple targets keep the system allocator.
#[cfg(all(
    feature = "jemalloc",
    not(any(target_family = "wasm", target_os = "windows", target_vendor = "apple"))
))]
mod allocator {
    readings_probe::wrap_global_allocator!(tikv_jemallocator::Jemalloc);

    // jemalloc keeps purged extents mapped and dirty under its default `retain`, and some
    // kernels never take those pages back: the resident set then reports the process peak
    // rather than what the model holds.
    #[unsafe(export_name = "_rjem_malloc_conf")]
    #[allow(non_upper_case_globals)]
    pub static malloc_conf: &[u8] = b"retain:false\0";

    /// Return the pages jemalloc holds dirty for reuse to the OS, so a resident-set
    /// reading taken right after reports what the process holds live rather than what
    /// it freed within the last decay period.
    pub fn purge() {
        // SAFETY: `arena.<MALLCTL_ARENAS_ALL>.purge` takes and returns no value.
        unsafe {
            tikv_jemalloc_sys::mallctl(
                c"arena.4096.purge".as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            );
        }
    }
}

#[cfg(not(all(
    feature = "jemalloc",
    not(any(target_family = "wasm", target_os = "windows", target_vendor = "apple"))
)))]
mod allocator {
    readings_probe::instrumented_allocator!();

    pub fn purge() {}
}

fn info_usage(stage: &str, probe: Option<&Probe>) {
    if let Some(mon) = probe {
        let _ = mon.log_event(stage);
    }
    if log::log_enabled!(log::Level::Info) {
        let usage = readings_probe::get_os_readings().unwrap();
        let allocated = readings_probe::alloc::ALLOCATED.load(std::sync::atomic::Ordering::Relaxed);
        let freeed = readings_probe::alloc::FREEED.load(std::sync::atomic::Ordering::Relaxed);
        info!(
            "Resource usage {}: vsz:{} rsz:{} rszmax:{} alloc:{}",
            stage,
            usage.virtual_size,
            usage.resident_size,
            usage.resident_size_max,
            allocated.saturating_sub(freeed),
        );
    }
}

pub const STAGES: &[&str] = &[
    "load",
    "analyse",
    "incorporate",
    "type",
    "link-weights",
    "declutter",
    "pulse",
    "pulse-to-type",
    "pulse-declutter",
    "set",
    "set-declutter",
    "nnef-cycle",
    "nnef-cycle-declutter",
    "tflite-cycle-predump",
    "tflite-cycle",
    "tflite-cycle-declutter",
    "before-optimize",
    "optimize",
];

/// Entrypoint for the command-line interface.
fn main() -> TractResult<()> {
    use clap::*;
    let mut app = command!()
        .arg(arg!(--readings "Start readings instrumentation"))
        .arg(arg!(--"readings-heartbeat" [MS] "Heartbeat for readings background collector").default_value("5"))
        .arg(arg!(verbose: -v ... "Sets the level of verbosity.").action(clap::ArgAction::Count))
        .arg(arg!(--"keep-last" "Keep last model alive to dump if there is an error"))
        .arg(arg!([model] "Sets the model to use").required(false))
        .arg(arg!(-f --format [format]
                  "Hint the model format ('onnx', 'nnef', 'tflite' or 'tf') instead of guess from extension."))
        .arg(Arg::new("input").long("input").short('i').num_args(1).action(clap::ArgAction::Append).long_help(
                "Set input shape and type, optionally by name and with a value (3,4,i32 or name:3,4,i32 or name:2,f32=1,2)."))
        .arg(Arg::new("constantize").long("constantize").num_args(1).action(clap::ArgAction::Append).long_help(
                "Transorm an input into a Constant"))

        .arg(arg!(--"assert").num_args(1).action(clap::ArgAction::Append).long_help("Adds a TDim pre-condition (prefix by optional \"scenario_name:\")"))
        .arg(arg!(--"scenario").num_args(1).action(clap::ArgAction::Append).long_help("Adds a scenario"))

        // deprecated
        .arg(arg!(--"input-bundle" [input_bundle] "Path to an input container (.npz). This sets input facts and tensor values.").hide(true))
        // deprecated
        .arg(arg!(--"allow-random-input" "Will use random generated input").hide(true))

        .arg(arg!(--"input-facts-from-bundle" [input_bundle] "Path to an input container (.npz). This only sets input facts."))

        .arg(arg!(--"onnx-test-data-set" [data_set] "Use onnx-test data-set as input (expect test_data_set_N dir with input_X.pb, etc. inside)"))
        .arg(arg!(--"onnx-ignore-output-shapes" "Ignore output shapes from model (workaround for pytorch export bug with mask axes)"))
        .arg(arg!(--"onnx-lazy-external-data" "Load external tensors as weights named after their initializers, never reading their bytes"))
        .arg(Arg::new("link-safetensors").long("link-safetensors").num_args(1).action(clap::ArgAction::Append).help("Read the weights known by their name from this safetensors file (repeatable)"))
        .arg(arg!(--"onnx-ignore-output-types" "Ignore output shapes from types (workaround for tdim conflicting with integer types)"))
        .arg(arg!(--"onnx-ignore-value-info" "Ignore value info from ONNX file while loading network"))

        .arg(arg!(--"input-node" [node] ... "Override input nodes names (auto-detects otherwise)."))
        .arg(Arg::new("output-node").long("output-node").num_args(1).action(clap::ArgAction::Append).long_help(
                "Override output nodes by name."))
        .arg(arg!(--"label-wires" "Propagate node labels to wires"))

        .arg(arg!(--"override-fact" [fact] "Override a fact."))

        .arg(arg!(--"analyse-fail-fast" "Stop analyse at first error."))
        .arg(arg!(--recursive "Apply to sub graphes"))
        .arg(arg!(--proto "Keep proto model around after parse"))
        .arg(arg!(--determinize "Enforce a seed in random operator"))
        .arg(arg!(--partial "Before analyse, eliminate dead branches"))

        .arg(arg!(--pass [STAGE] "Pass to stop preprocessing after.").value_parser(clap::builder::PossibleValuesParser::new(STAGES)))
        .arg(arg!(--"declutter-step" [STEP] "Stop decluttering process after application of patch number N"))
        .arg(arg!(--"declutter-set-step" [STEP] "Stop decluttering process (the one after --set application) at patch number N"))
        .arg(arg!(--"optimize-step" [STEP] "Stop optimizing process after application of patch number N"))
        .arg(arg!(--"extract-decluttered-sub" [SUB] "Zoom on a subgraph after decluttering by parent node name"))

        .arg(arg!(--"metal").long_help("Convert supported operators to Metal GPU equivalent. Only available on MacOS and iOS"))
        .arg(Arg::new("force-metal-backend").long("force-metal-backend").num_args(1).long_help("Force specific implementations for MM kernels. Possible values: mlx, ggml, mfa. Backend is dynamically selected if option is not present"))
        .arg(arg!(--"cuda").long_help("Convert supported operators to CUDA equivalent"))
        .arg(arg!(-r --runtime [runtime] "Run on alternative runtime (cuda, metal, ...)"))
        .arg(Arg::new("transform").short('t').long("transform").num_args(1).action(clap::ArgAction::Append).help("Apply a built-in transformation to the model"))
        .arg(Arg::new("set").long("set").num_args(1).action(clap::ArgAction::Append).long_help("Set a model symbol before analysis for inferred models or after decluttering for typed models"))
        .arg(Arg::new("hint").long("hint").num_args(1).action(clap::ArgAction::Append).long_help("Provide a typical value to a symbol to be used during planning (--hint S=12)"))
        .arg(Arg::new("autobatch-sessions").long("autobatch-sessions").num_args(1).long_help("Autobatch the model: serve that many concurrent sessions off one prepared copy of it, batching whatever turns arrive together. Needs a batch axis on axis 0, and wants a hint on its symbol for the memory arena to size the widest turn (--autobatch-sessions 4 --hint B=4)"))

        .arg(arg!(--"causal-llm-hints" "Figures out P and S and gives them suitable hints"))
        .arg(arg!(--llm "Shortcut setting --opl (aka all nnef extensions) --causal-llm-hints -t transformers_detect_all"))
        // deprecated
        .arg(arg!(--"allow-float-casts" "Allow casting between f16, f32 and f64 around model").hide(true))

        .arg(arg!(--"nnef-cycle" "Perform NNEF dump and reload before optimizing"))
        .arg(arg!(--"tflite-cycle" "Perform TFLITE dump and reload before optimizing"))

        .arg(arg!(--"no-nnef-tract-core" "Disable usage of tract-core extension in NNEF dump and load"))
        // deprecated: tract-core is now enabled by default
        .arg(arg!(--"nnef-tract-core" "no-op, kept for backward compatibility").hide(true))
        .arg(arg!(--"nnef-tract-resource" "Allow usage of tract-resource extension in NNEF dump and load"))
        .arg(arg!(--"nnef-tract-onnx" "Allow usage of tract-onnx extension in NNEF dump and load"))
        .arg(arg!(--"nnef-tract-pulse" "Allow usage of tract-pulse extension in NNEF dump and load"))
        .arg(arg!(--"nnef-tract-extra" "Allow usage of tract-extra extension in NNEF dump and load"))
        .arg(arg!(--"nnef-tract-transformers" "Allow usage of tract-transformers extension in NNEF dump and load"))
        .arg(arg!(--"nnef-extended-identifier" "Allow usage of the i\"...\" syntax to escape identifier names"))
        .arg(arg!(--"nnef-extern-all-constants" "Do not inline small tensors"))
        .arg(arg!(--"nnef-lazy-weights" "Read the large .dat weights of an NNEF directory or uncompressed tar only when needed"))
        .arg(arg!(--opl "Activates all NNEF tract extensions (like --nnef-tract-*)"))


        .arg(arg!(--"threads" [THREADS] "Setup a thread pool for computing. 0 will guess the number of physical cores"))
        .arg(arg!(--"spin-pool" "With --threads, run on a spin pool whose calling thread takes part, instead of rayon"))
        .arg(arg!(--"threading-threshold" [ELEMENTS] "Element-count below which row-parallel ops (softmax, norm, elementwise) run inline. 0 always threads"))

        .arg(arg!(-O --optimize "Optimize before running"))
        .arg(arg!(--"assert-maximal-mm-quality-cost" [MAX] "Maximum value for quality category (0=assembly, 4=dreadful rust code)"))
        .arg(arg!(--pulse [PULSE] "Translate to pulse network"))

        .arg(arg!(--"machine-friendly" "Machine friendly output"))
        .arg(arg!(--"emit-jsonl" "Emit one JSON object per metric on stdout (bench-suite child contract)"))
        .arg(arg!(--"timeout" [SECONDS] "Kill the process after this many seconds"))

        .subcommand(Command::new("list-ops").about("List ops in TF/ONNX frameworks"))
        .subcommand(Command::new("list-runtimes").about("List runtimes"))
        .subcommand(Command::new("kernels").about("Print kernels for the current platform"))
        .subcommand(
            Command::new("routines")
                .about("Print the single-winner kernel matrix: every function by every machine")
                .arg(
                    Arg::new("isa")
                        .long("isa")
                        .num_args(1)
                        .help("List the kernels of this machine instead of the host's"),
                ),
        )
        .subcommand(Command::new("selection").about(
            "Dump what mmm selection answers for every machine, as one diffable sweep",
        ))
        .subcommand(hwbench::command())
        .subcommand(cost_model::command())
        .subcommand(
            Command::new("list-knobs").about("List runtime configuration knobs and their values"),
        );

    let compare = clap::Command::new("compare")
        .long_about("Compares the output of tract and tensorflow on randomly generated input.")
        .arg(
            Arg::new("stage")
                .long("stage")
                .value_parser(clap::builder::PossibleValuesParser::new(STAGES))
                .help("Loading pipeline stage to compare with"),
        )
        .arg(
            Arg::new("twice")
                .long("twice")
                .action(ArgAction::SetTrue)
                .help("Run twice and compare"),
        )
        .arg(Arg::new("npz").long("npz").num_args(1).help("NPZ file to compare against"))
        .arg(
            Arg::new("pbdir")
                .long("pbdir")
                .num_args(1)
                .help("protobuf directory file to compare against (like ONNX tests)"),
        )
        .arg(
            Arg::new("stream")
                .long("stream")
                .action(ArgAction::SetTrue)
                .help("Compare pulsed execution against non-pulsed reference"),
        )
        .group(
            ArgGroup::new("reference")
                .args(["npz", "pbdir", "stage", "twice", "stream"])
                .required(true),
        )
        .arg(
            Arg::new("cumulative")
                .long("cumulative")
                .action(ArgAction::SetTrue)
                .help("Do not reset with reference values at each node"),
        )
        .arg(
            Arg::new("resilient")
                .long("resilient")
                .action(ArgAction::SetTrue)
                .help("Try nodes one per one to mitigate crashes"),
        );
    let compare = run_options(compare);
    let compare = assertions_options(compare);
    app = app.subcommand(output_options(compare));

    let bench =
        clap::Command::new("bench").long_about("Benchmarks tract on randomly generated input.");
    let bench = run_options(bench);
    let bench = output_options(bench);
    let bench = bench_options(bench);
    let bench = assertions_options(bench);
    app = app.subcommand(bench);

    #[cfg(not(target_family = "wasm"))]
    {
        let criterion = clap::Command::new("criterion")
            .long_about("Benchmarks tract on randomly generated input using criterion.");
        let criterion = run_options(criterion);
        app = app.subcommand(criterion);
    }

    #[cfg(feature = "bench-suite")]
    {
        app = app.subcommand(bench_suite::command());
        app = app.subcommand(
            clap::Command::new("bench-expectations")
                .long_about("Emit per-metric expectations for one (triple, device) from bench-data history.")
                .arg(arg!(--"bench-data" <DIR> "bench-data checkout root"))
                .arg(arg!(--thresholds <PATH> "Threshold config TOML"))
                .arg(arg!(--triple <TRIPLE> "Target triple"))
                .arg(arg!(--device <DEVICE> "Device key"))
                .arg(arg!(--out <PATH> "Output expectations file")),
        );
        app = app.subcommand(
            clap::Command::new("bench-append")
                .long_about("Append one nightly run to the columnar bench-data branch.")
                .arg(arg!(--metrics <PATH> "Metrics file produced by bench-suite"))
                .arg(arg!(--out <DIR> "bench-data checkout root"))
                .arg(arg!(--triple <TRIPLE> "Target triple"))
                .arg(arg!(--device <DEVICE> "Device key"))
                .arg(arg!(--day [DATE] "Run day YYYY-MM-DD (default: today)"))
                .arg(arg!(--commit [SHA] "Benched commit, recorded against the run day")),
        );
        app = app.subcommand(bench_suite::diff_command());
        app = app.subcommand(
            clap::Command::new("bench-report")
                .long_about("Render the PR-vs-main bench comparison comment + job summary.")
                .arg(arg!(--results <DIR> "Dir of per-device result subdirs (meta.json + metrics)"))
                .arg(arg!(--"bench-data" <DIR> "bench-data checkout root (the nightly reference)"))
                .arg(arg!(--thresholds <PATH> "Threshold config TOML"))
                .arg(arg!(--"pr-sha" <SHA> "PR commit sha"))
                .arg(arg!(--out <PATH> "PR comment markdown output path"))
                .arg(arg!(--reds [PATH] "Also write each device's regressed runs (JSON, bench-suite --only ids)"))
                .arg(arg!(--templates [DIR] "Template dir (default: ci)"))
                .arg(arg!(--today [DATE] "Override today's date YYYY-MM-DD (for reproducible output)")),
        );
        app = app.subcommand(
            clap::Command::new("bench-merge")
                .long_about("Fold a rebench's per-device results into the previous run's, keeping each metric's best.")
                .arg(arg!(--previous <DIR> "Previous run's result dirs (meta.json + metrics)"))
                .arg(arg!(--results <DIR> "Rebench result dirs"))
                .arg(arg!(--out <DIR> "Merged result dirs")),
        );
        app = app.subcommand(
            clap::Command::new("bench-mt-report")
                .long_about("Render the thread-scaling (mt-ladder) table; no bench-data reference.")
                .arg(arg!(--results <DIR> "Dir of per-device result subdirs (meta.json + metrics)"))
                .arg(arg!(--"pr-sha" <SHA> "PR commit sha"))
                .arg(arg!(--out <PATH> "PR comment markdown output path")),
        );
    }

    app = app.subcommand(dump_subcommand());
    app = app.subcommand(layout_report::command());

    let run = clap::Command::new("run")
        .long_about("Run the graph")
        .arg(Arg::new("dump").long("dump").action(ArgAction::SetTrue).help("Show output"))
        .arg(
            Arg::new("save-outputs-npz")
                .long("save-outputs-npz")
                .alias("save-outputs")
                .num_args(1)
                .help("Save the outputs into a npz file"),
        )
        .arg(
            Arg::new("save-outputs-nnef")
                .long("save-outputs-nnef")
                .num_args(1)
                .help("Save the output tensor into a folder of nnef .dat files"),
        )
        .arg(
            Arg::new("steps")
                .long("steps")
                .action(ArgAction::SetTrue)
                .help("Show all inputs and outputs"),
        )
        .arg(
            Arg::new("save-steps")
                .long("save-steps")
                .num_args(1)
                .help("Save intermediary values as a npz file"),
        )
        .arg(
            Arg::new("check-f16-overflow")
                .long("check-f16-overflow")
                .action(ArgAction::SetTrue)
                .help("Check for f16 overflow in all outputs"),
        )
        .arg(
            Arg::new("assert-sane-floats")
                .long("assert-sane-floats")
                .action(ArgAction::SetTrue)
                .help("Check float for NaN and infinites at each step"),
        )
        .arg(
            Arg::new("streams")
                .long("streams")
                .num_args(1)
                .help("Run that many concurrent streams, a state each, and check every one of them against the same stream run alone"),
        )
        .arg(
            Arg::new("turns")
                .long("turns")
                .num_args(1)
                .help("Turns each stream feeds, cycling the input (default: what the input holds)"),
        )
        .arg(
            Arg::new("assert-occupancy")
                .long("assert-occupancy")
                .num_args(1)
                .help("Fail unless the autobatched turns carried that many sessions on average"),
        )
        .arg(
            Arg::new("per-turn-diff")
                .long("per-turn-diff")
                .action(ArgAction::SetTrue)
                .help("Print the worst diff against running alone, turn by turn"),
        );
    let run = run_options(run);
    let run = output_options(run);
    let run = assertions_options(run);
    app = app.subcommand(run);

    #[cfg(feature = "transformers")]
    {
        let llm_bench =
            clap::Command::new("llm-bench").long_about("llamas.cpp-style bench (tg128 and pp512)");
        let llm_bench = assertions_options(llm_bench);
        let llm_bench = run_options(llm_bench);
        let llm_bench = bench_options(llm_bench);
        app = app.subcommand(llm_bench);
    }

    let matches = app.get_matches();

    if let Some(timeout) = matches.get_one::<String>("timeout") {
        let seconds: u64 = timeout.parse().expect("--timeout value must be an integer (seconds)");
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(seconds));
            eprintln!("Timeout: process killed after {seconds}s");
            exit_process(124);
        });
    }

    let probe = if matches.get_flag("readings") {
        let file = fs::File::create("readings.out").unwrap();
        let mut probe = Probe::new(file).unwrap();
        probe.register_i64("progress").unwrap();
        let heartbeat =
            matches.get_one::<String>("readings-heartbeat").unwrap().parse::<f32>().unwrap();
        probe.spawn_heartbeat(std::time::Duration::from_secs_f32(heartbeat / 1000.0)).unwrap();
        Some(probe)
    } else {
        None
    };

    if ::std::env::var("TRACT_LOG").is_err() {
        let level = match matches.get_count("verbose") {
            0 => "cli=warn,tract=warn",
            1 => "cli=info,tract=info",
            2 => "cli=debug,tract=debug",
            _ => "cli=trace,tract=trace",
        };
        unsafe {
            std::env::set_var("TRACT_LOG", level);
        }
    }

    let env = env_logger::Env::default().filter_or("TRACT_LOG", "warn");

    env_logger::Builder::from_env(env).format_timestamp_nanos().init();
    info_usage("init", probe.as_ref());

    #[cfg(not(target_family = "wasm"))]
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("failed to install ring provider");

    let res = handle(matches, probe.as_ref());

    if let Err(e) = res {
        error!("{e:?}");
        exit_process(1);
    }

    info_usage("done", probe.as_ref());
    exit_process(0)
}

/// End the process with `code`. Once a wgpu device exists the exit handlers are skipped:
/// NVIDIA's Vulkan driver tears itself down from an atexit handler while its own shader
/// compile threads are still running, which crashes or hangs a process whose work is done.
fn exit_process(code: i32) -> ! {
    #[cfg(all(unix, not(target_family = "wasm"), feature = "wgpu"))]
    if tract_wgpu::wgpu_context_created() {
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        // SAFETY: `_exit` takes no pointers and does not return; skipping destructors and
        // atexit handlers is the point, and std's buffered stdout was flushed just above.
        unsafe { libc::_exit(code) };
    }
    std::process::exit(code)
}

#[allow(clippy::let_and_return)]
fn dump_subcommand() -> clap::Command {
    use clap::*;
    let dump = clap::Command::new("dump")
        .long_about("Dumps the graph in human readable form.")
        .arg(
            Arg::new("axes")
            .long("axes")
            .action(clap::ArgAction::SetTrue)
            .help("Compute and display axis tracking")
            )
        .arg(
            Arg::new("axes-names")
            .number_of_values(1)
            .action(clap::ArgAction::Append)
            .long("axes-names")
            .help("Gave meaningful names to axes: [node_name=]axis0,axis1,..,axisN (apply to first input if no node_name is provided)")
            )
        .arg(
            Arg::new("assert-cost")
            .long("assert-cost")
            .num_args(1)
            .help("Checks computed against the provided value (form: \"FMA(F32)=2060448 DIV(F32)=24576\")")
            )
        .arg(
            Arg::new("memory-arena")
            .long("memory-arena")
            .num_args(1)
            .help("Dump arena memory statistics to a JSON file (MacOS / iOS only)")
        )
        .arg(
            Arg::new("nnef-override-output-name")
            .number_of_values(1)
            .long("nnef-override-output-name")
            .help("Rename output before dumping network")
            )
        .arg(
            Arg::new("nnef-dir")
            .long("nnef-dir")
            .num_args(1)
            .help("Dump the network in NNEF format (as a directory)"),
            )
        .arg(
            Arg::new("nnef-tar")
            .long("nnef-tar")
            .num_args(1)
            .help("Dump the network in NNEF format (as a tar file)"),
            )
        .arg(
            Arg::new("nnef")
            .long("nnef")
            .num_args(1)
            .help("Dump the network in NNEF format (as a tar.gz file)"),
            )
        .arg(
            Arg::new("tflite")
            .long("tflite")
            .num_args(1)
            .help("Dump the network in TfLite format"),
            )
        .arg(
            Arg::new("compress-submodels")
            .long("compress-submodels")
            .action(clap::ArgAction::SetTrue)
            .help("Compress submodels if any (as a .tgz file)"),
        )
        .arg(
            Arg::new("nnef-deterministic")
            .long("nnef-deterministic")
            .action(clap::ArgAction::SetTrue)
            .help("If provided, will try to make output .nnef.tar files deterministic"),
            )
        .arg(
            Arg::new("nnef-graph")
            .long("nnef-graph")
            .num_args(1)
            .help("Dump the network definition (without the weights) as a graph.nnef-like file"),
            )
        .arg(
            Arg::new("inner")
            .number_of_values(1)
            .action(clap::ArgAction::Append)
            .long("inner")
            .help("Navigate to a sub-model"),
            )
        .arg(
            Arg::new("summary")
            .short('s')
            .long("summary")
            .action(clap::ArgAction::SetTrue)
            .help("Display a short summary: properties, model inputs and outputs"),
            );
    let dump = run_options(dump);
    let dump = output_options(dump);
    let dump = assertions_options(dump);
    let dump = bench_options(dump);
    dump
}

fn assertions_options(command: clap::Command) -> clap::Command {
    use clap::*;
    command
        .arg(
            Arg::new("approx")
            .value_parser(["exact", "close", "approximate", "very", "super", "ultra"])
            .default_value("close")
            .long("approx")
            .help("Approximation level used in assertions."),
            )
        .arg(
            Arg::new("approx-custom")
            .long("approx-custom")
            .num_args(1)
            .help("Approximation level used in assertions (atol, rtol, outlier ratio). 3 coma-separated floats."),
            )
        .arg(
            Arg::new("assert-output")
            .action(clap::ArgAction::Append)
            .number_of_values(1)
            .long("assert-output")
            .help("Fact to check the ouput tensor against (@filename, or 3x4xf32)"),
            )
        .arg(
            Arg::new("assert-output-bundle")
            .long("assert-output-bundle")
            .num_args(1)
            .help("Checks values against these tensor (.npz)"),
            )
        .arg(
            Arg::new("assert-output-fact")
            .long("assert-output-fact")
            .num_args(1)
            .help("Infered shape and datum type must match exactly this"),
            )
        .arg(
            Arg::new("assert-output-count")
            .long("assert-output-count")
            .num_args(1)
            .help("Check the number of outputs found."),
            )
        .arg(
            Arg::new("allow-missing-outputs")
            .long("allow-missing-outputs")
            .action(clap::ArgAction::SetTrue)
            .help("Allow missing output in checks")
            )
        .arg(
            Arg::new("assert-llm-rbo")
            .long("assert-llm-rbo")
            .num_args(1)
            .help("Use RBO (Rank-Biased Overlap) on logit output. Pass minimum similarity score (0.0-1.0)")
            )
        .arg(
            Arg::new("assert-llm-rbo-p")
            .long("assert-llm-rbo-p")
            .default_value("0.9")
            .help("RBO persistence parameter (default 0.9)")
            )
        .arg(
            Arg::new("assert-llm-rbo-depth")
            .long("assert-llm-rbo-depth")
            .default_value("100")
            .help("RBO max evaluation depth (default 100)")
            )
        .arg(
            Arg::new("assert-op-count")
            .value_parser(clap::builder::NonEmptyStringValueParser::new())
            .number_of_values(2)
            .value_names(["operator", "count"])
            .action(clap::ArgAction::Append)
            .long("assert-op-count")
            .help("Specified operator must appear exactly the specified number of times. This argument can appear multiple times."),
            )
        .arg(
            Arg::new("assert-op-only")
            .long("assert-op-only")
            .num_args(1)
            .help("Assert all ops match the given comma-separated patterns (prefix* or exact)"),
            )
}

fn bench_options(command: clap::Command) -> clap::Command {
    use clap::*;
    command.args(&[
                 arg!(--"warmup-time" [warmup_time] "Time to run (approx.) before starting the clock."),
                 arg!(--"warmup-loops" [warmup_loops] "Number of loops to run before starting the clock."),
                 arg!(--"max-loops" [max_iters] "Sets the maximum number of iterations for each node [default: 100_000].").alias("max-iters"),
                 arg!(--"max-time" [max_time] "Sets the maximum execution time for each node (in ms) [default: 5000]."),
                 arg!(--"streams" [streams] "Saturate that many concurrent streams, one thread and one state each, instead of benching a single one. Under --turn-period, the load offered instead; under --capacity, the ceiling the search stops at."),
                 arg!(--"turn-period" [turn_period] "Wall-clock milliseconds one turn's input covers, pacing the streams against real time instead of saturating them."),
                 arg!(--"deadline" [deadline] "Milliseconds a turn may add over the arrival of its input before it counts as late [default: the turn period]."),
                 arg!(--"deadline-quantile" [quantile] "Quantile of added latency the deadline is read at [default: 0.99]."),
                 arg!(--"capacity" "Search the largest paced load which meets the deadline, doubling then bisecting up to the ceiling.").action(ArgAction::SetTrue),
                 arg!(--"session-duration" [session_duration] "Mean milliseconds a session is held before it leaves and another is admitted in its place, keeping the population steady. Off by default: sessions last the whole trial.") ])
}

fn run_options(command: clap::Command) -> clap::Command {
    use clap::*;
    command
        .arg(
            Arg::new("input-from-npz")
            .long("input-from-npz")
            .alias("input-from-bundle")
            .num_args(1)
            .help("Path to an input container (.npz). This sets tensor values."),
            )
        .arg(
            Arg::new("set")
                .long("set")
                .action(clap::ArgAction::Append)
                .number_of_values(1)
                .help("Bind a runtime symbol before running the model. RHS is a TDim expression \
                       reduced to i64 against symbols set so far (--set S=12, --set T=2*S)."),
        )
        .arg(
            Arg::new("input-from-nnef").long("input-from-nnef").num_args(1).help(
                "Path to a directory containing input tensors in NNEF format (.dat files). This sets tensor values.",
                ),
                )
        .arg(arg!(--pp [pp] "Random input for LLM-like prompt processing"))
        .arg(arg!(--tg [tg] "Random input for LLM-like text generation"))
        .arg(Arg::new("skip-order-opt-ram")
            .long("skip-order-opt-ram")
            .action(clap::ArgAction::SetTrue)
            .help("Plan node evaluation order without RAM optimisation"),
            )
        .arg(
            Arg::new("allow-random-input")
            .short('R')
            .long("allow-random-input")
            .action(clap::ArgAction::SetTrue)
            .help("Will use random generated input"),
            )
        .arg(
            Arg::new("random-range")
            .long("random-range")
            .num_args(1)
            .action(clap::ArgAction::Append)
            .help("Constraint random values to a given range (example: input=1.0..10.0)"),
            )
        .arg(
            Arg::new("allow-float-casts")
            .long("allow-float-casts")
            .action(clap::ArgAction::SetTrue)
            .help("Allow casting between f16, bf16, f32 and f64 around model"),
            )
        .arg(
            Arg::new("metal-gpu-trace")
                .long("metal-gpu-trace")
                .num_args(1)
                .help("Capture Metal GPU trace and save it at given path. Only available on MacOS and iOS")
        )
        .arg(
            Arg::new("cuda-gpu-trace")
                .long("cuda-gpu-trace")
                .action(clap::ArgAction::SetTrue)
                .help("Capture CUDA GPU trace. Must be used with nsys profile -c cudaProfilerApi before cargo command")
        )
        .arg(
            Arg::new("prompt-chunk-size")
                .long("prompt-chunk-size")
                .number_of_values(1)
                .help("Set prompt chunk size. Help splitting too big prompts")
        )
        .arg(
            Arg::new("drop-partial-pulse")
                .long("drop-partial-pulse")
                .action(clap::ArgAction::SetTrue)
                .help("Truncate input to a multiple of the pulse size, dropping trailing frames")
        )
}

fn output_options(command: clap::Command) -> clap::Command {
    use clap::*;
    command
        .args(&[
            arg!(--"natural-order" "dump nodes in id order instead of evaluation order"),
            arg!(--"opt-ram-order" "dump nodes in RAM optimising order"),
            arg!(-q --quiet "don't dump"),
        ])
        .arg(
            Arg::new("debug-op")
                .long("debug-op")
                .action(ArgAction::SetTrue)
                .help("show debug dump for each op"),
        )
        .arg(Arg::new("node-id").long("node-id").num_args(1).help("Select a node to dump"))
        .arg(Arg::new("successors").long("successors").num_args(1).help("Show successors of node"))
        .arg(Arg::new("op-name").long("op-name").num_args(1).help("Select one op to dump"))
        .arg(Arg::new("node-name").long("node-name").num_args(1).help("Select one node to dump"))
        .arg(
            Arg::new("const")
                .long("const")
                .action(ArgAction::SetTrue)
                .help("also display consts nodes"),
        )
        .arg(
            Arg::new("info")
                .long("info")
                .action(ArgAction::SetTrue)
                .help("show op inner information"),
        )
        .arg(
            Arg::new("io-long")
                .long("io-long")
                .action(ArgAction::SetTrue)
                .help("show full i/o information"),
        )
        .arg(
            Arg::new("io-none")
                .long("io-none")
                .action(ArgAction::SetTrue)
                .help("hide i/o information"),
        )
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .help("dump performance info as json"),
        )
        .arg(
            Arg::new("audit-json")
                .long("audit-json")
                .action(ArgAction::SetTrue)
                .help("dump full model graph as JSON for machine consumption"),
        )
        .arg(
            Arg::new("mm")
                .long("mm")
                .action(ArgAction::SetTrue)
                .help("display Matrix Multiplication report"),
        )
        .arg(
            Arg::new("outlet-labels")
                .long("outlet-labels")
                .action(ArgAction::SetTrue)
                .help("display outlet labels"),
        )
        .arg(
            Arg::new("cost")
                .long("cost")
                .action(ArgAction::SetTrue)
                .help("Include const information"),
        )
        .arg(
            Arg::new("tmp_mem_usage")
                .long("tmp-mem-usage")
                .action(ArgAction::SetTrue)
                .help("Include temporary memory usage information"),
        )
        .arg(
            Arg::new("profile")
                .long("profile")
                .action(ArgAction::SetTrue)
                .help("Include results for profile run"),
        )
        .arg(
            Arg::new("folded")
                .long("folded")
                .action(ArgAction::SetTrue)
                .help("Don't display submodel informations"),
        )
        .arg(
            Arg::new("invariants")
                .long("invariants")
                .action(ArgAction::SetTrue)
                .help("Display operators invariants"),
        )
}

/// Handles the command-line input.
fn handle(matches: clap::ArgMatches, probe: Option<&Probe>) -> TractResult<()> {
    match matches.subcommand() {
        Some(("list-runtimes", _)) => {
            tract_core::runtime::runtimes().for_each(|ir| {
                println!(" * {}", ir.name());
            });
            return Ok(());
        }
        Some(("list-knobs", _)) => {
            let name_style = White.bold();
            let shown = |s: String| if s.is_empty() { "(unset)".to_string() } else { s };
            for k in tract_core::knobs::all() {
                let current = shown((k.current)());
                let default = shown((k.default)());
                let from = match (k.source)() {
                    tract_core::knobs::KnobSource::Default => String::new(),
                    source => format!(", from {source}"),
                };
                let suffix =
                    if current != default { format!(", default {default}{from}") } else { from };
                let reach = match k.reach {
                    tract_core::knobs::KnobReach::Global => "",
                    tract_core::knobs::KnobReach::Load => ", load",
                    tract_core::knobs::KnobReach::Prepare => ", prepare",
                };
                println!(
                    "{} = {current}  [{}{reach}{suffix}]",
                    name_style.paint(k.name),
                    k.type_name
                );
                println!("    {}\n", k.doc);
            }
            return Ok(());
        }
        Some(("list-ops", _)) => {
            #[cfg(feature = "onnx")]
            {
                let onnx = tract_onnx::onnx();
                let names = onnx.op_register.0.keys().sorted().join(", ");
                println!("Onnx:\n");
                println!("{names}");
                println!("\n");
            }
            #[cfg(feature = "tf")]
            {
                let tf = tract_tensorflow::tensorflow();
                let names = tf.op_register.0.keys().sorted().join(", ");
                println!("Tensorflow:\n");
                println!("{names}");
                println!("\n");
            }
            return Ok(());
        }
        Some(("hwbench", m)) => return hwbench::handle(m),
        Some(("cost-model", m)) => return cost_model::handle(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-suite", m)) => return bench_suite::handle(m, matches.get_flag("spin-pool")),
        #[cfg(feature = "bench-suite")]
        Some(("bench-append", m)) => return bench_append::handle(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-expectations", m)) => return bench_expectations::handle(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-diff", m)) => return bench_suite::diff(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-report", m)) => return bench_report::handle(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-merge", m)) => return bench_report::handle_merge(m),
        #[cfg(feature = "bench-suite")]
        Some(("bench-mt-report", m)) => return bench_report::handle_mt(m),
        Some(("routines", m)) => {
            return routines::dump(m.get_one::<String>("isa").map(String::as_str));
        }
        Some(("selection", _)) => return selection::dump(),
        Some(("kernels", _)) => {
            println!();
            fn colored_name(m: &dyn MatMatMul) -> String {
                let color = if m.emulated() {
                    LightRed
                } else if m.arch().is_some() {
                    Green
                } else {
                    White
                };
                format!(
                    "{} {}",
                    color.paint(m.name()),
                    match m.boost().signum() {
                        1 => Green.paint("●"),
                        -1 => Red.paint("●"),
                        _ => "-".to_string().into(),
                    }
                )
            }
            println!("{}", White.bold().paint("# By implementation"));
            println!();
            for m in tract_linalg::MmmDispatch::native().runnable() {
                println!(
                    "{} · {:?} level {} boost {} -> {:?}",
                    colored_name(&**m),
                    m.isa(),
                    m.isa().level(),
                    m.boost(),
                    m.stores()
                );
                for packings in m.packings() {
                    println!("   - {:?} • {:?}", packings.0, packings.1);
                }
            }
            println!();
            println!("{}", White.bold().paint("# By weights"));
            println!();
            for w in [
                WeightType::Plain(f16::datum_type()),
                WeightType::Plain(f32::datum_type()),
                WeightType::Plain(f64::datum_type()),
                WeightType::Plain(i8::datum_type()),
                WeightType::from(Q4_0),
            ] {
                println!("{}", White.bold().paint(format!("{w:?}")));
                for packing in tract_linalg::MmmDispatch::native()
                    .all_possible_packing(w)
                    .sorted_by_key(|f| format!("{f:?}"))
                    .dedup()
                {
                    println!("  * {packing:?}");
                    for mmm in tract_linalg::MmmDispatch::native().runnable() {
                        for (ix, p) in mmm.packings().iter().enumerate() {
                            if p.0.dyn_eq(packing) {
                                println!(
                                    "    - {} ({ix}) {:?} {:?}",
                                    colored_name(&**mmm),
                                    p.0,
                                    p.1
                                );
                            } else if let Some(pe) = tract_linalg::MmmDispatch::native()
                                .panel_extractors()
                                .iter()
                                .find(|pe| pe.from.dyn_eq(packing) && p.0.dyn_eq(&pe.to))
                            {
                                println!(
                                    "    - {} ({ix}) {:?} {:?} using {}",
                                    colored_name(&**mmm),
                                    p.0,
                                    p.1,
                                    pe.name
                                );
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
        Some(("dump", m)) if m.contains_id("metal-gpu-trace") => {
            // Set env variable before loading metal lib
            unsafe {
                std::env::set_var("METAL_CAPTURE_ENABLED", "1");
                std::env::set_var("METAL_DEVICE_WRAPPER_TYPE", "1");
            }
        }
        _ => (),
    }

    let builder_result = Parameters::from_clap(&matches, probe);
    #[allow(unused_mut)]
    let mut params = match builder_result {
        Ok(params) => params,
        Err(e) => {
            if let Some(params::ModelBuildingError(broken_model, _)) = e.downcast_ref() {
                let mut broken_model: Box<dyn Model> =
                    tract_hir::tract_core::dyn_clone::clone(broken_model);
                let annotations = Annotations::from_model(broken_model.as_ref())?;
                let display_params = if let Some(("dump", sm)) = matches.subcommand() {
                    display_params_from_clap(&matches, sm)?
                } else {
                    DisplayParams::default()
                };

                if broken_model.output_outlets().len() == 0 {
                    broken_model.auto_outputs()?;
                }
                tract_libcli::terminal::render(
                    broken_model.as_ref(),
                    &annotations,
                    &display_params,
                )?;
            }
            Err(e)?
        }
    };

    let mut need_optimisations = false;

    #[cfg(feature = "multithread-mm")]
    if let Some(threads) = matches.get_one::<String>("threads") {
        let threads: usize = threads.parse()?;
        let threads = if threads == 0 { num_cpus::get_physical() } else { threads };
        let executor = if matches.get_flag("spin-pool") {
            multithread::Executor::spin(threads)
        } else {
            multithread::Executor::multithread(threads)
        };
        multithread::set_default_executor(executor);
    }
    #[cfg(not(feature = "multithread-mm"))]
    if matches.get_one::<String>("threads").is_some() {
        bail!("tract is compiled without multithread support")
    }
    #[cfg(feature = "multithread-mm")]
    if let Some(threshold) = matches.get_one::<String>("threading-threshold") {
        multithread::set_threading_element_threshold(threshold.parse()?);
    }

    match matches.subcommand() {
        Some(("bench", m)) => {
            need_optimisations = true;
            bench::handle(&params, m, &params::bench_limits_from_clap(m)?)
        }

        #[cfg(not(target_family = "wasm"))]
        Some(("criterion", m)) => {
            need_optimisations = true;
            bench::criterion(&params, &matches, m)
        }

        Some(("compare", m)) => {
            compare::handle(&mut params, &matches, m, display_params_from_clap(&matches, m)?)
        }

        Some(("run", m)) => run::handle(&params, &matches, m),

        Some(("layout-report", m)) => layout_report::handle(&params, m),

        None => dump::handle(
            &params,
            &DisplayParams::default(),
            &matches,
            &dump_subcommand().get_matches_from::<_, &'static str>([]),
            &BenchLimits::default(),
            vec![],
        ),

        Some(("dump", m)) => {
            need_optimisations = m.get_flag("profile");
            let inner = m
                .get_many::<String>("inner")
                .map(|ss| ss.map(|s| s.to_string()).collect())
                .unwrap_or_default();
            dump::handle(
                &params,
                &display_params_from_clap(&matches, m)?,
                &matches,
                m,
                &params::bench_limits_from_clap(m)?,
                inner,
            )
        }

        #[cfg(feature = "transformers")]
        Some(("llm-bench", m)) => {
            need_optimisations = true;
            llm::handle(&params, &matches, m, &params::bench_limits_from_clap(m)?, probe)
        }

        Some((s, _)) => bail!("Unknown subcommand {}.", s),
    }?;

    if need_optimisations {
        let style = nu_ansi_term::Style::new().fg(nu_ansi_term::Color::Red).bold();
        if cfg!(debug_assertions) {
            warn!("{}", style.paint("Profiling a debug build of tract!"));
        }
        if !matches.get_flag("cuda")
            && !matches.get_flag("metal")
            && !matches.get_flag("optimize")
            && !matches.contains_id("runtime")
        {
            warn!("{}", style.paint("Profiling a non-optimized model. Use -O or a runtime."));
        }
    }
    Ok(())
}

fn nnef(matches: &clap::ArgMatches) -> tract_nnef::internal::Nnef {
    let mut fw = tract_nnef::nnef();
    if matches.get_flag("nnef-tract-onnx") || matches.get_flag("opl") {
        #[cfg(feature = "onnx")]
        {
            use tract_onnx::WithOnnx;
            fw = fw.with_onnx();
        }
        #[cfg(not(feature = "onnx"))]
        {
            panic!("tract is build without ONNX support")
        }
    }
    if matches.get_flag("nnef-tract-pulse") || matches.get_flag("opl") {
        #[cfg(feature = "pulse-opl")]
        {
            use tract_pulse::WithPulse;
            fw = fw.with_pulse();
        }
        #[cfg(not(feature = "pulse-opl"))]
        {
            panic!("tract is build without pulse-opl support")
        }
    }
    if matches.get_flag("nnef-tract-extra") || matches.get_flag("opl") {
        #[cfg(feature = "extra")]
        {
            use tract_extra::WithTractExtra;
            fw = fw.with_tract_extra();
        }
        #[cfg(not(feature = "extra"))]
        {
            panic!("tract is build without tract-extra support")
        }
    }
    if matches.get_flag("nnef-tract-transformers")
        || matches.get_flag("llm")
        || matches.get_flag("opl")
    {
        #[cfg(feature = "transformers")]
        {
            use tract_transformers::WithTractTransformers;
            fw = fw.with_tract_transformers();
        }
        #[cfg(not(feature = "transformers"))]
        {
            panic!("tract is build without tract-transformers support")
        }
    }
    if matches.get_flag("no-nnef-tract-core") {
        fw = fw.without_tract_core();
    }
    if matches.get_flag("nnef-tract-resource") || matches.get_flag("opl") {
        use tract_nnef_resources::internal::JsonLoader;
        fw = fw.with_tract_resource().with_resource_loader(JsonLoader);
    }
    if matches.get_flag("nnef-extended-identifier") || matches.get_flag("opl") {
        fw.allow_extended_identifier_syntax(true);
    }
    if matches.get_flag("nnef-extern-all-constants") {
        fw.extern_all_constants(true);
    }
    if matches.get_flag("nnef-lazy-weights") {
        fw = fw.with_lazy_weights(true);
    }
    fw
}

#[cfg(test)]
mod precision_policy {
    /// The CLI links every crate that can declare a deviation, so its test binary sees them all.
    #[test]
    fn declared_deviations_match_the_policy() {
        let policy = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../doc/precision-policy.md"
        ))
        .unwrap();
        tract_core::tract_data::precision::check_against_policy(&policy).unwrap();
    }
}
