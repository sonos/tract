//! File cache of machine costs.
//!
//! A knob that is not at its compiled default wins over a stored measure.
//! [`resolve_rayon`] records that choice when a private rayon pool is built.
//! [`consider_auto_rayon`] may fill a missing entry first, and only when
//! `TRACT_WISDOM_AUTO` is set. The row-parallel element gate reads the pool's
//! hot launch, L2 stream, and measured scaling. Matmul gates keep their compiled
//! constants. An
//! explicit element threshold still wins, and a missing measure leaves `32768`.
//! A stored matmul kernel is used only for the shape and executor width it was
//! raced at.

mod auto;
mod cgroup;
mod file;
mod format;
mod host;
mod identity;
pub(crate) mod mmm;
mod mmm_calibrate;
mod mmm_race;
mod probes;
mod resolve;

pub use auto::consider_auto_rayon;
pub use cgroup::current as current_cgroup;
pub use file::SectionView;
pub use file::StoreError;
pub use file::Wisdom;
pub use file::cache_dir;
pub use file::cache_file;
pub use file::clear;
pub use file::load;
pub use file::store;
pub use format::EPOCH_ZERO;
pub use format::LoadError;
pub use format::Parsed;
pub use format::SectionUpdate;
pub use format::apply;
pub use format::parse;
pub use format::render;
pub use identity::Cgroup;
pub use identity::CoreProfile;
pub use identity::DetectError;
pub use identity::MachineId;
pub use mmm_calibrate::MMM_CALIBRATE_BUDGET;
pub use mmm_calibrate::MmmCalibrateRequest;
pub use mmm_calibrate::calibrate_mmm;
pub use mmm_race::MmmFuse;
pub use mmm_race::MmmRaceCase;
pub use mmm_race::RaceOutcome;
pub use mmm_race::Raced;
pub use mmm_race::race_mmm_case;
pub use probes::CALIBRATE_BUDGET;
pub use probes::CalibrateReport;
pub use probes::CalibrateRequest;
pub use probes::EXPLICIT_HOT_REGIONS;
pub use probes::EXPLICIT_REPEATS;
pub use probes::ExecutorKind;
pub use probes::FieldNote;
pub use probes::Power;
pub use probes::ProbeError;
pub use probes::accepted_sample;
pub use probes::accepted_scaling;
pub use probes::accepted_stream;
pub use probes::calibrate;
pub use probes::current_power;
pub use probes::default_widths;
pub use probes::dram_from_pair;
pub use probes::parse_width_list;
#[cfg(feature = "multithread-mm")]
pub use probes::sample_launch;
#[cfg(feature = "multithread-mm")]
pub use probes::sample_scaling;
#[cfg(feature = "multithread-mm")]
pub use probes::sample_stream;
pub use resolve::CostLayer;
pub use resolve::ParallelCosts;
pub use resolve::ResolvedCost;
pub use resolve::element_split_threshold;
pub use resolve::resolve_rayon;

/// First line of every wisdom file. Bump the number when the canonical
/// identity encoding or the meaning of a stored field changes.
pub const FORMAT_HEADER: &str = "# tract wisdom 1";

/// Bump when a probe's unit or meaning changes. Files from another version
/// are incompatible.
pub const PROBE_VERSION: u32 = 1;

/// Largest file `load` will accept, not counting the extra byte used to notice overflow.
pub const MAX_BYTES: usize = 256 * 1024;

/// Whether executor resolution should consult a wisdom file. Explicit cache
/// operations ignore this and still run.
pub fn enabled() -> bool {
    !crate::knobs::TRACT_DISABLE_WISDOM.get()
}
