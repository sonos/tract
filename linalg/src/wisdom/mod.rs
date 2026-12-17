//! File cache of machine costs. Inference does not read this module.
//!
//! A knob that is not at its compiled default wins over anything stored here.
//! That resolution is not wired in yet: [`enabled`] reports `TRACT_DISABLE_WISDOM`,
//! and [`load`], [`store`], and [`clear`] are the explicit cache operations.

mod file;
mod format;
mod host;
mod identity;
mod probes;

pub use file::SectionView;
pub use file::StoreError;
pub use file::Wisdom;
pub use file::cache_dir;
pub use file::cache_file;
pub use file::clear;
pub use file::load;
pub use file::store;
pub use format::LoadError;
pub use format::SectionUpdate;
pub use identity::Cgroup;
pub use identity::CoreProfile;
pub use identity::DetectError;
pub use identity::MachineId;
pub use probes::CalibrateReport;
pub use probes::CalibrateRequest;
pub use probes::ExecutorKind;
pub use probes::FieldNote;
pub use probes::Power;
pub use probes::ProbeError;
pub use probes::calibrate;
pub use probes::current_power;
pub use probes::default_widths;
pub use probes::parse_width_list;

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
