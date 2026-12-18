//! Canonical machine identity. Inference does not read this module.

mod cgroup;
mod format;
mod host;
mod identity;

pub use cgroup::current as current_cgroup;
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

/// First line of every wisdom file. Bump the number when the canonical
/// identity encoding or the meaning of a stored field changes.
pub const FORMAT_HEADER: &str = "# tract wisdom 1";

/// Bump when a probe's unit or meaning changes. Files from another version
/// are incompatible.
pub const PROBE_VERSION: u32 = 1;
