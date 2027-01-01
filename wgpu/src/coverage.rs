//! Load-time coverage check.
//!
//! Without JSPI a mid-graph GPU→CPU readback cannot complete in a browser.
//! [`ensure_wgpu_coverage`] still fails with named ops for that case.
//! The wgpu `Runtime::prepare` path skips it when
//! [`crate::hybrid_fallback_available`] (native blocking poll, or wasm built
//! with `--features jspi` on a JSPI browser): uncovered ops run on tract's
//! CPU kernels instead.

use tract_core::internal::*;

pub use tract_gpu::coverage::{UncoveredOp, mid_graph_readbacks, uncovered_ops};

/// Reject a model that would read back from the device before it is done.
pub fn ensure_wgpu_coverage(model: &TypedModel) -> TractResult<()> {
    let bad = mid_graph_readbacks(model)?;
    if bad.is_empty() {
        return Ok(());
    }
    let list =
        bad.iter().map(|u| format!("{} (node {:?})", u.op, u.node)).collect::<Vec<_>>().join(", ");
    bail!(
        "tract-wgpu cannot run this model; no GPU kernel for: {list}. \
         Mid-graph CPU fallback is not supported without JSPI."
    )
}
