//! Optional rejection of device-to-host boundaries consumed inside a prepared graph.

use tract_core::internal::*;

pub use tract_gpu::coverage::{UncoveredOp, mid_graph_readbacks, uncovered_ops};

tract_core::declare_knob!(
    prepare TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS,
    bool,
    false,
    "Reject prepared Metal graphs whose device-to-host boundaries have in-graph consumers."
);

/// Reject a prepared graph with in-graph consumers of device-to-host boundaries.
/// Host-only prologues and terminal output synchronization are allowed. This checks the
/// graph, not runtime materialization, output ownership, or CPU waits.
pub fn ensure_metal_coverage(model: &TypedModel) -> TractResult<()> {
    let bad = mid_graph_readbacks(model)?;
    ensure!(
        bad.is_empty(),
        "tract-metal model requires mid-graph device-to-host synchronization for: {}",
        bad.iter()
            .map(|op| format!("{} (node {:?})", op.op, op.node))
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}
