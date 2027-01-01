//! Static diagnostics for host operations and device-to-host boundaries in prepared graphs.

use crate::fact::DeviceTypedFactExt;
use crate::sync::{DeviceSync, DeviceSyncKind};
use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_core::ops::source::TypedSource;

/// A host operation identified while inspecting a prepared GPU graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncoveredOp {
    pub node: String,
    pub op: String,
}

fn is_glue(node: &TypedNode) -> bool {
    node.op_is::<TypedSource>() || node.op_is::<Const>() || node.op_is::<DeviceSync>()
}

/// Nodes the backend cannot run, in eval order. Glue (Source, Const, DeviceSync)
/// is ignored; everything else must produce `DeviceFact` outputs.
pub fn uncovered_ops(model: &TypedModel) -> TractResult<Vec<UncoveredOp>> {
    let mut out = Vec::new();
    for id in model.eval_order()? {
        let node = &model.nodes()[id];
        if is_glue(node) {
            continue;
        }
        let facts = model.node_output_facts(id)?;
        if facts.iter().all(|f| f.as_device_fact().is_some()) {
            continue;
        }
        out.push(UncoveredOp { node: node.name.to_string(), op: node.op.name().to_string() });
    }
    Ok(out)
}

/// Nodes that read a tensor brought back from the device, in eval order: each needs a
/// readback before the model is done. Nodes on the CPU fed from the host alone, such as a
/// prologue over the model's inputs, are not among them.
pub fn mid_graph_readbacks(model: &TypedModel) -> TractResult<Vec<UncoveredOp>> {
    let mut out = Vec::new();
    for id in model.eval_order()? {
        let node = &model.nodes()[id];
        if !node.op_as::<DeviceSync>().is_some_and(|s| s.kind == DeviceSyncKind::ToHost) {
            continue;
        }
        for succ in &node.outputs[0].successors {
            let reader = model.node(succ.node);
            out.push(UncoveredOp {
                node: reader.name.to_string(),
                op: reader.op.name().to_string(),
            });
        }
    }
    Ok(out)
}
