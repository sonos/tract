use super::OptimizerSession;
use super::TypedPass;
use crate::internal::*;
use crate::model::*;
use crate::ops::binary::TypedBinOp;
use crate::ops::dummy::Dummy;
use crate::ops::einsum::EinSum;
use crate::ops::konst::Const;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::fmt::Debug;

use crate::ops::change_axes::*;

#[derive(Clone, Default)]
pub struct ChangeAxes(HashSet<crate::ops::change_axes::AxisChange>, usize);

impl Debug for ChangeAxes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChangeAxes")
    }
}

impl TypedPass for ChangeAxes {
    fn reset(&mut self) -> TractResult<()> {
        self.0.clear();
        self.1 = 0;
        Ok(())
    }
    fn next(
        &mut self,
        _session: &mut OptimizerSession,
        model: &TypedModel,
    ) -> TractResult<Option<TypedModelPatch>> {
        let mut explored: HashSet<AxisChange> = Default::default();
        let mut interfaces = model.output_outlets()?.to_vec();
        interfaces.extend(model.input_outlets()?.iter());
        for node in &model.nodes[self.1..] {
            if node.op_is::<Dummy>() {
                continue;
            }
            for suggestion in node.op.suggested_axis_changes()? {
                let outlet = suggestion.0.as_outlet(node);
                let change = AxisChange { outlet, op: suggestion.1 };
                if self.0.insert(change.clone())
                    && let Some((patch, _)) =
                        change_axes(model, &change, &interfaces, &[], &mut explored)
                            .with_context(|| format!("Making patch for {change:?} from {node}"))?
                {
                    self.1 = node.id;
                    return Ok(Some(patch));
                }
            }
            for (slot, fact) in node.outputs.iter().enumerate() {
                for (ix, dim) in fact.fact.shape.iter().enumerate() {
                    if dim.is_one() {
                        let change =
                            AxisChange { outlet: OutletId::new(node.id, slot), op: AxisOp::Rm(ix) };
                        if self.0.insert(change.clone())
                            && let Some((patch, _)) =
                                change_axes(model, &change, &interfaces, &[], &mut explored)
                                    .with_context(|| {
                                        format!("Making patch for {change:?} from {node}")
                                    })?
                        {
                            self.1 = node.id;
                            return Ok(Some(patch));
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}

#[allow(clippy::type_complexity)]
pub fn change_axes(
    model: &TypedModel,
    change: &AxisChange,
    locked: &[OutletId],
    bounds: &[TVec<OutletId>],
    explored: &mut HashSet<AxisChange>,
) -> TractResult<Option<(TypedModelPatch, TVec<(InOut, AxisOp)>)>> {
    if explored.contains(change) {
        debug!("  Not considering change because deja vu {change:?}");
        return Ok(None);
    }
    if model
        .node(change.outlet.node)
        .op_as::<Const>()
        .is_some_and(|c| c.val().volume() == 1 && c.val().is_plain_ram())
    {
        debug!("  Not considering change from const {change:?}");
        return Ok(None);
    }
    debug!("  Considering change {change:?}");
    let mut todo_changes = vec![(change.clone(), None)];
    let mut changed_wires: HashMap<TVec<OutletId>, AxisOp> = HashMap::new();
    let bound_outlets = |o: OutletId| -> TVec<OutletId> {
        bounds.iter().find(|b| b.contains(&o)).cloned().unwrap_or_else(|| tvec!(o))
    };
    changed_wires.insert(bound_outlets(change.outlet), change.op.clone());
    let mut changed_ops: HashMap<usize, Box<dyn TypedOp>> = HashMap::new();
    let mut rewired_scalar_input: HashMap<InletId, (OutletId, AxisOp)> = Default::default();
    let mut replaced_const_input: HashMap<InletId, Arc<Tensor>> = Default::default();
    while let Some((change, emitter)) = todo_changes.pop() {
        rule_if!(explored.insert(change.clone()));
        let outlet_group = bound_outlets(change.outlet);
        for &outlet in &outlet_group {
            if locked.contains(&outlet) {
                debug!("    Change {change:?} blocked by locked interface {outlet:?}");
                return Ok(None);
            }
            let mut interfaces: Vec<(usize, InOut)> = vec![(outlet.node, InOut::Out(outlet.slot))];
            for inlet in model.outlet_successors(outlet) {
                interfaces.push((inlet.node, InOut::In(inlet.slot)));
            }
            for (node_id, io) in interfaces {
                if Some(node_id) == emitter {
                    continue;
                }
                let node = model.node(node_id);
                // if this is a revisit...
                let op = if let Some(op) = changed_ops.get(&node_id) {
                    trace!("  Change {:?} revisiting {}", change, model.node(node_id));
                    if op.is::<EinSum>() {
                        // FIXME Einsum can swallow any combination of axis change on all interfaces
                        op
                    } else {
                        debug!("  Change {:?} blocked: revisiting {}", change, model.node(node_id));
                        return Ok(None);
                    }
                } else {
                    &node.op
                };
                let more = op
                    .change_axes(model, node, io, &change.op)
                    .with_context(|| format!("Propagating {change:?} to node {node}"))?;
                if more.is_none() {
                    debug!("    Propagation of {change:?} blocked by {node}");
                    return Ok(None);
                }
                let AxisChangeConsequence { substitute_op, wire_changes, input_values } =
                    more.unwrap();
                for (slot, value) in input_values {
                    if !model.node(node.inputs[slot].node).op_is::<Const>() {
                        debug!(
                            "    Change {change:?} blocked: {node} replaces a non-constant input"
                        );
                        return Ok(None);
                    }
                    replaced_const_input.insert(InletId::new(node.id, slot), value);
                }
                trace!("    Change {:?} enters {} from {:?}", change.op, node, io);
                trace!("       propagates as {wire_changes:?}");
                if let Some(op) = substitute_op {
                    trace!("       replace op by {op:?}");
                    changed_ops.insert(node.id, op);
                }
                let mut inputs_per_group: Option<HashMap<TVec<OutletId>, usize>> = None;
                for (wire, op) in wire_changes.iter().cloned() {
                    let outlet = wire.as_outlet(node);
                    // stop upstram propagation to a scalar constant: we will clone it and alter it
                    // at patch generation time
                    if let InOut::In(inlet) = wire
                        && model
                            .node(outlet.node)
                            .op_as::<Const>()
                            .is_some_and(|k| k.val().volume() == 1 && !k.val().stays_lazy())
                    {
                        rewired_scalar_input.insert(InletId::new(node.id, inlet), (outlet, op));
                        continue;
                    }
                    let outlet_group = bound_outlets(wire.as_outlet(node));
                    match changed_wires.entry(outlet_group.clone()) {
                        Entry::Vacant(entry) => {
                            // The emitter is not revisited: its other inputs fed by these
                            // outlets must have accepted the same change. An input wire whose
                            // outlets feed no other input of the node has nothing to check.
                            let shared = match wire {
                                InOut::In(_) => inputs_per_group
                                    .get_or_insert_with(|| {
                                        let mut counts = HashMap::new();
                                        for input in &node.inputs {
                                            *counts.entry(bound_outlets(*input)).or_default() += 1;
                                        }
                                        counts
                                    })
                                    .get(&outlet_group)
                                    .is_some_and(|&count| count > 1),
                                InOut::Out(_) => true,
                            };
                            if shared
                                && node.inputs.iter().enumerate().any(|(slot, input)| {
                                    outlet_group.contains(input)
                                        && !wire_changes.contains(&(InOut::In(slot), op.clone()))
                                })
                            {
                                if let InOut::In(inlet) = wire
                                    && let Some(konst) = model.node(outlet.node).op_as::<Const>()
                                    && konst.val().is_plain_ram()
                                {
                                    let mut value = konst.val().clone().into_tensor();
                                    if op.change_tensor(&mut value, false).is_ok() {
                                        replaced_const_input.insert(
                                            InletId::new(node.id, inlet),
                                            value.into_arc_tensor(),
                                        );
                                        continue;
                                    }
                                }
                                debug!(
                                    "         {wire:?} {op:?} change on {outlet_group:?} leaves another input of {node} behind. Blocked."
                                );
                                return Ok(None);
                            }
                            trace!("         {wire:?} {op:?} change on {outlet_group:?} is new");
                            entry.insert(op.clone());
                            todo_changes
                                .push((AxisChange { outlet: outlet_group[0], op }, Some(node_id)));
                        }
                        Entry::Occupied(previous) => {
                            if *previous.get() == op {
                                trace!(
                                    "         {wire:?} {op:?} change on {outlet_group:?} already done"
                                );
                            } else {
                                debug!(
                                    "         {wire:?} {op:?} change on {outlet_group:?} conflicting with {previous:?}. Blocked."
                                );
                                return Ok(None);
                            }
                        }
                    }
                }
            }
        }
    }
    debug!("Translating {change:?} to patch");
    let mut patch = TypedModelPatch::new(format!("{change:?}"));
    let mut replaced_wires: HashMap<OutletId, OutletId> = HashMap::default();
    let nodes_to_replace = changed_wires
        .keys()
        .flat_map(|outlets| outlets.iter().map(|o| o.node))
        .chain(changed_ops.keys().copied())
        .collect::<std::collections::HashSet<usize>>();
    for node_id in model.eval_order()? {
        let node = model.node(node_id);
        if nodes_to_replace.contains(&node_id) {
            let mut inputs = tvec!();
            for (slot, orig) in node.inputs.iter().enumerate() {
                let tgt =
                    if let Some(value) = replaced_const_input.get(&InletId::new(node_id, slot)) {
                        let name = model.unique_name(&model.node(orig.node).name);
                        patch.add_const(name, value.clone())?
                    } else if let Some((outlet, alteration)) =
                        rewired_scalar_input.get(&InletId::new(node_id, slot))
                    {
                        let const_node = model.node(outlet.node);
                        let mut value =
                            const_node.op_as::<Const>().unwrap().val().clone().into_tensor();
                        alteration.change_tensor(&mut value, false)?;
                        let name = model.unique_name(&const_node.name);
                        patch.add_const(name, value)?
                    } else {
                        *replaced_wires
                            .entry(*orig)
                            .or_insert_with(|| patch.tap_model(model, *orig).unwrap())
                    };
                inputs.push(tgt);
            }
            let op: Box<dyn TypedOp> =
                changed_ops.get(&node_id).cloned().unwrap_or_else(|| node.op.clone());
            let new_wires = patch
                .wire_node(&node.name, op.clone(), &inputs)
                .with_context(|| format!("wriring changed_op {op:?}"))?;
            if new_wires.len() == 1
                && patch.node(new_wires[0].node).op_is::<crate::ops::source::TypedSource>()
            {
                patch.inputs.insert(new_wires[0].node, node_id);
            }
            for (ix, w) in new_wires.iter().enumerate() {
                replaced_wires.insert((node_id, ix).into(), *w);
            }
        } else {
            for orig in &node.inputs {
                if let Some(replacement) = replaced_wires.get(orig) {
                    patch.shunt_outside(model, *orig, *replacement)?;
                }
            }
        }
    }
    for output in model.output_outlets()? {
        if let Some(replacement) = replaced_wires.get(output) {
            unsafe {
                patch.shunt_outside_unchecked(*output, *replacement)?;
            }
        }
    }
    let mut interface_change = tvec!();
    for (ix, input) in model.input_outlets()?.iter().enumerate() {
        if let Some(change) = changed_wires.get(&bound_outlets(*input)) {
            interface_change.push((InOut::In(ix), change.clone()));
        }
    }
    for (ix, output) in model.output_outlets()?.iter().enumerate() {
        if let Some(change) = changed_wires.get(&bound_outlets(*output)) {
            interface_change.push((InOut::Out(ix), change.clone()));
        }
    }
    debug!("Patch ready for {change:?}");
    Ok(Some((patch, interface_change)))
}
/// The `AxisOp` `node` performs: an `AxisOp` itself, or the single one an `IntoShape` stands for.
pub fn node_axis_op(model: &TypedModel, node: &TypedNode) -> TractResult<Option<AxisOp>> {
    if let Some(op) = node.op_as::<AxisOp>() {
        return Ok(Some(op.clone()));
    }
    if let Some(into) = node.op_as::<IntoShape>()
        && let Some(input) = model.outlet_fact(node.inputs[0])?.shape.as_concrete()
    {
        return Ok(into.axis_op(input));
    }
    Ok(None)
}

/// Moves the axis op at `axis_node` (see [`node_axis_op`]) below its only successor:
/// `succ(axis(x), y)` becomes `axis'(succ'(x, y'))`, with `succ'` and `axis'` taken from
/// `succ.change_axes`.
///
/// This is the local form of the commutation [`change_axes`] floods through a whole region: it
/// succeeds whenever `succ` alone accepts the change, so it applies where the flood is blocked
/// further away by a model interface or a refusing op. The other inputs of `succ` must take the
/// change for free (see [`hoist_axis_op`]). `axis'` is wired as an `AxisOp`, which codegen turns
/// back into an `IntoShape`. Returns `None` when `succ` refuses the change, or when the change
/// would leave a new axis op on another input.
pub fn sink_axis_op(
    model: &TypedModel,
    axis_node: &TypedNode,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(axis_op = node_axis_op(model, axis_node)?);
    rule_if_let!(&[inlet] = &*axis_node.outputs[0].successors);
    rule_if!(!model.output_outlets()?.contains(&axis_node.id.into()));
    let succ = model.node(inlet.node);
    rule_if!(succ.outputs.len() == 1);
    let change = axis_op.recip();
    rule_if_some!(consequence = succ.op.change_axes(model, succ, InOut::In(inlet.slot), &change)?);
    rule_if!(consequence.input_values.is_empty());
    rule_if_some!(
        (input_changes, output_change) = split_wire_changes(succ, consequence.wire_changes)
    );
    rule_if!(input_changes[inlet.slot].as_ref().is_none_or(|c| *c == change));
    if let Some(output_change) = &output_change {
        let mut shape = succ.outputs[0].fact.shape.clone();
        rule_if!(output_change.change_shape(&mut shape, false).is_ok());
    }
    let mut patch = TypedModelPatch::new(format!("sink {axis_node} below {succ}"));
    let mut inputs = tvec!();
    for (slot, input) in succ.inputs.iter().enumerate() {
        let wire = if slot == inlet.slot {
            patch.tap_model(model, axis_node.inputs[0])?
        } else if let Some(change) = &input_changes[slot] {
            rule_if_some!(wire = wire_changed_for_free(model, &mut patch, succ, *input, change)?);
            wire
        } else {
            patch.tap_model(model, *input)?
        };
        inputs.push(wire);
    }
    let op = consequence.substitute_op.unwrap_or_else(|| succ.op.clone());
    let mut wire = patch.wire_node(&succ.name, op, &inputs)?[0];
    if let Some(output_change) = output_change
        && !output_change.is_noop()
    {
        wire = patch.wire_node(&axis_node.name, output_change.recip(), &[wire])?[0];
    }
    rule_if!(patch.outlet_fact(wire)?.shape == succ.outputs[0].fact.shape);
    patch.shunt_outside(model, succ.id.into(), wire)?;
    Ok(Some(patch))
}

/// Moves the axis op at `axis_node` (see [`node_axis_op`]) above its predecessor:
/// `axis(prec(x, y))` becomes `prec'(axis'(x), y')`, with `prec'` and `axis'` taken from
/// `prec.change_axes`. When `prec` feeds other nodes too, they keep it and `prec'` is a copy.
///
/// One input of `prec` receives the moved op, wired in the patch by
/// `wire_moved(patch, input, op)`. A caller hoisting the op to absorb it must do it there, in the
/// same patch: left standing as an `AxisOp`, it would be moved back below elementwise ops by their
/// declutter. The other inputs must take the change for free: a constant is rewritten, the
/// output of an axis op the change undoes is bypassed, and a uniform operand of a binary op
/// becomes a constant. Returns `None` when `prec` refuses the change, when more than one input
/// would need an axis op, or when `wire_moved` does.
pub fn hoist_axis_op(
    model: &TypedModel,
    axis_node: &TypedNode,
    wire_moved: impl FnOnce(&mut TypedModelPatch, OutletId, AxisOp) -> TractResult<Option<OutletId>>,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(axis_op = node_axis_op(model, axis_node)?);
    let prec = model.node(axis_node.inputs[0].node);
    rule_if!(prec.outputs.len() == 1);
    rule_if!(!prec.inputs.is_empty());
    rule_if_some!(consequence = prec.op.change_axes(model, prec, InOut::Out(0), &axis_op)?);
    rule_if!(consequence.input_values.is_empty());
    rule_if_some!(
        (input_changes, output_change) = split_wire_changes(prec, consequence.wire_changes)
    );
    rule_if!(output_change.is_none_or(|c| c == axis_op));
    let mut patch = TypedModelPatch::new(format!("hoist {axis_node} above {prec}"));
    let mut inputs = tvec!();
    let mut wire_moved = Some(wire_moved);
    for (input, change) in prec.inputs.iter().zip(input_changes) {
        let wire = match change {
            Some(change) if !change.is_noop() => {
                if let Some(wire) = wire_changed_for_free(model, &mut patch, prec, *input, &change)?
                {
                    wire
                } else {
                    rule_if_some!(wire_moved = wire_moved.take());
                    rule_if_some!(wire = wire_moved(&mut patch, *input, change)?);
                    wire
                }
            }
            _ => patch.tap_model(model, *input)?,
        };
        inputs.push(wire);
    }
    let op = consequence.substitute_op.unwrap_or_else(|| prec.op.clone());
    let wire = patch.wire_node(&prec.name, op, &inputs)?[0];
    rule_if!(patch.outlet_fact(wire)?.shape == axis_node.outputs[0].fact.shape);
    patch.shunt_outside(model, axis_node.id.into(), wire)?;
    Ok(Some(patch))
}

#[allow(clippy::type_complexity)]
fn split_wire_changes(
    node: &TypedNode,
    wire_changes: TVec<(InOut, AxisOp)>,
) -> Option<(TVec<Option<AxisOp>>, Option<AxisOp>)> {
    let mut input_changes: TVec<Option<AxisOp>> = tvec![None; node.inputs.len()];
    let mut output_change = None;
    for (io, op) in wire_changes {
        match io {
            InOut::In(slot) => input_changes[slot] = Some(op),
            InOut::Out(0) => output_change = Some(op),
            InOut::Out(_) => return None,
        }
    }
    Some((input_changes, output_change))
}

fn wire_changed_for_free(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    consumer: &TypedNode,
    outlet: OutletId,
    change: &AxisOp,
) -> TractResult<Option<OutletId>> {
    let prec = model.node(outlet.node);
    let fact = model.outlet_fact(outlet)?;
    let tensor = if let Some(konst) = prec.op_as::<Const>()
        && konst.val().is_plain_ram()
        && fact.exotic_fact.is_none()
    {
        Some(konst.val().clone().into_tensor())
    } else if let Some(uniform) = &fact.uniform
        && consumer.op_is::<TypedBinOp>()
    {
        Some(uniform.clone().into_tensor().broadcast_into_rank(fact.rank())?)
    } else {
        None
    };
    if let Some(mut tensor) = tensor {
        rule_if!(change.change_tensor(&mut tensor, true).is_ok());
        return Ok(Some(patch.add_const(model.unique_name(&prec.name), tensor)?));
    }
    if node_axis_op(model, prec)?.is_some_and(|op| op.recip() == *change) {
        return Ok(Some(patch.tap_model(model, prec.inputs[0])?));
    }
    Ok(None)
}
