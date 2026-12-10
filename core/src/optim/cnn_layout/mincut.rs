//! Layout assignment by minimum cut.
//!
//! Every tensor an axis move can reach from a convolution gets a label, kept in its current layout or flipped (channel
//! axis moved between first and last), so that the cost of the ops in their layouts plus the transposes between
//! tensors that disagree is minimal. With two labels and pairwise transpose costs this is an exact s-t minimum cut:
//! a tensor's cost of being kept or flipped are its edges to the terminals, a transpose is an edge between two tensors.
//!
//! The graph is found by exploring `change_axes` from every convolution: an op that carries the move ties its input
//! tensors to its output tensors (cutting that tie costs a transpose of the input), an `EinSum` accepts either layout on
//! each side (a packing cost on its operands, no tie), and an op that refuses the move, a model input or a model output
//! makes flipping the tensor next to it cost a transpose there. Costs come from a [`LayoutCosts`] of a few constants per
//! runtime, in FMA units: transposes per byte, ops per multiply-add or per element.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;

use super::declutter_axis_op;
use super::declutter_identity;
use super::prefer_nhwc;
use crate::internal::*;
use crate::ops::binary::TypedBinOp;
use crate::ops::cnn::Conv;
use crate::ops::einsum::EinSum;
use crate::ops::einsum::einsum_matmul::MatMulRoles;
use crate::ops::einsum::einsum_matmul::matmul_roles;
use crate::ops::einsum::prefix_matmul::transposed;
use crate::ops::konst::Const;

/// Which layout a depthwise convolution prefers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthwisePreference {
    /// The layout [`prefer_nhwc`] picks from its shape.
    Rule,
    /// A cost in each layout from the shape, in place of a preference: NCHW pays `nchw_row` extra elements per
    /// output row, NHWC a factor `nhwc` on every element, growing by one more `nhwc` per `nhwc_band` input elements
    /// the rows of one output row span (`kh * W_in * C`; `k * C` for a 1D convolution). `depthwise_other` is
    /// unused. Without a concrete shape, both layouts cost the same.
    Graded { nhwc: f64, nchw_row: f64, nhwc_band: f64 },
    /// NHWC from this many channels, NCHW below.
    NhwcFrom(usize),
    /// Always NHWC.
    Nhwc,
    /// Always NCHW.
    Nchw,
}

/// A cost factor large enough to decide a layout whatever the transposes it takes.
const FORCED: f64 = 1e6;

/// Whether a convolution must run in a given layout, for the convolutions a runtime only has a fast kernel for in
/// that layout. Called on the model before planning, whatever layout the convolution is in.
pub type ConvPin = fn(&TypedModel, &TypedNode) -> TractResult<bool>;

/// The cost constants of a runtime, in FMA units.
#[derive(Clone, Copy, Debug)]
pub struct LayoutCosts {
    /// The layout depthwise convolutions prefer.
    pub depthwise: DepthwisePreference,
    /// The convolutions that must run NHWC, whatever the transposes around them cost.
    pub nhwc_pin: Option<ConvPin>,
    /// The convolutions that must run NCHW, whatever the transposes around them cost.
    pub nchw_pin: Option<ConvPin>,
    /// Moving one byte in a transpose.
    pub transpose_per_byte: f64,
    /// Factor on the work of a depthwise convolution in the layout it does not prefer.
    pub depthwise_other: f64,
    /// Factor on the work of a dense (k x k) convolution run NHWC.
    pub dense_nhwc: f64,
    /// Extra cost per element of an `EinSum` operand that is NHWC.
    pub pack_nhwc_per_element: f64,
    /// Extra cost per output element of an elementwise op broadcasting a per-channel constant in NHWC.
    pub broadcast_nhwc_per_element: f64,
    /// Factor on the work of a matmul `EinSum` its translation to `PrefixMatMul` would not run with `transpose_a`,
    /// `transpose_b` and `transpose_c` all set, the order channels-first pointwise convolutions give.
    pub gemm_other: f64,
}

impl LayoutCosts {
    /// The CPU constants, from measurements on Cortex-A76 and Apple M4: only depthwise convolutions have a layout
    /// preference worth a transpose; dense convolutions, `EinSum` operands and per-channel broadcasts are neutral.
    pub const CPU: LayoutCosts = LayoutCosts {
        depthwise: DepthwisePreference::Rule,
        nhwc_pin: None,
        nchw_pin: None,
        transpose_per_byte: 1.0,
        depthwise_other: 2.5,
        dense_nhwc: 1.0,
        pack_nhwc_per_element: 0.0,
        broadcast_nhwc_per_element: 0.0,
        gemm_other: 1.0,
    };

    /// [`LayoutCosts::CPU`] with graded depthwise costs, for arm64 cores without a matrix unit (SME, Apple AMX):
    /// fitted on Cortex-A53, A55 and A76 depthwise convolutions, one thread.
    pub const ARM64_VECTOR: LayoutCosts = LayoutCosts {
        depthwise: DepthwisePreference::Graded { nhwc: 1.4, nchw_row: 45.0, nhwc_band: 131072.0 },
        ..LayoutCosts::CPU
    };

    /// The CPU constants for this host: [`LayoutCosts::ARM64_VECTOR`] on an arm64 without SME or Apple AMX,
    /// [`LayoutCosts::CPU`] elsewhere. Reads the ISA `TRACT_CPU_ISA` leaves.
    pub fn host() -> LayoutCosts {
        use tract_linalg::isa::{Arch, Isa};
        let isa = tract_linalg::isa::native();
        if isa.arch() == Some(Arch::Aarch64)
            && !isa.has(Isa::Aarch64Sme)
            && !isa.has(Isa::Aarch64AppleAmx)
        {
            LayoutCosts::ARM64_VECTOR
        } else {
            LayoutCosts::CPU
        }
    }

    /// Every depthwise convolution NHWC, the rest left to the CPU constants: the `nhwc` value of
    /// [`super::TRACT_CNN_LAYOUT`].
    pub const NHWC: LayoutCosts = LayoutCosts {
        depthwise: DepthwisePreference::Nhwc,
        depthwise_other: FORCED,
        ..LayoutCosts::CPU
    };

    /// Every depthwise and dense convolution NCHW: the `nchw` value of [`super::TRACT_CNN_LAYOUT`].
    pub const NCHW: LayoutCosts = LayoutCosts {
        depthwise: DepthwisePreference::Nchw,
        depthwise_other: FORCED,
        dense_nhwc: FORCED,
        ..LayoutCosts::CPU
    };

    /// `self`, or the five comma-separated constants of [`TRACT_CNN_LAYOUT_COSTS`] in field order when it is set.
    pub fn or_knob(self) -> TractResult<LayoutCosts> {
        let text = TRACT_CNN_LAYOUT_COSTS.get();
        if text.is_empty() {
            return Ok(self);
        }
        let values: Vec<f64> =
            text.split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>()?;
        let (
            [
                transpose_per_byte,
                depthwise_other,
                dense_nhwc,
                pack_nhwc_per_element,
                broadcast_nhwc_per_element,
            ],
            gemm_other,
        ) = (match values[..] {
            [a, b, c, d, e] => Some(([a, b, c, d, e], self.gemm_other)),
            [a, b, c, d, e, f] => Some(([a, b, c, d, e], f)),
            _ => None,
        })
        .with_context(|| {
            format!(
                "TRACT_CNN_LAYOUT_COSTS takes five or six comma-separated numbers, got {text:?}"
            )
        })?;
        Ok(LayoutCosts {
            depthwise: self.depthwise,
            nhwc_pin: self.nhwc_pin,
            nchw_pin: self.nchw_pin,
            transpose_per_byte,
            depthwise_other,
            dense_nhwc,
            pack_nhwc_per_element,
            broadcast_nhwc_per_element,
            gemm_other,
        })
    }
}

crate::declare_knob!(
    scopable TRACT_CNN_LAYOUT_COSTS,
    String,
    String::new(),
    "Cost constants of the mincut CNN layout, replacing the runtime's: transpose per byte, depthwise in the other \
     layout, dense NHWC, NHWC packing per element, NHWC per-channel broadcast per element, comma-separated. For \
     experiments."
);

/// Byte count assumed for a tensor of unknown size: large enough that no transpose of it is ever chosen.
const UNKNOWN_BYTES: f64 = 1e12;

/// The tensors the exploration reached with the move that flips each, and how ops tie them.
#[derive(Debug, Default)]
pub struct Explored {
    /// Reached tensors and the axis move flipping each.
    pub flips: HashMap<OutletId, AxisOp>,
    /// Ops carrying the move, with the reached tensors on each of their interfaces.
    pub rigid: HashMap<usize, Vec<(InOut, OutletId)>>,
    /// `EinSum` operands among the reached tensors.
    pub absorbed: Vec<(usize, OutletId)>,
    /// `EinSum`s next to reached tensors, with the reached tensor on each of their interfaces.
    pub einsums: HashMap<usize, Vec<(InOut, OutletId)>>,
    /// Reached tensors next to an op refusing the move or a model interface, once per such neighbour.
    pub blocked: Vec<OutletId>,
    /// Tensors reached with two different moves: they keep their layout.
    pub conflicts: HashSet<OutletId>,
}

/// The move flipping the input of convolution `conv` between channel-first and channel-last.
fn conv_flip(model: &TypedModel, conv: &TypedNode) -> TractResult<Option<AxisOp>> {
    let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
    if op.q_params.is_some() {
        return Ok(None);
    }
    let format = op.pool_spec.data_format;
    let last = model.outlet_fact(conv.inputs[0])?.rank() - 1;
    let c_first = format.has_n() as usize;
    Ok(Some(if format.c_is_last() {
        AxisOp::Move(last, c_first)
    } else {
        AxisOp::Move(c_first, last)
    }))
}

/// Explores `change_axes` from every convolution of `model`, without stopping at ops that refuse the move.
pub fn explore(model: &TypedModel) -> TractResult<Explored> {
    let mut ex = Explored::default();
    let mut queue = VecDeque::new();
    let interfaces: HashSet<OutletId> =
        model.input_outlets()?.iter().chain(model.output_outlets()?.iter()).copied().collect();
    let reach = |ex: &mut Explored, queue: &mut VecDeque<_>, outlet: OutletId, op: AxisOp| {
        if model.node(outlet.node).op_is::<Const>() {
            return;
        }
        match ex.flips.get(&outlet) {
            None => {
                ex.flips.insert(outlet, op.clone());
                queue.push_back((outlet, op));
            }
            Some(previous) if *previous != op => {
                ex.conflicts.insert(outlet);
            }
            _ => (),
        }
    };
    for node in model.nodes() {
        if let Some(op) = conv_flip(model, node)? {
            reach(&mut ex, &mut queue, node.inputs[0], op);
        }
    }
    let mut visited: HashSet<(usize, InOut)> = HashSet::new();
    while let Some((outlet, op)) = queue.pop_front() {
        if interfaces.contains(&outlet) {
            ex.blocked.push(outlet);
        }
        let mut sides = vec![(outlet.node, InOut::Out(outlet.slot))];
        sides.extend(model.outlet_successors(outlet).iter().map(|i| (i.node, InOut::In(i.slot))));
        for (node_id, io) in sides {
            if !visited.insert((node_id, io)) {
                continue;
            }
            let node = model.node(node_id);
            if node.op_is::<Const>() || node.op_is::<crate::ops::source::TypedSource>() {
                continue;
            }
            let Some(consequence) = node.op.change_axes(model, node, io, &op)? else {
                ex.blocked.push(outlet);
                continue;
            };
            if node.op_is::<EinSum>() {
                if io.is_input() {
                    ex.absorbed.push((node_id, outlet));
                }
                ex.einsums.entry(node_id).or_default().push((io, outlet));
                continue;
            }
            ex.rigid.entry(node_id).or_default().push((io, outlet));
            for (wire, wire_op) in consequence.wire_changes {
                let other = wire.as_outlet(node);
                if other == outlet {
                    continue;
                }
                ex.rigid.entry(node_id).or_default().push((wire, other));
                reach(&mut ex, &mut queue, other, wire_op);
            }
        }
    }
    for list in ex.rigid.values_mut() {
        list.sort_by_key(|(io, o)| (format!("{io:?}"), o.node, o.slot));
        list.dedup();
    }
    Ok(ex)
}

fn bytes(model: &TypedModel, outlet: OutletId) -> TractResult<f64> {
    let fact = model.outlet_fact(outlet)?;
    Ok(fact
        .shape
        .as_concrete()
        .map(|s| s.iter().product::<usize>() as f64 * fact.datum_type.size_of() as f64)
        .unwrap_or(UNKNOWN_BYTES))
}

fn elements(model: &TypedModel, outlet: OutletId) -> TractResult<f64> {
    Ok(model
        .outlet_fact(outlet)?
        .shape
        .as_concrete()
        .map(|s| s.iter().product::<usize>() as f64)
        .unwrap_or(0.0))
}

fn fma(model: &TypedModel, node: &TypedNode) -> TractResult<f64> {
    let inputs = model.node_input_facts(node.id)?;
    Ok(node
        .op
        .cost(&inputs)?
        .iter()
        .filter(|(c, _)| matches!(c, Cost::FMA(_)))
        .filter_map(|(_, d)| d.to_usize().ok())
        .map(|v| v as f64)
        .sum())
}

/// The output row length of depthwise `conv`, and the input elements the rows of one output row span, for
/// [`DepthwisePreference::Graded`]. `None` when a dimension is symbolic.
fn depthwise_extent(model: &TypedModel, conv: &TypedNode) -> TractResult<Option<(f64, f64)>> {
    let op = conv.op_as::<Conv>().context("depthwise_extent on a non-Conv")?;
    let input =
        op.pool_spec.data_format.shape(model.outlet_fact(conv.inputs[0])?.shape.to_tvec())?;
    let output = op.pool_spec.data_format.shape(conv.outputs[0].fact.shape.to_tvec())?;
    let (Ok(channels), Some(Ok(in_width)), Some(Ok(out_width))) = (
        input.c().to_usize(),
        input.hw_dims().last().map(|w| w.to_usize()),
        output.hw_dims().last().map(|w| w.to_usize()),
    ) else {
        return Ok(None);
    };
    let kernel = &op.pool_spec.kernel_shape;
    let span = match kernel.split_last() {
        Some((k, [])) => *k,
        Some((_, rows)) => rows.iter().product::<usize>() * in_width,
        None => 1,
    };
    Ok(Some((out_width as f64, (span * channels) as f64)))
}

/// Whether flipping `outlet` with `flip` makes its channel axis last.
fn flip_to_last(model: &TypedModel, outlet: OutletId, flip: &AxisOp) -> TractResult<bool> {
    let last = model.outlet_fact(outlet)?.rank() - 1;
    Ok(matches!(flip, AxisOp::Move(_, to) if *to == last))
}

/// The labelling of an explored model: the tensors to flip, and the cut's cost against keeping everything.
#[derive(Debug, Default)]
pub struct MinCut {
    pub flipped: HashSet<OutletId>,
    pub cost: f64,
    pub keep_cost: f64,
}

/// Solves the minimum cut of `model` explored as `ex` with `costs`.
pub fn solve(model: &TypedModel, ex: &Explored, costs: &LayoutCosts) -> TractResult<MinCut> {
    let outlets: Vec<OutletId> = ex.flips.keys().copied().collect();
    let index: HashMap<OutletId, usize> =
        outlets.iter().enumerate().map(|(i, o)| (*o, i)).collect();
    let n = outlets.len();
    let (source, sink) = (n, n + 1);
    let mut flip_cost = vec![0.0; n];
    let mut keep_cost = vec![0.0; n];
    let mut ties: Vec<(usize, usize, f64)> = vec![];
    let mut directed: Vec<(usize, usize, f64)> = vec![];
    for (i, o) in outlets.iter().enumerate() {
        if ex.conflicts.contains(o) {
            flip_cost[i] += f64::INFINITY;
        }
    }
    for o in &ex.blocked {
        flip_cost[index[o]] += costs.transpose_per_byte * bytes(model, *o)?;
    }
    for (_, o) in &ex.absorbed {
        let penalty = costs.pack_nhwc_per_element * elements(model, *o)?;
        if flip_to_last(model, *o, &ex.flips[o])? {
            flip_cost[index[o]] += penalty;
        } else {
            keep_cost[index[o]] += penalty;
        }
    }
    if costs.gemm_other != 1.0 {
        for (&node_id, sides) in &ex.einsums {
            gemm_orientation(
                model,
                ex,
                costs,
                node_id,
                sides,
                &index,
                &mut keep_cost,
                &mut flip_cost,
                &mut directed,
            )?;
        }
    }
    for (&node_id, sides) in &ex.rigid {
        let node = model.node(node_id);
        let reached = |input: bool| -> Vec<OutletId> {
            sides
                .iter()
                .filter(|(io, o)| io.is_input() == input && index.contains_key(o))
                .map(|(_, o)| *o)
                .collect()
        };
        let (inputs, outputs) = (reached(true), reached(false));
        for i in &inputs {
            for o in &outputs {
                ties.push((index[i], index[o], costs.transpose_per_byte * bytes(model, *i)?));
            }
        }
        for pair in outputs.windows(2) {
            ties.push((index[&pair[0]], index[&pair[1]], f64::INFINITY));
        }
        let Some(&out) = outputs.first() else { continue };
        let to_last = flip_to_last(model, out, &ex.flips[&out])?;
        let (mut nhwc, mut nchw) = (0.0, 0.0);
        if let Some(conv) = node.op_as::<Conv>() {
            let work = fma(model, node)?;
            let depthwise = conv.group > 1 && conv.group == conv.input_channels();
            if depthwise {
                let preference = match costs.depthwise {
                    DepthwisePreference::Graded { nhwc: a, nchw_row, nhwc_band } => {
                        if let Some((width, band)) = depthwise_extent(model, node)? {
                            nhwc = work * a * (1.0 + band / nhwc_band);
                            nchw = work * (1.0 + nchw_row / width);
                        }
                        None
                    }
                    DepthwisePreference::Rule => prefer_nhwc(model, node)?,
                    DepthwisePreference::NhwcFrom(channels) => {
                        Some(conv.input_channels() >= channels)
                    }
                    DepthwisePreference::Nhwc => Some(true),
                    DepthwisePreference::Nchw => Some(false),
                };
                if let Some(prefers_nhwc) = preference {
                    let other = work * costs.depthwise_other;
                    (nhwc, nchw) = if prefers_nhwc { (work, other) } else { (other, work) };
                }
            } else if conv.pool_spec.kernel_shape.iter().any(|k| *k > 1) {
                (nhwc, nchw) = (work * costs.dense_nhwc, work);
            }
            if let Some(pin) = costs.nhwc_pin
                && pin(model, node)?
            {
                nchw = f64::INFINITY;
            }
            if let Some(pin) = costs.nchw_pin
                && pin(model, node)?
            {
                nhwc = f64::INFINITY;
            }
        } else if node.op_is::<TypedBinOp>()
            && node
                .inputs
                .iter()
                .any(|i| model.node(i.node).op_as::<Const>().is_some_and(|c| c.val().volume() > 1))
        {
            nhwc = costs.broadcast_nhwc_per_element * elements(model, out)?;
        }
        let current_last = !to_last;
        let (keep, flip) = if current_last { (nhwc, nchw) } else { (nchw, nhwc) };
        keep_cost[index[&out]] += keep;
        flip_cost[index[&out]] += flip;
    }
    let mut flow = Dinic::new(n + 2);
    for i in 0..n {
        flow.add(source, i, flip_cost[i]);
        flow.add(i, sink, keep_cost[i]);
    }
    for (a, b, c) in ties {
        flow.add(a, b, c);
        flow.add(b, a, c);
    }
    for (a, b, c) in directed {
        flow.add(a, b, c);
    }
    let cost = flow.max_flow(source, sink);
    let to_sink = flow.reaching(sink);
    let flipped =
        outlets.iter().enumerate().filter(|(i, _)| to_sink[*i]).map(|(_, o)| *o).collect();
    Ok(MinCut { flipped, cost, keep_cost: keep_cost.iter().sum() })
}

/// Adds the cost of the order a matmul `EinSum` would run in, as a function of the labels of its reached interfaces:
/// [`LayoutCosts::gemm_other`] times its work unless its translation sets every transpose flag, the flags read with
/// the translation's own rule. Up to two labelled interfaces, the cost of two as one-label costs plus a directed edge
/// from the first to the second, paid when only the second is flipped; skipped if that edge would be negative.
#[allow(clippy::too_many_arguments)]
fn gemm_orientation(
    model: &TypedModel,
    ex: &Explored,
    costs: &LayoutCosts,
    node_id: usize,
    sides: &[(InOut, OutletId)],
    index: &HashMap<OutletId, usize>,
    keep_cost: &mut [f64],
    flip_cost: &mut [f64],
    directed: &mut Vec<(usize, usize, f64)>,
) -> TractResult<()> {
    let node = model.node(node_id);
    let Some(op) = node.op_as::<EinSum>() else { return Ok(()) };
    if node.inputs.len() != 2 {
        return Ok(());
    }
    let input_facts = model.node_input_facts(node_id)?;
    let input_shapes = op.actual_input_shapes_from_facts(&input_facts)?;
    let output_shape = node.outputs[0].fact.shape.to_tvec();
    let MatMulRoles::MatMul { m, k, n } = matmul_roles(op, &input_shapes, &output_shape) else {
        return Ok(());
    };
    let (m, k, n) = (m.repr, k.repr, n.repr);
    let Ok(k_len) = input_shapes[0][op.axes.axis(k)?.inputs[0][0]].to_usize() else {
        return Ok(());
    };
    let work = elements(model, node_id.into())? * k_len as f64;
    let role = |a: &Axis| -> Option<char> {
        let (left, right, out) =
            (!a.inputs[0].is_empty(), !a.inputs[1].is_empty(), !a.outputs[0].is_empty());
        if [m, k, n].contains(&a.repr) {
            return Some(a.repr);
        }
        let trivial = a.inputs[0].first().is_some_and(|p| input_shapes[0][*p].is_one())
            || a.inputs[1].first().is_some_and(|p| input_shapes[1][*p].is_one());
        if trivial {
            return None;
        }
        match (left, right, out) {
            (true, false, true) => Some(m),
            (false, true, true) => Some(n),
            (true, true, false) => Some(k),
            _ => None,
        }
    };
    let prefix: String =
        op.axes.iter_all_axes().filter(|a| role(a).is_none()).map(|a| a.repr).collect();
    let interfaces = [InOut::In(0), InOut::In(1), InOut::Out(0)];
    let mut labelled: Vec<(usize, OutletId)> = vec![];
    for (j, io) in interfaces.iter().enumerate() {
        if let Some((_, o)) = sides.iter().find(|(side, o)| side == io && index.contains_key(o)) {
            labelled.push((j, *o));
        }
    }
    if labelled.is_empty() || labelled.len() > 2 {
        return Ok(());
    }
    let cost = |flips: &[bool]| -> TractResult<Option<f64>> {
        let mut orders: Vec<String> = vec![];
        for (j, io) in interfaces.iter().enumerate() {
            let mut order: Vec<char> =
                op.axes.axes(*io).map(|a| role(a).unwrap_or(a.repr)).collect();
            if let Some(pos) = labelled.iter().position(|(lj, _)| *lj == j)
                && flips[pos]
            {
                let AxisOp::Move(from, to) = ex.flips[&labelled[pos].1] else { return Ok(None) };
                let axis = order.remove(from);
                order.insert(to, axis);
            }
            order.dedup();
            if order.iter().any(|c| order.iter().filter(|o| *o == c).count() > 1) {
                return Ok(None);
            }
            orders.push(order.into_iter().collect());
        }
        let (Ok(ta), Ok(tb), Ok(tc)) = (
            transposed(&orders[0], &prefix, m, k, false),
            transposed(&orders[1], &prefix, k, n, false),
            transposed(&orders[2], &prefix, m, n, true),
        ) else {
            return Ok(None);
        };
        let all = ta && tb && tc;
        Ok(Some(if all { 0.0 } else { (costs.gemm_other - 1.0) * work }))
    };
    let unary = |i: usize, delta: f64, keep_cost: &mut [f64], flip_cost: &mut [f64]| {
        if delta >= 0.0 {
            flip_cost[i] += delta;
        } else {
            keep_cost[i] -= delta;
        }
    };
    if labelled.len() == 1 {
        let (Some(c0), Some(c1)) = (cost(&[false])?, cost(&[true])?) else { return Ok(()) };
        unary(index[&labelled[0].1], c1 - c0, keep_cost, flip_cost);
        return Ok(());
    }
    let (Some(f00), Some(f01), Some(f10), Some(f11)) = (
        cost(&[false, false])?,
        cost(&[false, true])?,
        cost(&[true, false])?,
        cost(&[true, true])?,
    ) else {
        return Ok(());
    };
    let edge = f01 + f10 - f00 - f11;
    if edge < 0.0 {
        return Ok(());
    }
    let (x, y) = (index[&labelled[0].1], index[&labelled[1].1]);
    unary(x, f10 - f00, keep_cost, flip_cost);
    unary(y, f11 - f10, keep_cost, flip_cost);
    directed.push((x, y, edge));
    Ok(())
}

/// The patch running the op `name` with the move `change` on its interface `io` applied: moves on its other
/// interfaces as `change_axes` asks, the op in its changed form, and the moves back on its outputs.
fn wrap_op(
    model: &TypedModel,
    name: &str,
    io: InOut,
    change: &AxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    let node = model.node_by_name(name)?;
    let Some(consequence) = node.op.change_axes(model, node, io, change)? else { return Ok(None) };
    let mut changes: HashMap<InOut, AxisOp> = consequence.wire_changes.into_iter().collect();
    changes.entry(io).or_insert_with(|| change.clone());
    let op = consequence.substitute_op.unwrap_or_else(|| node.op.clone());
    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    let mut replaced = HashSet::new();
    for (slot, value) in consequence.input_values {
        inputs[slot] = patch.add_const(format!("{name}.cnn_layout_value.{slot}"), value)?;
        replaced.insert(slot);
    }
    for (slot, input) in inputs.iter_mut().enumerate() {
        if let Some(m) = changes.get(&InOut::In(slot)).filter(|_| !replaced.contains(&slot)) {
            *input =
                patch.wire_node(format!("{name}.cnn_layout_in.{slot}"), m.clone(), &[*input])?[0];
        }
    }
    let outputs = patch.wire_node(name, op, &inputs)?;
    for (slot, out) in outputs.iter().enumerate() {
        let mut wire = *out;
        if let Some(m) = changes.get(&InOut::Out(slot)) {
            wire = patch.wire_node(format!("{name}.cnn_layout_out.{slot}"), m.recip(), &[wire])?[0];
        }
        patch.shunt_outside(model, OutletId::new(node.id, slot), wire)?;
    }
    Ok(Some(patch))
}

/// Whether `node` is a move [`wrap_op`] inserted.
fn is_wrap(node: &TypedNode) -> bool {
    node.name.contains(".cnn_layout_in.") || node.name.contains(".cnn_layout_out.")
}

fn fold_inverse(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &AxisOp,
) -> TractResult<Option<TypedModelPatch>> {
    let previous = model.node(node.inputs[0].node);
    rule_if!(is_wrap(node) && is_wrap(previous));
    rule_if_some!(previous_op = previous.op_as::<AxisOp>());
    rule_if!(*previous_op == op.recip());
    let mut patch = TypedModelPatch::default();
    let source = patch.tap_model(model, previous.inputs[0])?;
    patch.shunt_outside(model, node.id.into(), source)?;
    Ok(Some(patch))
}

/// Rewrites `model` to the labelling `cut` of its exploration `ex`: every op with a flipped output, and every `EinSum`
/// interface with a flipped tensor, runs flipped with moves on its interfaces, and the moves between two flipped
/// interfaces fold, so the moves left are the transposes on the cut. Returns the names of the convolutions flipped.
pub fn apply(model: &mut TypedModel, ex: &Explored, cut: &MinCut) -> TractResult<Vec<String>> {
    let mut flipped_ops = vec![];
    for (&node_id, sides) in &ex.rigid {
        if let Some((io, outlet)) =
            sides.iter().find(|(io, o)| !io.is_input() && cut.flipped.contains(o))
        {
            flipped_ops.push((model.node(node_id).name.clone(), *io, ex.flips[outlet].clone()));
        }
    }
    flipped_ops.sort_by(|a, b| a.0.cmp(&b.0));
    if flipped_ops.is_empty() {
        return Ok(vec![]);
    }
    let convs = flipped_ops
        .iter()
        .filter(|(name, _, _)| model.node_by_name(name).is_ok_and(|n| n.op_is::<Conv>()))
        .map(|(name, _, _)| name.clone())
        .collect();
    for (name, io, change) in &flipped_ops {
        if let Some(patch) = wrap_op(model, name, *io, change)? {
            patch.apply(model)?;
        }
    }
    let mut einsum_sides: Vec<(String, InOut, AxisOp)> = vec![];
    for (&node_id, sides) in &ex.einsums {
        for (io, o) in sides {
            if cut.flipped.contains(o) {
                einsum_sides.push((model.node(node_id).name.clone(), *io, ex.flips[o].clone()));
            }
        }
    }
    einsum_sides.sort_by(|a, b| (&a.0, format!("{:?}", a.1)).cmp(&(&b.0, format!("{:?}", b.1))));
    for (name, io, change) in &einsum_sides {
        if let Some(patch) = wrap_op(model, name, *io, change)? {
            patch.apply(model)?;
        }
    }
    Rewriter::default().with_rule_for("cnn_layout_fold", fold_inverse).rewrite(&(), model)?;
    Rewriter::default()
        .with_rule_for("declutter_identity", declutter_identity)
        .with_rule_for("declutter_axis_op", declutter_axis_op)
        .rewrite(&(), model)?;
    Ok(convs)
}

/// Explores, solves and applies the minimum cut of the decluttered `model` with `costs`.
pub fn plan(model: &mut TypedModel, costs: &LayoutCosts) -> TractResult<()> {
    let ex = explore(model)?;
    if ex.flips.is_empty() {
        return Ok(());
    }
    let cut = solve(model, &ex, costs)?;
    let convs = apply(model, &ex, &cut)?;
    info!(
        "Layout mincut: {} of {} tensors flipped, cost {:.0} vs {:.0} keeping all, convs {:?}",
        cut.flipped.len(),
        ex.flips.len(),
        cut.cost,
        cut.keep_cost,
        convs
    );
    Ok(())
}

/// Dinic's maximum flow on a graph with `f64` capacities, infinity allowed.
struct Dinic {
    adjacency: Vec<Vec<usize>>,
    to: Vec<usize>,
    capacity: Vec<f64>,
}

impl Dinic {
    fn new(n: usize) -> Dinic {
        Dinic { adjacency: vec![vec![]; n], to: vec![], capacity: vec![] }
    }

    fn add(&mut self, a: usize, b: usize, capacity: f64) {
        if capacity <= 0.0 {
            return;
        }
        self.adjacency[a].push(self.to.len());
        self.to.push(b);
        self.capacity.push(capacity);
        self.adjacency[b].push(self.to.len());
        self.to.push(a);
        self.capacity.push(0.0);
    }

    fn levels(&self, source: usize) -> Vec<Option<usize>> {
        let mut level = vec![None; self.adjacency.len()];
        level[source] = Some(0);
        let mut queue = VecDeque::from([source]);
        while let Some(v) = queue.pop_front() {
            for &e in &self.adjacency[v] {
                let w = self.to[e];
                if self.capacity[e] > 1e-9 && level[w].is_none() {
                    level[w] = Some(level[v].unwrap() + 1);
                    queue.push_back(w);
                }
            }
        }
        level
    }

    fn push(
        &mut self,
        v: usize,
        sink: usize,
        limit: f64,
        level: &[Option<usize>],
        next: &mut [usize],
    ) -> f64 {
        if v == sink {
            return limit;
        }
        while next[v] < self.adjacency[v].len() {
            let e = self.adjacency[v][next[v]];
            let w = self.to[e];
            if self.capacity[e] > 1e-9 && level[w] == level[v].map(|l| l + 1) {
                let pushed = self.push(w, sink, limit.min(self.capacity[e]), level, next);
                if pushed > 0.0 {
                    self.capacity[e] -= pushed;
                    self.capacity[e ^ 1] += pushed;
                    return pushed;
                }
            }
            next[v] += 1;
        }
        0.0
    }

    fn max_flow(&mut self, source: usize, sink: usize) -> f64 {
        let mut total = 0.0;
        loop {
            let level = self.levels(source);
            if level[sink].is_none() {
                return total;
            }
            let mut next = vec![0; self.adjacency.len()];
            loop {
                let pushed = self.push(source, sink, f64::INFINITY, &level, &mut next);
                if pushed <= 0.0 {
                    break;
                }
                total += pushed;
                if !total.is_finite() {
                    return total;
                }
            }
        }
    }

    /// The nodes that can still reach `sink` in the residual graph: the sink side of the smallest minimum cut, so a node
    /// with no cost either way stays on the source side.
    fn reaching(&self, sink: usize) -> Vec<bool> {
        let mut reach = vec![false; self.adjacency.len()];
        reach[sink] = true;
        let mut queue = VecDeque::from([sink]);
        while let Some(v) = queue.pop_front() {
            for &e in &self.adjacency[v] {
                let u = self.to[e];
                if self.capacity[e ^ 1] > 1e-9 && !reach[u] {
                    reach[u] = true;
                    queue.push_back(u);
                }
            }
        }
        reach
    }
}
