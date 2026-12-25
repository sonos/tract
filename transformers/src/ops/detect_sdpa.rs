use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::{MultiBroadcastTo, Slice};
use tract_nnef::tract_core::ops::binary::TypedBinOp;
use tract_nnef::tract_core::ops::cast::Cast;
use tract_nnef::tract_core::ops::change_axes::perm_to_ops;
use tract_nnef::tract_core::ops::einsum::EinSum;
use tract_nnef::tract_core::ops::element_wise::ElementWiseOp;
use tract_nnef::tract_core::ops::logic::Iff;
use tract_nnef::tract_core::ops::math::{Add, IsNan, Mul, is_nan};
use tract_nnef::tract_core::ops::nn::{Softmax, SoftmaxKind};

use super::sdpa::Sdpa;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    Batch,
    Rows,
    Cols,
    Reduced,
}

/// An einsum axis in attention terms, with its positions in the first input, the second input
/// and the output (`None` when absent).
#[derive(Clone, Copy, Debug)]
struct AxisRole {
    role: Role,
    first: Option<usize>,
    second: Option<usize>,
    out: Option<usize>,
}

/// Role of every axis of a two-input einsum.
///
/// `Rows` lives in the first input and the output, `Cols` in the second input and the output,
/// `Reduced` in both inputs only, `Batch` everywhere. Any other axis (appearing twice in an
/// input, or summed out of a single input) makes the einsum unfit.
fn axis_roles(axes: &AxesMapping, first: usize) -> Option<TVec<AxisRole>> {
    let second = 1 - first;
    axes.iter_all_axes()
        .map(|axis| {
            let pos = |positions: &TVec<usize>| match positions.len() {
                0 => Some(None),
                1 => Some(Some(positions[0])),
                _ => None,
            };
            let (a, b, o) =
                (pos(&axis.inputs[first])?, pos(&axis.inputs[second])?, pos(&axis.outputs[0])?);
            let role = match (a.is_some(), b.is_some(), o.is_some()) {
                (true, true, true) => Role::Batch,
                (true, false, true) => Role::Rows,
                (false, true, true) => Role::Cols,
                (true, true, false) => Role::Reduced,
                _ => return None,
            };
            Some(AxisRole { role, first: a, second: b, out: o })
        })
        .collect()
}

/// Follow `outlet` up through axis ops to a `Mul` by a scalar constant. Returns the unscaled
/// outlet, the axis ops to replay on it (in wiring order) and the scalar.
fn peel_scalar_mul(
    model: &TypedModel,
    mut outlet: OutletId,
) -> TractResult<Option<(OutletId, Vec<AxisOp>, f32)>> {
    let mut axis_ops = vec![];
    loop {
        let node = model.node(outlet.node);
        if let Some(op) = node.op_as::<AxisOp>() {
            axis_ops.push(op.clone());
            outlet = node.inputs[0];
            continue;
        }
        rule_if_some!(bin = node.op_as::<TypedBinOp>());
        rule_if!(bin.0.is::<Mul>() && node.inputs.len() == 2);
        let consts = model.collect_const_inputs(node);
        rule_if!(consts.len() == 1 && consts[0].val().len() == 1);
        rule_if_some!(
            unscaled = node
                .inputs
                .iter()
                .find(|i| model.outlet_fact(**i).is_ok_and(|f| f.konst.is_none()))
        );
        rule_if!(model.outlet_fact(*unscaled)?.shape == node.outputs[0].fact.shape);
        let scale = consts[0].val().cast_to_scalar::<f32>()?;
        axis_ops.reverse();
        return Ok(Some((*unscaled, axis_ops, scale)));
    }
}

/// Fuse decomposed attention, `EinSum(Softmax(EinSum(q, k)), v)`, into an `Sdpa` node.
///
/// The score einsum must contract a single head-dim axis shared by Q and K, the softmax must
/// run over the key axis alone, and the value einsum must contract that key axis against V.
/// Every other axis is a batch axis, present with the same dim in Q, K, V and the output; at
/// most two of them are accepted. A scalar constant `Mul` on Q or K, behind any chain of axis
/// ops, is folded into the `Sdpa` scale. The fused op accumulates in the score einsum's
/// operating type, so the exploded fallback computes what the model did.
/// Compute type of a detected attention: unspecified when both einsums left theirs unspecified
/// and the default policy already gives `computed` on the fused op's inputs, explicit otherwise.
fn merged_compute_dt(
    patch: &TypedModelPatch,
    qk: &EinSum,
    pv: &EinSum,
    computed: DatumType,
    sdpa_inputs: &[OutletId],
) -> TractResult<Option<DatumType>> {
    if qk.compute_dt.is_none() && pv.compute_dt.is_none() {
        let facts =
            sdpa_inputs.iter().map(|o| patch.outlet_fact(*o)).collect::<TractResult<TVec<_>>>()?;
        if tract_core::ops::default_compute_dt(facts, false)? == computed {
            return Ok(None);
        }
    }
    Ok(Some(computed))
}

pub fn detect_sdpa_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    pv: &EinSum,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(!pv.quantized && node.inputs.len() == 2);
    rule_if_some!(s_slot = (0..2).find(|&i| model.node(node.inputs[i].node).op_is::<Softmax>()));
    let v_slot = 1 - s_slot;
    let sm_node = model.node(node.inputs[s_slot].node);
    let softmax = sm_node.op_as::<Softmax>().unwrap();
    rule_if!(softmax.kind == SoftmaxKind::Softmax && softmax.quant_output_dt.is_none());
    rule_if!(softmax.axes.len() == 1 && sm_node.outputs[0].successors.len() == 1);
    let key_axis = softmax.axes[0];

    let qk_node = model.node(sm_node.inputs[0].node);
    rule_if_some!(qk = qk_node.op_as::<EinSum>());
    rule_if!(!qk.quantized && qk_node.inputs.len() == 2);
    rule_if!(qk_node.outputs[0].successors.len() == 1);
    let key_in_qk = qk.axes.axis((InOut::Out(0), key_axis))?;
    rule_if_some!(k_slot = (0..2).find(|&i| !key_in_qk.inputs[i].is_empty()));
    let q_slot = 1 - k_slot;

    let dt = node.outputs[0].fact.datum_type;
    rule_if!(matches!(dt, DatumType::F16 | DatumType::F32));
    let q_outlet = qk_node.inputs[q_slot];
    let k_outlet = qk_node.inputs[k_slot];
    let v_outlet = node.inputs[v_slot];
    let q_fact = model.outlet_fact(q_outlet)?;
    let k_fact = model.outlet_fact(k_outlet)?;
    let v_fact = model.outlet_fact(v_outlet)?;
    rule_if!([q_fact, k_fact, v_fact].iter().all(|f| f.datum_type == dt));

    rule_if_some!(qk_roles = axis_roles(&qk.axes, q_slot));
    rule_if_some!(pv_roles = axis_roles(&pv.axes, s_slot));
    let only = |roles: &[AxisRole], role| {
        let found: TVec<_> = roles.iter().filter(|r| r.role == role).copied().collect();
        if found.len() == 1 { Some(found[0]) } else { None }
    };
    rule_if_some!(qk_rows = only(&qk_roles, Role::Rows));
    rule_if_some!(qk_cols = only(&qk_roles, Role::Cols));
    rule_if_some!(qk_head = only(&qk_roles, Role::Reduced));
    rule_if_some!(pv_rows = only(&pv_roles, Role::Rows));
    rule_if_some!(pv_vdim = only(&pv_roles, Role::Cols));
    rule_if_some!(pv_keys = only(&pv_roles, Role::Reduced));
    rule_if!(qk_cols.out == Some(key_axis) && pv_keys.first == Some(key_axis));
    rule_if!(qk_rows.out == pv_rows.first);

    let mut qk_batch: TVec<_> =
        qk_roles.iter().filter(|r| r.role == Role::Batch).copied().collect();
    let pv_batch: TVec<_> = pv_roles.iter().filter(|r| r.role == Role::Batch).copied().collect();
    rule_if!(qk_batch.len() == pv_batch.len() && qk_batch.len() <= 2);
    qk_batch.sort_by_key(|r| r.out);
    let mut batch_dims = tvec![];
    for b in &qk_batch {
        rule_if_some!(pvb = pv_batch.iter().find(|p| p.first == b.out));
        let dims = [
            &q_fact.shape[b.first.unwrap()],
            &k_fact.shape[b.second.unwrap()],
            &v_fact.shape[pvb.second.unwrap()],
        ];
        rule_if!(dims[0] == dims[1] && dims[0] == dims[2]);
        batch_dims.push(*pvb);
    }

    let (q_src, q_replay, q_scale) = match peel_scalar_mul(model, q_outlet)? {
        Some(peeled) => peeled,
        None => (q_outlet, vec![], 1.0),
    };
    let (k_src, k_replay, k_scale) = match peel_scalar_mul(model, k_outlet)? {
        Some(peeled) => peeled,
        None => (k_outlet, vec![], 1.0),
    };

    let mut patch = TypedModelPatch::new(format!("Fuse attention into SDPA at {node_name}"));
    let canonical = |patch: &mut TypedModelPatch,
                     name: &str,
                     outlet: OutletId,
                     replay: &[AxisOp],
                     order: TVec<usize>|
     -> TractResult<OutletId> {
        let mut wire = patch.tap_model(model, outlet)?;
        for (ix, op) in replay.iter().chain(perm_to_ops(&order).iter()).enumerate() {
            wire = patch.wire_node(format!("{node_name}.{name}.{ix}"), op.clone(), &[wire])?[0];
        }
        if order.len() == 2 {
            wire = patch.wire_node(
                format!("{node_name}.{name}.add_batch"),
                AxisOp::Add(0),
                &[wire],
            )?[0];
        }
        Ok(wire)
    };
    let q_order = qk_batch
        .iter()
        .map(|b| b.first.unwrap())
        .chain([qk_rows.first.unwrap(), qk_head.first.unwrap()])
        .collect();
    let k_order = qk_batch
        .iter()
        .map(|b| b.second.unwrap())
        .chain([qk_cols.second.unwrap(), qk_head.second.unwrap()])
        .collect();
    let v_order = batch_dims
        .iter()
        .map(|b| b.second.unwrap())
        .chain([pv_keys.second.unwrap(), pv_vdim.second.unwrap()])
        .collect();
    let q = canonical(&mut patch, "q", q_src, &q_replay, q_order)?;
    let k = canonical(&mut patch, "k", k_src, &k_replay, k_order)?;
    let v = canonical(&mut patch, "v", v_outlet, &[], v_order)?;

    let computed = qk.effective_compute_dt(&model.node_input_facts(qk_node.id)?)?;
    let sdpa = Sdpa {
        scale: Some(tensor0(q_scale * k_scale)),
        out_dt: dt,
        compute_dt: merged_compute_dt(&patch, qk, pv, computed, &[q, k, v])?,
        is_causal: false,
    };
    let mut wire = patch.wire_node(format!("{node_name}.sdpa"), sdpa, &[q, k, v])?[0];
    if batch_dims.is_empty() {
        wire = patch.wire_node(format!("{node_name}.rm_batch"), AxisOp::Rm(0), &[wire])?[0];
    }
    let canonical_out: TVec<Option<usize>> =
        batch_dims.iter().map(|b| b.out).chain([pv_rows.out, pv_vdim.out]).collect();
    let out_order: TVec<usize> = (0..canonical_out.len())
        .map(|pos| canonical_out.iter().position(|p| *p == Some(pos)).unwrap())
        .collect();
    for (ix, op) in perm_to_ops(&out_order).into_iter().enumerate() {
        wire = patch.wire_node(format!("{node_name}.out.{ix}"), op, &[wire])?[0];
    }
    patch.shunt_outside(model, node.id.into(), wire)?;
    Ok(Some(patch))
}

/// A score-tensor axis op that leaves the last two axes (query rows, key columns) alone. It only
/// regroups or squeezes the leading head axes, so it keeps their row-major flat index.
fn is_head_axis_op(op: &AxisOp, rank: usize) -> bool {
    rank >= 2
        && match op {
            AxisOp::Reshape(at, from, _) => at + from.len() <= rank - 2,
            AxisOp::Add(axis) => *axis <= rank - 2,
            AxisOp::Rm(axis) => *axis < rank - 2,
            AxisOp::Move(..) => false,
        }
}

fn is_float_cast(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    Ok(node.op_as::<Cast>().is_some_and(|c| c.to.is_float())
        && model.outlet_fact(node.inputs[0])?.datum_type.is_float())
}

/// What lies between the score einsum and the softmax: a scalar scale, and at most one additive
/// mask with the score shape where it is added.
#[derive(Clone, Debug)]
struct ScoreChain {
    scale: f32,
    scaled: bool,
    mask: Option<(OutletId, ShapeFact)>,
}

/// Walk from the softmax input up to the score einsum, through head axis ops, float casts, scalar
/// `Mul`s and one mask `Add` (which must come after every scale). Returns the einsum node.
fn walk_scores_up(
    model: &TypedModel,
    mut outlet: OutletId,
    mut chain: ScoreChain,
) -> TractResult<Option<(usize, ScoreChain)>> {
    loop {
        let node = model.node(outlet.node);
        rule_if!(node.outputs[outlet.slot].successors.len() == 1);
        if node.op_is::<EinSum>() {
            return Ok(Some((node.id, chain)));
        }
        if let Some(op) = node.op_as::<AxisOp>() {
            rule_if!(is_head_axis_op(op, model.outlet_fact(node.inputs[0])?.rank()));
            outlet = node.inputs[0];
            continue;
        }
        if is_float_cast(model, node)? {
            outlet = node.inputs[0];
            continue;
        }
        rule_if_some!(bin = node.op_as::<TypedBinOp>());
        rule_if!(node.inputs.len() == 2);
        let shape = &node.outputs[0].fact.shape;
        if bin.0.is::<Mul>() {
            let consts = model.collect_const_inputs(node);
            rule_if!(consts.len() == 1 && consts[0].val().len() == 1);
            chain.scale *= consts[0].val().cast_to_scalar::<f32>()?;
            chain.scaled = true;
            rule_if_some!(
                scores = node
                    .inputs
                    .iter()
                    .find(|i| model.outlet_fact(**i).is_ok_and(|f| f.konst.is_none()))
            );
            rule_if!(&model.outlet_fact(*scores)?.shape == shape);
            outlet = *scores;
            continue;
        }
        rule_if!(bin.0.is::<Add>() && chain.mask.is_none() && !chain.scaled);
        for (scores, mask) in [(0, 1), (1, 0)] {
            if &model.outlet_fact(node.inputs[scores])?.shape != shape {
                continue;
            }
            let mut chain = chain.clone();
            chain.mask = Some((node.inputs[mask], shape.clone()));
            if let Some(found) = walk_scores_up(model, node.inputs[scores], chain)? {
                return Ok(Some(found));
            }
        }
        return Ok(None);
    }
}

/// What lies between the softmax and the value einsum, besides head axis ops and casts.
#[derive(Debug, Default)]
struct ProbsChain {
    /// `Iff(IsNan(x), fill, x)`: the fill value.
    nan_fill: Option<Arc<Tensor>>,
    /// A `Slice` of the query rows (tract pushes the model's output slice up to here, as in
    /// last-token logits): start and end.
    rows: Option<(TDim, TDim)>,
}

/// Walk from the softmax output down to the value einsum, through head axis ops, float casts,
/// one `Iff(IsNan(x), fill, x)` and one slice of the query rows. Returns the einsum node and the
/// outlet it reads the probabilities from.
fn walk_probs_down(
    model: &TypedModel,
    mut outlet: OutletId,
) -> TractResult<Option<(usize, OutletId, ProbsChain)>> {
    let mut chain = ProbsChain::default();
    loop {
        let succs = &model.node(outlet.node).outputs[outlet.slot].successors;
        if succs.len() == 2 && chain.nan_fill.is_none() {
            let (a, b) = (model.node(succs[0].node), model.node(succs[1].node));
            let (nan, iff) = if a.op_is::<Iff>() { (b, a) } else { (a, b) };
            rule_if!(iff.op_is::<Iff>());
            rule_if!(nan.op_as::<ElementWiseOp>().is_some_and(|ew| ew.0.is::<IsNan>()));
            rule_if!(iff.inputs[0] == nan.id.into() && iff.inputs[2] == outlet);
            rule_if!(nan.outputs[0].successors.len() == 1);
            rule_if_some!(value = model.outlet_fact(iff.inputs[1])?.konst.clone());
            rule_if!(value.len() == 1 && value.datum_type().is_float());
            chain.nan_fill = Some(value);
            outlet = iff.id.into();
            continue;
        }
        rule_if!(succs.len() == 1);
        let node = model.node(succs[0].node);
        if node.op_is::<EinSum>() {
            return Ok(Some((node.id, outlet, chain)));
        }
        if let Some(slice) = node.op_as::<Slice>() {
            let rank = model.outlet_fact(outlet)?.rank();
            rule_if!(rank >= 2 && slice.axis == rank - 2 && chain.rows.is_none());
            chain.rows = Some((slice.start.clone(), slice.end.clone()));
            outlet = node.id.into();
            continue;
        }
        if let Some(op) = node.op_as::<AxisOp>() {
            rule_if!(is_head_axis_op(op, model.outlet_fact(outlet)?.rank()));
            outlet = node.id.into();
            continue;
        }
        rule_if!(is_float_cast(model, node)?);
        outlet = node.id.into();
    }
}

/// Position of an axis in one einsum operand, `None` when absent. Fails on a repeated axis.
fn single(positions: &TVec<usize>) -> Option<Option<usize>> {
    match positions.len() {
        0 => Some(None),
        1 => Some(Some(positions[0])),
        _ => None,
    }
}

/// Axis ops bringing an operand to `[B, H, a, b]`: drop the unit axes, put the batch axis first (a
/// unit axis if there is none), merge the head axes (in the given order) into `H`, and keep the two
/// tail axes. Fails unless every axis is covered.
fn canonical_ops(
    shape: &[TDim],
    units: &[usize],
    batch: Option<usize>,
    heads: &[usize],
    tail: [usize; 2],
) -> Option<TVec<AxisOp>> {
    let order: TVec<usize> =
        units.iter().chain(batch.iter()).chain(heads.iter()).chain(tail.iter()).copied().collect();
    let mut sorted = order.clone();
    sorted.sort();
    if sorted.iter().copied().ne(0..shape.len()) {
        return None;
    }
    let mut ops = perm_to_ops(&order);
    ops.extend(units.iter().map(|_| AxisOp::Rm(0)));
    let first_head = batch.is_some() as usize;
    let dims: TVec<TDim> = heads.iter().map(|&h| shape[h].clone()).collect();
    match dims.len() {
        0 => ops.push(AxisOp::Add(first_head)),
        1 => (),
        _ => ops.push(AxisOp::Reshape(first_head, dims.clone(), tvec![dims.iter().product()])),
    }
    if batch.is_none() {
        ops.push(AxisOp::Add(0));
    }
    Some(simplify_axis_ops(ops))
}

/// Drop the `Rm(x)`/`Add(x)` pairs `canonical_ops` leaves when an operand already has a leading
/// unit axis.
fn simplify_axis_ops(mut ops: TVec<AxisOp>) -> TVec<AxisOp> {
    while let Some(ix) = ops.windows(2).position(|w| match (&w[0], &w[1]) {
        (AxisOp::Rm(a), AxisOp::Add(b)) | (AxisOp::Add(a), AxisOp::Rm(b)) => a == b,
        _ => false,
    }) {
        ops.remove(ix);
        ops.remove(ix);
    }
    ops
}

/// `[1, h*r, s, d]` built as `Reshape(MultiBroadcastTo(AddAxis(2)))` of `[1, h, s, d]`: the head
/// repeat of grouped-query attention. Returns the unrepeated outlet and `r`.
fn peel_head_repeat(
    model: &TypedModel,
    outlet: OutletId,
) -> TractResult<Option<(OutletId, usize)>> {
    let reshape = model.node(outlet.node);
    rule_if_some!(AxisOp::Reshape(1, from, to) = reshape.op_as::<AxisOp>());
    rule_if!(from.len() == 2 && to.len() == 1 && reshape.outputs[0].fact.rank() == 4);
    rule_if_some!(broadcast = model.previous_node(reshape));
    rule_if!(broadcast.op_is::<MultiBroadcastTo>());
    rule_if_some!(add = model.previous_node(broadcast));
    rule_if!(add.op_as::<AxisOp>() == Some(&AxisOp::Add(2)));
    let narrow = &model.outlet_fact(broadcast.inputs[0])?.shape;
    let wide = &broadcast.outputs[0].fact.shape;
    rule_if!(narrow.rank() == 5 && wide.rank() == 5 && narrow[2].is_one());
    rule_if!((0..5).all(|ax| ax == 2 || narrow[ax] == wide[ax]));
    rule_if_some!(r = wide[2].to_usize().ok());
    Ok(Some((add.inputs[0], r)))
}

/// Repeat each head of a `[1, h, s, d]` wire `r` times, kv-major: `[1, h*r, s, d]`.
fn wire_head_repeat(
    patch: &mut TypedModelPatch,
    name: &str,
    wire: OutletId,
    r: usize,
) -> TractResult<OutletId> {
    let shape = patch.outlet_fact(wire)?.shape.to_tvec();
    let wire = patch.wire_node(format!("{name}.add_group"), AxisOp::Add(2), &[wire])?[0];
    let mut wide = shape.clone();
    wide.insert(2, r.to_dim());
    let wire =
        patch.wire_node(format!("{name}.repeat"), MultiBroadcastTo::new(wide.into()), &[wire])?[0];
    let fold = AxisOp::Reshape(1, tvec![shape[1].clone(), r.to_dim()], tvec![shape[1].clone() * r]);
    Ok(patch.wire_node(format!("{name}.fold_group"), fold, &[wire])?[0])
}

/// The leading (head) axes of an attention einsum, in flat head order: kv-head axes, present in
/// both operands, then query-group axes, present on the score side only.
///
/// The outermost axis is a batch, kept apart, if both operands have it and its extent is not a
/// number: the head counts must be known.
struct Heads {
    /// Positions of the batch axis in the score-side operand, in K or V, and in the output.
    batch: Option<(usize, usize, usize)>,
    /// Positions in the score-side operand (Q, or the probabilities).
    first: TVec<usize>,
    /// Positions of the kv-head axes in K or V.
    second: TVec<usize>,
    /// Positions in the einsum output.
    out: TVec<usize>,
}

impl Heads {
    /// From (first, second, out) position triples, sorted by `key` (the score layout order).
    /// `shape` is the one of the score-side operand. Fails if a kv-head axis comes after a
    /// query-group axis: `Sdpa` groups are kv-major.
    fn new(
        mut leads: TVec<(usize, Option<usize>, usize)>,
        shape: &[TDim],
        key: impl Fn(&(usize, Option<usize>, usize)) -> usize,
    ) -> Option<Heads> {
        leads.sort_by_key(key);
        let batch = match leads.first() {
            Some(&(first, Some(second), out)) if shape[first].to_usize().is_err() => {
                leads.remove(0);
                Some((first, second, out))
            }
            _ => None,
        };
        let kv = leads.iter().take_while(|l| l.1.is_some()).count();
        if leads[kv..].iter().any(|l| l.1.is_some()) {
            return None;
        }
        Some(Heads {
            batch,
            first: leads.iter().map(|l| l.0).collect(),
            second: leads.iter().filter_map(|l| l.1).collect(),
            out: leads.iter().map(|l| l.2).collect(),
        })
    }
}

/// Fuse decomposed attention as exporters emit it from eager attention code: `EinSum(q, k)`;
/// any of head reshapes, float casts, a scalar scale and an additive mask; `Softmax` over the
/// keys; head reshapes, casts and a NaN replacement; then `EinSum(probs, v)`.
///
/// An outermost axis of symbolic extent is the batch, on every operand and on the mask.
///
/// Rows and keys must be the last two score axes. The leading axes are heads: kv heads (in Q and
/// K, or in the probabilities and V) first, then query groups. Unit axes an einsum sums away are
/// dropped. When K and V disagree on kv heads (K repeated for the score einsum only), the repeat
/// is peeled off K, or the narrower one is repeated. A NaN replacement after the softmax
/// (fully masked rows) moves to the `Sdpa` output, where it yields the same zeros.
///
/// bf16 attention accumulates in f32, like every bf16 reduction in tract. f16 accumulates in f32
/// when any of the score einsum, the softmax or the value einsum runs in f32.
pub fn detect_sdpa_chain_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    softmax: &Softmax,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(softmax.kind == SoftmaxKind::Softmax && softmax.quant_output_dt.is_none());
    let sm_rank = node.outputs[0].fact.rank();
    rule_if!(sm_rank >= 2 && *softmax.axes == [sm_rank - 1]);
    let chain = ScoreChain { scale: 1.0, scaled: false, mask: None };
    rule_if_some!((qk_id, chain) = walk_scores_up(model, node.inputs[0], chain)?);
    rule_if_some!((pv_id, probs, probs_chain) = walk_probs_down(model, node.id.into())?);
    let (qk_node, pv_node) = (model.node(qk_id), model.node(pv_id));
    let qk = qk_node.op_as::<EinSum>().unwrap();
    let pv = pv_node.op_as::<EinSum>().unwrap();
    rule_if!(!qk.quantized && !pv.quantized);
    rule_if!(qk_node.inputs.len() == 2 && pv_node.inputs.len() == 2);

    // Score einsum: the last output axis is the keys (K only), the one before the rows (Q only).
    let r = qk_node.outputs[0].fact.rank();
    rule_if!(r >= 2);
    let keys = qk.axes.axis((InOut::Out(0), r - 1))?;
    rule_if_some!(
        k_slot = (0..2).find(|&i| keys.inputs[i].len() == 1 && keys.inputs[1 - i].is_empty())
    );
    let q_slot = 1 - k_slot;
    let q_fact = model.outlet_fact(qk_node.inputs[q_slot])?;
    let k_fact = model.outlet_fact(qk_node.inputs[k_slot])?;
    let unit = |fact: &TypedFact, pos: Option<usize>| pos.is_none_or(|p| fact.shape[p].is_one());
    let (mut q_units, mut k_units, mut qk_leads) = (tvec![], tvec![], tvec![]);
    let (mut q_rows, mut k_keys, mut head) = (None, None, None);
    for axis in qk.axes.iter_all_axes() {
        rule_if_some!(q = single(&axis.inputs[q_slot]));
        rule_if_some!(k = single(&axis.inputs[k_slot]));
        rule_if_some!(o = single(&axis.outputs[0]));
        match (q, k, o) {
            (None, Some(k), Some(o)) if o == r - 1 => k_keys = Some(k),
            (Some(q), None, Some(o)) if o == r - 2 => q_rows = Some(q),
            (Some(q), k, Some(o)) if o < r - 2 => qk_leads.push((q, k, o)),
            (q, k, None) if unit(q_fact, q) && unit(k_fact, k) => {
                q_units.extend(q);
                k_units.extend(k);
            }
            (Some(q), Some(k), None) if head.is_none() => head = Some((q, k)),
            _ => return Ok(None),
        }
    }
    rule_if_some!(q_rows = q_rows);
    rule_if_some!(k_keys = k_keys);
    rule_if_some!((q_head, k_head) = head);
    rule_if_some!(qk_heads = Heads::new(qk_leads, &q_fact.shape, |l| l.2));
    for (&q, &k) in qk_heads.first.iter().zip(qk_heads.second.iter()) {
        rule_if!(q_fact.shape[q] == k_fact.shape[k]);
    }

    // Value einsum: the last probability axis is the keys (in V, summed), the one before the rows.
    let s_slot = (0..2).find(|&i| pv_node.inputs[i] == probs).unwrap();
    let v_slot = 1 - s_slot;
    let s_fact = model.outlet_fact(probs)?;
    let v_fact = model.outlet_fact(pv_node.inputs[v_slot])?;
    let o_fact = &pv_node.outputs[0].fact;
    let rs = s_fact.rank();
    rule_if!(rs >= 2);
    let (mut v_units, mut out_units, mut pv_leads) = (tvec![], tvec![], tvec![]);
    let (mut v_keys, mut rows_out, mut vdim) = (None, None, None);
    for axis in pv.axes.iter_all_axes() {
        rule_if_some!(s = single(&axis.inputs[s_slot]));
        rule_if_some!(v = single(&axis.inputs[v_slot]));
        rule_if_some!(o = single(&axis.outputs[0]));
        match (s, v, o) {
            (Some(s), Some(v), None) if s == rs - 1 => v_keys = Some(v),
            (Some(s), None, o) if s == rs - 2 && (o.is_some() || s_fact.shape[s].is_one()) => {
                rows_out = Some(o)
            }
            (Some(s), v, Some(o)) if s < rs - 2 => pv_leads.push((s, v, o)),
            (None, Some(v), Some(o)) if vdim.is_none() => vdim = Some((v, o)),
            (None, Some(v), None) if v_fact.shape[v].is_one() => v_units.push(v),
            (None, None, Some(o)) if o_fact.shape[o].is_one() => out_units.push(o),
            _ => return Ok(None),
        }
    }
    rule_if_some!(v_keys = v_keys);
    rule_if_some!(rows_out = rows_out);
    rule_if_some!((v_vdim, out_vdim) = vdim);
    rule_if_some!(pv_heads = Heads::new(pv_leads, &s_fact.shape, |l| l.0));
    for (&s, &v) in pv_heads.first.iter().zip(pv_heads.second.iter()) {
        rule_if!(s_fact.shape[s] == v_fact.shape[v]);
    }
    rule_if!(qk_heads.batch.is_some() == pv_heads.batch.is_some());
    let batch = qk_heads.batch.map(|(q, _, _)| &q_fact.shape[q]);
    if let (Some((_, k, _)), Some((s, v, _))) = (qk_heads.batch, pv_heads.batch) {
        let others = [&k_fact.shape[k], &s_fact.shape[s], &v_fact.shape[v]];
        rule_if!(others.into_iter().all(|dim| Some(dim) == batch));
    }
    let pv_lead_dims: TVec<TDim> =
        pv_heads.first.iter().map(|&s| s_fact.shape[s].clone()).collect();
    let hq: TDim = qk_heads.first.iter().map(|&q| q_fact.shape[q].clone()).product();
    rule_if!(hq == pv_lead_dims.iter().product::<TDim>());

    let dt = v_fact.datum_type;
    rule_if!(matches!(dt, DatumType::F16 | DatumType::BF16 | DatumType::F32));
    rule_if!(q_fact.datum_type.is_float() && k_fact.datum_type.is_float());
    let sm_dt = model.outlet_fact(node.inputs[0])?.datum_type;
    let compute_dt = if dt == DatumType::F16
        && [
            qk.effective_compute_dt(&model.node_input_facts(qk_node.id)?)?,
            sm_dt,
            pv.effective_compute_dt(&model.node_input_facts(pv_node.id)?)?,
        ]
        .iter()
        .all(|t| *t == DatumType::F16)
    {
        DatumType::F16
    } else {
        DatumType::F32
    };

    // Operands as [batch, heads, rows or keys, dim].
    let (q_src, q_replay, q_scale) = match peel_scalar_mul(model, qk_node.inputs[q_slot])? {
        Some(peeled) => peeled,
        None => (qk_node.inputs[q_slot], vec![], 1.0),
    };
    let (k_src, k_replay, k_scale) = match peel_scalar_mul(model, qk_node.inputs[k_slot])? {
        Some(peeled) => peeled,
        None => (qk_node.inputs[k_slot], vec![], 1.0),
    };
    rule_if_some!(
        q_ops = canonical_ops(
            &q_fact.shape,
            &q_units,
            qk_heads.batch.map(|b| b.0),
            &qk_heads.first,
            [q_rows, q_head]
        )
    );
    rule_if_some!(
        k_ops = canonical_ops(
            &k_fact.shape,
            &k_units,
            qk_heads.batch.map(|b| b.1),
            &qk_heads.second,
            [k_keys, k_head]
        )
    );
    rule_if_some!(
        v_ops = canonical_ops(
            &v_fact.shape,
            &v_units,
            pv_heads.batch.map(|b| b.1),
            &pv_heads.second,
            [v_keys, v_vdim]
        )
    );
    let k_heads: TDim = qk_heads.second.iter().map(|&k| k_fact.shape[k].clone()).product();
    let v_heads: TDim = pv_heads.second.iter().map(|&v| v_fact.shape[v].clone()).product();
    rule_if_some!(mut k_heads = k_heads.to_usize().ok());
    rule_if_some!(v_heads = v_heads.to_usize().ok());
    rule_if_some!(q_heads = hq.to_usize().ok());
    rule_if!(k_heads > 0 && v_heads > 0);
    rule_if!(q_heads % k_heads == 0 && q_heads % v_heads == 0);

    let mut patch = TypedModelPatch::new(format!("Fuse attention chain into SDPA at {node_name}"));
    let wire_ops = |patch: &mut TypedModelPatch,
                    name: &str,
                    outlet: OutletId,
                    ops: &[AxisOp]|
     -> TractResult<OutletId> {
        let mut wire = patch.tap_model(model, outlet)?;
        for (ix, op) in ops.iter().enumerate() {
            wire = patch.wire_node(format!("{node_name}.{name}.{ix}"), op.clone(), &[wire])?[0];
        }
        if patch.outlet_fact(wire)?.datum_type != dt {
            wire = patch.wire_node(format!("{node_name}.{name}.cast"), Cast::new(dt), &[wire])?[0];
        }
        Ok(wire)
    };
    let slice_rows =
        |patch: &mut TypedModelPatch, name: &str, wire: OutletId| match &probs_chain.rows {
            Some((start, end)) => {
                let slice = Slice { axis: 2, start: start.clone(), end: end.clone() };
                Ok(patch.wire_node(format!("{node_name}.{name}.rows"), slice, &[wire])?[0])
            }
            None => TractResult::Ok(wire),
        };
    let q_ops: Vec<AxisOp> = q_replay.into_iter().chain(q_ops).collect();
    let q = wire_ops(&mut patch, "q", q_src, &q_ops)?;
    let q = slice_rows(&mut patch, "q", q)?;
    let mut narrow_k = None;
    if k_heads > v_heads && k_replay.is_empty() && k_ops.is_empty() {
        narrow_k = peel_head_repeat(model, k_src)?.filter(|(_, rep)| k_heads == v_heads * rep);
    }
    let mut k = if let Some((narrow, _)) = narrow_k {
        k_heads = v_heads;
        wire_ops(&mut patch, "k", narrow, &[])?
    } else {
        let k_ops: Vec<AxisOp> = k_replay.into_iter().chain(k_ops).collect();
        wire_ops(&mut patch, "k", k_src, &k_ops)?
    };
    let mut v = wire_ops(&mut patch, "v", pv_node.inputs[v_slot], &v_ops)?;
    if k_heads < v_heads {
        rule_if!(v_heads % k_heads == 0);
        k = wire_head_repeat(&mut patch, &format!("{node_name}.k"), k, v_heads / k_heads)?;
    } else if v_heads < k_heads {
        rule_if!(k_heads % v_heads == 0);
        v = wire_head_repeat(&mut patch, &format!("{node_name}.v"), v, k_heads / v_heads)?;
    }

    let mut inputs = tvec![q, k, v];
    if let Some((mask, score_shape)) = &chain.mask {
        let m_shape = &model.outlet_fact(*mask)?.shape;
        let (mr, sr) = (m_shape.rank(), score_shape.rank());
        rule_if!(mr >= 2 && mr <= sr);
        rule_if!(m_shape[mr - 2..] == score_shape[sr - 2..]);
        let mut ops = tvec![];
        if m_shape[..mr - 2].iter().all(|d| d.is_one()) {
            ops.extend((0..mr - 2).map(|_| AxisOp::Rm(0)));
            ops.extend([AxisOp::Add(0), AxisOp::Add(0)]);
        } else if let Some(batch) = batch {
            rule_if!(mr == sr && mr >= 3 && &m_shape[0] == batch && &score_shape[0] == batch);
            let heads: TVec<TDim> = m_shape[1..mr - 2].into();
            rule_if!(heads.iter().all(|d| d.is_one()) || *heads == score_shape[1..sr - 2]);
            match heads.len() {
                0 => ops.push(AxisOp::Add(1)),
                1 => (),
                _ => ops.push(AxisOp::Reshape(1, heads.clone(), tvec![heads.iter().product()])),
            }
        } else {
            rule_if!(mr == sr && m_shape[..mr - 2] == score_shape[..sr - 2]);
            if mr > 3 {
                let dims: TVec<TDim> = m_shape[..mr - 2].into();
                ops.push(AxisOp::Reshape(0, dims.clone(), tvec![dims.iter().product()]));
            }
            ops.push(AxisOp::Add(0));
        }
        let mut wire = patch.tap_model(model, *mask)?;
        for (ix, op) in simplify_axis_ops(ops).into_iter().enumerate() {
            wire = patch.wire_node(format!("{node_name}.mask.{ix}"), op, &[wire])?[0];
        }
        inputs.push(slice_rows(&mut patch, "mask", wire)?);
    }

    let sdpa = Sdpa {
        scale: Some(tensor0(chain.scale * q_scale * k_scale)),
        out_dt: dt,
        compute_dt: merged_compute_dt(&patch, qk, pv, compute_dt, &inputs)?,
        is_causal: false,
    };
    let mut wire = patch.wire_node(format!("{node_name}.sdpa"), sdpa, &inputs)?[0];
    if let Some(fill) = probs_chain.nan_fill {
        let fill = fill.cast_to_dt(dt)?.into_owned().into_shape(&[1, 1, 1, 1])?;
        let fill = patch.add_const(format!("{node_name}.nan_fill"), fill)?;
        let nan = patch.wire_node(format!("{node_name}.is_nan"), is_nan(), &[wire])?[0];
        wire = patch.wire_node(format!("{node_name}.nan_replace"), Iff, &[nan, fill, wire])?[0];
    }
    // [B, H, rows, vdim] to the probabilities' leading axes, rows, vdim; then to the value
    // einsum's output order, with its unit axes.
    let mut out_ops = tvec![];
    if batch.is_none() {
        out_ops.push(AxisOp::Rm(0));
    }
    let first_head = batch.is_some() as usize;
    match pv_lead_dims.len() {
        0 => out_ops.push(AxisOp::Rm(first_head)),
        1 => (),
        _ => out_ops.push(AxisOp::Reshape(first_head, tvec![hq], pv_lead_dims.clone())),
    }
    if rows_out.is_none() {
        out_ops.push(AxisOp::Rm(first_head + pv_lead_dims.len()));
    }
    let batch_out = pv_heads.batch.map(|b| b.2);
    let targets: TVec<usize> = batch_out
        .into_iter()
        .chain(pv_heads.out.iter().copied())
        .chain(rows_out)
        .chain([out_vdim])
        .collect();
    let mut order: TVec<usize> = (0..targets.len()).collect();
    order.sort_by_key(|&i| targets[i]);
    out_ops.extend(perm_to_ops(&order));
    out_units.sort();
    out_ops.extend(out_units.iter().map(|&o| AxisOp::Add(o)));
    for (ix, op) in out_ops.into_iter().enumerate() {
        wire = patch.wire_node(format!("{node_name}.out.{ix}"), op, &[wire])?[0];
    }
    if o_fact.datum_type != dt {
        let cast = Cast::new(o_fact.datum_type);
        wire = patch.wire_node(format!("{node_name}.out.cast"), cast, &[wire])?[0];
    }
    patch.shunt_outside(model, pv_node.id.into(), wire)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rewriter::DetectSdpaTransform;
    use tract_nnef::tract_core::ops::math::{add, mul};
    use tract_nnef::tract_core::transform::ModelTransform;

    fn seq_tensor(shape: &[usize], seed: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37 + seed).sin()).collect();
        Tensor::from_shape(shape, &v).unwrap()
    }

    fn einsum(expr: &str, dt: DatumType) -> EinSum {
        EinSum::new(expr.parse().unwrap(), dt)
    }

    fn reshape(at: usize, from: &[usize], to: &[usize]) -> AxisOp {
        AxisOp::Reshape(
            at,
            from.iter().map(|d| d.to_dim()).collect(),
            to.iter().map(|d| d.to_dim()).collect(),
        )
    }

    /// Fuses `model`, checks every softmax went into an `Sdpa`, and compares both on `inputs`.
    fn fuse_and_compare(
        model: TypedModel,
        inputs: TVec<Tensor>,
        approx: Approximation,
    ) -> TractResult<TypedModel> {
        let run = |model: &TypedModel| -> TractResult<TValue> {
            let inputs = inputs.iter().map(|t| t.clone().into_tvalue()).collect();
            Ok(model.clone().into_runnable()?.spawn()?.run(inputs)?.remove(0))
        };
        let reference = run(&model)?;
        let mut fused = model;
        DetectSdpaTransform.transform(&mut fused)?;
        ensure!(fused.nodes().iter().all(|n| !n.op_is::<Softmax>()), "softmax left: {fused}");
        ensure!(fused.nodes().iter().any(|n| n.op_is::<Sdpa>()), "no Sdpa: {fused}");
        let found = run(&fused)?;
        reference.close_enough(&found, approx)?;
        Ok(fused)
    }

    /// Torch-exported GQA attention, as in Mistral-Nemo: Q folded into (kv heads, groups), the
    /// scores unfolded to heads for a bf16 scale, an f32 masked softmax, folded back for the value
    /// einsum. With `last_row`, tract's last-token slice sits between softmax and value einsum.
    fn gqa_llm_chain(last_row: bool) -> TractResult<()> {
        let (kv, g, s, sk, d) = (2, 3, 5, 7, 8);
        let dt = f16::datum_type();
        let mut model = TypedModel::default();
        let q = model.add_source("q", dt.fact([1, kv * g, s, d]))?;
        let k = model.add_source("k", dt.fact([1, kv, sk, d]))?;
        let v = model.add_source("v", dt.fact([1, kv, sk, d]))?;
        let q = model.wire_node("q.fold", reshape(1, &[kv * g], &[kv, g]), &[q])?[0];
        let scores = model.wire_node("qk", einsum("acbmk,acnk->cbmn", dt), &[q, k])?[0];
        let scores = model.wire_node("qk.heads", reshape(0, &[kv, g], &[kv * g]), &[scores])?[0];
        let scale = model.add_const("scale", tensor3(&[[[f16::from_f32(0.35)]]]))?;
        let scores = model.wire_node("scores.scaled", mul(), &[scores, scale])?[0];
        let scores = model.wire_node("to_f32", Cast::new(f32::datum_type()), &[scores])?[0];
        let mask: Vec<f32> =
            (0..s * sk).map(|i| if i % sk > i / sk + 2 { -1e9 } else { 0.0 }).collect();
        let mask = model.add_const("mask", Tensor::from_shape(&[1, s, sk], &mask)?)?;
        let scores = model.wire_node("scores.masked", add(), &[scores, mask])?[0];
        let probs = model.wire_node(
            "softmax",
            Softmax::new(tvec![2], None, SoftmaxKind::Softmax),
            &[scores],
        )?;
        let mut probs = model.wire_node("to_f16", Cast::new(dt), &probs)?[0];
        let mut pv = "cbmk,ackn->cbmn";
        if last_row {
            let slice = Slice { axis: 1, start: (s - 1).to_dim(), end: s.to_dim() };
            probs = model.wire_node("last_row", slice, &[probs])?[0];
            pv = "cbmk,ackn->cbn";
        }
        let probs = model.wire_node("probs.fold", reshape(0, &[kv * g], &[kv, g]), &[probs])?[0];
        let out = model.wire_node("pv", einsum(pv, dt), &[probs, v])?;
        model.select_output_outlets(&out)?;
        let inputs = tvec![
            seq_tensor(&[1, kv * g, s, d], 0.1).cast_to_dt(dt)?.into_owned(),
            seq_tensor(&[1, kv, sk, d], 0.2).cast_to_dt(dt)?.into_owned(),
            seq_tensor(&[1, kv, sk, d], 0.3).cast_to_dt(dt)?.into_owned(),
        ];
        let fused = fuse_and_compare(model, inputs, Approximation::Approximate)?;
        let sdpa = fused.nodes().iter().find_map(|n| n.op_as::<Sdpa>()).unwrap();
        ensure!(sdpa.compute_dt == Some(f32::datum_type()));
        Ok(())
    }

    #[test]
    fn gqa_llm_chain_all_rows() -> TractResult<()> {
        gqa_llm_chain(false)
    }

    #[test]
    fn gqa_llm_chain_last_row() -> TractResult<()> {
        gqa_llm_chain(true)
    }

    /// Torch-onnx SDPA decomposition, as in the Qwen3 text encoder: K repeated to the query
    /// heads for the score einsum only, sqrt-scales on Q and K, a mask with a fully masked row,
    /// and the NaN replacement of that row after the softmax.
    #[test]
    fn repeated_k_and_nan_replace() -> TractResult<()> {
        let (kv, g, s, d) = (2, 2, 6, 8);
        let dt = f32::datum_type();
        let mut model = TypedModel::default();
        let q = model.add_source("q", dt.fact([1, kv * g, s, d]))?;
        let k = model.add_source("k", dt.fact([1, kv, s, d]))?;
        let v = model.add_source("v", dt.fact([s, kv, d]))?;
        let k = model.wire_node("k.group", AxisOp::Add(2), &[k])?[0];
        let wide = MultiBroadcastTo::new(tvec![1, kv, g, s, d].into());
        let k = model.wire_node("k.repeat", wide, &[k])?[0];
        let k = model.wire_node("k.heads", reshape(1, &[kv, g], &[kv * g]), &[k])?[0];
        let half = tensor4(&[[[[0.6f32]]]]);
        let q_scale = model.add_const("q.scale", half.clone())?;
        let k_scale = model.add_const("k.scale", half)?;
        let q = model.wire_node("q.scaled", mul(), &[q, q_scale])?[0];
        let k = model.wire_node("k.scaled", mul(), &[k, k_scale])?[0];
        let scores = model.wire_node("qk", einsum("abmk,abnk->bmn", dt), &[q, k])?[0];
        let mask: Vec<f32> = (0..s * s)
            .map(|i| if i / s == 0 || i % s > i / s { f32::NEG_INFINITY } else { 0.0 })
            .collect();
        let mask = model.add_const("mask", Tensor::from_shape(&[1, s, s], &mask)?)?;
        let scores = model.wire_node("scores.masked", add(), &[scores, mask])?[0];
        let probs = model.wire_node(
            "softmax",
            Softmax::new(tvec![2], None, SoftmaxKind::Softmax),
            &[scores],
        )?[0];
        let nan = model.wire_node("is_nan", is_nan(), &[probs])?[0];
        let zero = model.add_const("zero", tensor3(&[[[0f32]]]))?;
        let probs = model.wire_node("nan_replace", Iff, &[nan, zero, probs])?[0];
        let probs = model.wire_node("probs.fold", reshape(0, &[kv * g], &[kv, g]), &[probs])?[0];
        let out = model.wire_node("pv", einsum("cbmk,kcn->cbmn", dt), &[probs, v])?;
        model.select_output_outlets(&out)?;
        let inputs = tvec![
            seq_tensor(&[1, kv * g, s, d], 0.1),
            seq_tensor(&[1, kv, s, d], 0.2),
            seq_tensor(&[s, kv, d], 0.3),
        ];
        let fused = fuse_and_compare(model, inputs, Approximation::Close)?;
        ensure!(fused.nodes().iter().all(|n| !n.op_is::<MultiBroadcastTo>()), "K repeat left");
        Ok(())
    }

    /// The unmasked DiT layout from torch-onnx: heads in the middle, a unit batch summed away.
    #[test]
    fn dit_heads_in_the_middle() -> TractResult<()> {
        let (h, s, d) = (3, 5, 8);
        let dt = f32::datum_type();
        let mut model = TypedModel::default();
        let q = model.add_source("q", dt.fact([1, s, h, d]))?;
        let k = model.add_source("k", dt.fact([1, s, h, d]))?;
        let v = model.add_source("v", dt.fact([s, h, d]))?;
        let scale = model.add_const("scale", tensor4(&[[[[0.35f32]]]]))?;
        let q = model.wire_node("q.scaled", mul(), &[q, scale])?[0];
        let scores = model.wire_node("qk", einsum("ambk,anbk->bmn", dt), &[q, k])?[0];
        let probs = model.wire_node(
            "softmax",
            Softmax::new(tvec![2], None, SoftmaxKind::Softmax),
            &[scores],
        )?[0];
        let out = model.wire_node("pv", einsum("bmk,kbn->mbn", dt), &[probs, v])?;
        model.select_output_outlets(&out)?;
        let inputs = tvec![
            seq_tensor(&[1, s, h, d], 0.1),
            seq_tensor(&[1, s, h, d], 0.2),
            seq_tensor(&[s, h, d], 0.3),
        ];
        fuse_and_compare(model, inputs, Approximation::Close)?;
        Ok(())
    }

    /// Grouped-query attention as torch exports it for any number of rows: a symbolic batch in
    /// front of the heads and of the mask, K and V in their few heads, V not transposed.
    #[test]
    fn grouped_queries_with_a_symbolic_batch() -> TractResult<()> {
        let (b, kv, g, s, d) = (3, 2, 4, 5, 8);
        let dt = f32::datum_type();
        for mask_heads in [1, kv * g] {
            let mut model = TypedModel::default();
            let batch = model.symbols.sym("B").to_dim();
            let fact = |dims: &[usize]| {
                let dims = dims.iter().map(|d| d.to_dim());
                dt.fact([batch.clone()].into_iter().chain(dims).collect::<TVec<_>>())
            };
            let q = model.add_source("q", fact(&[kv * g, s, d]))?;
            let k = model.add_source("k", fact(&[kv, s, d]))?;
            let v = model.add_source("v", fact(&[s, kv, d]))?;
            let mask = model.add_source("mask", fact(&[mask_heads, s, s]))?;
            let q = model.wire_node("q.fold", reshape(1, &[kv * g], &[kv, g]), &[q])?[0];
            let scores = model.wire_node("qk", einsum("acbmk,acnk->acbmn", dt), &[q, k])?[0];
            let unfold = reshape(1, &[kv, g], &[kv * g]);
            let scores = model.wire_node("qk.heads", unfold.clone(), &[scores])?[0];
            let scale = model.add_const("scale", tensor4(&[[[[0.35f32]]]]))?;
            let scores = model.wire_node("scores.scaled", mul(), &[scores, scale])?[0];
            let scores = model.wire_node("scores.masked", add(), &[scores, mask])?[0];
            let softmax = Softmax::new(tvec![3], None, SoftmaxKind::Softmax);
            let probs = model.wire_node("softmax", softmax, &[scores])?[0];
            let probs = model.wire_node("p.fold", reshape(1, &[kv * g], &[kv, g]), &[probs])?[0];
            let out = model.wire_node("pv", einsum("acbmk,akcn->acbmn", dt), &[probs, v])?[0];
            let out = model.wire_node("out", unfold, &[out])?;
            model.select_output_outlets(&out)?;
            let mask: Vec<f32> = (0..b * mask_heads * s * s)
                .map(|i| if i % s > i / s % s || i % 7 == 6 { f32::MIN } else { 0.0 })
                .collect();
            let inputs = tvec![
                seq_tensor(&[b, kv * g, s, d], 0.1),
                seq_tensor(&[b, kv, s, d], 0.2),
                seq_tensor(&[b, s, kv, d], 0.3),
                Tensor::from_shape(&[b, mask_heads, s, s], &mask)?,
            ];
            let fused = fuse_and_compare(model, inputs, Approximation::Close)?;
            let sdpa = fused.nodes().iter().find(|n| n.op_is::<Sdpa>()).unwrap();
            let heads = &fused.outlet_fact(sdpa.inputs[1])?.shape[1];
            ensure!(heads == &kv.to_dim(), "K is repeated: {fused}");
        }
        Ok(())
    }

    /// An axis of symbolic extent in Q alone is neither the batch nor a number of heads.
    #[test]
    fn a_symbolic_group_of_queries_is_left_alone() -> TractResult<()> {
        let dt = f32::datum_type();
        let mut model = TypedModel::default();
        let [b, g] = ["B", "G"].map(|sym| model.symbols.sym(sym).to_dim());
        let q = model.add_source("q", dt.fact(dims!(b, g, 5, 8)))?;
        let k = model.add_source("k", dt.fact(dims!(b, 5, 8)))?;
        let v = model.add_source("v", dt.fact(dims!(b, 5, 8)))?;
        let scores = model.wire_node("qk", einsum("bgmk,bnk->bgmn", dt), &[q, k])?;
        let softmax = Softmax::new(tvec![3], None, SoftmaxKind::Softmax);
        let probs = model.wire_node("softmax", softmax, &scores)?[0];
        let out = model.wire_node("pv", einsum("bgmn,bnv->bgmv", dt), &[probs, v])?;
        model.select_output_outlets(&out)?;
        DetectSdpaTransform.transform(&mut model)?;
        ensure!(!model.nodes().iter().any(|n| n.op_is::<Sdpa>()), "fused: {model}");
        Ok(())
    }

    /// Compute type of the Sdpa fused from a plain f32 attention whose einsums declare
    /// `compute_dt`, or leave it unspecified.
    fn fused_compute_dt(compute_dt: Option<DatumType>) -> TractResult<Option<DatumType>> {
        let (h, s, d) = (2, 5, 8);
        let dt = f32::datum_type();
        let einsum = |expr: &str| -> TractResult<EinSum> {
            let axes = expr.parse()?;
            Ok(match compute_dt {
                Some(compute_dt) => EinSum::new(axes, compute_dt),
                None => EinSum::with_default_compute(axes, dt),
            })
        };
        let mut model = TypedModel::default();
        let q = model.add_source("q", dt.fact([1, s, h, d]))?;
        let k = model.add_source("k", dt.fact([1, s, h, d]))?;
        let v = model.add_source("v", dt.fact([s, h, d]))?;
        let scores = model.wire_node("qk", einsum("ambk,anbk->bmn")?, &[q, k])?[0];
        let probs = model.wire_node(
            "softmax",
            Softmax::new(tvec![2], None, SoftmaxKind::Softmax),
            &[scores],
        )?[0];
        let out = model.wire_node("pv", einsum("bmk,kbn->mbn")?, &[probs, v])?;
        model.select_output_outlets(&out)?;
        let inputs = tvec![
            seq_tensor(&[1, s, h, d], 0.1),
            seq_tensor(&[1, s, h, d], 0.2),
            seq_tensor(&[s, h, d], 0.3),
        ];
        let fused = fuse_and_compare(model, inputs, Approximation::Close)?;
        Ok(fused.nodes().iter().find_map(|n| n.op_as::<Sdpa>()).unwrap().compute_dt)
    }

    #[test]
    fn unspecified_einsums_give_unspecified_sdpa() -> TractResult<()> {
        ensure!(fused_compute_dt(None)?.is_none());
        Ok(())
    }

    #[test]
    fn explicit_einsums_give_explicit_sdpa() -> TractResult<()> {
        ensure!(fused_compute_dt(Some(f32::datum_type()))? == Some(f32::datum_type()));
        Ok(())
    }
}
