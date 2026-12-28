use tract_nnef::internal::*;
use tract_nnef::tract_core::axes::{AxesMapping, Axis};
use tract_nnef::tract_core::ops::array::MultiBroadcastTo;
use tract_nnef::tract_core::ops::binary::{BinMiniOp, TypedBinOp};
use tract_nnef::tract_core::ops::cast::Cast;
use tract_nnef::tract_core::ops::change_axes::{AxisChangeConsequence, AxisOp, InOut};
use tract_nnef::tract_core::ops::logic::And;
use tract_nnef::tract_core::ops::logic::Iff;
use tract_nnef::tract_core::ops::math::{Add, Mul};
use tract_nnef::tract_core::ops::nn::{Softmax, SoftmaxKind};
use tract_nnef::tract_core::rule_if;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_scaled_masked_softmax);
    registry.register_primitive(
        "tract_transformers_scaled_masked_softmax",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Scalar.tensor().named("mask"),
            TypeName::Scalar.named("scale"),
            TypeName::Logical.named("post_softmax_mask"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_scaled_masked_softmax,
    );
}

fn de_scaled_masked_softmax(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let mask = invocation.named_arg_as(builder, "mask")?;
    let scale = invocation.named_arg_as(builder, "scale")?;
    let post_softmax_mask: bool =
        invocation.get_named_arg_as(builder, "post_softmax_mask")?.unwrap_or(false);
    builder.wire(ScaledMaskedSoftmax { scale, post_softmax_mask }, &[input, mask])
}

fn ser_scaled_masked_softmax(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &ScaledMaskedSoftmax,
) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    let mask = ast.mapping[&node.inputs[1]].clone();
    Ok(Some(invocation(
        "tract_transformers_scaled_masked_softmax",
        &[input, mask],
        &[
            ("scale", numeric(op.scale.cast_to_scalar::<f32>()?)),
            ("post_softmax_mask", logical(op.post_softmax_mask)),
        ],
    )))
}

/// Fused scale + mask + softmax over the last axis, with optional post-softmax zeroing.
///
/// - Float mask: `A = SOFTMAX(INPUT * SCALE + MASK, axis=-1)`
/// - Bool mask:  `A = SOFTMAX(IFF(MASK, INPUT * SCALE, -inf), axis=-1)`
///
/// If `post_softmax_mask` is true (bool mask only), also applies:
/// `A = IFF(MASK, A, 0)` — zeros out positions where the mask is false.
///
/// The mask dtype determines which mode is used at eval time.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct ScaledMaskedSoftmax {
    /// A single value, of any rank: the detections keep the rank of the constant they
    /// lift it from. It scales as a scalar, and never adds axes to the output.
    pub scale: Arc<Tensor>,
    pub post_softmax_mask: bool,
}

impl Op for ScaledMaskedSoftmax {
    fn name(&self) -> StaticName {
        "ScaledMaskedSoftmax".to_string().into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        let mut v = vec![format!("scale: {:?}", self.scale)];
        if self.post_softmax_mask {
            v.push("post_softmax_mask: true".to_string());
        }
        Ok(v)
    }
    op_as_typed_op!();
}

impl EvalOp for ScaledMaskedSoftmax {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (input, mask) = args_2!(inputs);
        let dt = input.datum_type();
        let scale = self.scale.cast_to_dt(dt)?.into_owned().into_shape(&[])?;
        if dt == f32::datum_type() && broadcasts_to(mask.shape(), input.shape()) {
            let scale = scale.cast_to_scalar::<f32>()?;
            return self.eval_f32(input.into_tensor(), &mask, scale);
        }
        let softmax_axis = tvec!(input.rank() - 1);
        let scaled = Mul.eval(input, scale.into_tvalue(), dt)?;

        let pre_softmax: TValue = if mask.datum_type() == bool::datum_type() {
            // Boolean mask: keep score where mask=true, replace with -inf where mask=false.
            let fill = tensor0(-f32::INFINITY).cast_to_dt(dt)?.into_owned();
            Iff.eval(
                &EvalContext::out_of_plan(),
                tvec![mask.clone(), scaled.into(), fill.into_tvalue()],
            )?
            .remove(0)
        } else {
            Add.eval(scaled.into(), mask.clone(), dt)?.into()
        };

        let softmax_out = Softmax::new(softmax_axis, None, SoftmaxKind::Softmax)
            .eval(&EvalContext::out_of_plan(), tvec![pre_softmax])?[0]
            .clone();

        if self.post_softmax_mask {
            // Zero out positions where the bool mask is false.
            let zero = tensor0(0f32).cast_to_dt(dt)?.into_owned();
            Ok(Iff
                .eval(&EvalContext::out_of_plan(), tvec![mask, softmax_out, zero.into_tvalue()])?)
        } else {
            Ok(tvec![softmax_out])
        }
    }
}

impl ScaledMaskedSoftmax {
    fn eval_f32(&self, mut scores: Tensor, mask: &Tensor, scale: f32) -> TractResult<TVec<TValue>> {
        if mask.datum_type() == bool::datum_type() {
            zip_rows(
                &mut scores,
                mask,
                |score, keep: bool| {
                    if keep { score * scale } else { f32::NEG_INFINITY }
                },
            )?;
        } else {
            zip_rows(&mut scores, mask, |score, mask: f32| score * scale + mask)?;
        }
        let softmax = Softmax::new(tvec!(scores.rank() - 1), None, SoftmaxKind::Softmax);
        let mut output =
            softmax.eval(&EvalContext::out_of_plan(), tvec![scores.into_tvalue()])?.remove(0);
        if self.post_softmax_mask {
            let mut weights = output.into_tensor();
            zip_rows(&mut weights, mask, |weight, keep: bool| if keep { weight } else { 0. })?;
            output = weights.into_tvalue();
        }
        Ok(tvec![output])
    }
}

/// Whether `shape` broadcasts to `to` as it is, without growing it.
fn broadcasts_to(shape: &[usize], to: &[usize]) -> bool {
    shape.len() <= to.len()
        && shape.iter().rev().zip(to.iter().rev()).all(|(dim, to)| dim == to || *dim == 1)
}

/// Replaces each value of `values` by `f` of it and of the item `other` broadcasts there.
fn zip_rows<T: Datum + Copy>(
    values: &mut Tensor,
    other: &Tensor,
    f: impl Fn(f32, T) -> f32,
) -> TractResult<()> {
    let mut values = values.to_plain_array_view_mut::<f32>()?;
    let other = other.to_plain_array_view::<T>()?;
    let other = other.broadcast(values.raw_dim()).context("mask does not broadcast to input")?;
    tract_ndarray::Zip::from(values.rows_mut()).and(other.rows()).for_each(|mut row, other| {
        if let (Some(row), Some(other)) = (row.as_slice_mut(), other.as_slice()) {
            row.iter_mut().zip(other).for_each(|(v, o)| *v = f(*v, *o));
        } else {
            row.zip_mut_with(&other, |v, o| *v = f(*v, *o));
        }
    });
    Ok(())
}

/// A boolean expression in coordinate symbols that is false wherever the mask
/// at `outlet` is false: its `uniform_tdim` when known, else the conjunction of
/// the known factors of an `And`, followed through ops that move or cast values
/// without changing them.
fn mask_upper_bound(model: &TypedModel, outlet: OutletId) -> TractResult<Option<TDim>> {
    let fact = model.outlet_fact(outlet)?;
    if fact.uniform_tdim.is_some() {
        return Ok(fact.uniform_tdim.clone());
    }
    let node = model.node(outlet.node);
    if node.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<And>()) {
        let mut factors = vec![];
        for input in &node.inputs {
            if let Some(bound) = mask_upper_bound(model, *input)? {
                factors.push(bound);
            }
        }
        return Ok(match factors.len() {
            0 => None,
            1 => factors.pop(),
            _ => Some(TDim::Mul(factors).reduce()),
        });
    }
    if node.inputs.len() == 1 && (node.op_is::<AxisOp>() || node.op_is::<Cast>()) {
        let Some(bound) = mask_upper_bound(model, node.inputs[0])? else { return Ok(None) };
        let mut input_fact = model.outlet_fact(node.inputs[0])?.clone();
        input_fact.uniform_tdim = Some(bound);
        let output_facts = node.op.as_typed().unwrap().output_facts(&[&input_fact])?;
        return Ok(output_facts[outlet.slot].uniform_tdim.clone());
    }
    Ok(None)
}

impl TypedOp for ScaledMaskedSoftmax {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(!self.scale.is_zero()?);
        ensure!(inputs.len() == 2);
        let (input, mask) = (inputs[0], inputs[1]);
        ensure!(
            input.datum_type == mask.datum_type || mask.datum_type == bool::datum_type(),
            "mask must be same dtype as input or bool"
        );
        ensure!(
            input.rank() == mask.rank() || mask.datum_type == bool::datum_type(),
            "float mask must have same rank as input"
        );
        let dt = input.datum_type;
        let fact = dt.fact(input.shape.clone());
        Ok(tvec!(fact))
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        // Insert leading `AddAxis` ops on the mask to bring it to the same
        // rank as the scores.  SMS already broadcast-aligns right when the
        // mask has lower rank (see `output_facts`), but downstream consumers
        // like blockify require the chunked input axes to be at matched
        // positions across all of SMS's inputs.  Pre-aligning ranks at
        // declutter time satisfies both.
        let scores_fact = model.outlet_fact(node.inputs[0])?;
        let mask_fact = model.outlet_fact(node.inputs[1])?;
        let rank_diff = scores_fact.shape.rank().saturating_sub(mask_fact.shape.rank());
        if rank_diff > 0 && mask_fact.datum_type == bool::datum_type() {
            let mut patch = TypedModelPatch::new(format!("sms_align_mask_rank@{}", node.name));
            let scores = patch.tap_model(model, node.inputs[0])?;
            let mut mask = patch.tap_model(model, node.inputs[1])?;
            for i in 0..rank_diff {
                mask = patch.wire_node(
                    format!("{}.mask_unsqueeze_{i}", node.name),
                    tract_nnef::tract_core::ops::change_axes::AxisOp::Add(0),
                    &[mask],
                )?[0];
            }
            let out = patch.wire_node(&node.name, self.clone(), &[scores, mask])?[0];
            patch.shunt_outside(model, node.id.into(), out)?;
            return Ok(Some(patch));
        }
        Ok(None)
    }

    fn input_roi(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TVec<Option<TDim>>>> {
        // Introduction: an upper bound of the mask defines which positions matter for scores.
        // When the mask has lower rank than the scores, its coord symbols are
        // expressed in mask-frame (🎯0 = mask axis 0).  Scores broadcasting
        // right-aligns the mask, so mask axis K corresponds to scores axis
        // K + rank_diff — remap each coord symbol accordingly before planting.
        let mask_fact = model.outlet_fact(node.inputs[1])?;
        if let Some(mask_expr) = &mask_upper_bound(model, node.inputs[1])? {
            let scores_fact = model.outlet_fact(node.inputs[0])?;
            let rank_diff = scores_fact.shape.rank().saturating_sub(mask_fact.shape.rank());
            let remapped = if rank_diff == 0 {
                mask_expr.clone()
            } else {
                let mut sub_map: HashMap<Symbol, TDim> = Default::default();
                for sym in mask_expr.symbols() {
                    let Some(k) = tract_nnef::tract_core::ops::logic::sym_to_coord_axis(&sym)
                    else {
                        continue;
                    };
                    let Some(scope) = sym.scope() else { continue };
                    sub_map.insert(sym, TDim::Sym(scope.coord_sym(k + rank_diff)));
                }
                if sub_map.is_empty() {
                    mask_expr.clone()
                } else {
                    mask_expr
                        .substitute_all(&sub_map)
                        .map(|d| d.reduce())
                        .unwrap_or_else(|_| mask_expr.clone())
                }
            };
            return Ok(Some(tvec![Some(remapped), None]));
        }
        // Bubbling: delegate to the natural blanket implementation.
        tract_nnef::tract_core::optim::propagate_roi::bubble_roi(model, node)
    }

    /// Axes layout: every non-reducing axis is identity-mapped between
    /// inputs and the output (with the bool mask right-aligned and
    /// possibly missing leading axes).  The softmax-reducing axis (last)
    /// is *deliberately disconnected* between input side and output side:
    /// its size is preserved but it is not "the same axis" — splitting it
    /// through a reshape would break softmax's normalisation semantics.
    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        // Only an axis inserted ahead of the softmax's own: the reduction stays
        // last, the scale is a scalar, and nothing of the values moves. The
        // other changes would have to answer for how the mask, which broadcasts
        // right-aligned and may be shorter, follows the input's axes around.
        let facts = model.node_input_facts(node.id)?;
        let (rank, mask_rank) = (facts[0].rank(), facts[1].rank());
        rule_if!(rank >= 1);
        rule_if!(matches!(change, AxisOp::Add(axis) if *axis < rank));
        let mut wire_changes =
            tvec!((InOut::In(0), change.clone()), (InOut::Out(0), change.clone()));
        // A mask as long as the input answers to its axes one for one; a shorter
        // one keeps its shape and goes on broadcasting onto the trailing axes.
        if mask_rank == rank {
            wire_changes.push((InOut::In(1), change.clone()));
        }
        Ok(Some(AxisChangeConsequence::substitute(self.clone()).wires(wire_changes)))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        _outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        let input = inputs[0];
        let mask = inputs[1];
        let rank = input.rank();
        let mask_rank = mask.rank();
        if rank == 0 {
            return AxesMapping::disconnected_for_ranks(&[rank, mask_rank], &[rank]);
        }

        let mut axes: TVec<Axis> = tvec!();
        let mut labels = 'a'..;
        let rank_diff = rank.saturating_sub(mask_rank);
        let mask_non_reducing = mask_rank.saturating_sub(1);

        // Non-reducing axes (all but the last): identity-mapped between
        // input 0 and the output.  Mask broadcasts right-aligned; align
        // its non-reducing axes with the trailing input 0 axes.
        for i in 0..rank.saturating_sub(1) {
            let mut ax = Axis::new(labels.next().unwrap(), 2, 1).input(0, i).output(0, i);
            if i >= rank_diff {
                let mask_axis = i - rank_diff;
                if mask_axis < mask_non_reducing {
                    ax = ax.input(1, mask_axis);
                }
            }
            axes.push(ax);
        }

        // Softmax-reducing axis on the *input* side: last axis of input 0
        // (and last axis of the mask, when present).  Not connected to
        // any output axis.
        let mut in_red = Axis::new(labels.next().unwrap(), 2, 1).input(0, rank - 1);
        if 0 < mask_rank && mask_rank <= rank {
            in_red = in_red.input(1, mask_rank - 1);
        }
        axes.push(in_red);

        // Reducing axis on the *output* side: a fresh label, only on the
        // output.  Same size as the input-side reducing axis but
        // semantically distinct (post-normalisation positions).
        axes.push(Axis::new(labels.next().unwrap(), 2, 1).output(0, rank - 1));

        AxesMapping::new(2, 1, axes)
    }

    as_op!();
}

/// Search pattern => A = SOFTMAX(A * SCALE + MASK, AXIS=-1)
pub fn scaled_masked_softmax_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &Softmax,
) -> TractResult<Option<TypedModelPatch>> {
    let rank = node.outputs[0].fact.rank();
    rule_if!(op.axes.as_slice() == [rank - 1]);

    let in_fact = model.node_input_facts(node.id)?[0];
    let dt = in_fact.datum_type;
    // Only F16 and F32 is supported.
    rule_if!(matches!(dt, DatumType::F32 | DatumType::F16));

    // Try boolean-mask pattern first: Softmax(Iff(bool_mask, [Mul(x,scale) | x], fill))
    if let Some(patch) = try_match_bool_iff_softmax(model, node, node_name, op, dt)? {
        return Ok(Some(patch));
    }

    // Identify Add operator (Mask)
    rule_if_some!(add_prev = model.previous_node(node));
    rule_if_some!(add_prev_op = add_prev.op_as::<TypedBinOp>());
    rule_if!(add_prev_op.0.is::<Add>());

    let mut in_add = model.previous_nodes(add_prev);
    rule_if!(in_add.len() == 2);

    in_add.reverse();
    let (left, right) = (in_add.pop().unwrap(), in_add.pop().unwrap());

    let (scale_node, mask_outlet) = if left.op_is::<TypedBinOp>() {
        (left, add_prev.inputs[1])
    } else {
        (right, add_prev.inputs[0])
    };

    rule_if_some!(scale_op = scale_node.op_as::<TypedBinOp>());
    rule_if!(scale_op.0.is::<Mul>());

    // Retrieve Scale
    let mul_consts = model.collect_const_inputs(scale_node);
    rule_if!(mul_consts.len() == 1);
    let scale = mul_consts[0].val().clone();

    rule_if!(scale.len() == 1);
    rule_if!(scale.datum_type() == dt);

    let mut patch = TypedModelPatch::default();
    let input = patch.taps(model, &scale_node.inputs)?[0];
    let mask = patch.taps(model, &[mask_outlet])?[0];

    let out = patch.wire_node(
        format!("{node_name}.scaled_masked_softmax"),
        ScaledMaskedSoftmax { scale, post_softmax_mask: false },
        &[input, mask],
    )?;

    patch.shunt_outside(model, node.id.into(), out[0])?;
    Ok(Some(patch))
}

/// Pattern: Softmax(Iff(cond, A, B)) where exactly one of A/B is the fill (uniform/const)
/// and the other is the attention scores.
///
/// Two sub-cases handled:
///   - `Iff(mask,  scores, fill)` — cond=True means "valid, keep score"
///   - `Iff(~mask, fill,   scores)` — cond=True means "masked, replace with fill";
///     we look through a BitNot/Not predecessor to recover the non-negated mask.
///
/// Also detects a downstream post-softmax Iff of the form:
///   `Iff(~mask, 0, softmax_out)` and folds it into `post_softmax_mask=true`.
///
/// The operator masks with -inf. A finite fill, as `finfo.min`, gives the same result except on a
/// row with no valid position, as the padding of a batch has: its weights are even, not NaN. So
/// it only matches when the post-softmax Iff zeroes that row anyway.
fn try_match_bool_iff_softmax(
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    _op: &Softmax,
    dt: DatumType,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(iff_node = model.previous_node(node));
    rule_if!(iff_node.op_is::<Iff>());

    rule_if_some!(
        (scores_outlet, (bool_mask_outlet, mask_axis_ops), fill) =
            match_masking_iff(model, iff_node)?
    );

    // Optionally unwrap Mul(x, scale); fall back to identity scale (1.0).
    let (scores_outlet, scale) = try_extract_scale(model, scores_outlet, dt).unwrap_or_else(|| {
        let one = tensor0(1f32).cast_to_dt(dt).unwrap().into_owned().into_arc_tensor();
        (scores_outlet, one)
    });

    // Detect optional downstream post-softmax Iff: Iff(~mask, 0, softmax_out).
    let post_mask_succ =
        try_detect_post_softmax_iff(model, node, &(bool_mask_outlet, mask_axis_ops.clone()))?;
    rule_if!(fill == f32::NEG_INFINITY || (fill <= NEGLIGIBLE_FILL && post_mask_succ.is_some()));

    let mut patch = TypedModelPatch::default();
    let scores = patch.tap_model(model, scores_outlet)?;
    let mut bool_mask = patch.tap_model(model, bool_mask_outlet)?;
    for (ix, op) in mask_axis_ops.into_iter().enumerate() {
        bool_mask = patch.wire_node(format!("{node_name}.mask.{ix}"), op, &[bool_mask])?[0];
    }

    let out = patch.wire_node(
        format!("{node_name}.scaled_masked_softmax"),
        ScaledMaskedSoftmax { scale, post_softmax_mask: post_mask_succ.is_some() },
        &[scores, bool_mask],
    )?;

    // Shunt the Softmax node, and also the downstream post-softmax Iff if present.
    patch.shunt_outside(model, node.id.into(), out[0])?;
    if let Some(post_iff_outlet) = post_mask_succ {
        patch.shunt_outside(model, post_iff_outlet, out[0])?;
    }
    Ok(Some(patch))
}

/// The highest finite fill taken for a mask. No score comes near it, so the softmax of a masked
/// position is zero as long as the row has a valid one.
const NEGLIGIBLE_FILL: f32 = -10_000.;

/// A mask and the axis changes that fit it to the scores.
type Mask = (OutletId, TVec<AxisOp>);

/// Splits `Iff(mask, data, fill)`, or `Iff(~mask, fill, data)`, into the data, the mask, which is
/// true where the data is kept, and the value of the fill.
fn match_masking_iff(
    model: &TypedModel,
    iff: &TypedNode,
) -> TractResult<Option<(OutletId, Mask, f32)>> {
    let [cond, branch_t, branch_f] = [iff.inputs[0], iff.inputs[1], iff.inputs[2]];
    rule_if!(model.outlet_fact(cond)?.datum_type == bool::datum_type());
    match (uniform_value(model, branch_t)?, uniform_value(model, branch_f)?) {
        (None, Some(fill)) => Ok(Some((branch_t, (cond, tvec!()), fill))),
        (Some(fill), None) => {
            rule_if_some!(mask = unwrap_bool_not(model, cond)?);
            Ok(Some((branch_f, mask, fill)))
        }
        _ => Ok(None),
    }
}

/// Checks whether the single successor of `softmax_node` zeroes the positions `mask` masks:
///   `Iff(~mask, 0, softmax_out)` or `Iff(mask, softmax_out, 0)`
///
/// Returns the outlet id of that Iff node if the pattern matches, `None` otherwise.
fn try_detect_post_softmax_iff(
    model: &TypedModel,
    softmax_node: &TypedNode,
    mask: &Mask,
) -> TractResult<Option<OutletId>> {
    rule_if_some!(succ = model.single_succ(softmax_node.id)?);
    rule_if!(succ.op_is::<Iff>());
    rule_if_some!((data, post_mask, fill) = match_masking_iff(model, succ)?);
    rule_if!(data == softmax_node.id.into() && post_mask == *mask && fill == 0.);
    Ok(Some(OutletId::new(succ.id, 0)))
}

/// The value all the items of `outlet` are known to have, if any.
fn uniform_value(model: &TypedModel, outlet: OutletId) -> TractResult<Option<f32>> {
    let fact = model.outlet_fact(outlet)?;
    let uniform = fact.uniform.clone().or_else(|| fact.konst.as_ref()?.as_uniform().map(Arc::new));
    uniform.map(|value| value.cast_to_scalar::<f32>()).transpose()
}

/// Walk the graph upstream from `outlet`, passing through shape-only ops
/// (axis changes and MultiBroadcastTo), looking for a logical/bitwise NOT.
/// If found, returns the input to that NOT (the non-negated bool wire) and the axis changes that
/// fit it to the scores. Broadcasting it is left to the softmax, which pairs the axes of a mask
/// with the last ones of the scores.
/// Returns `None` if no such NOT is reachable.
fn unwrap_bool_not(
    model: &TypedModel,
    mut outlet: OutletId,
) -> TractResult<Option<(OutletId, TVec<AxisOp>)>> {
    use tract_nnef::tract_core::ops::element_wise::ElementWiseOp;
    use tract_nnef::tract_core::ops::logic::{BitNot, Not};

    let mut axis_ops = tvec!();
    loop {
        let node = model.node(outlet.node);
        if let Some(ew) = node.op_as::<ElementWiseOp>() {
            rule_if!(ew.0.is::<Not>() || ew.0.is::<BitNot>());
            return Ok(Some((node.inputs[0], axis_ops)));
        }
        if let Some(op) = node.op_as::<AxisOp>() {
            axis_ops.insert(0, op.clone());
        } else {
            rule_if_some!(op = node.op_as::<MultiBroadcastTo>());
            // A reshape needs the dimensions the broadcast gives.
            rule_if!(!axis_ops.iter().any(|op| matches!(op, AxisOp::Reshape(..))));
            for _ in model.outlet_fact(node.inputs[0])?.rank()..op.shape.rank() {
                axis_ops.insert(0, AxisOp::Add(0));
            }
        }
        outlet = node.inputs[0];
    }
}

/// If the node at `outlet` is `Mul(x, const_scale)`, return `(x_outlet, scale_tensor)`.
fn try_extract_scale(
    model: &TypedModel,
    outlet: OutletId,
    dt: DatumType,
) -> Option<(OutletId, Arc<Tensor>)> {
    let node = model.node(outlet.node);
    let bin = node.op_as::<TypedBinOp>()?;
    if !bin.0.is::<Mul>() {
        return None;
    }
    let consts = model.collect_const_inputs(node);
    if consts.len() != 1 {
        return None;
    }
    let scale = consts[0].val().clone();
    if scale.len() != 1 || scale.datum_type() != dt {
        return None;
    }
    // The non-const input is the scores.
    let scores_outlet = node
        .inputs
        .iter()
        .copied()
        .find(|o| model.outlet_fact(*o).map(|f| f.konst.is_none()).unwrap_or(false))?;
    Some((scores_outlet, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_nnef::tract_core::ops::change_axes::InOut;
    use tract_nnef::tract_core::ops::logic::not;

    fn smsoftmax() -> ScaledMaskedSoftmax {
        ScaledMaskedSoftmax { scale: tensor0(1f32).into_arc_tensor(), post_softmax_mask: false }
    }

    /// Same-rank f32 mask: non-reducing axes identity-mapped on both
    /// inputs and output; reducing axis disconnected (input vs output).
    #[test]
    fn axes_mapping_same_rank_float_mask() {
        let op = smsoftmax();
        let input = f32::fact([2usize, 3, 4]);
        let mask = f32::fact([2usize, 3, 4]);
        let output = f32::fact([2usize, 3, 4]);
        let am = op.axes_mapping(&[&input, &mask], &[&output]).unwrap();

        // Non-reducing input axes track to the corresponding output axes.
        assert_eq!(am.track_axis((InOut::In(0), 0), InOut::Out(0)).unwrap(), Some(0));
        assert_eq!(am.track_axis((InOut::In(0), 1), InOut::Out(0)).unwrap(), Some(1));
        // Mask's non-reducing axes also track to the same outputs.
        assert_eq!(am.track_axis((InOut::In(1), 0), InOut::Out(0)).unwrap(), Some(0));
        assert_eq!(am.track_axis((InOut::In(1), 1), InOut::Out(0)).unwrap(), Some(1));
        // Reducing axis on either input does NOT track to the output.
        assert_eq!(am.track_axis((InOut::In(0), 2), InOut::Out(0)).unwrap(), None);
        assert_eq!(am.track_axis((InOut::In(1), 2), InOut::Out(0)).unwrap(), None);
    }

    /// Same-rank bool mask: same shape as f32 mask above.
    #[test]
    fn axes_mapping_same_rank_bool_mask() {
        let op = smsoftmax();
        let input = f32::fact([2usize, 3, 4]);
        let mask = bool::fact([2usize, 3, 4]);
        let output = f32::fact([2usize, 3, 4]);
        let am = op.axes_mapping(&[&input, &mask], &[&output]).unwrap();
        assert_eq!(am.track_axis((InOut::In(0), 0), InOut::Out(0)).unwrap(), Some(0));
        assert_eq!(am.track_axis((InOut::In(0), 1), InOut::Out(0)).unwrap(), Some(1));
        assert_eq!(am.track_axis((InOut::In(0), 2), InOut::Out(0)).unwrap(), None);
    }

    /// Lower-rank bool mask: broadcasts right-aligned.  Mask axis 0
    /// aligns with input axis 1 (= rank − mask_rank + 0 = 3 − 2 + 0).
    #[test]
    fn axes_mapping_broadcast_bool_mask() {
        let op = smsoftmax();
        let input = f32::fact([2usize, 3, 4]);
        let mask = bool::fact([3usize, 4]);
        let output = f32::fact([2usize, 3, 4]);
        let am = op.axes_mapping(&[&input, &mask], &[&output]).unwrap();
        // Input non-reducing axes still track to output.
        assert_eq!(am.track_axis((InOut::In(0), 0), InOut::Out(0)).unwrap(), Some(0));
        assert_eq!(am.track_axis((InOut::In(0), 1), InOut::Out(0)).unwrap(), Some(1));
        // Mask's non-reducing axis (0) aligns with input axis 1.
        assert_eq!(am.track_axis((InOut::In(1), 0), InOut::In(0)).unwrap(), Some(1));
        // Mask's reducing axis (1) aligns with input axis 2.
        assert_eq!(am.track_axis((InOut::In(1), 1), InOut::In(0)).unwrap(), Some(2));
        // Reducing axes don't reach output.
        assert_eq!(am.track_axis((InOut::In(0), 2), InOut::Out(0)).unwrap(), None);
        assert_eq!(am.track_axis((InOut::In(1), 1), InOut::Out(0)).unwrap(), None);
    }

    /// Scalar bool mask: no axes shared between mask and input/output.
    /// Input non-reducing axes still track to output; reducing axis still
    /// disconnected from output.
    #[test]
    fn axes_mapping_scalar_bool_mask() {
        let op = smsoftmax();
        let input = f32::fact([2usize, 3, 4]);
        let mask = bool::fact([] as [usize; 0]);
        let output = f32::fact([2usize, 3, 4]);
        let am = op.axes_mapping(&[&input, &mask], &[&output]).unwrap();
        assert_eq!(am.track_axis((InOut::In(0), 0), InOut::Out(0)).unwrap(), Some(0));
        assert_eq!(am.track_axis((InOut::In(0), 1), InOut::Out(0)).unwrap(), Some(1));
        assert_eq!(am.track_axis((InOut::In(0), 2), InOut::Out(0)).unwrap(), None);
    }

    /// SMS::input_roi planted from mask uniform_tdim must remap coord
    /// symbols across the rank gap.  Mask axis K corresponds to scores
    /// axis K + rank_diff (right-align broadcast).  Without the remap,
    /// the planted ROI uses mask-frame indices on a scores-frame fact
    /// (a silent semantic bug that PropagateRoi then bubbles forward).
    #[test]
    fn input_roi_remaps_coord_syms_across_rank_diff() -> TractResult<()> {
        let mut model = TypedModel::default();
        // Scores: rank 4 — [B=2, H=8, T_q=4, T_k=4]
        let scores = model.add_source("scores", f32::fact([2usize, 8, 4, 4]))?;
        // Mask: rank 3 — [B=2, T_q=4, T_k=4], with band uniform_tdim on its
        // own axis 2 (T_k axis): `Mul(Ge(🎯2, 1), Ge(2, 🎯2))` = `1 ≤ k ≤ 2`.
        let mask_axis_k = model.symbols.coord_sym(2);
        let band = TDim::Mul(vec![
            TDim::Ge(Box::new(TDim::Sym(mask_axis_k.clone())), Box::new(TDim::Val(1))),
            TDim::Ge(Box::new(TDim::Val(2)), Box::new(TDim::Sym(mask_axis_k))),
        ]);
        let mut mask_fact = bool::fact([2usize, 4, 4]);
        mask_fact.uniform_tdim = Some(band);
        let mask = model.add_source("mask", mask_fact)?;
        let sms = model.wire_node("sms", smsoftmax(), &[scores, mask])?[0];
        model.select_output_outlets(&[sms])?;

        let sms_node = &model.nodes()[sms.node];
        let input_rois = sms_node.op.as_typed().unwrap().input_roi(&model, sms_node)?;
        let input_rois = input_rois.expect("SMS should return Some");
        let scores_roi = input_rois[0].as_ref().expect("SMS should plant ROI on scores");

        // After remap, mask axis 2 → scores axis 3 (rank_diff = 1).  The
        // planted ROI on scores must use 🎯3, not 🎯2.
        let printed = format!("{scores_roi}");
        eprintln!("SMS scores ROI: {printed}");
        let uses_axis_3 = scores_roi
            .symbols()
            .iter()
            .any(|s| tract_nnef::tract_core::ops::logic::sym_to_coord_axis(s) == Some(3));
        let uses_axis_2 = scores_roi
            .symbols()
            .iter()
            .any(|s| tract_nnef::tract_core::ops::logic::sym_to_coord_axis(s) == Some(2));
        assert!(
            uses_axis_3,
            "expected planted ROI to mention scores axis 3 (= mask axis 2 + rank_diff 1), got {printed}"
        );
        assert!(
            !uses_axis_2,
            "expected planted ROI to NOT mention scores axis 2 (the un-shifted mask axis 2), got {printed}"
        );
        Ok(())
    }

    /// A band mask ANDed with a data-dependent mask (e.g. a padding mask built
    /// from a runtime length) has no `uniform_tdim`, but the band still bounds
    /// it: SMS must plant the band as the scores ROI.
    #[test]
    fn input_roi_bounds_mask_by_known_and_factor() -> TractResult<()> {
        let mut model = TypedModel::default();
        let scores = model.add_source("scores", f32::fact([8usize, 4, 4]))?;
        let k = model.symbols.coord_sym(1);
        let band = TDim::Ge(Box::new(TDim::Val(2)), Box::new(TDim::Sym(k)));
        let mut band_fact = bool::fact([4usize, 4]);
        band_fact.uniform_tdim = Some(band);
        let band = model.add_source("band", band_fact)?;
        let padding = model.add_source("padding", bool::fact([4usize, 4]))?;
        let mask =
            model.wire_node("and", tract_nnef::tract_core::ops::logic::and(), &[band, padding])?;
        let mask = model.wire_node("add_axis", AxisOp::Add(0), &mask)?[0];
        let sms = model.wire_node("sms", smsoftmax(), &[scores, mask])?[0];
        model.select_output_outlets(&[sms])?;

        let sms_node = &model.nodes()[sms.node];
        let input_rois = sms_node.op.as_typed().unwrap().input_roi(&model, sms_node)?;
        let scores_roi = input_rois.expect("SMS should return Some")[0].clone();
        let k_scores = model.symbols.coord_sym(2);
        assert_eq!(
            scores_roi,
            Some(TDim::Ge(Box::new(TDim::Val(2)), Box::new(TDim::Sym(k_scores))))
        );
        Ok(())
    }

    /// `Softmax(Iff(~mask, fill, scores))`, and `Iff(~post_mask, post_fill, _)` if any, on three
    /// rows: no valid position, some, all. Checks that the detection keeps the result, and returns
    /// the operator it made.
    fn detect(fill: f32, post: Option<(bool, f32)>) -> TractResult<Option<ScaledMaskedSoftmax>> {
        use tract_nnef::tract_core::ops::logic::not;
        let mut model = TypedModel::default();
        let scores = model.add_source("scores", f32::fact([1usize, 3, 4]))?;
        let mask = model.add_source("mask", bool::fact([1usize, 3, 4]))?;
        let other = model.add_source("other", bool::fact([1usize, 3, 4]))?;
        let uniform = |v: f32| Tensor::from_shape(&[1, 1, 1], &[v]);
        let fill = model.add_const("fill", uniform(fill)?)?;
        let masked = model.wire_node("masked", not(), &[mask])?[0];
        let filled = model.wire_node("filled", Iff, &[masked, fill, scores])?;
        let softmax = Softmax::new(tvec!(2), None, SoftmaxKind::Softmax);
        let mut output = model.wire_node("softmax", softmax, &filled)?[0];
        if let Some((same_mask, post_fill)) = post {
            let zero = model.add_const("zero", uniform(post_fill)?)?;
            let post_mask = if same_mask { mask } else { other };
            let post_masked = model.wire_node("post_masked", not(), &[post_mask])?[0];
            output = model.wire_node("post", Iff, &[post_masked, zero, output])?[0];
        }
        model.select_output_outlets(&[output])?;

        let row = |r: usize, c: usize| r == 2 || (r == 1 && c >= 2);
        let bools = |f: &dyn Fn(usize, usize) -> bool| -> TractResult<TValue> {
            let items: Vec<bool> = (0..12).map(|i| f(i / 4, i % 4)).collect();
            Ok(Tensor::from_shape(&[1, 3, 4], &items)?.into_tvalue())
        };
        let scores: Vec<f32> = (0..12).map(|i| (i * 5 % 7) as f32 - 3.).collect();
        let inputs = tvec!(
            Tensor::from_shape(&[1, 3, 4], &scores)?.into_tvalue(),
            bools(&row)?,
            bools(&|r, c| (r + c) % 2 == 0)?,
        );
        let mut detected = model.clone();
        Rewriter::default()
            .with_rule_for("detect-scaled-masked-softmax", scaled_masked_softmax_rule)
            .rewrite(&(), &mut detected)?;
        let op = detected.nodes.iter().find_map(|n| n.op_as::<ScaledMaskedSoftmax>().cloned());
        let expected = model.into_runnable()?.run(inputs.clone())?;
        let found = detected.into_runnable()?.run(inputs)?;
        expected[0].close_enough(&found[0], Approximation::Close)?;
        Ok(op)
    }

    #[test]
    fn detect_a_mask_of_minus_infinity() -> TractResult<()> {
        assert_eq!(detect(f32::NEG_INFINITY, None)?, Some(smsoftmax()));
        Ok(())
    }

    #[test]
    fn detect_a_finite_mask_only_when_zeroed_after() -> TractResult<()> {
        let post_softmax_mask =
            Some(ScaledMaskedSoftmax { post_softmax_mask: true, ..smsoftmax() });
        for fill in [f32::MIN, -65504., -10_000.] {
            assert_eq!(detect(fill, None)?, None);
            assert_eq!(detect(fill, Some((true, 0.)))?, post_softmax_mask);
            assert_eq!(detect(fill, Some((false, 0.)))?, None);
            assert_eq!(detect(fill, Some((true, 1.)))?, None);
        }
        Ok(())
    }

    #[test]
    fn a_fill_among_the_scores_is_no_mask() -> TractResult<()> {
        assert_eq!(detect(0., None)?, None);
        assert_eq!(detect(-1., Some((true, 0.)))?, None);
        Ok(())
    }

    /// The mask gets the axis of the heads after it is negated. Batch and heads are as many, so
    /// that a mask paired with the heads would go unnoticed.
    #[test]
    fn a_mask_negated_before_it_gets_all_its_axes() -> TractResult<()> {
        let mut model = TypedModel::default();
        let scores = model.add_source("scores", f32::fact([2usize, 2, 3, 3]))?;
        let mask = model.add_source("mask", bool::fact([2usize, 1, 3]))?;
        let fill = tensor0(f32::NEG_INFINITY).broadcast_into_rank(4)?;
        let fill = model.add_const("fill", fill)?;
        let masked = model.wire_node("masked", not(), &[mask])?;
        let queries = MultiBroadcastTo { shape: [2usize, 3, 3].into() };
        let masked = model.wire_node("queries", queries, &masked)?;
        let masked = model.wire_node("heads", AxisOp::Add(1), &masked)?;
        let heads = MultiBroadcastTo { shape: [2usize, 2, 3, 3].into() };
        let masked = model.wire_node("broadcast", heads, &masked)?[0];
        let filled = model.wire_node("filled", Iff, &[masked, fill, scores])?;
        let softmax = Softmax::new(tvec!(3), None, SoftmaxKind::Softmax);
        let output = model.wire_node("softmax", softmax, &filled)?;
        model.select_output_outlets(&output)?;

        let scores: Vec<f32> = (0..36).map(|i| (i * 5 % 7) as f32 - 3.).collect();
        let mask = [true, true, true, true, false, false];
        let inputs = tvec!(
            Tensor::from_shape(&[2, 2, 3, 3], &scores)?.into_tvalue(),
            Tensor::from_shape(&[2, 1, 3], &mask)?.into_tvalue(),
        );
        let mut detected = model.clone();
        Rewriter::default()
            .with_rule_for("detect-scaled-masked-softmax", scaled_masked_softmax_rule)
            .rewrite(&(), &mut detected)?;
        assert!(detected.nodes.iter().any(|n| n.op_is::<ScaledMaskedSoftmax>()));
        let expected = model.into_runnable()?.run(inputs.clone())?;
        let found = detected.into_runnable()?.run(inputs)?;
        expected[0].close_enough(&found[0], Approximation::Close)
    }
}
