use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::{Slice, TypedConcat};
use tract_nnef::tract_core::ops::binary::BinMiniOp;
use tract_nnef::tract_core::ops::binary::TypedBinOp;
use tract_nnef::tract_core::ops::element_wise::ElementWiseOp;
use tract_nnef::tract_core::ops::math::{Add, Mul, Neg};

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_apply_rope);
    registry.register_primitive(
        "tract_transformers_apply_rope",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Scalar.tensor().named("cos"),
            TypeName::Scalar.tensor().named("sin"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_apply_rope,
    );
    registry.register_dumper(ser_rotate_half);
    registry.register_primitive(
        "tract_transformers_rotate_half",
        &[TypeName::Scalar.tensor().named("input")],
        &[("output", TypeName::Scalar.tensor())],
        de_rotate_half,
    );
}

fn de_apply_rope(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let cos = invocation.named_arg_as(builder, "cos")?;
    let sin = invocation.named_arg_as(builder, "sin")?;
    builder.wire(ApplyRope, &[input, cos, sin])
}

fn ser_apply_rope(
    ast: &mut IntoAst,
    node: &TypedNode,
    _op: &ApplyRope,
) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    let cos: Arc<RValue> = ast.mapping[&node.inputs[1]].clone();
    let sin: Arc<RValue> = ast.mapping[&node.inputs[2]].clone();
    Ok(Some(invocation("tract_transformers_apply_rope", &[input, cos, sin], &[])))
}

fn de_rotate_half(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    builder.wire(RotateHalf, &[input])
}

fn ser_rotate_half(
    ast: &mut IntoAst,
    node: &TypedNode,
    _op: &RotateHalf,
) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    Ok(Some(invocation("tract_transformers_rotate_half", &[input], &[])))
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct RotateHalf;

impl Op for RotateHalf {
    fn name(&self) -> StaticName {
        "RotateHalf".to_string().into()
    }
    op_as_typed_op!();
}

impl EvalOp for RotateHalf {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let shape: TVec<_> = input.shape().into();
        let mut tensor = Tensor::zero_dt(input.datum_type(), &shape)?;

        let axis = shape.len() - 1;
        ensure!(
            shape[axis] % 2 == 0,
            "RotateHalf possible only if the most inner dimension of the shape {:?} is divible by 2",
            shape
        );
        let half = shape[axis] / 2;
        unsafe { tensor.assign_slice_unchecked(0..half, &input, half.., axis) };
        Neg {}.eval_in_place(&mut tensor, None)?;
        unsafe { tensor.assign_slice_unchecked(half.., &input, 0..half, axis) };
        Ok(tvec![tensor.into()])
    }
}

impl TypedOp for RotateHalf {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let dt = inputs[0].datum_type;
        let fact = dt.fact(inputs[0].shape.clone());
        Ok(tvec!(fact))
    }

    as_op!();
}

/// Search pattern:
/// Y = Concat(Neg(Slice(X, X.shape[-1]/2.., -1)), Slice(X, ..X.shape[-1]/2, -1))
pub fn rotate_half_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &TypedConcat,
) -> TractResult<Option<TypedModelPatch>> {
    let out_fact = model.node_output_facts(node.id)?[0];
    let dt = out_fact.datum_type;
    rule_if!(dt.is_float() || dt.is_integer());
    rule_if!(op.axis == out_fact.rank() - 1);

    let in_concat = model.previous_nodes(node);
    rule_if!(in_concat.len() == 2);

    let neg_half = in_concat[0];
    rule_if_some!(neg_half_op = neg_half.op_as::<ElementWiseOp>());
    rule_if!(neg_half_op.0.is::<Neg>());

    rule_if_some!(neg_half_slice = model.previous_node(neg_half));
    rule_if_some!(neg_half_slice_op = neg_half_slice.op_as::<Slice>());

    rule_if!(neg_half_slice_op.axis == op.axis);

    let pos_half = in_concat[1];
    rule_if_some!(pos_half_op = pos_half.op_as::<Slice>());

    rule_if!(pos_half_op.axis == op.axis);
    rule_if!(pos_half_op.end == neg_half_slice_op.start);
    rule_if!(neg_half_slice_op.end == out_fact.shape[op.axis].clone());

    // Ensure it is a half rotation
    rule_if_some!(pos_half_slice_end = pos_half_op.end.as_i64());
    rule_if_some!(concatenated_last_dim = out_fact.shape[op.axis].as_i64());
    rule_if!(pos_half_slice_end * 2 == concatenated_last_dim);

    let in_fact = model.node_input_facts(neg_half_slice.id)?[0];

    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &neg_half_slice.inputs)?;

    if pos_half_op.start != 0.into() || neg_half_slice_op.end != in_fact.shape[op.axis] {
        inputs = patch.wire_node(
            format!("{node_name}.rotate_half.slice"),
            Slice {
                start: pos_half_op.start.clone(),
                end: neg_half_slice_op.end.clone(),
                axis: op.axis,
            },
            &inputs,
        )?;
    }

    let out = patch.wire_node(format!("{node_name}.rotate_half"), RotateHalf, &inputs)?;
    patch.shunt_outside(model, node.id.into(), out[0])?;

    Ok(Some(patch))
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct ApplyRope;

impl ApplyRope {
    pub fn is_supported_dt(dt: DatumType) -> bool {
        matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16)
    }
}

impl Op for ApplyRope {
    fn name(&self) -> StaticName {
        "ApplyRope".to_string().into()
    }
    op_as_typed_op!();
}

impl EvalOp for ApplyRope {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (input, cos, sin) = args_3!(inputs);
        let rotated_input =
            args_1!(RotateHalf.eval(&EvalContext::out_of_plan(), tvec![input.clone()])?);
        let mul_with_cos = Mul.eval(input.clone(), cos, input.datum_type())?;
        let mul_with_sin = Mul.eval(rotated_input, sin, input.datum_type())?;
        let output = Add.eval(mul_with_cos.into(), mul_with_sin.into(), input.datum_type())?;
        Ok(tvec![output.into()])
    }
}

impl TypedOp for ApplyRope {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let dt = inputs[0].datum_type;
        let fact = dt.fact(inputs[0].shape.clone());
        Ok(tvec!(fact))
    }

    as_op!();
}

/// Search pattern:
/// Y = X * Cos + RotateHalf(X) * Sin
pub fn apply_rope_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &TypedBinOp,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.0.is::<Add>());

    let in_add = model.previous_nodes(node);
    rule_if!(in_add.len() == 2);

    let cos_mul = in_add[0];
    rule_if_let!(Some(cos_mul_op) = cos_mul.op_as::<TypedBinOp>());
    rule_if!(cos_mul_op.0.is::<Mul>());

    let sin_mul = in_add[1];
    rule_if_let!(Some(sin_mul_op) = sin_mul.op_as::<TypedBinOp>());
    rule_if!(sin_mul_op.0.is::<Mul>());

    rule_if_let!(
        Some((rotate_half_in_idx, rotate_half)) = model.single_prev_node_as::<RotateHalf>(sin_mul)
    );

    // If cos and rotate half don't share the same input, we check if they don't
    // input node that are the same.
    let (apply_rope_in, cos) = if !cos_mul.inputs.contains(&rotate_half.inputs[0]) {
        rule_if_some!(rotate_half_prev = model.previous_node(rotate_half));
        rule_if_some!(
            (cos_common_input_idx, _) = model
                .previous_nodes(cos_mul)
                .iter()
                .enumerate()
                .find(|(_, n)| n.same_as(rotate_half_prev))
        );
        (rotate_half.inputs[0], cos_mul.inputs[1 - cos_common_input_idx])
    } else {
        let apply_rope_in = rotate_half.inputs[0];
        let cos =
            if cos_mul.inputs[0] == apply_rope_in { cos_mul.inputs[1] } else { cos_mul.inputs[0] };
        (apply_rope_in, cos)
    };

    let sin = sin_mul.inputs[1 - rotate_half_in_idx];

    rule_if!(ApplyRope::is_supported_dt(model.outlet_fact(apply_rope_in)?.datum_type));
    rule_if!(ApplyRope::is_supported_dt(model.outlet_fact(cos)?.datum_type));
    rule_if!(ApplyRope::is_supported_dt(model.outlet_fact(sin)?.datum_type));

    let mut patch = TypedModelPatch::default();
    let input = patch.tap_model(model, apply_rope_in)?;
    let cos = patch.tap_model(model, cos)?;
    let sin = patch.tap_model(model, sin)?;
    let out = patch.wire_node(format!("{node_name}.apply_rope"), ApplyRope, &[input, cos, sin])?;
    patch.shunt_outside(model, node.id.into(), out[0])?;

    Ok(Some(patch))
}

/// Recognize rotary embeddings expressed as two half-width product sums.
/// The slices must cover one input and share the same cosine and sine tensors.
pub fn split_apply_rope_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    op: &TypedConcat,
) -> TractResult<Option<TypedModelPatch>> {
    use tract_core::ops::math::Sub;
    rule_if!(op.axis == 3 && node.inputs.len() == 2);
    let lo = model.node(node.inputs[0].node);
    let hi = model.node(node.inputs[1].node);
    rule_if!(lo.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<Sub>()));
    rule_if!(hi.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<Add>()));
    let products =
        [lo.inputs[0], lo.inputs[1], hi.inputs[0], hi.inputs[1]].map(|o| model.node(o.node));
    rule_if!(products.iter().all(|n| n.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<Mul>())));
    let (a, cos) = (products[0].inputs[0], products[0].inputs[1]);
    let (b, sin) = (products[1].inputs[0], products[1].inputs[1]);
    rule_if!(
        products[2].inputs.as_slice() == [b, cos] && products[3].inputs.as_slice() == [a, sin]
    );
    let am = model.node(a.node);
    let bm = model.node(b.node);
    rule_if!(am.op_as::<AxisOp>() == Some(&AxisOp::Move(1, 2)));
    rule_if!(bm.op_as::<AxisOp>() == Some(&AxisOp::Move(1, 2)));
    let an = model.node(am.inputs[0].node);
    let bn = model.node(bm.inputs[0].node);
    rule_if_some!(asl = an.op_as::<Slice>());
    rule_if_some!(bsl = bn.op_as::<Slice>());
    rule_if!(an.inputs == bn.inputs && asl.axis == 3 && bsl.axis == 3);
    let fact = model.outlet_fact(an.inputs[0])?;
    rule_if!(fact.rank() == 4 && ApplyRope::is_supported_dt(fact.datum_type));
    rule_if!(asl.start == 0.to_dim() && asl.end == bsl.start && bsl.end == fact.shape[3]);
    rule_if!(asl.end.clone() * 2 == bsl.end);
    let cf = model.outlet_fact(cos)?;
    let sf = model.outlet_fact(sin)?;
    rule_if!(cf.rank() == 4 && cf.shape == sf.shape && cf.shape[3] == asl.end);
    rule_if!(cf.datum_type == fact.datum_type && sf.datum_type == fact.datum_type);
    let af = model.outlet_fact(a)?;
    rule_if!((0..3).all(|axis| cf.shape[axis].is_one() || cf.shape[axis] == af.shape[axis]));
    let mut patch = TypedModelPatch::default();
    let input = patch.tap_model(model, an.inputs[0])?;
    let input = patch.wire_node(format!("{name}.input"), AxisOp::Move(1, 2), &[input])?[0];
    let cos = patch.tap_model(model, cos)?;
    let sin = patch.tap_model(model, sin)?;
    let cos = patch.wire_node(format!("{name}.cos"), TypedConcat { axis: 3 }, &[cos, cos])?[0];
    let sin = patch.wire_node(format!("{name}.sin"), TypedConcat { axis: 3 }, &[sin, sin])?[0];
    let output = patch.wire_node(format!("{name}.rope"), ApplyRope, &[input, cos, sin])?[0];
    patch.shunt_outside(model, node.id.into(), output)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_nnef::tract_core::ops::math::Neg;
    use tract_num_traits::AsPrimitive;
    use tract_num_traits::Zero;

    fn run_test_case<F: Datum + Zero + Copy>(a_shape: &[usize]) -> TractResult<()>
    where
        usize: AsPrimitive<F>,
    {
        let a_len = a_shape.iter().product::<usize>();
        let input = Tensor::from_shape(a_shape, &(0..a_len).map(|f| f.as_()).collect::<Vec<F>>())?;
        let rotated = RotateHalf.eval(&EvalContext::out_of_plan(), tvec![input.clone().into()])?;
        let mut back =
            args_1!(RotateHalf.eval(&EvalContext::out_of_plan(), rotated)?).into_tensor();
        Neg {}.eval_in_place(&mut back, None)?;
        back.close_enough(&input, Approximation::Close)?;
        Ok(())
    }

    #[test]
    fn test_rotate_half() -> TractResult<()> {
        run_test_case::<f32>(&[2, 2])?;
        run_test_case::<f32>(&[512, 512])?;
        run_test_case::<f32>(&[10, 512, 1024])?;

        Ok(())
    }
}
