use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::{Slice, TypedConcat};
use tract_nnef::tract_core::ops::binary::BinMiniOp;
use tract_nnef::tract_core::ops::binary::TypedBinOp;
use tract_nnef::tract_core::ops::element_wise::ElementWiseOp;
use tract_nnef::tract_core::ops::math::{Add, Mul, Neg};
use tract_nnef::tract_core::tract_data::half::slice::HalfFloatSliceExt;
use tract_nnef::tract_core::tract_linalg::multithread::par_chunks_mut;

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

/// Whether `tensor`'s items lie where a flat read expects them, in the order its shape gives. An
/// axis of one is never walked, so its own stride is free. `IntoShape` can hand down any other.
fn is_naturally_strided(tensor: &Tensor) -> bool {
    let mut expected = 1;
    for (&dim, &stride) in tensor.shape().iter().zip(tensor.strides()).rev() {
        if dim != 1 && stride != expected {
            return false;
        }
        expected *= dim as isize;
    }
    true
}

/// The rotation in one pass over the rows of `input`, in f32. None when the cosines and the sines
/// are not whole rows, that broadcast over the outer axes, or when a tensor cannot be read as host
/// memory in the order of its shape.
fn rotate_rows(input: &Tensor, cos: &Tensor, sin: &Tensor) -> TractResult<Option<Tensor>> {
    let dt = input.datum_type();
    rule_if!(dt == f32::datum_type() || dt == f16::datum_type());
    rule_if!([cos, sin].iter().all(|t| t.datum_type() == dt && t.shape() == cos.shape()));
    rule_if!(input.rank() >= 1 && cos.rank() == input.rank());
    let (outer, dim) = input.shape().split_at(input.rank() - 1);
    let dim = dim[0];
    rule_if!(dim > 0 && dim.is_multiple_of(2) && cos.shape()[outer.len()] == dim);
    rule_if!(cos.shape().iter().zip(outer).all(|(c, i)| c == i || *c == 1));
    rule_if!([input, cos, sin].into_iter().all(is_naturally_strided));

    let angles_shape = &cos.shape()[..outer.len()];
    // Which row of the angles goes with a row of the input.
    let angles = |mut row: usize| {
        let (mut at, mut stride) = (0, 1);
        for (&len, &angles) in outer.iter().zip(angles_shape).rev() {
            if angles != 1 {
                at += row % len * stride;
            }
            stride *= angles;
            row /= len;
        }
        at
    };
    let (cos, sin) = (cos.cast_to::<f32>()?, sin.cast_to::<f32>()?);
    rule_if_some!(cos = cos.try_as_plain_ram().ok());
    rule_if_some!(sin = sin.try_as_plain_ram().ok());
    let (cos, sin) = (cos.as_slice::<f32>()?, sin.as_slice::<f32>()?);
    let row_of = |row: usize| angles(row) * dim..(angles(row) + 1) * dim;

    // SAFETY: every item is written below, before any is read.
    let mut output = unsafe { Tensor::uninitialized_dt(dt, input.shape())? };
    if output.len() == 0 {
        return Ok(Some(output));
    }
    let elements = output.len();
    rule_if_some!(input = input.try_as_plain_ram().ok());
    let mut plain = output.try_as_plain_ram_mut()?;
    if dt == f32::datum_type() {
        let input = input.as_slice::<f32>()?;
        par_chunks_mut(plain.as_slice_mut::<f32>()?, dim, elements, |first, chunk| {
            for (row, out) in (first..).zip(chunk.chunks_exact_mut(dim)) {
                let angles = row_of(row);
                rotate(&input[row * dim..][..dim], &cos[angles.clone()], &sin[angles], out);
            }
            Ok(())
        })?;
    } else {
        let input = input.as_slice::<f16>()?;
        par_chunks_mut(plain.as_slice_mut::<f16>()?, dim, elements, |first, chunk| {
            let (mut wide, mut rotated) = (vec![0f32; dim], vec![0f32; dim]);
            for (row, out) in (first..).zip(chunk.chunks_exact_mut(dim)) {
                let angles = row_of(row);
                input[row * dim..][..dim].convert_to_f32_slice(&mut wide);
                rotate(&wide, &cos[angles.clone()], &sin[angles], &mut rotated);
                out.convert_from_f32_slice(&rotated);
            }
            Ok(())
        })?;
    }
    Ok(Some(output))
}

/// `x * cos + rotate_half(x) * sin`.
fn rotate(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let half = x.len() / 2;
    let (x_low, x_high) = x.split_at(half);
    let (cos_low, cos_high) = cos.split_at(half);
    let (sin_low, sin_high) = sin.split_at(half);
    let (out_low, out_high) = out.split_at_mut(half);
    for i in 0..half {
        out_low[i] = x_low[i] * cos_low[i] - x_high[i] * sin_low[i];
    }
    for i in 0..half {
        out_high[i] = x_high[i] * cos_high[i] + x_low[i] * sin_high[i];
    }
}

impl EvalOp for ApplyRope {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (input, cos, sin) = args_3!(inputs);
        if let Some(output) = rotate_rows(&input, &cos, &sin)? {
            return Ok(tvec!(output.into_tvalue()));
        }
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

    #[test]
    fn one_pass_matches_the_operators() -> TractResult<()> {
        let noise = |seed: usize, shape: &[usize]| {
            let len = shape.iter().product::<usize>();
            let values: Vec<f32> =
                (0..len).map(|i| ((i * 7919 + seed * 104729) % 1009) as f32 / 504. - 1.).collect();
            Tensor::from_shape(shape, &values)
        };
        for (shape, angles) in [
            (&[1, 3, 5, 8][..], &[1, 1, 5, 8][..]),
            (&[2, 3, 5, 8], &[2, 1, 5, 8]),
            (&[2, 3, 5, 6], &[2, 3, 1, 6]),
            (&[40, 30, 64], &[1, 30, 64]),
            (&[4], &[4]),
            (&[0, 4], &[1, 4]),
        ] {
            for dt in [f32::datum_type(), f16::datum_type()] {
                let [x, cos, sin] = [(1, shape), (2, angles), (3, angles)].map(|(seed, shape)| {
                    noise(seed, shape).unwrap().cast_to_dt(dt).unwrap().into_owned()
                });
                let got = rotate_rows(&x, &cos, &sin)?.context("Has a single pass")?;
                let half = RotateHalf
                    .eval(&EvalContext::out_of_plan(), tvec!(x.clone().into_tvalue()))?
                    .remove(0);
                let a = Mul.eval(x.into_tvalue(), cos.into_tvalue(), dt)?;
                let b = Mul.eval(half, sin.into_tvalue(), dt)?;
                let expected = Add.eval(a.into(), b.into(), dt)?;
                // In f16, one rounding instead of three.
                let close = if dt == f32::datum_type() { 1e-6 } else { 2e-3 };
                got.close_enough(&expected, Approximation::Custom(close, 0., 0.))?;
            }
        }
        // One angle for the whole row is left to the operators.
        let x = noise(1, &[2, 8])?;
        assert!(rotate_rows(&x, &noise(2, &[2, 1])?, &noise(3, &[2, 1])?)?.is_none());
        Ok(())
    }

    #[test]
    fn unnatural_strides_are_left_to_the_operators() -> TractResult<()> {
        let flat = Tensor::from_shape(&[2, 8], &[0f32; 16])?;
        let mut rotated = flat.clone();
        // The geometry `IntoShape` can hand down: these bytes, strides the shape does not imply.
        unsafe { rotated.set_geometry_unchecked(&[2, 8], &[1, 2]) };
        assert!(rotate_rows(&rotated, &flat, &flat)?.is_none());
        assert!(rotate_rows(&flat, &rotated, &flat)?.is_none());
        assert!(rotate_rows(&flat, &flat, &rotated)?.is_none());
        assert!(rotate_rows(&flat, &flat, &flat)?.is_some());
        Ok(())
    }

    #[test]
    fn a_length_one_axis_keeps_the_single_pass() -> TractResult<()> {
        let values: Vec<f32> = (0..16).map(|i| i as f32 / 16. - 0.5).collect();
        let flat = Tensor::from_shape(&[2, 1, 8], &values)?;
        let mut odd = flat.clone();
        unsafe { odd.set_geometry_unchecked(&[2, 1, 8], &[8, 99, 1]) };
        let rotated = |x: &Tensor| -> TractResult<Vec<f32>> {
            let out = rotate_rows(x, &flat, &flat)?.context("Has a single pass")?;
            Ok(out.try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
        };
        assert_eq!(rotated(&flat)?, rotated(&odd)?);
        Ok(())
    }

    #[test]
    fn f16_rounds_once_at_the_overflow_boundary() -> TractResult<()> {
        // Given an f16 row whose second rotated item is exactly 65522: above 65504, the largest
        // finite f16, and past 65520, from which rounding goes to infinity.
        let dt = f16::datum_type();
        let tensor = |values: [f32; 2]| tensor1(&values).cast_to_dt(dt).map(|t| t.into_owned());
        let x = tensor([46176., 46496.])?;
        let cos = tensor([0.70703125; 2])?;
        let sin = tensor([0.70703125; 2])?;
        let second = |t: &Tensor| -> TractResult<f32> {
            Ok(t.cast_to::<f32>()?.try_as_plain_ram()?.as_slice::<f32>()?[1])
        };

        // When it goes through the four operators, which round each product to f16 first.
        let half =
            RotateHalf.eval(&EvalContext::out_of_plan(), tvec!(x.clone().into_tvalue()))?.remove(0);
        let a = Mul.eval(x.clone().into_tvalue(), cos.clone().into_tvalue(), dt)?;
        let b = Mul.eval(half, sin.clone().into_tvalue(), dt)?;

        // Then both products round down, and their sum is the largest finite f16.
        assert_eq!((second(&a)?, second(&b)?), (32864., 32640.));
        assert_eq!(second(&Add.eval(a.into(), b.into(), dt)?)?, 65504.);

        // When it goes through the single pass, which rounds the exact value only once.
        let exact = 46496f64 * 0.70703125 + 46176f64 * 0.70703125;
        assert_eq!(exact, 65522.);
        assert_eq!(f16::from_f64(exact), f16::INFINITY);

        let got = rotate_rows(&x, &cos, &sin)?.context("Has a single pass")?;

        // Then the result is infinity, the f16 nearest to that exact value.
        assert_eq!(second(&got)?, f32::INFINITY);
        Ok(())
    }
}
