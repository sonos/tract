use crate::registry::{DeserOp, Registry};
use crate::ser::{BuiltinOp, SubgraphBuilder};
use crate::tflite::{
    AbsOptions, AbsOptionsArgs, BuiltinOperator, BuiltinOptions, CosOptions, CosOptionsArgs,
    ExpOptions, ExpOptionsArgs, GeluOptions, GeluOptionsArgs, HardSwishOptions,
    HardSwishOptionsArgs, LeakyReluOptions, LeakyReluOptionsArgs, LogicalNotOptions,
    LogicalNotOptionsArgs, SquareOptions, SquareOptionsArgs,
};
use tract_core::internal::*;
use tract_core::ops::cast::Cast;
use tract_core::ops::element_wise::ElementWiseOp;
use tract_core::ops::logic::{not, Not};
use tract_core::ops::math::*;
use tract_core::ops::nn::gelu_approximate::gelu_approximate;
use tract_core::ops::nn::gelu_exact::gelu_exact;
use tract_core::ops::nn::{hard_swish, leaky_relu, sigmoid, HardSwish, LeakyRelu, Sigmoid};
use tract_core::ops::nn::{GeluApproximate, GeluExact};

pub fn register_all(reg: &mut Registry) {
    reg.reg_to_tflite(ser);

    reg.reg_to_tract(BuiltinOperator::ABS, |op| deser(op, abs()));
    reg.reg_to_tract(BuiltinOperator::CAST, de_cast);
    reg.reg_to_tract(BuiltinOperator::CEIL, |op| deser(op, ceil()));
    reg.reg_to_tract(BuiltinOperator::COS, |op| deser(op, cos()));
    reg.reg_to_tract(BuiltinOperator::EXP, |op| deser(op, exp()));
    reg.reg_to_tract(BuiltinOperator::FLOOR, |op| deser(op, floor()));
    reg.reg_to_tract(BuiltinOperator::GELU, de_gelu);
    reg.reg_to_tract(BuiltinOperator::HARD_SWISH, |op| deser(op, hard_swish()));
    reg.reg_to_tract(BuiltinOperator::LEAKY_RELU, de_leaky_relu);
    reg.reg_to_tract(BuiltinOperator::LOG, |op| deser(op, ln()));
    reg.reg_to_tract(BuiltinOperator::LOGICAL_NOT, |op| deser(op, not()));
    reg.reg_to_tract(BuiltinOperator::SIN, |op| deser(op, sin()));
    reg.reg_to_tract(BuiltinOperator::LOGISTIC, |op| deser_with_output_type(op, sigmoid()));
    reg.reg_to_tract(BuiltinOperator::NEG, |op| deser(op, neg()));
    reg.reg_to_tract(BuiltinOperator::SQRT, |op| deser(op, sqrt()));
    reg.reg_to_tract(BuiltinOperator::SQUARE, |op| deser(op, square()));
    reg.reg_to_tract(BuiltinOperator::RSQRT, |op| deser(op, rsqrt()));
    reg.reg_to_tract(BuiltinOperator::TANH, |op| deser_with_output_type(op, tanh()));
}

fn deser(op: &mut DeserOp, ew: ElementWiseOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    op.ctx.target.wire_node(op.prefix, ew, op.inputs)
}

tract_core::element_wise!(relu6_f32, Relu6F32,
    [f32] => |_, xs| { xs.iter_mut().for_each(|x| *x=x.clamp(0.0,6.0)); Ok(()) }
);

pub(super) fn deser_with_output_type(
    op: &mut DeserOp,
    ew: ElementWiseOp,
) -> TractResult<TVec<OutletId>> {
    use tract_core::ops::cast::wire_cast;
    use tract_core::ops::quant::{quantize_linear_i8, quantize_linear_u8, DequantizeLinearF32};
    op.ensure_inputs(1)?;
    let input_dt = op.ctx.target.outlet_fact(op.inputs[0])?.datum_type;
    let output_dt = op.output_fact(0)?.datum_type;
    if !input_dt.is_quantized() {
        return deser(op, ew);
    }
    let (zero_point, scale) = input_dt.zp_scale();
    let target = &mut op.ctx.target;
    let raw = wire_cast(op.prefix, target, op.inputs, input_dt.unquantized())?;
    let x = target.wire_node(
        format!("{}.dequant", op.prefix),
        DequantizeLinearF32 { scale, zero_point },
        &raw,
    )?;
    let y = target.wire_node(op.prefix, ew, &x)?;
    let (zp, scale) = output_dt.zp_scale();
    let quant = match output_dt {
        DatumType::QI8(_) => quantize_linear_i8(scale.recip(), zp.try_into()?),
        DatumType::QU8(_) => quantize_linear_u8(scale.recip(), zp.try_into()?),
        _ => bail!("Unsupported activation output type {output_dt:?}"),
    };
    let y = target.wire_node(format!("{}.quant", op.prefix), quant, &y)?;
    wire_cast(op.prefix, target, &y, output_dt)
}

fn de_cast(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    let to = op.output_fact(0)?.datum_type;
    op.ctx.target.wire_node(op.prefix, Cast { to }, op.inputs)
}

fn de_gelu(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_gelu_options);
    let gelu = if options.approximate() { gelu_approximate(false) } else { gelu_exact() };
    deser_with_output_type(op, gelu)
}

fn de_leaky_relu(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_leaky_relu_options);
    op.ensure_inputs(1)?;
    op.ctx.target.wire_node(op.prefix, leaky_relu(options.alpha()), op.inputs)
}

fn ser(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &ElementWiseOp,
) -> TractResult<()> {
    let input = builder.map_outlet(model, node.inputs[0])?;
    let output = builder.map_outlet(model, node.id.into())?;
    if (*op.0).is::<Abs>() {
        let options = AbsOptions::create(builder.fb(), &AbsOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(101, 1, BuiltinOperator::ABS, BuiltinOptions::AbsOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<Cos>() {
        let options = CosOptions::create(builder.fb(), &CosOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(108, 1, BuiltinOperator::COS, BuiltinOptions::CosOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<Exp>() {
        let options = ExpOptions::create(builder.fb(), &ExpOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(47, 1, BuiltinOperator::EXP, BuiltinOptions::ExpOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<GeluExact>()
        || (*op.0).downcast_ref::<GeluApproximate>().is_some_and(|gelu| !gelu.fast_impl)
    {
        let approximate = (*op.0).is::<GeluApproximate>();
        let options = GeluOptions::create(builder.fb(), &GeluOptionsArgs { approximate });
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(127, 1, BuiltinOperator::GELU, BuiltinOptions::GeluOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<HardSwish>() {
        let options = HardSwishOptions::create(builder.fb(), &HardSwishOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(117, 1, BuiltinOperator::HARD_SWISH, BuiltinOptions::HardSwishOptions),
            options.as_union_value(),
        )
    } else if let Some(leaky) = (*op.0).downcast_ref::<LeakyRelu>() {
        let options =
            LeakyReluOptions::create(builder.fb(), &LeakyReluOptionsArgs { alpha: leaky.alpha });
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(98, 1, BuiltinOperator::LEAKY_RELU, BuiltinOptions::LeakyReluOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<Not>() {
        let options = LogicalNotOptions::create(builder.fb(), &LogicalNotOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(87, 1, BuiltinOperator::LOGICAL_NOT, BuiltinOptions::LogicalNotOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<Square>() {
        let options = SquareOptions::create(builder.fb(), &SquareOptionsArgs {});
        builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(92, 1, BuiltinOperator::SQUARE, BuiltinOptions::SquareOptions),
            options.as_union_value(),
        )
    } else if (*op.0).is::<Ceil>() {
        builder.write_op(&[input], &[output], 104, 1, BuiltinOperator::CEIL)
    } else if (*op.0).is::<Floor>() {
        builder.write_op(&[input], &[output], 8, 1, BuiltinOperator::FLOOR)
    } else if (*op.0).is::<Neg>() {
        builder.write_op(&[input], &[output], 59, 1, BuiltinOperator::NEG)
    } else if (*op.0).is::<Sin>() {
        builder.write_op(&[input], &[output], 66, 1, BuiltinOperator::SIN)
    } else if (*op.0).is::<Sqrt>() {
        builder.write_op(&[input], &[output], 75, 1, BuiltinOperator::SQRT)
    } else if (*op.0).is::<Rsqrt>() {
        builder.write_op(&[input], &[output], 76, 1, BuiltinOperator::RSQRT)
    } else if (*op.0).is::<Sigmoid>() {
        builder.write_op(&[input], &[output], 14, 1, BuiltinOperator::LOGISTIC)
    } else if (*op.0).is::<Tanh>() {
        builder.write_op(&[input], &[output], 28, 1, BuiltinOperator::TANH)
    } else if (*op.0).is::<Ln>() {
        builder.write_op(&[input], &[output], 73, 1, BuiltinOperator::LOG)
    } else {
        todo!("Serialization of ElementWise op {:?}", op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_survives_a_tflite_round_trip() -> TractResult<()> {
        let x = tensor1(&[-3f32, -1., 0., 0.5, 2.]);
        for (gelu, expected) in [
            (gelu_exact(), [-0.004049694f32, -0.15865525, 0., 0.34573123, 1.9544997]),
            (gelu_approximate(false), [-0.003637392f32, -0.15880801, 0., 0.345714, 1.9545977]),
        ] {
            let mut model = TypedModel::default();
            let source = model.add_source("x", f32::fact([5usize]))?;
            let output = model.wire_node("gelu", gelu, &[source])?;
            model.select_output_outlets(&output)?;
            let mut buf = vec![];
            crate::tflite().write(&model, &mut buf)?;
            let model = crate::tflite().model_for_read(&mut &*buf)?;
            let output = model.into_runnable()?.run(tvec!(x.clone().into_tvalue()))?;
            output[0].close_enough(&tensor1(&expected), Approximation::Custom(1e-6, 1e-6, 0.0))?;
        }
        Ok(())
    }

    #[test]
    fn quantized_activations() -> TractResult<()> {
        for (bytes, expected) in [
            (include_bytes!("../../testdata/relu.tflite").as_slice(), [-8, -8, 0, 24]),
            (include_bytes!("../../testdata/relu6.tflite").as_slice(), [-8, -8, 0, 16]),
            (include_bytes!("../../testdata/tanh.tflite").as_slice(), [-123, 0, 123, 127]),
            (include_bytes!("../../testdata/logistic.tflite").as_slice(), [-97, 0, 97, 127]),
            (include_bytes!("../../testdata/gelu.tflite").as_slice(), [-101, -100, 127, 127]),
            (include_bytes!("../../testdata/gelu_tanh.tflite").as_slice(), [-100, -100, 127, 127]),
        ] {
            let model = crate::tflite().model_for_read(&mut &*bytes)?;
            let x = tensor1(&[-4i8, 0, 4, 16])
                .cast_to_dt(model.input_fact(0)?.datum_type)?
                .into_owned();
            let optimized = model.clone().into_optimized()?;
            assert!(optimized.nodes.iter().any(|node| node
                .op_as::<ElementWiseOp>()
                .is_some_and(|op| op.0.is::<tract_core::ops::quant::LookupTable>())));
            for model in [model, optimized] {
                let output = model.into_runnable()?.run(tvec!(x.clone().into_tvalue()))?;
                assert_eq!(output[0].try_as_plain_ram()?.as_slice::<i8>()?, &expected);
            }
        }
        Ok(())
    }
}
