use crate::ops::wire_fused_activation;
use crate::registry::{DeserOp, Registry};
use crate::ser::{BuiltinOp, SubgraphBuilder};
use crate::tflite::{
    ActivationFunctionType, AddOptions, AddOptionsArgs, BuiltinOperator, BuiltinOptions,
    DivOptions, DivOptionsArgs, MaximumMinimumOptions, MaximumMinimumOptionsArgs, MulOptions,
    MulOptionsArgs, SubOptions, SubOptionsArgs,
};
use tract_core::internal::*;
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cast::{cast, wire_cast};
use tract_core::ops::change_axes::wire_rank_broadcast;
use tract_core::ops::logic::{self, comp_eq, comp_gt, comp_gte, comp_lt, comp_lte, comp_ne};

pub fn register_all(reg: &mut Registry) {
    reg.reg_to_tflite(ser_bin);

    reg.reg_to_tract(BuiltinOperator::ADD, deser_add);
    reg.reg_to_tract(BuiltinOperator::SUB, deser_sub);
    reg.reg_to_tract(BuiltinOperator::MUL, deser_mul);
    reg.reg_to_tract(BuiltinOperator::SQUARED_DIFFERENCE, deser_squared_difference);
    reg.reg_to_tract(BuiltinOperator::DIV, deser_div);
    reg.reg_to_tract(BuiltinOperator::MAXIMUM, |op| deser_bin(op, tract_core::ops::math::max()));
    reg.reg_to_tract(BuiltinOperator::MINIMUM, |op| deser_bin(op, tract_core::ops::math::min()));

    reg.reg_to_tract(BuiltinOperator::EQUAL, |op| deser_comp(op, comp_eq()));
    reg.reg_to_tract(BuiltinOperator::NOT_EQUAL, |op| deser_comp(op, comp_ne()));
    reg.reg_to_tract(BuiltinOperator::LESS, |op| deser_comp(op, comp_lt()));
    reg.reg_to_tract(BuiltinOperator::LESS_EQUAL, |op| deser_comp(op, comp_lte()));
    reg.reg_to_tract(BuiltinOperator::GREATER, |op| deser_comp(op, comp_gt()));
    reg.reg_to_tract(BuiltinOperator::GREATER_EQUAL, |op| deser_comp(op, comp_gte()));
    reg.reg_to_tract(BuiltinOperator::LOGICAL_OR, |op| deser_bin(op, logic::or()));
    reg.reg_to_tract(BuiltinOperator::LOGICAL_AND, |op| deser_bin(op, logic::and()));
}

fn wire_cast_and_rank_broadcast(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    ensure!(op.inputs.len() == 2, "Expected 2 inputs, got {}", op.inputs.len());
    let wire = wire_cast(
        format!("{}.cast", op.prefix),
        op.ctx.target,
        op.inputs,
        DatumType::super_type_for(op.facts()?.iter().map(|f| f.datum_type))
            .context("No super type")?,
    )?;
    wire_rank_broadcast(op.prefix, op.ctx.target, &wire)
}

fn deser_bin(op: &mut DeserOp, mini: TypedBinOp) -> TractResult<TVec<OutletId>> {
    let wires = wire_cast_and_rank_broadcast(op)?;
    op.ctx.target.wire_node(op.prefix, mini, &wires)
}

fn deser_comp(
    op: &mut DeserOp,
    comp: Box<dyn tract_core::ops::binary::BinMiniOp>,
) -> TractResult<TVec<OutletId>> {
    let wires = wire_cast_and_rank_broadcast(op)?;
    op.ctx.target.wire_node(op.prefix, TypedBinOp(comp, None), &wires)
}

/// An arithmetic operator and its fused activation.
///
/// Each quantized tensor of a TFLite operator has its own scale and zero point: unless they all
/// agree, the operator is computed on the f32 values and its result is quantized to the output
/// type.
fn deser_arithmetic(
    op: &mut DeserOp,
    mini: TypedBinOp,
    activation: ActivationFunctionType,
) -> TractResult<TVec<OutletId>> {
    ensure!(op.inputs.len() == 2, "Expected 2 inputs, got {}", op.inputs.len());
    let output_dt = op.output_fact(0)?.datum_type;
    let same_type = op.facts()?.iter().all(|fact| fact.datum_type == output_dt);
    if !output_dt.is_quantized() || same_type {
        let wires = deser_bin(op, mini)?;
        return wire_fused_activation(op, &wires, &activation);
    }
    let name = format!("{}.f32", op.prefix);
    let wires = wire_cast(format!("{name}.cast"), op.ctx.target, op.inputs, f32::datum_type())?;
    let wires = wire_rank_broadcast(&name, op.ctx.target, &wires)?;
    let wires = op.ctx.target.wire_node(&name, mini, &wires)?;
    let wires = wire_fused_activation(op, &wires, &activation)?;
    op.ctx.target.wire_node(op.prefix, cast(output_dt), &wires)
}

fn deser_add(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_add_options);
    deser_arithmetic(op, tract_core::ops::math::add(), options.fused_activation_function())
}

fn deser_sub(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_sub_options);
    deser_arithmetic(op, tract_core::ops::math::sub(), options.fused_activation_function())
}

/// (a - b)², as in LayerNorm's variance.
fn deser_squared_difference(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let wires = wire_cast_and_rank_broadcast(op)?;
    let diff = op.ctx.target.wire_node(
        format!("{}.sub", op.prefix),
        tract_core::ops::math::sub(),
        &wires,
    )?;
    op.ctx.target.wire_node(op.prefix, tract_core::ops::math::square(), &diff)
}

fn deser_mul(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_mul_options);
    deser_arithmetic(op, tract_core::ops::math::mul(), options.fused_activation_function())
}

fn deser_div(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_div_options);
    deser_arithmetic(op, tract_core::ops::math::div(), options.fused_activation_function())
}

fn ser_bin(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &TypedBinOp,
) -> TractResult<()> {
    use tract_linalg::BinOp;
    let inputs = builder.map_outlets(model, &node.inputs)?;
    let outputs = builder.map_outlets(model, [OutletId::from(node.id)])?;

    macro_rules! ser_logic {
        ($tract:ty, $code:expr, $version:expr, $builtin:ident) => {
            if op.0.is::<$tract>() {
                return builder.write_op(
                    &inputs,
                    &outputs,
                    $code,
                    $version,
                    BuiltinOperator::$builtin,
                );
            }
        };
    }

    ser_logic!(logic::Or, 84, 1, LOGICAL_OR);
    ser_logic!(logic::And, 86, 1, LOGICAL_AND);

    if op.0.is::<tract_core::ops::math::Div>() {
        let options = DivOptions::create(
            builder.fb(),
            &DivOptionsArgs { fused_activation_function: ActivationFunctionType::NONE },
        );
        return builder.write_op_with_options(
            &inputs,
            &outputs,
            BuiltinOp::new(42, 1, BuiltinOperator::DIV, BuiltinOptions::DivOptions),
            options.as_union_value(),
        );
    }

    // Comparison ops
    match op.0.name() {
        "LT" => return builder.write_op(&inputs, &outputs, 58, 1, BuiltinOperator::LESS),
        "GT" => return builder.write_op(&inputs, &outputs, 61, 1, BuiltinOperator::GREATER),
        "GTE" => return builder.write_op(&inputs, &outputs, 62, 1, BuiltinOperator::GREATER_EQUAL),
        "LTE" => return builder.write_op(&inputs, &outputs, 63, 1, BuiltinOperator::LESS_EQUAL),
        "Eq" => return builder.write_op(&inputs, &outputs, 71, 1, BuiltinOperator::EQUAL),
        "NE" => return builder.write_op(&inputs, &outputs, 72, 1, BuiltinOperator::NOT_EQUAL),
        _ => {}
    }

    match op.0.as_linalg_binop().with_context(|| "Missing implementation for binary")? {
        BinOp::Add => {
            let options = AddOptions::create(
                builder.fb(),
                &AddOptionsArgs {
                    fused_activation_function: ActivationFunctionType::NONE,
                    pot_scale_int16: false,
                },
            );
            builder.write_op_with_options(
                &inputs,
                &outputs,
                BuiltinOp::new(0, 1, BuiltinOperator::ADD, BuiltinOptions::AddOptions),
                options.as_union_value(),
            )
        }
        BinOp::Sub => {
            let options = SubOptions::create(
                builder.fb(),
                &SubOptionsArgs {
                    fused_activation_function: ActivationFunctionType::NONE,
                    pot_scale_int16: false,
                },
            );
            builder.write_op_with_options(
                &inputs,
                &outputs,
                BuiltinOp::new(41, 1, BuiltinOperator::SUB, BuiltinOptions::SubOptions),
                options.as_union_value(),
            )
        }
        BinOp::Mul => {
            let options = MulOptions::create(
                builder.fb(),
                &MulOptionsArgs { fused_activation_function: ActivationFunctionType::NONE },
            );
            builder.write_op_with_options(
                &inputs,
                &outputs,
                BuiltinOp::new(18, 1, BuiltinOperator::MUL, BuiltinOptions::MulOptions),
                options.as_union_value(),
            )
        }
        BinOp::Max => {
            let options =
                MaximumMinimumOptions::create(builder.fb(), &MaximumMinimumOptionsArgs {});
            builder.write_op_with_options(
                &inputs,
                &outputs,
                BuiltinOp::new(
                    55,
                    1,
                    BuiltinOperator::MAXIMUM,
                    BuiltinOptions::MaximumMinimumOptions,
                ),
                options.as_union_value(),
            )
        }
        BinOp::Min => {
            let options =
                MaximumMinimumOptions::create(builder.fb(), &MaximumMinimumOptionsArgs {});
            builder.write_op_with_options(
                &inputs,
                &outputs,
                BuiltinOp::new(
                    57,
                    1,
                    BuiltinOperator::MINIMUM,
                    BuiltinOptions::MaximumMinimumOptions,
                ),
                options.as_union_value(),
            )
        }
        it => todo!("Missing iplementation for binary {it:?} serialization"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tflite::{
        Buffer, BufferArgs, Model, ModelArgs, Operator, OperatorArgs, OperatorCode,
        OperatorCodeArgs, QuantizationParameters, QuantizationParametersArgs, SubGraph,
        SubGraphArgs, Tensor as FlatTensor, TensorArgs, TensorType,
    };
    use flatbuffers::FlatBufferBuilder;

    /// `y = a <op> b` over four i8 values, with the (zero point, scale) of `a`, `b` and `y`.
    fn model(
        code: BuiltinOperator,
        fused_activation_function: ActivationFunctionType,
        quantization: [(i64, f32); 3],
    ) -> TractResult<TypedModel> {
        let mut fb = FlatBufferBuilder::new();
        let empty = Buffer::create(&mut fb, &BufferArgs::default());
        let buffers = fb.create_vector(&[empty]);
        let mut tensors = vec![];
        for (name, (zero_point, scale)) in ["a", "b", "y"].into_iter().zip(quantization) {
            let name = Some(fb.create_string(name));
            let shape = Some(fb.create_vector(&[4i32]));
            let zero_point = Some(fb.create_vector(&[zero_point]));
            let scale = Some(fb.create_vector(&[scale]));
            let quantization = Some(QuantizationParameters::create(
                &mut fb,
                &QuantizationParametersArgs { zero_point, scale, ..Default::default() },
            ));
            let type_ = TensorType::INT8;
            tensors.push(FlatTensor::create(
                &mut fb,
                &TensorArgs { name, shape, type_, quantization, ..Default::default() },
            ));
        }
        let tensors = fb.create_vector(&tensors);
        let (builtin_options_type, options) = match code {
            BuiltinOperator::ADD => {
                let args = AddOptionsArgs { fused_activation_function, ..Default::default() };
                (BuiltinOptions::AddOptions, AddOptions::create(&mut fb, &args).as_union_value())
            }
            BuiltinOperator::SUB => {
                let args = SubOptionsArgs { fused_activation_function, ..Default::default() };
                (BuiltinOptions::SubOptions, SubOptions::create(&mut fb, &args).as_union_value())
            }
            BuiltinOperator::MUL => {
                let args = MulOptionsArgs { fused_activation_function };
                (BuiltinOptions::MulOptions, MulOptions::create(&mut fb, &args).as_union_value())
            }
            _ => {
                let args = DivOptionsArgs { fused_activation_function };
                (BuiltinOptions::DivOptions, DivOptions::create(&mut fb, &args).as_union_value())
            }
        };
        let (inputs, outputs) = (fb.create_vector(&[0, 1]), fb.create_vector(&[2]));
        let operator = Operator::create(
            &mut fb,
            &OperatorArgs {
                inputs: Some(inputs),
                outputs: Some(outputs),
                builtin_options_type,
                builtin_options: Some(options),
                ..Default::default()
            },
        );
        let operators = fb.create_vector(&[operator]);
        let subgraph = SubGraph::create(
            &mut fb,
            &SubGraphArgs {
                tensors: Some(tensors),
                inputs: Some(inputs),
                outputs: Some(outputs),
                operators: Some(operators),
                name: None,
            },
        );
        let subgraphs = fb.create_vector(&[subgraph]);
        let code = OperatorCode::create(
            &mut fb,
            &OperatorCodeArgs {
                deprecated_builtin_code: code.0 as i8,
                builtin_code: code,
                version: 2,
                ..Default::default()
            },
        );
        let operator_codes = fb.create_vector(&[code]);
        let model = Model::create(
            &mut fb,
            &ModelArgs {
                version: 3,
                operator_codes: Some(operator_codes),
                subgraphs: Some(subgraphs),
                buffers: Some(buffers),
                ..Default::default()
            },
        );
        fb.finish(model, Some("TFL3"));
        crate::tflite().model_for_read(&mut std::io::Cursor::new(fb.finished_data()))
    }

    fn check(
        code: BuiltinOperator,
        activation: ActivationFunctionType,
        quantization: [(i64, f32); 3],
        expected: [i8; 4],
    ) -> TractResult<()> {
        let model = model(code, activation, quantization)?;
        let quantized = |values: &[i8], ix: usize| -> TractResult<TValue> {
            let mut tensor = tensor1(values);
            unsafe { tensor.set_datum_type(model.input_fact(ix)?.datum_type) };
            Ok(tensor.into_tvalue())
        };
        let inputs = tvec!(quantized(&[2, 12, -6, 100], 0)?, quantized(&[4, -4, 8, 120], 1)?);
        for model in [model.clone(), model.into_optimized()?] {
            let (zero_point, scale) = quantization[2];
            let dt = i8::datum_type().with_zp_scale(zero_point as i32, scale);
            assert_eq!(model.output_fact(0)?.datum_type, dt);
            let output = model.into_runnable()?.run(inputs.clone())?;
            assert_eq!(output[0].try_as_plain_ram()?.as_slice::<i8>()?, &expected);
        }
        Ok(())
    }

    /// With a = 0, 5, -4, 49 and b = 1, -1, 2, 30, y has a zero point of -10 and a step of 0.5.
    #[test]
    fn quantized_arithmetic_with_a_scale_per_tensor() -> TractResult<()> {
        let quantization = [(2, 0.5), (0, 0.25), (-10, 0.5)];
        let none = ActivationFunctionType::NONE;
        check(BuiltinOperator::ADD, none, quantization, [-8, -2, -14, 127])?;
        check(BuiltinOperator::SUB, none, quantization, [-12, 2, -22, 28])?;
        check(BuiltinOperator::MUL, none, quantization, [-10, -20, -26, 127])?;
        check(BuiltinOperator::DIV, none, quantization, [-10, -20, -14, -7])?;
        check(BuiltinOperator::ADD, ActivationFunctionType::RELU6, quantization, [-8, -2, -10, 2])
    }

    /// Inputs of one type and an output of another: the output has its own scale.
    #[test]
    fn quantized_add_scales_its_output() -> TractResult<()> {
        let quantization = [(0, 0.5), (0, 0.5), (0, 1.0)];
        let none = ActivationFunctionType::NONE;
        check(BuiltinOperator::ADD, none, quantization, [3, 4, 1, 110])
    }

    #[test]
    fn quantized_add_with_one_scale() -> TractResult<()> {
        let none = ActivationFunctionType::NONE;
        check(BuiltinOperator::ADD, none, [(1, 0.5); 3], [5, 7, 1, 127])
    }
}
