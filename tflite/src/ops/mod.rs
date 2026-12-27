use tract_core::internal::*;
use tract_core::ops::change_axes::wire_with_rank_broadcast;
use tract_core::ops::logic::Iff;
use tract_core::prelude::tract_itertools::Itertools;

use crate::registry::{DeserContext, DeserOp, Registry};
use crate::ser::SubgraphBuilder;
use crate::tflite::{ActivationFunctionType, BuiltinOperator};

// https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/core/c/builtin_op_data.h

macro_rules! builtin {
    ($op: expr, $id:ident) => {
        $op.flat.$id().with_context(|| {
            format!(
                "Wrong option type {:?} for operator {:?}",
                $op.flat.builtin_options_type(),
                $op.flat
            )
        })?
    };
}

mod array;
mod cnn;
mod element_wise;
mod math;
mod nn;

pub fn register_all(reg: &mut Registry) {
    array::register_all(reg);
    cnn::register_all(reg);
    element_wise::register_all(reg);
    math::register_all(reg);
    nn::register_all(reg);
    reg.reg_to_tflite(ser_iff);
    reg.reg_to_tract(BuiltinOperator::SELECT, de_iff);
    reg.reg_to_tract(BuiltinOperator::SELECT_V2, de_iff);
}

fn wire_fused_activation(
    op: &mut DeserOp,
    wires: &[OutletId],
    activation: &ActivationFunctionType,
) -> TractResult<TVec<OutletId>> {
    let prefix = format!("{}.fused", op.prefix);
    let mut op = DeserOp {
        ctx: DeserContext { model: op.ctx.model, subgraph: op.ctx.subgraph, target: op.ctx.target },
        prefix: &prefix,
        flat: op.flat,
        inputs: wires,
        output_facts: op.output_facts,
    };
    match *activation {
        ActivationFunctionType::NONE => Ok(wires.into()),
        ActivationFunctionType::RELU => nn::de_relu(&mut op),
        ActivationFunctionType::RELU6 => nn::de_relu6(&mut op),
        af => bail!("Unsupported fused activation type: {af:?}"),
    }
}

/// The input, kernel and bias of a linear operator, whose bias is optional.
///
/// An omitted bias is replaced by `output_channels` zeros.
fn linearops_inputs(op: &mut DeserOp, output_channels: usize) -> TractResult<TVec<OutletId>> {
    let mut inputs: TVec<OutletId> = op.inputs.into();
    if inputs.len() == 2 {
        let input_dt = op.ctx.target.outlet_fact(inputs[0])?.datum_type;
        let bias_dt = if input_dt.is_quantized() { i32::datum_type() } else { input_dt };
        let name = op.ctx.target.unique_name(format!("{}.zero_bias", op.prefix));
        let bias = Tensor::zero_dt(bias_dt, &[output_channels])?;
        inputs.push(op.ctx.target.add_const(name, bias)?);
    }
    ensure!(inputs.len() == 3, "Expected 2 or 3 inputs, got {}", inputs.len());
    Ok(inputs)
}

fn linearops_quantization_suport(
    op: &mut DeserOp,
    input: &TypedFact,
    inputs: &mut TVec<OutletId>,
) -> TractResult<Option<DatumType>> {
    if op.output_fact(0)?.datum_type.is_quantized() {
        let p = &op.prefix;
        let iqp = input.datum_type.qparams().context("Quantized output needs a quantized input")?;
        let oqp = op.output_fact(0)?.datum_type;
        let flat_inputs = op.flat.inputs().context("TFLite operator has no inputs")?;
        ensure!(flat_inputs.len() > 1, "Quantized linear operator needs a kernel input");
        let k_tensor = crate::tensors::flat_tensor(op.ctx.subgraph, flat_inputs.get(1))?;
        let k_qp = k_tensor.quantization().context("Quantized operator with unquantized kernel")?;
        let k_scale = k_qp.scale().context("Quantized kernel without scale")?;
        let k_scale = match k_scale.len() {
            0 => bail!("Quantized kernel without scale"),
            1 => rctensor0(k_scale.get(0)),
            _ => rctensor1(&k_scale.iter().collect_vec()),
        };
        let k_zp = k_qp
            .zero_point()
            .context("Quantized kernel without zero point")?
            .iter()
            .map(|i| i as i32)
            .collect_vec();
        ensure!(!k_zp.is_empty(), "Quantized kernel without zero point");
        let k_zp = if k_zp.iter().all_equal() { tensor0(k_zp[0]) } else { tensor1(&k_zp) };
        inputs.push(op.ctx.target.add_const(format!("{p}.i0"), rctensor0(iqp.zp_scale().0))?);
        inputs.push(op.ctx.target.add_const(format!("{p}.iscale"), rctensor0(iqp.zp_scale().1))?);
        inputs.push(op.ctx.target.add_const(format!("{p}.k0"), k_zp.into_arc_tensor())?);
        inputs.push(op.ctx.target.add_const(format!("{p}.kscale"), k_scale)?);
        inputs.push(op.ctx.target.add_const(format!("{p}.c0"), rctensor0(oqp.zp_scale().0))?);
        inputs.push(op.ctx.target.add_const(format!("{p}.cscale"), rctensor0(oqp.zp_scale().1))?);
        Ok(Some(oqp))
    } else {
        Ok(None)
    }
}

fn ser_iff(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    _op: &Iff,
) -> TractResult<()> {
    let inputs = builder.map_outlets(model, &node.inputs)?;
    let outputs = builder.map_outlets(model, [OutletId::new(node.id, 0)])?;
    builder.write_op(&inputs, &outputs, 123, 1, BuiltinOperator::SELECT_V2)
}

fn de_iff(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    wire_with_rank_broadcast(op.prefix, op.ctx.target, Iff, op.inputs)
}
