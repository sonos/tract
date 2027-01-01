use std::sync::Arc;

use crate::internal::*;
use tract_core::ops::matmul::dyn_quant::DynQuantLinear;
use tract_linalg::dyn_quant::DynQuantGemm;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_dyn_quant_linear);
    registry.register_primitive(
        "tract_core_dyn_quant_linear",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Any.tensor().named("wq"),
            TypeName::Scalar.tensor().named("w_scale"),
            TypeName::Scalar.tensor().named("bias"),
            TypeName::Scalar.tensor().named("w_offset").default(false),
            TypeName::Integer.named("k_axis"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_dyn_quant_linear,
    );
}

fn ser_dyn_quant_invocation(
    ast: &mut IntoAst,
    node_name: &str,
    input: Arc<RValue>,
    gemm: &DynQuantGemm,
    k_axis: usize,
) -> TractResult<Arc<RValue>> {
    let (m, k) = (gemm.m(), gemm.k());
    fn konst(
        ast: &mut IntoAst,
        node_name: &str,
        name: &str,
        tensor: &Tensor,
    ) -> TractResult<Arc<RValue>> {
        ast.konst(format!("{node_name}_{name}"), &Arc::new(tensor.clone()))
    }
    let wq = konst(ast, node_name, "wq", &Tensor::from_shape(&[m, k], gemm.weights())?)?;
    let scale = konst(ast, node_name, "w_scale", &Tensor::from_shape(&[m], gemm.scale())?)?;
    let bias = konst(ast, node_name, "bias", &Tensor::from_shape(&[m], gemm.bias())?)?;
    let mut named: TVec<(&str, RValue)> =
        tvec![("wq", (*wq).clone()), ("w_scale", (*scale).clone()), ("bias", (*bias).clone())];
    if let Some(offset) = gemm.offset() {
        let offset = konst(ast, node_name, "w_offset", &Tensor::from_shape(&[m], offset)?)?;
        named.push(("w_offset", (*offset).clone()));
    }
    named.push(("k_axis", numeric(k_axis)));
    Ok(invocation("tract_core_dyn_quant_linear", &[input], &named))
}

fn ser_dyn_quant_linear(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &DynQuantLinear,
) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    Ok(Some(ser_dyn_quant_invocation(ast, &node.name, input, &op.gemm, op.k_axis)?))
}

fn tensor_f32(tensor: &Arc<Tensor>) -> TractResult<Vec<f32>> {
    Ok(tensor.try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
}

fn de_dyn_quant_linear(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let wq: Arc<Tensor> = invocation.named_arg_as(builder, "wq")?;
    let (m, k) = (wq.shape()[0], wq.shape()[1]);
    let scale: Arc<Tensor> = invocation.named_arg_as(builder, "w_scale")?;
    let bias: Arc<Tensor> = invocation.named_arg_as(builder, "bias")?;
    let mut gemm = DynQuantGemm::new(
        wq.try_as_plain_ram()?.as_slice::<i8>()?,
        m,
        k,
        tensor_f32(&scale)?,
        Some(tensor_f32(&bias)?),
    )?;
    if let Some(offset) = invocation.optional_named_arg_as::<Arc<Tensor>>(builder, "w_offset")? {
        gemm = gemm.with_offset(tensor_f32(&offset)?)?;
    }
    let k_axis: usize = invocation.named_arg_as(builder, "k_axis")?;
    let op = DynQuantLinear { gemm: Arc::new(gemm), k_axis };
    builder.wire(op, &[input])
}
