use crate::internal::*;
use crate::ser::*;
use tract_core::ops::einsum::EinSum;
use tract_core::ops::einsum::einsum_matmul::EinSumMatMul;
use tract_core::tract_data::itertools::Itertools;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser);
    registry.register_dumper(ser_matmul);
    registry.register_primitive(
        "tract_core_einsum",
        &parameters(),
        &[("output", TypeName::Scalar.tensor())],
        de_einsum,
    );
    registry.register_primitive(
        "tract_core_einsum_q",
        &parameters_q(),
        &[("output", TypeName::Scalar.tensor())],
        de_einsum_q,
    );
}

pub fn parameters() -> Vec<Parameter> {
    vec![
        TypeName::Scalar.tensor().array().named("inputs"),
        TypeName::String.named("expr"),
        TypeName::String.named("acc"),
        TypeName::String.named("output").default(""),
        TypeName::String.named("compute_dt"),
        TypeName::String.named("out_dt"),
    ]
}

pub fn parameters_q() -> Vec<Parameter> {
    vec![
        TypeName::Scalar.tensor().array().named("inputs"),
        TypeName::String.named("expr"),
        TypeName::String.named("acc"),
        TypeName::String.named("output").default(""),
        TypeName::Scalar.tensor().named("bias").default(0),
        TypeName::Integer.tensor().named("a0"),
        TypeName::Scalar.tensor().named("a_scale"),
        TypeName::Integer.tensor().named("b0"),
        TypeName::Scalar.tensor().named("b_scale"),
        TypeName::Integer.tensor().named("c0"),
        TypeName::Scalar.tensor().named("c_scale"),
        TypeName::String.named("compute_dt"),
        TypeName::String.named("out_dt"),
    ]
}

pub fn ser(ast: &mut IntoAst, node: &TypedNode, op: &EinSum) -> TractResult<Option<Arc<RValue>>> {
    if op.quantized { ser_einsum_q(ast, node, op) } else { ser_einsum(ast, node, op) }
}

pub fn ser_matmul(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &EinSumMatMul,
) -> TractResult<Option<Arc<RValue>>> {
    if op.op.quantized { ser_einsum_q(ast, node, &op.op) } else { ser_einsum(ast, node, &op.op) }
}

pub fn ser_einsum(
    ast: &mut IntoAst,
    node: &TypedNode,
    einsum: &EinSum,
) -> TractResult<Option<Arc<RValue>>> {
    let inputs: Vec<_> = node.inputs.iter().map(|i| (*ast.mapping[i]).clone()).collect();
    Ok(Some(invocation(
        "tract_core_einsum",
        &[Arc::new(RValue::Array(inputs))],
        &[
            ("expr", string(einsum.axes.to_string())),
            ("compute_dt", datum_type(einsum.compute_dt)),
            ("out_dt", datum_type(einsum.out_dt)),
        ],
    )))
}

pub fn ser_einsum_q(
    ast: &mut IntoAst,
    node: &TypedNode,
    einsum: &EinSum,
) -> TractResult<Option<Arc<RValue>>> {
    let inputs = node.inputs.iter().map(|i| (*ast.mapping[i]).clone()).collect_vec();
    Ok(Some(invocation(
        "tract_core_einsum_q",
        &[Arc::new(RValue::Array(vec![inputs[0].clone(), inputs[1].clone()]))],
        &[
            ("expr", string(einsum.axes.to_string())),
            ("compute_dt", datum_type(einsum.compute_dt)),
            ("out_dt", datum_type(einsum.out_dt)),
            ("bias", inputs[2].clone()),
            ("a0", inputs[3].clone()),
            ("a_scale", inputs[4].clone()),
            ("b0", inputs[5].clone()),
            ("b_scale", inputs[6].clone()),
            ("c0", inputs[7].clone()),
            ("c_scale", inputs[8].clone()),
        ],
    )))
}

pub fn de_einsum(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let expr = invocation.named_arg_as::<String>(builder, "expr")?.parse::<AxesMapping>()?;
    let inputs: TVec<OutletId> = invocation.named_arg_as(builder, "inputs")?;
    let compute_dt = de_compute_dt(builder, invocation)?;
    let out_dt = match invocation.get_named_arg_as::<String>(builder, "out_dt")? {
        Some(dt) => dt.parse()?,
        None => compute_dt,
    };
    let einsum = EinSum { axes: expr, compute_dt, out_dt, quantized: false };
    builder.wire(einsum, &inputs)
}

pub fn de_einsum_q(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<Value> {
    let expr = invocation.named_arg_as::<String>(builder, "expr")?.parse::<AxesMapping>()?;
    let mut inputs: TVec<OutletId> = invocation.named_arg_as(builder, "inputs")?;
    for qp in parameters_q().iter().skip(4).take(7) {
        inputs.push(invocation.named_arg_as(builder, &qp.id.0)?);
    }
    let compute_dt = de_compute_dt(builder, invocation)?;
    let out_dt = match invocation.get_named_arg_as::<String>(builder, "out_dt")? {
        Some(dt) => dt,
        None => invocation
            .get_named_arg_as::<String>(builder, "output")?
            .filter(|dt| !dt.is_empty())
            .context("Expected an output type for tract_core_einsum_q")?,
    };
    let out_dt = out_dt.parse()?;
    let einsum = EinSum::newq(expr, compute_dt, out_dt);
    builder.wire(einsum, &inputs)
}

fn de_compute_dt(
    builder: &mut ModelBuilder,
    invocation: &ResolvedInvocation,
) -> TractResult<DatumType> {
    let dt = match invocation.get_named_arg_as::<String>(builder, "compute_dt")? {
        Some(dt) => dt,
        None => invocation.named_arg_as::<String>(builder, "acc")?,
    };
    dt.parse()
}
