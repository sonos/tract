use crate::ast::Literal;
use crate::internal::*;
use crate::ops::nnef::deser::wire_max_pool;
use crate::ops::nnef::deser::wire_sum_pool;
use crate::ops::nnef::ser::cnn_pool;
use crate::ser::*;
use tract_core::ops::cnn::MaxPool;
use tract_core::ops::cnn::PaddingSpec;
use tract_core::ops::cnn::PoolSpec;
use tract_core::ops::cnn::SumPool;
use tract_core::ops::nn::DataFormat;

/// `box` and `max_pool` with a `ceil` flag for ONNX `ceil_mode`, which the NNEF
/// fragments cannot express. Only NCHW pools in ceil mode are dumped through these.
pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_sum_pool);
    registry.register_primitive(
        "tract_core_box",
        &pool_parameters(true),
        &[("output", TypeName::Scalar.tensor())],
        de_sum_pool,
    );
    registry.register_dumper(ser_max_pool);
    registry.register_primitive(
        "tract_core_max_pool",
        &pool_parameters(false),
        &[("output", TypeName::Scalar.tensor())],
        de_max_pool,
    );
}

fn pool_parameters(normalize: bool) -> Vec<Parameter> {
    let mut params = vec![
        TypeName::Scalar.tensor().named("input"),
        TypeName::Integer.array().named("size"),
        TypeName::String.named("border").default("constant"),
        TypeName::Integer.array().array().named("padding").default(Literal::Array(vec![])),
        TypeName::Integer.array().named("stride").default(Literal::Array(vec![])),
        TypeName::Integer.array().named("dilation").default(Literal::Array(vec![])),
    ];
    if normalize {
        params.push(TypeName::Logical.named("normalize").default(false));
    }
    params.push(TypeName::Logical.named("ceil").default(false));
    params
}

fn ceil_mode(pool_spec: &PoolSpec) -> bool {
    pool_spec.data_format == DataFormat::NCHW
        && matches!(pool_spec.padding, PaddingSpec::ExplicitOnnxPool(_, _, true))
}

fn ser_sum_pool(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &SumPool,
) -> TractResult<Option<Arc<RValue>>> {
    if !ceil_mode(&op.pool_spec) {
        return Ok(None);
    }
    let border = if op.count_include_pad { "constant" } else { "ignore" };
    let extra = vec![("normalize", logical(op.normalize)), ("ceil", logical(true))];
    cnn_pool(ast, node, "tract_core_box", &op.pool_spec, extra, border)
}

fn ser_max_pool(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &MaxPool,
) -> TractResult<Option<Arc<RValue>>> {
    if !ceil_mode(&op.pool_spec) {
        return Ok(None);
    }
    cnn_pool(
        ast,
        node,
        "tract_core_max_pool",
        &op.pool_spec,
        vec![("ceil", logical(true))],
        "ignore",
    )
}

fn de_sum_pool(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let ceil = invocation.named_arg_as(builder, "ceil")?;
    wire_sum_pool(builder, invocation, ceil)
}

fn de_max_pool(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let ceil = invocation.named_arg_as(builder, "ceil")?;
    wire_max_pool(builder, invocation, ceil, None)
}
