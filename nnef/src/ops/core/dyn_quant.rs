use std::sync::Arc;

use crate::internal::*;
use crate::ser::string;
use tract_core::ops::matmul::dyn_quant::{DynQuantEpilogue, DynQuantLinear};
use tract_linalg::dyn_quant::{DynQuantGemm, PostAct, PostBin};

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
            TypeName::Scalar.tensor().named("other").default(false),
            TypeName::Scalar.tensor().named("row_scale").default(false),
            TypeName::Scalar.tensor().named("row_shift").default(false),
            TypeName::Integer.named("k_axis"),
            TypeName::String.named("act").default("none"),
            TypeName::Scalar.named("hs_alpha").default(0.0f32),
            TypeName::Scalar.named("hs_beta").default(0.0f32),
            TypeName::Scalar.named("hs_lo").default(0.0f32),
            TypeName::Scalar.named("hs_hi").default(0.0f32),
            TypeName::String.named("bin").default("none"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_dyn_quant_linear,
    );
}

fn act_name(act: &PostAct) -> (&'static str, [f32; 4]) {
    match act {
        PostAct::None => ("none", [0.0; 4]),
        PostAct::HardSwish => ("hard_swish", [0.0; 4]),
        PostAct::HardSigmoid { alpha, beta, lo, hi } => ("hard_sigmoid", [*alpha, *beta, *lo, *hi]),
    }
}

#[allow(clippy::too_many_arguments)]
fn ser_dyn_quant_invocation(
    ast: &mut IntoAst,
    node_name: &str,
    input: Arc<RValue>,
    gemm: &DynQuantGemm,
    k_axis: usize,
    act: &PostAct,
    bin: PostBin,
    row_scale: Option<&[f32]>,
    row_shift: Option<&[f32]>,
    other: Option<Arc<RValue>>,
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
    if bin != PostBin::None {
        let other = other.context("DynQuantLinear epilogue needs a second input")?;
        named.push(("other", (*other).clone()));
    }
    if let Some(row_scale) = row_scale {
        let row_scale = konst(ast, node_name, "row_scale", &Tensor::from_shape(&[m], row_scale)?)?;
        named.push(("row_scale", (*row_scale).clone()));
    }
    if let Some(row_shift) = row_shift {
        let row_shift = konst(ast, node_name, "row_shift", &Tensor::from_shape(&[m], row_shift)?)?;
        named.push(("row_shift", (*row_shift).clone()));
    }
    let (act_name, [alpha, beta, lo, hi]) = act_name(act);
    let bin_name = match bin {
        PostBin::None => "none",
        PostBin::Add => "add",
        PostBin::Mul => "mul",
    };
    named.push(("k_axis", numeric(k_axis)));
    named.push(("act", string(act_name)));
    named.push(("hs_alpha", numeric(alpha)));
    named.push(("hs_beta", numeric(beta)));
    named.push(("hs_lo", numeric(lo)));
    named.push(("hs_hi", numeric(hi)));
    named.push(("bin", string(bin_name)));
    Ok(invocation("tract_core_dyn_quant_linear", &[input], &named))
}

fn ser_dyn_quant_linear(
    ast: &mut IntoAst,
    node: &TypedNode,
    op: &DynQuantLinear,
) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    if let Some(second) = &op.second {
        let first = ser_dyn_quant_invocation(
            ast,
            &format!("{}_first", node.name),
            input,
            &op.gemm,
            op.k_axis,
            &op.mid_act,
            PostBin::None,
            None,
            None,
            None,
        )?;
        let other = if op.epilogue.bin != PostBin::None {
            Some(ast.mapping[&node.inputs[1]].clone())
        } else {
            None
        };
        let second = ser_dyn_quant_invocation(
            ast,
            &format!("{}_second", node.name),
            first,
            second,
            op.k_axis,
            &op.epilogue.act,
            op.epilogue.bin,
            op.epilogue.row_scale.as_deref(),
            op.epilogue.row_shift.as_deref(),
            other,
        )?;
        return Ok(Some(second));
    }
    let other = if op.epilogue.bin != PostBin::None {
        Some(ast.mapping[&node.inputs[1]].clone())
    } else {
        None
    };
    Ok(Some(ser_dyn_quant_invocation(
        ast,
        &node.name,
        input,
        &op.gemm,
        op.k_axis,
        &op.epilogue.act,
        op.epilogue.bin,
        op.epilogue.row_scale.as_deref(),
        op.epilogue.row_shift.as_deref(),
        other,
    )?))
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
    let act_name: String = invocation.named_arg_as(builder, "act")?;
    let act = match act_name.as_str() {
        "none" => PostAct::None,
        "hard_swish" => PostAct::HardSwish,
        "hard_sigmoid" => PostAct::HardSigmoid {
            alpha: invocation.named_arg_as(builder, "hs_alpha")?,
            beta: invocation.named_arg_as(builder, "hs_beta")?,
            lo: invocation.named_arg_as(builder, "hs_lo")?,
            hi: invocation.named_arg_as(builder, "hs_hi")?,
        },
        other => bail!("unknown DynQuantLinear act {other}"),
    };
    let bin_name: String = invocation.named_arg_as(builder, "bin")?;
    let bin = match bin_name.as_str() {
        "none" => PostBin::None,
        "add" => PostBin::Add,
        "mul" => PostBin::Mul,
        other => bail!("unknown DynQuantLinear bin {other}"),
    };
    let row_scale = invocation
        .optional_named_arg_as::<Arc<Tensor>>(builder, "row_scale")?
        .map(|t| tensor_f32(&t))
        .transpose()?;
    let row_shift = invocation
        .optional_named_arg_as::<Arc<Tensor>>(builder, "row_shift")?
        .map(|t| tensor_f32(&t))
        .transpose()?;
    let other = invocation.optional_named_arg_as::<OutletId>(builder, "other")?;
    ensure!(
        (bin != PostBin::None) == other.is_some(),
        "DynQuantLinear bin {bin_name} and other input disagree"
    );
    let op = DynQuantLinear {
        gemm: Arc::new(gemm),
        second: None,
        k_axis,
        mid_act: PostAct::None,
        epilogue: DynQuantEpilogue { row_scale, row_shift, act, bin },
    };
    let mut inputs = vec![input];
    if let Some(other) = other {
        inputs.push(other);
    }
    builder.wire(op, &inputs)
}
