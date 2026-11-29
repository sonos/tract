use crate::internal::*;
use tract_core::ops::fft::Fft;
use tract_core::ops::fft::Istft;
use tract_core::ops::fft::IstftNorm;
use tract_core::ops::fft::IstftWindow;
use tract_core::ops::fft::Stft;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_fft);
    registry.register_primitive(
        "tract_core_fft",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Integer.named("axis"),
            TypeName::Logical.named("inverse"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_fft,
    );
    registry.register_dumper(ser_stft);
    registry.register_primitive(
        "tract_core_stft",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Integer.named("axis"),
            TypeName::Integer.named("frame"),
            TypeName::Integer.named("stride"),
            TypeName::Scalar.tensor().named("window").default(false),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_stft,
    );
    registry.register_dumper(ser_istft);
    registry.register_primitive(
        "tract_core_istft",
        &[
            TypeName::Scalar.tensor().named("input"),
            TypeName::Integer.named("axis"),
            TypeName::Integer.named("frame"),
            TypeName::Integer.named("stride"),
            TypeName::String.named("window"),
            TypeName::Logical.named("onesided").default(false),
            TypeName::String.named("norm").default("window-product"),
            TypeName::Scalar.tensor().named("custom_window").default(false),
        ],
        &[("output", TypeName::Scalar.tensor())],
        de_istft,
    );
}

fn ser_fft(ast: &mut IntoAst, node: &TypedNode, op: &Fft) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    Ok(Some(invocation(
        "tract_core_fft",
        &[input],
        &[("axis", numeric(op.axis)), ("inverse", logical(op.inverse))],
    )))
}

fn de_fft(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let axis: usize = invocation.named_arg_as(builder, "axis")?;
    let inverse: bool = invocation.named_arg_as(builder, "inverse")?;
    let op = Fft { axis, inverse };
    builder.wire(op, &[input])
}

fn ser_stft(ast: &mut IntoAst, node: &TypedNode, op: &Stft) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    let mut named: TVec<(_, RValue)> = tvec![
        ("axis", numeric(op.axis)),
        ("frame", numeric(op.frame)),
        ("stride", numeric(op.stride)),
    ];
    if let Some(w) = &op.window {
        let w = ast.konst(format!("{}_window", node.name), w)?;
        named.push(("window", (*w).clone()));
    }
    Ok(Some(invocation("tract_core_stft", &[input], &named)))
}

fn de_stft(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let axis: usize = invocation.named_arg_as(builder, "axis")?;
    let frame: usize = invocation.named_arg_as(builder, "frame")?;
    let stride: usize = invocation.named_arg_as(builder, "stride")?;
    let window = invocation.optional_named_arg_as::<Arc<Tensor>>(builder, "window")?;
    let op = Stft { axis, frame, stride, window };
    builder.wire(op, &[input])
}

fn ser_istft(ast: &mut IntoAst, node: &TypedNode, op: &Istft) -> TractResult<Option<Arc<RValue>>> {
    let input = ast.mapping[&node.inputs[0]].clone();
    let (window_name, custom) = match &op.window {
        IstftWindow::HannPeriodic => ("hann", None),
        IstftWindow::SqrtHannPeriodic => ("sqrt-hann", None),
        IstftWindow::Vorbis => ("vorbis", None),
        IstftWindow::Custom(t) => ("custom", Some(t.clone())),
    };
    let norm = match op.norm {
        IstftNorm::None => "none",
        IstftNorm::WindowProduct => "window-product",
        IstftNorm::ScaleN => "n",
    };
    let mut named: TVec<(_, RValue)> = tvec![
        ("axis", numeric(op.axis)),
        ("frame", numeric(op.frame)),
        ("stride", numeric(op.stride)),
        ("window", string(window_name)),
        ("onesided", logical(op.onesided)),
        ("norm", string(norm)),
    ];
    if let Some(w) = custom {
        let w = ast.konst(format!("{}_window", node.name), &w)?;
        named.push(("custom_window", (*w).clone()));
    }
    Ok(Some(invocation("tract_core_istft", &[input], &named)))
}

fn de_istft(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let input = invocation.named_arg_as(builder, "input")?;
    let axis: usize = invocation.named_arg_as(builder, "axis")?;
    let frame: usize = invocation.named_arg_as(builder, "frame")?;
    let stride: usize = invocation.named_arg_as(builder, "stride")?;
    let window_name: String = invocation.named_arg_as(builder, "window")?;
    let onesided: bool = invocation.named_arg_as(builder, "onesided")?;
    let norm_name: String = invocation.named_arg_as(builder, "norm")?;
    let custom = invocation.optional_named_arg_as::<Arc<Tensor>>(builder, "custom_window")?;
    let window = match window_name.as_str() {
        "hann" => IstftWindow::HannPeriodic,
        "sqrt-hann" => IstftWindow::SqrtHannPeriodic,
        "vorbis" => IstftWindow::Vorbis,
        "custom" => IstftWindow::Custom(custom.context("custom_window required")?),
        other => bail!("unknown Istft window {other}"),
    };
    let norm = match norm_name.as_str() {
        "none" => IstftNorm::None,
        "window-product" => IstftNorm::WindowProduct,
        "n" => IstftNorm::ScaleN,
        other => bail!("unknown Istft norm {other}"),
    };
    let op = Istft { axis, frame, stride, window, onesided, norm };
    builder.wire(op, &[input])
}
