use tract_core::internal::*;
use tract_core::ops::element_wise::ElementWiseMiniOp;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, ModuleKind, PipelineKey, ShaderDtype, WORKGROUP,
    Width, dtypes, op_in_set, pack_u32s, preamble, unary_ops_vec4_wgsl, unary_ops_wgsl,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{register_wgpu_op, with_wgpu_queue};

pub fn all_pipeline_keys(shader_f16: bool) -> Vec<PipelineKey> {
    let mut keys = Vec::new();
    for dt in dtypes(shader_f16) {
        for name in ELEMENT_WISE_OPS {
            for width in [Width::Scalar, Width::Vec4] {
                keys.push(PipelineKey {
                    module: ModuleKey { kind: ModuleKind::ElementWise, dtype: *dt },
                    entry: EntryPoint::wide(name, width, *dt),
                });
            }
        }
    }
    keys
}

pub fn is_supported(mini_op: &dyn ElementWiseMiniOp, dt: DatumType) -> bool {
    let name = mini_op.name().to_lowercase();
    ELEMENT_WISE_OPS.contains(&name.as_str()) && matches!(dt, DatumType::F32 | DatumType::F16)
}

/// Contiguous layouts with a length multiple of four take four values a thread.
fn width_for(input: &DeviceTensor, output: &DeviceTensor) -> Width {
    let natural = Tensor::natural_strides(output.shape());
    if output.len().is_multiple_of(4)
        && input.strides() == &natural[..]
        && output.strides() == &natural[..]
    {
        Width::Vec4
    } else {
        Width::Scalar
    }
}

pub fn wgpu_element_wise_dispatch(
    mini_op: &dyn ElementWiseMiniOp,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        ensure!(output.shape() == input.shape() && output.datum_type() == input.datum_type());
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let name = op_in_set(ELEMENT_WISE_OPS, &mini_op.name()).with_context(|| {
            format!("tract-wgpu has no element-wise kernel for {}", mini_op.name())
        })?;
        let width = width_for(input, output);
        let key = PipelineKey {
            module: ModuleKey { kind: ModuleKind::ElementWise, dtype: dt },
            entry: EntryPoint::wide(name, width, dt),
        };
        let pipeline = q.context().pipeline(key)?;
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let params = pack_u32s(&[
            element_offset(input, 0) as u32,
            element_offset(output, 0) as u32,
            output.len() as u32,
            0,
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        let threads = if width == Width::Scalar { output.len() } else { output.len() / 4 };
        q.dispatch("element_wise", &pipeline, &bg, dyn_off, threads as u64)
    })
}

pub fn wgpu_element_wise_op(
    mini_op: Box<dyn ElementWiseMiniOp>,
) -> tract_gpu::ops::element_wise::GpuElementWise {
    tract_gpu::ops::element_wise::GpuElementWise::new(mini_op, "Wgpu", wgpu_element_wise_dispatch)
}

register_wgpu_op!(tract_core::ops::element_wise::ElementWiseOp, |source, node, op| {
    rule_if!(is_supported(&*op.0, source.node_input_facts(node.id)?[0].datum_type));
    Ok(Some(Box::new(wgpu_element_wise_op(op.0.clone()))))
});

pub(crate) fn element_wise_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let lib = unary_ops_wgsl(t);
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    len: u32,
    _pad: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

{lib}
"#
    ));
    for name in ELEMENT_WISE_OPS {
        s.push_str(&format!(
            r#"
@compute @workgroup_size({WORKGROUP})
fn {name}_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i >= params.len) {{ return; }}
    outp[params.off_out + i] = op_{name}(inp[params.off_in + i]);
}}
"#
        ));
    }
    s.push_str(&element_wise_vec4_entries(t, suf));
    s
}

/// Four contiguous values a thread: the kernel is bandwidth-bound, so the
/// wider load and store are the win. Only generated for layouts that run with
/// the output element for element.
fn element_wise_vec4_entries(t: &str, suf: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        r#"
fn load4(i: u32) -> vec4<{t}> {{
    let b = params.off_in + i * 4u;
    return vec4<{t}>(inp[b], inp[b + 1u], inp[b + 2u], inp[b + 3u]);
}}

fn store4(i: u32, v: vec4<{t}>) {{
    let b = params.off_out + i * 4u;
    outp[b] = v.x;
    outp[b + 1u] = v.y;
    outp[b + 2u] = v.z;
    outp[b + 3u] = v.w;
}}
"#
    ));
    s.push_str(&unary_ops_vec4_wgsl(t));
    for name in ELEMENT_WISE_OPS {
        s.push_str(&format!(
            r#"
@compute @workgroup_size({WORKGROUP})
fn {name}_v4_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i * 4u >= params.len) {{ return; }}
    store4(i, op_{name}_v(load4(i)));
}}
"#
        ));
    }
    s
}

pub const ELEMENT_WISE_OPS: &[&str] = &[
    "abs",
    "exp",
    "ln",
    "sigmoid",
    "square",
    "sqrt",
    "rsqrt",
    "recip",
    "ceil",
    "floor",
    "round",
    "roundhalftoeven",
    "cos",
    "acos",
    "acosh",
    "cosh",
    "sin",
    "asin",
    "asinh",
    "sinh",
    "tan",
    "atan",
    "atanh",
    "tanh",
    "erf",
    "neg",
    "sign",
    "hardswish",
    "silu",
    "geluexact",
];
