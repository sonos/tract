use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    ChainStep, EntryPoint, GRID_LIMIT, LAYER_NORM_WG, LayoutKind, ShaderDtype, Width, pack_u32s,
    preamble, unary_ops_vec4_wgsl, unary_ops_wgsl,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{register_wgpu_op, with_wgpu_queue};

pub fn wgpu_layer_norm_dispatch(
    input: &DeviceTensor,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    axis: usize,
    eps: f32,
    epilogue: &[ChainStep],
    output: &DeviceTensor,
) -> TractResult<()> {
    layer_norm_launch(input, affine, axis, eps, epilogue, output, false)
}

#[cfg(test)]
pub(crate) fn layer_norm_dispatch_forced(
    input: &DeviceTensor,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    axis: usize,
    eps: f32,
    output: &DeviceTensor,
    force_scalar: bool,
) -> TractResult<()> {
    layer_norm_launch(input, affine, axis, eps, &[], output, force_scalar)
}

fn layer_norm_wide(
    input: &DeviceTensor,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    axis: usize,
    output: &DeviceTensor,
) -> bool {
    let k = input.shape()[axis];
    let inner: usize = input.shape()[axis + 1..].iter().product();
    let aligned = |t: &DeviceTensor| element_offset(t, 0).is_multiple_of(4);
    inner == 1
        && k.is_multiple_of(4)
        && aligned(input)
        && aligned(output)
        && affine.is_none_or(|(scale, bias)| aligned(scale) && aligned(bias))
}

fn layer_norm_launch(
    input: &DeviceTensor,
    affine: Option<(&DeviceTensor, &DeviceTensor)>,
    axis: usize,
    eps: f32,
    epilogue: &[ChainStep],
    output: &DeviceTensor,
    force_scalar: bool,
) -> TractResult<()> {
    ensure!(output.shape() == input.shape() && output.datum_type() == input.datum_type());
    ensure!(
        epilogue.iter().all(|s| matches!(s, ChainStep::Unary(_))),
        "layer norm epilogue is unary-only"
    );
    let k = input.shape()[axis];
    if let Some((scale, bias)) = affine {
        for t in [scale, bias] {
            ensure!(t.datum_type() == DatumType::F32 && t.len() == k);
        }
    }
    let wide = !force_scalar && layer_norm_wide(input, affine, axis, output);
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let outer: usize = input.shape()[..axis].iter().product();
        let inner: usize = input.shape()[axis + 1..].iter().product();
        let rows = outer * inner;
        if rows == 0 || k == 0 {
            return Ok(());
        }
        let mut buffers = vec![get_wgpu_buffer(input)];
        let (mut off_scale, mut off_bias) = (0, 0);
        if let Some((scale, bias)) = affine {
            q.retain_tensor(scale);
            q.retain_tensor(bias);
            buffers.push(get_wgpu_buffer(scale));
            buffers.push(get_wgpu_buffer(bias));
            off_scale = element_offset(scale, 0);
            off_bias = element_offset(bias, 0);
        }
        buffers.push(get_wgpu_buffer(output));
        let layout = if affine.is_some() { LayoutKind::Chain(4) } else { LayoutKind::Unary };
        let entry = if wide {
            EntryPoint::wide("layer_norm", Width::Vec4, dt)
        } else {
            EntryPoint::typed("layer_norm", dt)
        };
        let pipeline = q.context().chain_pipeline(
            ("layer_norm", dt, affine.is_some(), wide, epilogue.to_vec()),
            layout,
            entry,
            || layer_norm_module(dt, affine.is_some(), wide, epilogue),
        )?;
        let bg = q.context().bind_group(layout, &buffers, q.uniform())?;
        let params = pack_u32s(&[
            element_offset(input, 0) as u32,
            element_offset(output, 0) as u32,
            off_scale as u32,
            off_bias as u32,
            k as u32,
            inner as u32,
            rows as u32,
            eps.to_bits(),
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        let x = rows.min(GRID_LIMIT as usize) as u32;
        let y = rows.div_ceil(GRID_LIMIT as usize) as u32;
        let label = if wide { "layer_norm_vec4" } else { "layer_norm" };
        q.dispatch_grid(label, &pipeline, &bg, dyn_off, [x, y, 1])
    })
}

register_wgpu_op!(tract_core::ops::nn::LayerNorm, |source, node, op| {
    let input_facts = source.node_input_facts(node.id)?;
    rule_if!(crate::utils::is_supported_fact(input_facts[0]));
    rule_if!(input_facts[1..].iter().all(|f| f.datum_type == DatumType::F32));
    Ok(Some(Box::new(crate::ops::layer_norm::WgpuLayerNorm {
        axis: op.axis,
        eps: op.eps.clone(),
        epilogue: vec![],
    })))
});

/// Layer norm over the middle axis of an `(outer, k, inner)` view, one
/// workgroup per normalized row. `affine` multiplies by an F32 scale and adds
/// an F32 bias along that axis. `wide` loads and stores four values at a time
/// and is valid only when `inner == 1`, `k` is a multiple of four, and every
/// bound tensor's element offset is a multiple of four. `epilogue` is
/// unary-only and runs after the affine, before the store.
pub fn layer_norm_module(
    dt: ShaderDtype,
    affine: bool,
    wide: bool,
    epilogue: &[ChainStep],
) -> String {
    let t = dt.wgsl();
    let storage = if wide { format!("vec4<{t}>") } else { t.to_string() };
    let scale_ty = if wide { "vec4<f32>" } else { "f32" };
    let entry = if wide {
        format!("layer_norm_v4_{}", dt.suffix())
    } else {
        format!("layer_norm_{}", dt.suffix())
    };
    let (bindings, apply) = if affine {
        (
            format!(
                "@group(0) @binding(0) var<storage, read> inp: array<{storage}>;
@group(0) @binding(1) var<storage, read> scale: array<{scale_ty}>;
@group(0) @binding(2) var<storage, read> bias: array<{scale_ty}>;
@group(0) @binding(3) var<storage, read_write> outp: array<{storage}>;
@group(0) @binding(4) var<uniform> params: Params;"
            ),
            if wide {
                "y = y * scale[params.off_scale / 4u + i] + bias[params.off_bias / 4u + i];"
            } else {
                "y = y * scale[params.off_scale + i] + bias[params.off_bias + i];"
            },
        )
    } else {
        (
            format!(
                "@group(0) @binding(0) var<storage, read> inp: array<{storage}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{storage}>;
@group(0) @binding(2) var<uniform> params: Params;"
            ),
            "",
        )
    };
    let epi = if epilogue.is_empty() {
        String::new()
    } else {
        let (ty, suffix) = if wide { (format!("vec4<{t}>"), "_v") } else { (t.to_string(), "") };
        let steps: String = epilogue
            .iter()
            .map(|step| match step {
                ChainStep::Unary(op) => format!("            v = op_{op}{suffix}(v);\n"),
                ChainStep::Binary { .. } => unreachable!(),
            })
            .collect();
        format!(
            "        {{\n            var v = {ty}(y);\n{steps}            y = {}(v);\n        }}\n",
            if wide { "vec4<f32>" } else { "f32" }
        )
    };
    let body = if wide {
        format!(
            r#"    let n = params.k / 4u;
    let in_base = (params.off_in + base) / 4u;
    var sum = 0.0;
    for (var i = lid.x; i < n; i += {LAYER_NORM_WG}u) {{
        sum += dot(vec4<f32>(inp[in_base + i]), vec4<f32>(1.0));
    }}
    let mean = workgroup_sum(lid.x, sum) / f32(params.k);
    var sq = 0.0;
    for (var i = lid.x; i < n; i += {LAYER_NORM_WG}u) {{
        let d = vec4<f32>(inp[in_base + i]) - vec4<f32>(mean);
        sq += dot(d, d);
    }}
    let inv = inverseSqrt(workgroup_sum(lid.x, sq) / f32(params.k) + params.eps);
    let out_base = (params.off_out + base) / 4u;
    for (var i = lid.x; i < n; i += {LAYER_NORM_WG}u) {{
        var y = (vec4<f32>(inp[in_base + i]) - vec4<f32>(mean)) * inv;
        {apply}
{epi}        outp[out_base + i] = vec4<{t}>(y);
    }}"#
        )
    } else {
        format!(
            r#"    var sum = 0.0;
    for (var i = lid.x; i < params.k; i += {LAYER_NORM_WG}u) {{
        sum += f32(inp[params.off_in + base + i * params.inner]);
    }}
    let mean = workgroup_sum(lid.x, sum) / f32(params.k);
    var sq = 0.0;
    for (var i = lid.x; i < params.k; i += {LAYER_NORM_WG}u) {{
        let d = f32(inp[params.off_in + base + i * params.inner]) - mean;
        sq += d * d;
    }}
    let inv = inverseSqrt(workgroup_sum(lid.x, sq) / f32(params.k) + params.eps);
    for (var i = lid.x; i < params.k; i += {LAYER_NORM_WG}u) {{
        var y = (f32(inp[params.off_in + base + i * params.inner]) - mean) * inv;
        {apply}
{epi}        outp[params.off_out + base + i * params.inner] = {t}(y);
    }}"#
        )
    };
    let mut s = preamble(dt);
    if !epilogue.is_empty() {
        s.push_str(&unary_ops_wgsl(t));
        if wide {
            s.push_str(&unary_ops_vec4_wgsl(t));
        }
    }
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    off_scale: u32,
    off_bias: u32,
    k: u32,
    inner: u32,
    rows: u32,
    eps: f32,
}}

{bindings}

var<workgroup> partial: array<f32, {LAYER_NORM_WG}>;

fn workgroup_sum(lid: u32, v: f32) -> f32 {{
    partial[lid] = v;
    for (var stride = {LAYER_NORM_WG}u / 2u; stride > 0u; stride /= 2u) {{
        workgroupBarrier();
        if (lid < stride) {{
            partial[lid] += partial[lid + stride];
        }}
    }}
    workgroupBarrier();
    let total = partial[0];
    workgroupBarrier();
    return total;
}}

@compute @workgroup_size({LAYER_NORM_WG})
fn {entry}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let row = wid.y * {GRID_LIMIT}u + wid.x;
    if (row >= params.rows) {{ return; }}
    let base = (row / params.inner) * params.k * params.inner + row % params.inner;
{body}
}}
"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use crate::kernels::shaders::ChainStep;
    use crate::test_utils::{fill, gpu_vs_cpu, transformed};
    use tract_core::internal::*;

    #[test]
    fn layer_norm_runs_on_device() -> TractResult<()> {
        use tract_core::ops::math::{add, mul};
        use tract_core::ops::nn::LayerNorm;
        for (axis, affine) in [(2, false), (2, true), (1, false)] {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([2, 77, 48]))?;
            let op = LayerNorm { axis, eps: rctensor0(1e-5f32) };
            let mut y = model.wire_node("layer_norm", op, &[x])?[0];
            if affine {
                let gamma =
                    model.add_const("gamma", Tensor::from_shape(&[1, 1, 48], &fill(1, 48))?)?;
                let beta =
                    model.add_const("beta", Tensor::from_shape(&[1, 1, 48], &fill(2, 48))?)?;
                y = model.wire_node("scale", mul(), &[y, gamma])?[0];
                y = model.wire_node("shift", add(), &[y, beta])?[0];
            }
            model.select_output_outlets(&[y])?;
            let model = transformed(model)?;
            crate::ensure_wgpu_coverage(&model)?;
            let norms = model
                .nodes()
                .iter()
                .filter(|n| n.op_is::<crate::ops::layer_norm::WgpuLayerNorm>())
                .collect::<Vec<_>>();
            ensure!(norms.len() == 1, "expected one device layer norm, got {}", norms.len());
            let inputs = if affine { 3 } else { 1 };
            ensure!(norms[0].inputs.len() == inputs, "gamma and beta should fold into the norm");
        }
        Ok(())
    }

    #[test]
    fn layer_norm_matches_cpu() -> TractResult<()> {
        use tract_core::ops::math::{add, mul};
        use tract_core::ops::nn::LayerNorm;
        let cases: &[(&[usize], usize, bool)] = &[
            (&[8, 1024], 1, false),
            (&[8, 1022], 1, false),
            (&[8, 64], 1, true),
            (&[8, 62], 1, true),
            (&[2, 64, 16], 1, false),
        ];
        for (shape, axis, affine) in cases {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact(*shape))?;
            let op = LayerNorm { axis: *axis, eps: rctensor0(1e-5f32) };
            let mut y = model.wire_node("layer_norm", op, &[x])?[0];
            if *affine {
                let mut gamma_shape = vec![1; shape.len()];
                gamma_shape[*axis] = shape[*axis];
                let gamma = Tensor::from_shape(&gamma_shape, &fill(1, shape[*axis]))?;
                let beta = Tensor::from_shape(&gamma_shape, &fill(2, shape[*axis]))?;
                let gamma = model.add_const("gamma", gamma)?;
                let beta = model.add_const("beta", beta)?;
                y = model.wire_node("scale", mul(), &[y, gamma])?[0];
                y = model.wire_node("shift", add(), &[y, beta])?[0];
            }
            model.select_output_outlets(&[y])?;
            let len = shape.iter().product();
            gpu_vs_cpu(model, Tensor::from_shape(shape, &fill(4, len))?)
                .with_context(|| format!("shape {shape:?} axis {axis} affine {affine}"))?;
        }
        Ok(())
    }

    /// A silu after LayerNorm fuses into its store, on the four-wide path
    /// (normalized axis last, a multiple of four) and on the scalar one.
    #[test]
    fn layer_norm_unary_fuses() -> TractResult<()> {
        use tract_core::ops::nn::LayerNorm;
        use tract_core::ops::nn::silu::silu;
        for axis in [2, 1] {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([2, 77, 48]))?;
            let op = LayerNorm { axis, eps: rctensor0(1e-5f32) };
            let y = model.wire_node("layer_norm", op, &[x])?[0];
            let y = model.wire_node("silu", silu(), &[y])?[0];
            model.select_output_outlets(&[y])?;
            let translated = transformed(model.clone())?;
            crate::ensure_wgpu_coverage(&translated)?;
            let norms: Vec<_> = translated
                .nodes()
                .iter()
                .filter_map(|n| n.op_as::<crate::ops::layer_norm::WgpuLayerNorm>())
                .collect();
            ensure!(norms.len() == 1);
            let epi = &norms[0].epilogue;
            ensure!(epi == &[ChainStep::Unary("silu".into())], "expected fused silu, got {epi:?}");
            let input = Tensor::from_shape(&[2, 77, 48], &fill(3, 2 * 77 * 48))?;
            gpu_vs_cpu(model, input).with_context(|| format!("axis {axis}"))?;
        }
        Ok(())
    }
}
