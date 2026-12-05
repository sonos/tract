use tract_core::internal::*;
use tract_core::ops::nn::SoftmaxKind;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, ModuleKind, PipelineKey, ShaderDtype, WORKGROUP,
    Width, keys_for, pack_u32s, preamble,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{register_wgpu_op, with_wgpu_queue};

const ROW_WG: u32 = 256;
const ROW_MIN_K: usize = 128;

pub fn all_pipeline_keys(shader_f16: bool) -> Vec<PipelineKey> {
    keys_for(ModuleKind::Softmax, &["softmax", "softmax_rows", "softmax_strided"], shader_f16)
}

fn reshape_to_rank_3(shape: &[usize], axis: usize) -> [usize; 3] {
    let outer: usize = shape[..axis].iter().product();
    let k = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    [outer.max(1), k, inner.max(1)]
}

pub fn wgpu_softmax_dispatch(
    input: &DeviceTensor,
    axis: usize,
    kind: SoftmaxKind,
    output: &DeviceTensor,
) -> TractResult<()> {
    softmax_dispatch(input, axis, kind, output, None)
}

fn softmax_dispatch(
    input: &DeviceTensor,
    axis: usize,
    kind: SoftmaxKind,
    output: &DeviceTensor,
    force_wide: Option<bool>,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        ensure!(output.shape() == input.shape());
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let nd3 = reshape_to_rank_3(input.shape(), axis);
        let n = (nd3[0] * nd3[2]) as u64;
        if n == 0 || nd3[1] == 0 {
            return Ok(());
        }
        let off_in = element_offset(input, 0);
        let off_out = element_offset(output, 0);
        let rows = nd3[2] == 1 && nd3[1] >= ROW_MIN_K;
        let strided = nd3[2] > 1
            && nd3[1] >= ROW_MIN_K
            && !crate::kernels::TRACT_DISABLE_WGPU_SOFTMAX_STRIDED.get();
        let aligned = nd3[2] == 1
            && nd3[1].is_multiple_of(4)
            && input.strides()[axis] == 1
            && output.strides()[axis] == 1
            && off_in.is_multiple_of(4)
            && off_out.is_multiple_of(4);
        let wide = force_wide.unwrap_or(aligned);
        if wide {
            ensure!(aligned, "vec4 softmax requires a contiguous 4-aligned axis");
        }
        let pipeline = if wide {
            let entry = if rows {
                EntryPoint::wide("softmax_rows", Width::Vec4, dt)
            } else {
                EntryPoint::wide("softmax", Width::Vec4, dt)
            };
            q.context().chain_pipeline(
                ("softmax_vec4", dt, rows),
                LayoutKind::Unary,
                entry,
                || softmax_vec4_wgsl(dt, rows),
            )?
        } else {
            let entry = if rows {
                "softmax_rows"
            } else if strided {
                "softmax_strided"
            } else {
                "softmax"
            };
            q.context().pipeline(PipelineKey {
                module: ModuleKey { kind: ModuleKind::Softmax, dtype: dt },
                entry: EntryPoint::typed(entry, dt),
            })?
        };
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let params = pack_u32s(&[
            off_in as u32,
            off_out as u32,
            nd3[0] as u32,
            nd3[1] as u32,
            nd3[2] as u32,
            (kind == SoftmaxKind::LogSoftmax) as u32,
            0,
            0,
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        if rows || strided {
            let x = n.min(GRID_LIMIT as u64) as u32;
            let y = n.div_ceil(GRID_LIMIT as u64) as u32;
            let label = if wide {
                "softmax_rows_v4"
            } else if strided {
                "softmax_strided"
            } else {
                "softmax_rows"
            };
            q.dispatch_grid(label, &pipeline, &bg, dyn_off, [x, y, 1])
        } else {
            let label = if wide { "softmax_v4" } else { "softmax" };
            q.dispatch(label, &pipeline, &bg, dyn_off, n)
        }
    })
}

register_wgpu_op!(tract_core::ops::nn::Softmax, |source, node, op| {
    rule_if!(matches!(
        source.node_input_facts(node.id)?[0].datum_type,
        DatumType::F32 | DatumType::F16
    ));
    rule_if!(op.quant_output_dt.is_none());
    rule_if!(op.axes.len() == 1);
    Ok(Some(Box::new(tract_gpu::ops::softmax::GpuSoftmax::from_tract_core(
        op,
        "Wgpu",
        wgpu_softmax_dispatch,
    )?)))
});

pub(crate) fn softmax_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    outer: u32,
    k: u32,
    inner: u32,
    log_out: u32,
    _p1: u32,
    _p2: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WORKGROUP})
fn softmax_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var m = f32(inp[params.off_in + (o * params.k) * params.inner + r]);
    for (var k = 1u; k < params.k; k++) {{
        m = max(m, f32(inp[params.off_in + (o * params.k + k) * params.inner + r]));
    }}
    var sum = 0.0;
    for (var k = 0u; k < params.k; k++) {{
        sum += exp(f32(inp[params.off_in + (o * params.k + k) * params.inner + r]) - m);
    }}
    let inv = 1.0 / sum;
    let shift = m + log(sum);
    for (var k = 0u; k < params.k; k++) {{
        let x = f32(inp[params.off_in + (o * params.k + k) * params.inner + r]);
        var y = exp(x - m) * inv;
        if (params.log_out != 0u) {{ y = x - shift; }}
        outp[params.off_out + (o * params.k + k) * params.inner + r] = {t}(y);
    }}
}}

var<workgroup> part_max: array<f32, {ROW_WG}>;
var<workgroup> part_sum: array<f32, {ROW_WG}>;

fn is_neg_inf(v: f32) -> bool {{ return bitcast<u32>(v) == 0xff800000u; }}

// A running exp-sum taken from its max `m_from` to `m_to`. A sum that has only seen -inf holds
// nothing: exp(-inf - -inf) would be NaN.
fn rescaled(s: f32, m_from: f32, m_to: f32) -> f32 {{
    if (is_neg_inf(m_from)) {{ return 0.0; }}
    return s * exp(m_from - m_to);
}}

@compute @workgroup_size({ROW_WG})
fn softmax_rows_{suf}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let row = wid.y * {GRID_LIMIT}u + wid.x;
    if (row >= params.outer) {{ return; }}
    let src = params.off_in + row * params.k;
    let dst = params.off_out + row * params.k;
    // A constant -inf is a WGSL shader-creation error in Tint (Chrome); build it at runtime.
    var neg_inf_bits = 0xff800000u;
    var m = bitcast<f32>(neg_inf_bits);
    var s = 0.0;
    for (var i = lid.x; i < params.k; i += {ROW_WG}u) {{
        let x = f32(inp[src + i]);
        if (x > m) {{ s = rescaled(s, m, x); m = x; }}
        if (!is_neg_inf(m)) {{ s += exp(x - m); }}
    }}
    part_max[lid.x] = m;
    part_sum[lid.x] = s;
    for (var stride = {ROW_WG}u / 2u; stride > 0u; stride /= 2u) {{
        workgroupBarrier();
        if (lid.x < stride) {{
            let m0 = part_max[lid.x];
            let m1 = part_max[lid.x + stride];
            let mm = max(m0, m1);
            part_sum[lid.x] = rescaled(part_sum[lid.x], m0, mm) + rescaled(part_sum[lid.x + stride], m1, mm);
            part_max[lid.x] = mm;
        }}
    }}
    workgroupBarrier();
    let mx = part_max[0];
    let sum = part_sum[0];
    let inv = 1.0 / sum;
    let shift = mx + log(sum);
    for (var i = lid.x; i < params.k; i += {ROW_WG}u) {{
        let x = f32(inp[src + i]);
        var y = exp(x - mx) * inv;
        if (params.log_out != 0u) {{ y = x - shift; }}
        outp[dst + i] = {t}(y);
    }}
}}

@compute @workgroup_size({ROW_WG})
fn softmax_strided_{suf}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let line = wid.y * {GRID_LIMIT}u + wid.x;
    let n = params.outer * params.inner;
    if (line >= n) {{ return; }}
    let o = line / params.inner;
    let r = line % params.inner;
    let src = params.off_in + o * params.k * params.inner + r;
    let dst = params.off_out + o * params.k * params.inner + r;
    var neg_inf_bits = 0xff800000u;
    var m = bitcast<f32>(neg_inf_bits);
    var s = 0.0;
    for (var i = lid.x; i < params.k; i += {ROW_WG}u) {{
        let x = f32(inp[src + i * params.inner]);
        if (x > m) {{ s = rescaled(s, m, x); m = x; }}
        if (!is_neg_inf(m)) {{ s += exp(x - m); }}
    }}
    part_max[lid.x] = m;
    part_sum[lid.x] = s;
    for (var stride = {ROW_WG}u / 2u; stride > 0u; stride /= 2u) {{
        workgroupBarrier();
        if (lid.x < stride) {{
            let m0 = part_max[lid.x];
            let m1 = part_max[lid.x + stride];
            let mm = max(m0, m1);
            part_sum[lid.x] = rescaled(part_sum[lid.x], m0, mm) + rescaled(part_sum[lid.x + stride], m1, mm);
            part_max[lid.x] = mm;
        }}
    }}
    workgroupBarrier();
    let mx = part_max[0];
    let sum = part_sum[0];
    let inv = 1.0 / sum;
    let shift = mx + log(sum);
    for (var i = lid.x; i < params.k; i += {ROW_WG}u) {{
        let x = f32(inp[src + i * params.inner]);
        var y = exp(x - mx) * inv;
        if (params.log_out != 0u) {{ y = x - shift; }}
        outp[dst + i * params.inner] = {t}(y);
    }}
}}
"#
    ));
    s
}

/// Softmax over a contiguous axis (`inner == 1`, stride 1) with `k` and both
/// element offsets multiples of four. Loads and stores `vec4`. `rows` is the
/// workgroup reduction used for `k >= ROW_MIN_K`; otherwise one thread walks
/// the row in three passes. Values are accumulated in f32. `-inf` contributes
/// nothing to the sum, and a row of only `-inf` stays NaN.
fn softmax_vec4_wgsl(dt: ShaderDtype, rows: bool) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    let entry = if rows { format!("softmax_rows_v4_{suf}") } else { format!("softmax_v4_{suf}") };
    let body = if rows {
        format!(
            r#"var<workgroup> part_max: array<f32, {ROW_WG}>;
var<workgroup> part_sum: array<f32, {ROW_WG}>;

fn is_neg_inf(v: f32) -> bool {{ return bitcast<u32>(v) == 0xff800000u; }}

fn rescaled(s: f32, m_from: f32, m_to: f32) -> f32 {{
    if (is_neg_inf(m_from)) {{ return 0.0; }}
    return s * exp(m_from - m_to);
}}

fn absorb(m: f32, s: f32, x: f32) -> vec2<f32> {{
    var mm = m;
    var ss = s;
    if (x > mm) {{
        ss = rescaled(ss, mm, x);
        mm = x;
    }}
    if (!is_neg_inf(mm)) {{ ss += exp(x - mm); }}
    return vec2<f32>(mm, ss);
}}

@compute @workgroup_size({ROW_WG})
fn {entry}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let row = wid.y * {GRID_LIMIT}u + wid.x;
    if (row >= params.outer) {{ return; }}
    let src = (params.off_in + row * params.k) / 4u;
    let dst = (params.off_out + row * params.k) / 4u;
    let k4 = params.k / 4u;
    // A constant -inf is a WGSL shader-creation error in Tint (Chrome); build it at runtime.
    var neg_inf_bits = 0xff800000u;
    var m = bitcast<f32>(neg_inf_bits);
    var s = 0.0;
    for (var i = lid.x; i < k4; i += {ROW_WG}u) {{
        let v = vec4<f32>(inp[src + i]);
        var ms = absorb(m, s, v.x);
        ms = absorb(ms.x, ms.y, v.y);
        ms = absorb(ms.x, ms.y, v.z);
        ms = absorb(ms.x, ms.y, v.w);
        m = ms.x;
        s = ms.y;
    }}
    part_max[lid.x] = m;
    part_sum[lid.x] = s;
    for (var stride = {ROW_WG}u / 2u; stride > 0u; stride /= 2u) {{
        workgroupBarrier();
        if (lid.x < stride) {{
            let m0 = part_max[lid.x];
            let m1 = part_max[lid.x + stride];
            let mm = max(m0, m1);
            part_sum[lid.x] = rescaled(part_sum[lid.x], m0, mm) + rescaled(part_sum[lid.x + stride], m1, mm);
            part_max[lid.x] = mm;
        }}
    }}
    workgroupBarrier();
    let mx = part_max[0];
    let sum = part_sum[0];
    let inv = 1.0 / sum;
    let shift = mx + log(sum);
    for (var i = lid.x; i < k4; i += {ROW_WG}u) {{
        let x = vec4<f32>(inp[src + i]);
        var y = exp(x - vec4<f32>(mx)) * inv;
        if (params.log_out != 0u) {{ y = x - vec4<f32>(shift); }}
        outp[dst + i] = vec4<{t}>(y);
    }}
}}
"#
        )
    } else {
        format!(
            r#"@compute @workgroup_size({WORKGROUP})
fn {entry}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    let base = (params.off_in + (o * params.k) * params.inner + r) / 4u;
    let dst = (params.off_out + (o * params.k) * params.inner + r) / 4u;
    let k4 = params.k / 4u;
    let v0 = vec4<f32>(inp[base]);
    var m = v0.x;
    m = max(m, v0.y);
    m = max(m, v0.z);
    m = max(m, v0.w);
    for (var q = 1u; q < k4; q++) {{
        let v = vec4<f32>(inp[base + q]);
        m = max(m, max(max(v.x, v.y), max(v.z, v.w)));
    }}
    var sum = 0.0;
    for (var q = 0u; q < k4; q++) {{
        let v = vec4<f32>(inp[base + q]);
        sum += exp(v.x - m) + exp(v.y - m) + exp(v.z - m) + exp(v.w - m);
    }}
    let inv = 1.0 / sum;
    let shift = m + log(sum);
    for (var q = 0u; q < k4; q++) {{
        let x = vec4<f32>(inp[base + q]);
        var y = exp(x - vec4<f32>(m)) * inv;
        if (params.log_out != 0u) {{ y = x - vec4<f32>(shift); }}
        outp[dst + q] = vec4<{t}>(y);
    }}
}}
"#
        )
    };
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    outer: u32,
    k: u32,
    inner: u32,
    log_out: u32,
    _p1: u32,
    _p2: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<vec4<{t}>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<{t}>>;
@group(0) @binding(2) var<uniform> params: Params;

{body}"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;

    use crate::test_utils::{fill, gpu_vs_cpu};

    #[test]
    fn softmax_strided_matches_cpu() -> TractResult<()> {
        use tract_core::ops::nn::{Softmax, SoftmaxKind};
        for shape in [[2usize, 256, 8], [1, 512, 16], [4, 128, 4]] {
            let mut model = TypedModel::default();
            let a = model.add_source("a", f32::fact(shape))?;
            let y = model.wire_node(
                "sm",
                Softmax { axes: tvec![1], quant_output_dt: None, kind: SoftmaxKind::Softmax },
                &[a],
            )?[0];
            model.select_output_outlets(&[y])?;
            let n: usize = shape.iter().product();
            gpu_vs_cpu(model, Tensor::from_shape(&shape, &fill(7, n))?)?;
        }
        Ok(())
    }

    #[test]
    fn profile_softmax_strided() -> TractResult<()> {
        use tract_core::ops::nn::{Softmax, SoftmaxKind};

        crate::wgpu_context();
        let shape = [32usize, 1024, 16];
        let mut model = TypedModel::default();
        let a = model.add_source("a", f32::fact(shape))?;
        let y = model.wire_node(
            "sm",
            Softmax { axes: tvec![1], quant_output_dt: None, kind: SoftmaxKind::Softmax },
            &[a],
        )?[0];
        model.select_output_outlets(&[y])?;
        let rt = tract_core::runtime::runtime_for_name("wgpu")?.unwrap();
        let runnable = rt.prepare(model)?;
        let input = Tensor::from_shape(&shape, &fill(3, shape.iter().product()))?;
        let iters = 16u32;
        for _ in 0..2 {
            let _ = runnable.run(tvec!(input.clone().into()))?;
        }
        let (_r, profile) = crate::with_wgpu_queue(|q| {
            q.profile(|| {
                for _ in 0..iters {
                    let _ = runnable.run(tvec!(input.clone().into()))?;
                }
                Ok(())
            })
        })?;
        let mut lines = vec![format!("timestamps shape={shape:?} iters={iters}")];
        for (label, time) in &profile {
            let us = time.nanos / time.calls.max(1) as f64 / 1_000.0;
            lines.push(format!("{label}: {us:.1} us/call calls={}", time.calls));
        }
        std::fs::write("/tmp/wgpu-softmax-strided.txt", lines.join("\n")).unwrap();
        Ok(())
    }
}
