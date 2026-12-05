use tract_core::internal::*;
use tract_core::ops::cnn::{MaxPool, OptMaxPool, OptSumPool, PoolSpec, SumPool};
use tract_gpu::ops::pool::{GpuPool, PoolGeometry2d, PoolKind};
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, ModuleKind, PipelineKey, ShaderDtype, WORKGROUP,
    keys_for, pack_u32s, preamble,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::with_wgpu_queue;

pub fn all_pipeline_keys(shader_f16: bool) -> Vec<PipelineKey> {
    keys_for(
        ModuleKind::Pool,
        &["max_pool_2d", "sum_pool_2d", "global_avg_pool_2d", "global_max_pool_2d"],
        shader_f16,
    )
}

/// f16/f32 pools over one or two spatial axes with a static shape, in any data format, with or
/// without a batch axis.
pub fn wgpu_pool_supported(pool_spec: &PoolSpec, fact: &TypedFact) -> bool {
    matches!(fact.datum_type, DatumType::F16 | DatumType::F32)
        && matches!(pool_spec.kernel_shape.len(), 1 | 2)
        && fact.shape.as_concrete().is_some()
}

pub fn wgpu_pool_dispatch(
    pool_spec: &PoolSpec,
    kind: PoolKind,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let g = PoolGeometry2d::new(pool_spec, input.shape(), output.shape())?
            .context("wgpu pool is 1D or 2D")?;
        let (count_include_pad, normalize) = match kind {
            PoolKind::Max => (0u32, 0u32),
            PoolKind::Sum { count_include_pad, normalize } => {
                (count_include_pad as u32, normalize as u32)
            }
        };
        let global = g.is_global();
        let global_average = matches!(kind, PoolKind::Sum { normalize: true, .. }) && global;
        let global_max = matches!(kind, PoolKind::Max)
            && global
            && std::env::var("TRACT_DISABLE_WGPU_GLOBAL_MAX_POOL").is_err();
        let nchw_vec4 = (global_average || global_max)
            && !g.channels_last
            && (g.ih * g.iw).is_multiple_of(4)
            && element_offset(input, 0).is_multiple_of(4)
            && std::env::var("TRACT_DISABLE_WGPU_POOL_VEC4").is_err();
        let stem = if global_average && nchw_vec4 {
            "global_avg_pool_2d_v4"
        } else if global_average {
            "global_avg_pool_2d"
        } else if global_max && nchw_vec4 {
            "global_max_pool_2d_v4"
        } else if global_max {
            "global_max_pool_2d"
        } else {
            match kind {
                PoolKind::Max => "max_pool_2d",
                PoolKind::Sum { .. } => "sum_pool_2d",
            }
        };
        let pipeline = if stem.ends_with("_v4") {
            q.context().chain_pipeline(
                (stem, dt),
                LayoutKind::Unary,
                EntryPoint::typed(stem, dt),
                || global_pool_v4_wgsl(dt, global_average),
            )?
        } else {
            q.context().pipeline(PipelineKey {
                module: ModuleKey { kind: ModuleKind::Pool, dtype: dt },
                entry: EntryPoint::typed(stem, dt),
            })?
        };
        let nelem = (g.n * g.oh * g.ow * g.c) as u64;
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let params = pack_u32s(&[
            element_offset(input, 0) as u32,
            element_offset(output, 0) as u32,
            g.n as u32,
            g.ih as u32,
            g.iw as u32,
            g.c as u32,
            g.oh as u32,
            g.ow as u32,
            g.kh as u32,
            g.kw as u32,
            g.stride_h as u32,
            g.stride_w as u32,
            g.pad_h as u32,
            g.pad_w as u32,
            g.dil_h as u32,
            g.dil_w as u32,
            count_include_pad,
            normalize,
            g.channels_last as u32,
            0,
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        if global_average || global_max {
            q.dispatch_grid("pool_global", &pipeline, &bg, dyn_off, [(g.n * g.c) as u32, 1, 1])
        } else {
            q.dispatch("pool", &pipeline, &bg, dyn_off, nelem)
        }
    })
}

fn try_make_wgpu_pool(
    source: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<Box<dyn TypedOp>>> {
    let facts = source.node_input_facts(node.id)?;
    rule_if_some!(op = GpuPool::from_core(node.op.as_ref(), "Wgpu", wgpu_pool_dispatch));
    rule_if!(wgpu_pool_supported(&op.pool_spec, facts[0]));
    Ok(Some(Box::new(op)))
}

crate::register_wgpu_op!(MaxPool, |source, node, _op| try_make_wgpu_pool(source, node));
crate::register_wgpu_op!(SumPool, |source, node, _op| try_make_wgpu_pool(source, node));
crate::register_wgpu_op!(OptMaxPool, |source, node, _op| try_make_wgpu_pool(source, node));
crate::register_wgpu_op!(OptSumPool, |source, node, _op| try_make_wgpu_pool(source, node));

/// Referenced from the transform so the registrations above survive linking.
pub fn link_translators() {}

/// NCHW global pool with four contiguous spatial loads a thread.
fn global_pool_v4_wgsl(dt: ShaderDtype, average: bool) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let name = if average { "global_avg_pool_2d_v4" } else { "global_max_pool_2d_v4" };
    let neg_inf = match dt {
        ShaderDtype::F32 => "-3.402823e+38",
        ShaderDtype::F16 => "-65504.0",
    };
    let (init, combine, tree, finish) = if average {
        (
            "0.0",
            "acc += v.x + v.y + v.z + v.w;",
            "pool_scratch[local.x] += pool_scratch[local.x + stride];",
            "outp[params.off_out + oidx] = {t}(pool_scratch[0] / f32(spatial));",
        )
    } else {
        (
            neg_inf,
            "acc = max(acc, max(max(v.x, v.y), max(v.z, v.w)));",
            "pool_scratch[local.x] = max(pool_scratch[local.x], pool_scratch[local.x + stride]);",
            "outp[params.off_out + oidx] = {t}(pool_scratch[0]);",
        )
    };
    let finish = finish.replace("{t}", t);
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    n: i32,
    ih: i32,
    iw: i32,
    c: i32,
    oh: i32,
    ow: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_h: i32,
    pad_w: i32,
    dil_h: i32,
    dil_w: i32,
    count_include_pad: i32,
    normalize: i32,
    channels_last: i32,
    _p0: i32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> pool_scratch: array<f32, {WORKGROUP}>;

@compute @workgroup_size({WORKGROUP})
fn {name}_{suf}(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>
) {{
    let nc = i32(group.x);
    if (nc >= params.n * params.c) {{ return; }}
    let c = nc % params.c;
    let n = nc / params.c;
    let spatial = params.ih * params.iw;
    let base = params.off_in + u32(((n * params.c + c) * params.ih) * params.iw);
    var acc = {init};
    for (var i = i32(local.x); i < spatial / 4; i += {WORKGROUP}) {{
        let p = base + u32(i) * 4u;
        let v = vec4<f32>(f32(inp[p]), f32(inp[p + 1u]), f32(inp[p + 2u]), f32(inp[p + 3u]));
        {combine}
    }}
    pool_scratch[local.x] = acc;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (local.x < stride) {{
            {tree}
        }}
        workgroupBarrier();
    }}
    if (local.x == 0u) {{
        let oidx = u32(((n * params.c + c) * params.oh) * params.ow);
        {finish}
    }}
}}
"#
    ));
    s
}

pub(crate) fn pool_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let neg_inf = match dt {
        ShaderDtype::F32 => "f32(-3.402823e+38)",
        ShaderDtype::F16 => "f16(-65504.0)",
    };
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    n: i32,
    ih: i32,
    iw: i32,
    c: i32,
    oh: i32,
    ow: i32,
    kh: i32,
    kw: i32,
    stride_h: i32,
    stride_w: i32,
    pad_h: i32,
    pad_w: i32,
    dil_h: i32,
    dil_w: i32,
    count_include_pad: i32,
    normalize: i32,
    channels_last: i32,
    _p0: i32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> pool_scratch: array<f32, {WORKGROUP}>;

fn in_idx_nhwc(n: i32, h: i32, w: i32, c: i32) -> u32 {{
    return u32(((n * params.ih + h) * params.iw + w) * params.c + c);
}}
fn in_idx_nchw(n: i32, c: i32, h: i32, w: i32) -> u32 {{
    return u32(((n * params.c + c) * params.ih + h) * params.iw + w);
}}
fn out_idx_nhwc(n: i32, h: i32, w: i32, c: i32) -> u32 {{
    return u32(((n * params.oh + h) * params.ow + w) * params.c + c);
}}
fn out_idx_nchw(n: i32, c: i32, h: i32, w: i32) -> u32 {{
    return u32(((n * params.c + c) * params.oh + h) * params.ow + w);
}}

@compute @workgroup_size({WORKGROUP})
fn global_avg_pool_2d_{suf}(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>
) {{
    let nc = i32(group.x);
    if (nc >= params.n * params.c) {{ return; }}
    let c = nc % params.c;
    let n = nc / params.c;
    let spatial = params.ih * params.iw;
    var acc = 0.0;
    for (var i = i32(local.x); i < spatial; i += {WORKGROUP}) {{
        let h = i / params.iw;
        let w = i - h * params.iw;
        var idx: u32;
        if (params.channels_last != 0) {{
            idx = in_idx_nhwc(n, h, w, c);
        }} else {{
            idx = in_idx_nchw(n, c, h, w);
        }}
        acc += f32(inp[params.off_in + idx]);
    }}
    pool_scratch[local.x] = acc;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (local.x < stride) {{
            pool_scratch[local.x] += pool_scratch[local.x + stride];
        }}
        workgroupBarrier();
    }}
    if (local.x == 0u) {{
        var oidx: u32;
        if (params.channels_last != 0) {{
            oidx = out_idx_nhwc(n, 0, 0, c);
        }} else {{
            oidx = out_idx_nchw(n, c, 0, 0);
        }}
        outp[params.off_out + oidx] = {t}(pool_scratch[0] / f32(spatial));
    }}
}}

@compute @workgroup_size({WORKGROUP})
fn global_max_pool_2d_{suf}(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>
) {{
    let nc = i32(group.x);
    if (nc >= params.n * params.c) {{ return; }}
    let c = nc % params.c;
    let n = nc / params.c;
    let spatial = params.ih * params.iw;
    var best = {neg_inf};
    for (var i = i32(local.x); i < spatial; i += {WORKGROUP}) {{
        let h = i / params.iw;
        let w = i - h * params.iw;
        var idx: u32;
        if (params.channels_last != 0) {{
            idx = in_idx_nhwc(n, h, w, c);
        }} else {{
            idx = in_idx_nchw(n, c, h, w);
        }}
        best = max(best, inp[params.off_in + idx]);
    }}
    pool_scratch[local.x] = f32(best);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {{
        if (local.x < stride) {{
            pool_scratch[local.x] = max(pool_scratch[local.x], pool_scratch[local.x + stride]);
        }}
        workgroupBarrier();
    }}
    if (local.x == 0u) {{
        var oidx: u32;
        if (params.channels_last != 0) {{
            oidx = out_idx_nhwc(n, 0, 0, c);
        }} else {{
            oidx = out_idx_nchw(n, c, 0, 0);
        }}
        outp[params.off_out + oidx] = {t}(pool_scratch[0]);
    }}
}}

@compute @workgroup_size({WORKGROUP})
fn max_pool_2d_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = i32(gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x);
    let nout = params.n * params.oh * params.ow * params.c;
    if (i >= nout) {{ return; }}
    var rest = i;
    let c = rest % params.c; rest = rest / params.c;
    let ow = rest % params.ow; rest = rest / params.ow;
    let oh = rest % params.oh;
    let n = rest / params.oh;
    let h0 = oh * params.stride_h - params.pad_h;
    let w0 = ow * params.stride_w - params.pad_w;
    var best = {neg_inf};
    for (var kh = 0; kh < params.kh; kh++) {{
        let ih = h0 + kh * params.dil_h;
        if (ih < 0 || ih >= params.ih) {{ continue; }}
        for (var kw = 0; kw < params.kw; kw++) {{
            let iw = w0 + kw * params.dil_w;
            if (iw < 0 || iw >= params.iw) {{ continue; }}
            var idx: u32;
            if (params.channels_last != 0) {{
                idx = in_idx_nhwc(n, ih, iw, c);
            }} else {{
                idx = in_idx_nchw(n, c, ih, iw);
            }}
            best = max(best, inp[params.off_in + idx]);
        }}
    }}
    var oidx: u32;
    if (params.channels_last != 0) {{
        oidx = out_idx_nhwc(n, oh, ow, c);
    }} else {{
        oidx = out_idx_nchw(n, c, oh, ow);
    }}
    outp[params.off_out + oidx] = best;
}}

@compute @workgroup_size({WORKGROUP})
fn sum_pool_2d_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = i32(gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x);
    let nout = params.n * params.oh * params.ow * params.c;
    if (i >= nout) {{ return; }}
    var rest = i;
    let c = rest % params.c; rest = rest / params.c;
    let ow = rest % params.ow; rest = rest / params.ow;
    let oh = rest % params.oh;
    let n = rest / params.oh;
    let h0 = oh * params.stride_h - params.pad_h;
    let w0 = ow * params.stride_w - params.pad_w;
    var acc = 0.0;
    var count = 0;
    for (var kh = 0; kh < params.kh; kh++) {{
        let ih = h0 + kh * params.dil_h;
        if (ih < 0 || ih >= params.ih) {{ continue; }}
        for (var kw = 0; kw < params.kw; kw++) {{
            let iw = w0 + kw * params.dil_w;
            if (iw < 0 || iw >= params.iw) {{ continue; }}
            var idx: u32;
            if (params.channels_last != 0) {{
                idx = in_idx_nhwc(n, ih, iw, c);
            }} else {{
                idx = in_idx_nchw(n, c, ih, iw);
            }}
            acc += f32(inp[params.off_in + idx]);
            count += 1;
        }}
    }}
    if (params.normalize != 0) {{
        var denom = count;
        if (params.count_include_pad != 0) {{
            denom = params.kh * params.kw;
        }}
        if (denom > 0) {{
            acc = acc / f32(denom);
        }}
    }}
    var oidx: u32;
    if (params.channels_last != 0) {{
        oidx = out_idx_nhwc(n, oh, ow, c);
    }} else {{
        oidx = out_idx_nchw(n, c, oh, ow);
    }}
    outp[params.off_out + oidx] = {t}(acc);
}}
"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;

    use crate::test_utils::{fill, gpu_vs_cpu, transformed};

    /// Max and average pools in every data format, with and without a batch axis, over one and
    /// two spatial axes: each must run on the device and match the CPU.
    #[test]
    fn pools_in_every_layout_run_on_device() -> TractResult<()> {
        use tract_core::ops::cnn::{MaxPool, PaddingSpec, PoolSpec, SumPool};
        use tract_core::ops::nn::DataFormat;
        let c = 5;
        for format in [DataFormat::NCHW, DataFormat::NHWC, DataFormat::CHW, DataFormat::HWC] {
            for hw in [vec![9usize, 11], vec![13]] {
                let rank = hw.len();
                let spec = PoolSpec::new(
                    format,
                    tvec![3; rank],
                    PaddingSpec::SameUpper,
                    None,
                    Some(tvec![2; rank]),
                    c,
                    c,
                );
                let shape = format.from_n_c_hw(2, c, &*hw)?.shape;
                for max in [true, false] {
                    let op: Box<dyn TypedOp> = if max {
                        Box::new(MaxPool::new(spec.clone(), None))
                    } else {
                        Box::new(SumPool::new(spec.clone(), false, true))
                    };
                    let case = format!("{format:?} {hw:?} max={max}");
                    let mut model = TypedModel::default();
                    let x = model.add_source("x", f32::fact(&*shape))?;
                    let y = model.wire_node("pool", op, &[x])?[0];
                    model.select_output_outlets(&[y])?;
                    let translated = transformed(model.clone())?;
                    ensure!(
                        translated
                            .nodes()
                            .iter()
                            .any(|n| n.op.name().ends_with("Pool")
                                && n.op.name().starts_with("Wgpu")),
                        "{case}: the pool did not reach the device"
                    );
                    let len = shape.iter().product();
                    gpu_vs_cpu(model, Tensor::from_shape(&shape, &fill(5, len))?)
                        .with_context(|| case.clone())?;
                }
            }
        }
        Ok(())
    }

    /// Squeeze/excitation blocks use full-spatial average pools. The WGPU path
    /// reduces each channel across a workgroup instead of making one invocation
    /// walk the complete image serially.
    #[test]
    fn global_average_pool_matches_cpu() -> TractResult<()> {
        use tract_core::ops::cnn::{PaddingSpec, PoolSpec, SumPool};
        use tract_core::ops::nn::DataFormat;
        for (n, c, h, w) in [(1usize, 16usize, 64usize, 64usize), (2, 3, 7, 11)] {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([n, c, h, w]))?;
            let pool = SumPool {
                pool_spec: PoolSpec {
                    data_format: DataFormat::NCHW,
                    kernel_shape: tvec![h, w],
                    padding: PaddingSpec::Valid,
                    dilations: None,
                    strides: Some(tvec![h, w]),
                    input_channels: c,
                    output_channels: c,
                },
                count_include_pad: true,
                normalize: true,
            };
            let y = model.wire_node("global-average", pool, &[x])?[0];
            model.select_output_outlets(&[y])?;
            gpu_vs_cpu(model, Tensor::from_shape(&[n, c, h, w], &fill(17, n * c * h * w))?)
                .with_context(|| format!("n{n} c{c} {h}x{w}"))?;
        }
        Ok(())
    }

    #[test]
    fn global_max_pool_matches_cpu() -> TractResult<()> {
        use tract_core::ops::cnn::{MaxPool, PaddingSpec, PoolSpec};
        use tract_core::ops::nn::DataFormat;
        for (n, c, h, w) in [(1usize, 32usize, 56usize, 56usize), (2, 8, 16, 16), (1, 5, 7, 9)] {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact([n, c, h, w]))?;
            let pool = MaxPool {
                pool_spec: PoolSpec {
                    data_format: DataFormat::NCHW,
                    kernel_shape: tvec![h, w],
                    padding: PaddingSpec::Valid,
                    dilations: None,
                    strides: Some(tvec![h, w]),
                    input_channels: c,
                    output_channels: c,
                },
                with_index_outputs: None,
            };
            let y = model.wire_node("global-max", pool, &[x])?[0];
            model.select_output_outlets(&[y])?;
            gpu_vs_cpu(model, Tensor::from_shape(&[n, c, h, w], &fill(11, n * c * h * w))?)
                .with_context(|| format!("n{n} c{c} {h}x{w}"))?;
        }
        Ok(())
    }

    #[test]
    fn profile_global_pool() -> TractResult<()> {
        use tract_core::ops::cnn::{MaxPool, PaddingSpec, PoolSpec, SumPool};
        use tract_core::ops::nn::DataFormat;

        crate::wgpu_context();
        let (n, c, h, w) = (1usize, 64usize, 56usize, 56usize);
        let shape = [n, c, h, w];
        let input = Tensor::from_shape(&shape, &fill(7, n * c * h * w))?;
        let make = |max: bool| -> TractResult<_> {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact(shape))?;
            let op: Box<dyn TypedOp> = if max {
                Box::new(MaxPool {
                    pool_spec: PoolSpec {
                        data_format: DataFormat::NCHW,
                        kernel_shape: tvec![h, w],
                        padding: PaddingSpec::Valid,
                        dilations: None,
                        strides: Some(tvec![h, w]),
                        input_channels: c,
                        output_channels: c,
                    },
                    with_index_outputs: None,
                })
            } else {
                Box::new(SumPool {
                    pool_spec: PoolSpec {
                        data_format: DataFormat::NCHW,
                        kernel_shape: tvec![h, w],
                        padding: PaddingSpec::Valid,
                        dilations: None,
                        strides: Some(tvec![h, w]),
                        input_channels: c,
                        output_channels: c,
                    },
                    count_include_pad: true,
                    normalize: true,
                })
            };
            let y = model.wire_node("pool", op, &[x])?[0];
            model.select_output_outlets(&[y])?;
            let rt = tract_core::runtime::runtime_for_name("wgpu")?.unwrap();
            Ok(rt.prepare(model)?)
        };
        let avg = make(false)?;
        let maxp = make(true)?;
        let iters = 16u32;
        for run in [&avg, &maxp] {
            for _ in 0..2 {
                let _ = run.run(tvec!(input.clone().into()))?;
            }
        }
        let (_r, profile) = crate::with_wgpu_queue(|q| {
            q.profile(|| {
                for _ in 0..iters {
                    let _ = avg.run(tvec!(input.clone().into()))?;
                    let _ = maxp.run(tvec!(input.clone().into()))?;
                }
                Ok(())
            })
        })?;
        let mut lines = vec![format!("timestamps shape={shape:?} iters={iters}")];
        for (label, time) in &profile {
            let us = time.nanos / time.calls.max(1) as f64 / 1_000.0;
            lines.push(format!("{label}: {us:.1} us/call calls={}", time.calls));
        }
        std::fs::write("/tmp/wgpu-global-pool.txt", lines.join("\n")).unwrap();
        Ok(())
    }
}
