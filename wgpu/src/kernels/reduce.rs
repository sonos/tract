use tract_core::internal::*;
use tract_gpu::ops::reduce::Reducer;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, ModuleKind, PipelineKey, ShaderDtype, WORKGROUP,
    keys_for, op_in_set, pack_u32s, preamble,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::{register_wgpu_op, with_wgpu_queue};

/// The reducers the module has an entry point for, spelled as the WGSL names
/// them.
const REDUCE_OPS: &[&str] = &[
    "reduce_sum",
    "reduce_prod",
    "reduce_max",
    "reduce_min",
    "reduce_mean",
    "reduce_mean_of_squares",
];

pub fn all_pipeline_keys(shader_f16: bool) -> Vec<PipelineKey> {
    keys_for(ModuleKind::Reduce, REDUCE_OPS, shader_f16)
}

fn reshape_to_rank_3(shape: &[usize], axis: usize) -> [usize; 3] {
    let outer: usize = shape[..axis].iter().product();
    let k = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    [outer.max(1), k, inner.max(1)]
}

pub fn wgpu_reduce_launch(
    reducer: &Reducer,
    input: &DeviceTensor,
    axis: usize,
    output: &DeviceTensor,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        ensure!(output.datum_type() == input.datum_type());
        ensure!(output.shape()[axis] == 1);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        if reducer.is_logic() {
            bail!("tract-wgpu reduce has no bool path yet");
        }
        let name = op_in_set(REDUCE_OPS, &format!("reduce_{reducer}"))
            .with_context(|| format!("tract-wgpu has no reduce kernel for {reducer}"))?;
        let key = PipelineKey {
            module: ModuleKey { kind: ModuleKind::Reduce, dtype: dt },
            entry: EntryPoint::typed(name, dt),
        };
        let pipeline = q.context().pipeline(key)?;
        let nd3 = reshape_to_rank_3(input.shape(), axis);
        let n = (nd3[0] * nd3[2]) as u64;
        if n == 0 || nd3[1] == 0 {
            return Ok(());
        }
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let params = pack_u32s(&[
            element_offset(input, 0) as u32,
            element_offset(output, 0) as u32,
            nd3[0] as u32,
            nd3[1] as u32,
            nd3[2] as u32,
            0,
            0,
            0,
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        q.dispatch("reduce", &pipeline, &bg, dyn_off, n)
    })
}

/// Which reducer a trailing cooperative run implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceRunKind {
    Sum,
    Mean,
    Max,
    Min,
}

impl ReduceRunKind {
    fn from_reducer(r: tract_core::ops::nn::Reducer) -> Option<Self> {
        use tract_core::ops::nn::Reducer::*;
        match r {
            Sum => Some(Self::Sum),
            Mean => Some(Self::Mean),
            Max => Some(Self::Max),
            Min => Some(Self::Min),
            _ => None,
        }
    }

    fn entry_name(self) -> &'static str {
        match self {
            Self::Sum => "sum_run",
            Self::Mean => "mean_run",
            Self::Max => "max_run",
            Self::Min => "min_run",
        }
    }
}

/// Whether a floating point sum/max/min or mean covers a trailing run of axes
/// large enough for cooperative reduction. A sum may cover one trailing axis or
/// several; max, min and an f32 mean need several. An f32 mean is one
/// cooperative sum divided by the reduced length. An f16 mean is the rounded
/// two-pass kernel: exactly two axes and its height limit.
pub fn is_trailing_reduce_run(
    op: &tract_core::ops::nn::Reduce,
    shape: &[TDim],
    dt: DatumType,
) -> bool {
    use tract_core::ops::nn::Reducer;
    let Some(&first) = op.axes.first().filter(|&&axis| axis < shape.len()) else {
        return false;
    };
    if !op.axes.iter().copied().eq(first..shape.len()) {
        return false;
    }
    let k_ok = shape[first..]
        .iter()
        .product::<TDim>()
        .to_usize()
        .is_ok_and(|k| k >= SUM_RUN_WG as usize / 4);
    if !k_ok {
        return false;
    }
    match op.reducer {
        Reducer::Sum if dt.is_float() => true,
        Reducer::Max | Reducer::Min if dt.is_float() => op.axes.len() > 1,
        Reducer::Mean if dt == DatumType::F32 => {
            op.axes.len() > 1
                && !crate::kernels::TRACT_DISABLE_WGPU_MEAN_F32.get()
                && shape[..first].iter().product::<TDim>().to_usize().is_ok_and(|n| n <= 65535)
        }
        Reducer::Mean
            if dt == DatumType::F16
                && op.axes.len() == 2
                && shape[first].to_usize().is_ok_and(|rows| (1..=256).contains(&rows))
                && shape[..first].iter().product::<TDim>().to_usize().is_ok_and(|n| n <= 65535) =>
        {
            true
        }
        _ => false,
    }
}

/// One workgroup per output value, its threads striding over the reduced
/// values and meeting in workgroup memory.
pub fn wgpu_sum_run_launch(
    input: &DeviceTensor,
    first_axis: usize,
    kind: ReduceRunKind,
    output: &DeviceTensor,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let outer: usize = input.shape()[..first_axis].iter().product();
        let k: usize = input.shape()[first_axis..].iter().product();
        ensure!(outer <= 65535, "sum run over {outer} outputs exceeds one grid dimension");
        let layout = LayoutKind::Unary;
        let mean = kind == ReduceRunKind::Mean;
        let f32_mean = mean && dt == ShaderDtype::F32;
        let rounded_mean = mean && !f32_mean;
        let (width, height) = if rounded_mean {
            (input.shape()[first_axis + 1], input.shape()[first_axis])
        } else {
            (k, 0)
        };
        let offset = element_offset(input, 0);
        // Any four-aligned width keeps the same left-to-right f32 sum as the
        // scalar loop. The old shape list was the Longpipe maps this was timed
        // on; a 16-channel 72×128 pool was still on that scalar loop, one
        // workgroup per channel, and that was the slow global pool.
        let vec4 = mean
            && dt == ShaderDtype::F16
            && width.is_multiple_of(4)
            && height <= 256
            && offset.is_multiple_of(4)
            && input.strides() == &Tensor::natural_strides(input.shape())[..];
        let wg = if vec4 && height <= 32 { 32 } else { 64 };
        let name = match (kind, vec4) {
            (ReduceRunKind::Mean, _) if f32_mean => "mean_run_f32",
            (ReduceRunKind::Mean, true) => "mean_run_vec4",
            (ReduceRunKind::Mean, false) => "mean_run",
            (kind, _) => kind.entry_name(),
        };
        let pipeline = q.context().chain_pipeline(
            (name, dt, wg),
            layout,
            EntryPoint::typed(name, dt),
            || {
                if rounded_mean {
                    rounded_mean_wgsl(name, vec4, wg)
                } else {
                    reduce_run_module(dt, kind)
                }
            },
        )?;
        let bg = q.context().bind_group(
            layout,
            &[get_wgpu_buffer(input), get_wgpu_buffer(output)],
            q.uniform(),
        )?;
        let params = pack_u32s(&[
            offset as u32,
            element_offset(output, 0) as u32,
            width as u32,
            height as u32,
        ]);
        let dyn_off = q.alloc_uniform(&params)?;
        q.dispatch_grid(name, &pipeline, &bg, dyn_off, [outer as u32, 1, 1])
    })
}

register_wgpu_op!(tract_core::ops::nn::Reduce, |source, node, op| {
    let fact = &source.node_input_facts(node.id)?[0];
    let dt = fact.datum_type;
    if is_trailing_reduce_run(op, fact.shape.dims(), dt) {
        let kind = ReduceRunKind::from_reducer(op.reducer)
            .expect("is_trailing_reduce_run only accepts Sum/Mean/Max/Min");
        return Ok(Some(Box::new(crate::ops::sum_run::WgpuSumRun {
            first_axis: op.axes[0],
            kind,
        })));
    }
    if let Ok(gpu_op) =
        tract_gpu::ops::reduce::GpuReduce::from_tract_core(op, "Wgpu", wgpu_reduce_launch)
    {
        rule_if!(gpu_op.reducer.is_supported_dt(dt));
        return Ok(Some(Box::new(gpu_op)));
    }
    Ok(None)
});

/// Threads in a cooperative sum: each output gets one workgroup this wide.
pub const SUM_RUN_WG: u32 = 256;

/// A sum/max/min, or an f32 mean, over trailing values: one workgroup per
/// output, threads striding over its `k` values, then a tree over workgroup
/// memory. The mean is the sum divided by `k` at the store.
fn reduce_run_module(dt: ShaderDtype, kind: ReduceRunKind) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let name = if kind == ReduceRunKind::Mean { "mean_run_f32" } else { kind.entry_name() };
    let store = if kind == ReduceRunKind::Mean {
        format!("{t}(partial[0] / f32(params.k))")
    } else {
        format!("{t}(partial[0])")
    };
    let (init, combine, tree) = match kind {
        ReduceRunKind::Sum | ReduceRunKind::Mean => {
            ("0.0", "acc += f32(inp[base + i]);", "partial[lid.x] += partial[lid.x + stride];")
        }
        ReduceRunKind::Max => (
            "-3.40282347e+38",
            "acc = max(acc, f32(inp[base + i]));",
            "partial[lid.x] = max(partial[lid.x], partial[lid.x + stride]);",
        ),
        ReduceRunKind::Min => (
            "3.40282347e+38",
            "acc = min(acc, f32(inp[base + i]));",
            "partial[lid.x] = min(partial[lid.x], partial[lid.x + stride]);",
        ),
    };
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    k: u32,
    _p0: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> partial: array<f32, {SUM_RUN_WG}>;

@compute @workgroup_size({SUM_RUN_WG})
fn {name}_{suf}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let base = params.off_in + wid.x * params.k;
    var acc = {init};
    for (var i = lid.x; i < params.k; i += {SUM_RUN_WG}u) {{
        {combine}
    }}
    partial[lid.x] = acc;
    for (var stride = {SUM_RUN_WG}u / 2u; stride > 0u; stride /= 2u) {{
        workgroupBarrier();
        if (lid.x < stride) {{
            {tree}
        }}
    }}
    if (lid.x == 0u) {{
        outp[params.off_out + wid.x] = {store};
    }}
}}
"#
    ));
    s
}

/// A fused width then height mean. Both sums visit values in their original
/// order and the intermediate row mean is rounded to f16.
fn rounded_mean_wgsl(name: &str, vec4: bool, wg: u32) -> String {
    let (input_type, sum_row) = if vec4 {
        (
            "vec4<f16>",
            r#"
        var x = 0u;
        let n4 = params.width / 4u;
        let base = row / 4u;
        while (x + 4u <= n4) {
            let v0 = inp[base + x];
            let v1 = inp[base + x + 1u];
            let v2 = inp[base + x + 2u];
            let v3 = inp[base + x + 3u];
            acc += f32(v0.x);
            acc += f32(v0.y);
            acc += f32(v0.z);
            acc += f32(v0.w);
            acc += f32(v1.x);
            acc += f32(v1.y);
            acc += f32(v1.z);
            acc += f32(v1.w);
            acc += f32(v2.x);
            acc += f32(v2.y);
            acc += f32(v2.z);
            acc += f32(v2.w);
            acc += f32(v3.x);
            acc += f32(v3.y);
            acc += f32(v3.z);
            acc += f32(v3.w);
            x += 4u;
        }
        for (; x < n4; x++) {
            let v = inp[base + x];
            acc += f32(v.x);
            acc += f32(v.y);
            acc += f32(v.z);
            acc += f32(v.w);
        }"#,
        )
    } else {
        (
            "f16",
            r#"
        for (var x = 0u; x < params.width; x++) {
            acc += f32(inp[row + x]);
        }"#,
        )
    };
    format!(
        r#"enable f16;
struct Params {{ off_in: u32, off_out: u32, width: u32, height: u32 }}
@group(0) @binding(0) var<storage, read> inp: array<{input_type}>;
@group(0) @binding(1) var<storage, read_write> outp: array<f16>;
@group(0) @binding(2) var<uniform> params: Params;
var<workgroup> rows: array<f32, 256>;

@compute @workgroup_size({wg})
fn {name}_f16(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    for (var y = lid.x; y < params.height; y += {wg}u) {{
        let row = params.off_in + (wid.x * params.height + y) * params.width;
        var acc = 0.0;
        {sum_row}
        rows[y] = f32(f16(acc / f32(params.width)));
    }}
    workgroupBarrier();
    if (lid.x == 0u) {{
        var acc = 0.0;
        for (var y = 0u; y < params.height; y++) {{
            acc += rows[y];
        }}
        outp[params.off_out + wid.x] = f16(acc / f32(params.height));
    }}
}}
"#
    )
}

pub(crate) fn reduce_wgsl(dt: ShaderDtype) -> String {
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
    _p0: u32,
    _p1: u32,
    _p2: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size({WORKGROUP})
fn reduce_sum_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = 0.0;
    for (var k = 0u; k < params.k; k++) {{
        acc += f32(inp[params.off_in + (o * params.k + k) * params.inner + r]);
    }}
    outp[params.off_out + i] = {t}(acc);
}}

@compute @workgroup_size({WORKGROUP})
fn reduce_prod_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = 1.0;
    for (var k = 0u; k < params.k; k++) {{
        acc *= f32(inp[params.off_in + (o * params.k + k) * params.inner + r]);
    }}
    outp[params.off_out + i] = {t}(acc);
}}

@compute @workgroup_size({WORKGROUP})
fn reduce_max_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = inp[params.off_in + (o * params.k) * params.inner + r];
    for (var k = 1u; k < params.k; k++) {{
        acc = max(acc, inp[params.off_in + (o * params.k + k) * params.inner + r]);
    }}
    outp[params.off_out + i] = acc;
}}

@compute @workgroup_size({WORKGROUP})
fn reduce_min_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = inp[params.off_in + (o * params.k) * params.inner + r];
    for (var k = 1u; k < params.k; k++) {{
        acc = min(acc, inp[params.off_in + (o * params.k + k) * params.inner + r]);
    }}
    outp[params.off_out + i] = acc;
}}

@compute @workgroup_size({WORKGROUP})
fn reduce_mean_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = 0.0;
    for (var k = 0u; k < params.k; k++) {{
        acc += f32(inp[params.off_in + (o * params.k + k) * params.inner + r]);
    }}
    outp[params.off_out + i] = {t}(acc / f32(params.k));
}}

@compute @workgroup_size({WORKGROUP})
fn reduce_mean_of_squares_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    let n = params.outer * params.inner;
    if (i >= n) {{ return; }}
    let o = i / params.inner;
    let r = i % params.inner;
    var acc = 0.0;
    for (var k = 0u; k < params.k; k++) {{
        let v = f32(inp[params.off_in + (o * params.k + k) * params.inner + r]);
        acc += v * v;
    }}
    outp[params.off_out + i] = {t}(acc / f32(params.k));
}}
"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;
    use tract_gpu::tensor::IntoDevice;

    use crate::test_utils::{f16_vs_f32, fill, gpu_vs_cpu};

    /// A sum/max/min over both trailing axes at once, as a global pooling is:
    /// one cooperative launch instead of one per axis.
    #[test]
    fn trailing_reduce_run_matches_cpu() -> TractResult<()> {
        use tract_core::ops::nn::{Reduce, Reducer};
        for reducer in [Reducer::Sum, Reducer::Max, Reducer::Min] {
            for shape in [[3, 20, 17], [16, 9, 16], [2, 1000, 3]] {
                let mut model = TypedModel::default();
                let a = model.add_source("a", f32::fact(shape))?;
                let y = model.wire_node("reduce", Reduce { axes: tvec![1, 2], reducer }, &[a])?[0];
                model.select_output_outlets(&[y])?;
                let n: usize = shape.iter().product();
                gpu_vs_cpu(model, Tensor::from_shape(&shape, &fill(7, n))?)?;
            }
        }
        Ok(())
    }

    /// A sum over only the last axis also takes the cooperative workgroup.
    #[test]
    fn single_axis_trailing_sum_run_matches_cpu() -> TractResult<()> {
        use tract_core::ops::nn::{Reduce, Reducer};
        use tract_gpu::ops::reduce::GpuReduce;

        use crate::ops::sum_run::WgpuSumRun;
        use crate::test_utils::transformed;

        for shape in [[64, 256], [8, 4096], [256, 128]] {
            let mut model = TypedModel::default();
            let a = model.add_source("a", f32::fact(shape))?;
            let y =
                model.wire_node("sum", Reduce { axes: tvec![1], reducer: Reducer::Sum }, &[a])?[0];
            model.select_output_outlets(&[y])?;
            let gpu = transformed(model.clone())?;
            ensure!(
                gpu.nodes().iter().any(|n| n.op_is::<WgpuSumRun>()),
                "single-axis trailing sum stayed on GpuReduce for {shape:?}"
            );
            ensure!(
                gpu.nodes().iter().all(|n| !n.op_is::<GpuReduce>()),
                "single-axis trailing sum still has a GpuReduce for {shape:?}"
            );
            let n: usize = shape.iter().product();
            gpu_vs_cpu(model, Tensor::from_shape(&shape, &fill(7, n))?)?;
        }
        Ok(())
    }

    /// GPU timestamps: one thread per row versus one workgroup per row.
    #[test]
    fn profile_single_axis_sum_run() -> TractResult<()> {
        use tract_gpu::ops::reduce::Reducer;
        use tract_gpu::tensor::DeviceTensor;

        use super::{ReduceRunKind, wgpu_reduce_launch, wgpu_sum_run_launch};
        use crate::with_wgpu_queue;

        with_wgpu_queue(|q| {
            let (rows, k) = (512usize, 4096usize);
            let n = rows * k;
            let input = Tensor::from_shape(&[rows, k], &fill(3, n))?.into_device()?;
            let out_s = DeviceTensor::uninitialized_dt(DatumType::F32, &[rows, 1])?;
            let out_c = DeviceTensor::uninitialized_dt(DatumType::F32, &[rows, 1])?;
            let iters = 32u32;
            for _ in 0..2 {
                wgpu_reduce_launch(&Reducer::Sum, &input, 1, &out_s)?;
                wgpu_sum_run_launch(&input, 1, ReduceRunKind::Sum, &out_c)?;
            }
            q.flush()?;
            let (_r, profile) = q.profile(|| {
                for _ in 0..iters {
                    wgpu_reduce_launch(&Reducer::Sum, &input, 1, &out_s)?;
                    wgpu_sum_run_launch(&input, 1, ReduceRunKind::Sum, &out_c)?;
                }
                Ok(())
            })?;
            let mut lines =
                vec![format!("timestamps={} shape={rows}x{k}", q.context().timestamps())];
            for (label, t) in &profile {
                let us = t.nanos / t.calls.max(1) as f64 / 1_000.0;
                lines.push(format!("{label}: {us:.1} us/call calls={}", t.calls));
            }
            // Parallel vs serial reduction reassociates; CPU match is covered
            // by single_axis_trailing_sum_run_matches_cpu.
            std::fs::write("/tmp/wgpu-reduce-times.txt", lines.join("\n")).unwrap();
            Ok(())
        })
    }

    #[test]
    fn fp16_trailing_mean_run_matches_cpu() -> TractResult<()> {
        use tract_core::ops::nn::{Reduce, Reducer};
        let shape = [2, 4, 23, 40];
        let build = |dt: DatumType| -> TractResult<TypedModel> {
            let mut model = TypedModel::default();
            let a = model.add_source("a", dt.fact(shape))?;
            let y = model.wire_node(
                "mean",
                Reduce { axes: tvec![2, 3], reducer: Reducer::Mean },
                &[a],
            )?;
            model.select_output_outlets(&y)?;
            Ok(model)
        };
        let data = Tensor::from_shape(&shape, &fill(13, shape.iter().product()))?;
        f16_vs_f32(build, data, Approximation::Close)
    }

    #[test]
    fn fp16_trailing_mean_preserves_two_pass_rounding() -> TractResult<()> {
        use super::{ReduceRunKind, wgpu_reduce_launch, wgpu_sum_run_launch};
        use tract_gpu::ops::reduce::Reducer;
        crate::wgpu_context();
        for shape @ [n, c, h, _] in [
            [1, 480, 23, 40],
            [1, 72, 45, 80],
            [1, 24, 65, 19],
            [1, 16, 72, 128],
            [1, 16, 36, 64],
            [1, 96, 9, 16],
        ] {
            let input = Tensor::from_shape(&shape, &fill(11, shape.iter().product()))?
                .cast_to::<f16>()?
                .into_owned()
                .into_device()?;
            let rows = Tensor::zero::<f16>(&[n, c, h, 1])?.into_device()?;
            let split = Tensor::zero::<f16>(&[n, c, 1, 1])?.into_device()?;
            let fused = Tensor::zero::<f16>(&[n, c, 1, 1])?.into_device()?;
            wgpu_reduce_launch(&Reducer::Mean, &input, 3, &rows)?;
            wgpu_reduce_launch(&Reducer::Mean, &rows, 2, &split)?;
            wgpu_sum_run_launch(&input, 2, ReduceRunKind::Mean, &fused)?;
            // WGSL f32 division is not correctly rounded: kernels may differ by an f16 ulp.
            fused
                .to_host()?
                .into_tensor()
                .close_enough(&split.to_host()?.into_tensor(), Approximation::Close)?;
        }
        Ok(())
    }

    /// Scalar two-pass Max/Min vs one cooperative trailing launch.
    #[test]
    fn profile_trailing_max_min_run() -> TractResult<()> {
        use super::{ReduceRunKind, wgpu_reduce_launch, wgpu_sum_run_launch};
        use tract_gpu::ops::reduce::Reducer;
        use tract_gpu::tensor::IntoDevice;

        crate::wgpu_context();
        let shape = [32usize, 64, 64];
        let n: usize = shape.iter().product();
        let input = Tensor::from_shape(&shape, &fill(5, n))?.into_device()?;
        let mid = Tensor::zero::<f32>(&[shape[0], shape[1], 1])?.into_device()?;
        let scalar = Tensor::zero::<f32>(&[shape[0], 1, 1])?.into_device()?;
        let coop = Tensor::zero::<f32>(&[shape[0], 1, 1])?.into_device()?;
        let iters = 16u32;
        crate::with_wgpu_queue(|q| {
            for _ in 0..2 {
                for kind in [ReduceRunKind::Max, ReduceRunKind::Min] {
                    let r = match kind {
                        ReduceRunKind::Max => Reducer::Max,
                        ReduceRunKind::Min => Reducer::Min,
                        _ => unreachable!(),
                    };
                    wgpu_reduce_launch(&r, &input, 2, &mid)?;
                    wgpu_reduce_launch(&r, &mid, 1, &scalar)?;
                    wgpu_sum_run_launch(&input, 1, kind, &coop)?;
                }
            }
            q.flush()
        })?;
        let (_r, profile) = crate::with_wgpu_queue(|q| {
            q.profile(|| {
                for _ in 0..iters {
                    for kind in [ReduceRunKind::Max, ReduceRunKind::Min] {
                        let r = match kind {
                            ReduceRunKind::Max => Reducer::Max,
                            ReduceRunKind::Min => Reducer::Min,
                            _ => unreachable!(),
                        };
                        wgpu_reduce_launch(&r, &input, 2, &mid)?;
                        wgpu_reduce_launch(&r, &mid, 1, &scalar)?;
                        wgpu_sum_run_launch(&input, 1, kind, &coop)?;
                    }
                }
                Ok(())
            })
        })?;
        let mut lines = vec![format!("timestamps shape={shape:?} iters={iters}")];
        for (label, time) in &profile {
            let us = time.nanos / time.calls.max(1) as f64 / 1_000.0;
            lines.push(format!("{label}: {us:.1} us/call calls={}", time.calls));
        }
        std::fs::write("/tmp/wgpu-reduce-max-min.txt", lines.join("\n")).unwrap();
        Ok(())
    }

    #[test]
    fn f32_trailing_mean_matches_cpu() -> TractResult<()> {
        use tract_core::ops::nn::{Reduce, Reducer};

        use crate::test_utils::{fill, gpu_vs_cpu};
        for shape in [[1usize, 16, 72, 128], [1, 32, 9, 16], [2, 8, 7, 13]] {
            let mut model = TypedModel::default();
            let x = model.add_source("x", f32::fact(shape))?;
            let y = model.wire_node(
                "mean",
                Reduce { axes: tvec![2, 3], reducer: Reducer::Mean },
                &[x],
            )?[0];
            model.select_output_outlets(&[y])?;
            gpu_vs_cpu(model, Tensor::from_shape(&shape, &fill(3, shape.iter().product()))?)
                .with_context(|| format!("{shape:?}"))?;
        }
        Ok(())
    }

    #[test]
    fn profile_f32_trailing_mean() -> TractResult<()> {
        use tract_core::ops::nn::{Reduce, Reducer};

        use crate::test_utils::fill;
        crate::wgpu_context();
        let shape = [1usize, 64, 72, 128];
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(shape))?;
        let y =
            model.wire_node("mean", Reduce { axes: tvec![2, 3], reducer: Reducer::Mean }, &[x])?[0];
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
        std::fs::write("/tmp/wgpu-mean-f32.txt", lines.join("\n")).unwrap();
        Ok(())
    }
}
