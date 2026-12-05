use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;
use tract_gpu::utils::TransposeLaunch;
use tract_gpu::utils::merge_copy_axes;
use tract_gpu::utils::transpose_launch;

use crate::kernels::shaders::{
    AT8, EntryPoint, GRID_LIMIT, LayoutKind, ModuleKey, ModuleKind, PipelineKey, ShaderDtype,
    WORKGROUP, keys_for, pack_u32s, pad8_stride, pad8_u32, preamble,
};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::with_wgpu_queue;

/// Axes the copy shader's `Params` carries a shape and two strides for.
const PARAM_AXES: usize = 8;

pub fn all_pipeline_keys(shader_f16: bool) -> Vec<PipelineKey> {
    let mut keys = keys_for(ModuleKind::Copy, &["copy"], shader_f16);
    keys.extend(keys_for(ModuleKind::Transpose, &["copy_transpose"], shader_f16));
    keys
}

/// Copies `input` into `output` under the given strides. A copy that is a
/// batch of 2-D transposes (see [`transpose_launch`]) goes through the tiled
/// transpose. Aligned contiguous f16 or f32 copies, including last-axis
/// contiguous multi-D ones, move four values per invocation; other copies run
/// one invocation per element.
pub fn wgpu_copy_nd_dispatch(
    input: &DeviceTensor,
    input_offset: usize,
    input_strides: &[isize],
    output: &DeviceTensor,
    output_offset: usize,
    output_shape: &[usize],
    output_strides: &[isize],
) -> TractResult<()> {
    let geo = merge_copy_axes(input_strides, output_shape, output_strides);
    if let Some(t) = transpose_launch(&geo.input_strides, &geo.shape, &geo.output_strides) {
        return wgpu_transpose_dispatch(input, input_offset, output, output_offset, &t);
    }
    ensure!(
        geo.shape.len() <= PARAM_AXES,
        "A copy of {output_shape:?} merges to rank {}, past the {PARAM_AXES} axes the shader takes",
        geo.shape.len()
    );
    let mut geo = geo;
    for axis in (0..geo.shape.len()).rev() {
        if geo.shape[axis] == 1 {
            geo.shape.remove(axis);
            geo.input_strides.remove(axis);
            geo.output_strides.remove(axis);
        }
    }
    let mut axis = geo.shape.len().saturating_sub(1);
    while axis > 0 {
        axis -= 1;
        let extent = geo.shape[axis + 1] as isize;
        if geo.input_strides[axis] == geo.input_strides[axis + 1] * extent
            && geo.output_strides[axis] == geo.output_strides[axis + 1] * extent
        {
            geo.shape[axis] *= geo.shape.remove(axis + 1);
            geo.input_strides.remove(axis);
            geo.output_strides.remove(axis);
        }
    }
    let (output_shape, input_strides, output_strides) =
        (&geo.shape[..], &geo.input_strides[..], &geo.output_strides[..]);
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let n: u64 = output_shape.iter().map(|d| *d as u64).product();
        let off_in = element_offset(input, input_offset);
        let off_out = element_offset(output, output_offset);
        let vec4_ok = std::env::var("TRACT_DISABLE_WGPU_COPY_VEC4").is_err()
            && matches!(dt, ShaderDtype::F16 | ShaderDtype::F32)
            && !output_shape.is_empty()
            && *input_strides.last().unwrap_or(&0) == 1
            && *output_strides.last().unwrap_or(&0) == 1
            && output_shape.last().is_some_and(|d| d.is_multiple_of(4))
            && off_in.is_multiple_of(4)
            && off_out.is_multiple_of(4);
        if vec4_ok && output_shape.len() == 1 {
            let pipeline = q.context().chain_pipeline(
                ("copy_vec4", dt),
                LayoutKind::Unary,
                EntryPoint::typed("copy_vec4", dt),
                || copy_vec4_wgsl(dt),
            )?;
            let bg = q.context().bind_group(
                LayoutKind::Unary,
                &[get_wgpu_buffer(input), get_wgpu_buffer(output)],
                q.uniform(),
            )?;
            let values = [off_in as u32 / 4, off_out as u32 / 4, n as u32 / 4, 0];
            let dyn_off = q.alloc_uniform(&pack_u32s(&values))?;
            return q.dispatch("copy_vec4", &pipeline, &bg, dyn_off, n / 4);
        }
        if vec4_ok && output_shape.len() > 1 {
            let mut shape = output_shape.to_vec();
            let last = *shape.last().unwrap();
            *shape.last_mut().unwrap() = last / 4;
            let n4 = n / 4;
            let pipeline = q.context().chain_pipeline(
                ("copy_vec4_nd", dt),
                LayoutKind::Unary,
                EntryPoint::typed("copy_vec4_nd", dt),
                || copy_vec4_nd_wgsl(dt),
            )?;
            let bg = q.context().bind_group(
                LayoutKind::Unary,
                &[get_wgpu_buffer(input), get_wgpu_buffer(output)],
                q.uniform(),
            )?;
            let rank = shape.len();
            let mut vals = vec![off_in as u32, off_out as u32, rank as u32, n4 as u32];
            vals.extend_from_slice(&pad8_stride(input_strides));
            vals.extend_from_slice(&pad8_stride(output_strides));
            vals.extend_from_slice(&pad8_u32(&shape));
            let dyn_off = q.alloc_uniform(&pack_u32s(&vals))?;
            return q.dispatch("copy_vec4_nd", &pipeline, &bg, dyn_off, n4);
        }
        let key = PipelineKey {
            module: ModuleKey { kind: ModuleKind::Copy, dtype: dt },
            entry: EntryPoint::typed("copy", dt),
        };
        let pipeline = q.context().pipeline(key)?;
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let rank = output_shape.len().max(1);
        let mut vals = vec![
            element_offset(input, input_offset) as u32,
            element_offset(output, output_offset) as u32,
            rank as u32,
            n as u32,
        ];
        vals.extend_from_slice(&pad8_stride(input_strides));
        vals.extend_from_slice(&pad8_stride(output_strides));
        vals.extend_from_slice(&pad8_u32(output_shape));
        let dyn_off = q.alloc_uniform(&pack_u32s(&vals))?;
        q.dispatch("copy", &pipeline, &bg, dyn_off, n)
    })
}

fn copy_vec4_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suffix = dt.suffix();
    format!(
        "{}\n\
struct Params {{ off_in: u32, off_out: u32, len: u32, _pad: u32 }}
@group(0) @binding(0) var<storage, read> inp: array<vec4<{t}>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<{t}>>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size({WORKGROUP})
fn copy_vec4_{suffix}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i >= params.len) {{ return; }}
    outp[params.off_out + i] = inp[params.off_in + i];
}}",
        preamble(dt)
    )
}

/// Last-axis contiguous multi-D copy: each thread moves four values along the
/// unit-stride axis. Outer axes keep their element strides; the last shape
/// extent is already divided by four in the launch params.
fn copy_vec4_nd_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    rank: u32,
    len: u32,
    in_s0: vec4<u32>,
    in_s1: vec4<u32>,
    out_s0: vec4<u32>,
    out_s1: vec4<u32>,
    out_sh0: vec4<u32>,
    out_sh1: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

{AT8}

@compute @workgroup_size({WORKGROUP})
fn copy_vec4_nd_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i >= params.len) {{ return; }}
    var rest = i;
    var in_i = params.off_in;
    var out_i = params.off_out;
    let r = params.rank;
    for (var k = 0u; k < r; k++) {{
        let axis = r - 1u - k;
        let dim = max(at8(params.out_sh0, params.out_sh1, axis), 1u);
        let c = rest % dim;
        rest = rest / dim;
        let scale = select(1u, 4u, axis == r - 1u);
        in_i += c * scale * at8(params.in_s0, params.in_s1, axis);
        out_i += c * scale * at8(params.out_s0, params.out_s1, axis);
    }}
    outp[out_i] = inp[in_i];
    outp[out_i + 1u] = inp[in_i + 1u];
    outp[out_i + 2u] = inp[in_i + 2u];
    outp[out_i + 3u] = inp[in_i + 3u];
}}
"#
    ));
    s
}

fn wgpu_transpose_dispatch(
    input: &DeviceTensor,
    input_offset: usize,
    output: &DeviceTensor,
    output_offset: usize,
    t: &TransposeLaunch,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        q.retain_tensor(input);
        q.retain_tensor(output);
        let dt = ShaderDtype::from_datum(input.datum_type())?;
        let key = PipelineKey {
            module: ModuleKey { kind: ModuleKind::Transpose, dtype: dt },
            entry: EntryPoint::typed("copy_transpose", dt),
        };
        let pipeline = q.context().pipeline(key)?;
        let in_buf = get_wgpu_buffer(input);
        let out_buf = get_wgpu_buffer(output);
        let bg = q.context().bind_group(LayoutKind::Unary, &[in_buf, out_buf], q.uniform())?;
        let [col_tiles, row_tiles, batch] = t.groups;
        let tiles = col_tiles * row_tiles * batch;
        let vals = [
            element_offset(input, input_offset),
            element_offset(output, output_offset),
            t.rows,
            t.cols,
            t.in_batch_stride as usize,
            t.in_col_stride as usize,
            t.out_batch_stride as usize,
            t.out_row_stride as usize,
            col_tiles,
            row_tiles,
            tiles,
        ]
        .map(|v| v as u32);
        let dyn_off = q.alloc_uniform(&pack_u32s(&vals))?;
        let x = tiles.min(GRID_LIMIT as usize) as u32;
        let y = tiles.div_ceil(GRID_LIMIT as usize) as u32;
        q.dispatch_grid("copy_transpose", &pipeline, &bg, dyn_off, [x, y, 1])
    })
}

pub(crate) fn copy_wgsl(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    rank: u32,
    len: u32,
    in_s0: vec4<u32>,
    in_s1: vec4<u32>,
    out_s0: vec4<u32>,
    out_s1: vec4<u32>,
    out_sh0: vec4<u32>,
    out_sh1: vec4<u32>,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

{AT8}

@compute @workgroup_size({WORKGROUP})
fn copy_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i >= params.len) {{ return; }}
    if (params.rank == 1u) {{
        outp[params.off_out + i * params.out_s0.x] = inp[params.off_in + i * params.in_s0.x];
        return;
    }}
    var rest = i;
    var in_i = params.off_in;
    var out_i = params.off_out;
    let r = params.rank;
    for (var k = 0u; k < r; k++) {{
        let axis = r - 1u - k;
        let dim = max(at8(params.out_sh0, params.out_sh1, axis), 1u);
        let c = rest % dim;
        rest = rest / dim;
        in_i += c * at8(params.in_s0, params.in_s1, axis);
        out_i += c * at8(params.out_s0, params.out_s1, axis);
    }}
    outp[out_i] = inp[in_i];
}}
"#
    ));
    s
}

/// A batch of 2-D transposes as `tract_gpu::utils::TransposeLaunch` describes
/// them: each workgroup stages one `TRANSPOSE_TILE` square through workgroup
/// memory, reading it along the input's unit-stride rows and writing it along
/// the output's unit-stride columns. Tiles are numbered columns first, then
/// rows, then batch, and the numbering folds onto the grid's x and y.
pub(crate) fn transpose_wgsl(dt: ShaderDtype) -> String {
    use tract_gpu::utils::{TRANSPOSE_ROWS, TRANSPOSE_TILE};
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_in: u32,
    off_out: u32,
    rows: u32,
    cols: u32,
    in_batch_stride: u32,
    in_col_stride: u32,
    out_batch_stride: u32,
    out_row_stride: u32,
    col_tiles: u32,
    row_tiles: u32,
    tiles: u32,
}}

@group(0) @binding(0) var<storage, read> inp: array<{t}>;
@group(0) @binding(1) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> tile: array<array<{t}, {TRANSPOSE_TILE_PADDED}>, {TRANSPOSE_TILE}>;

@compute @workgroup_size({TRANSPOSE_TILE}, {TRANSPOSE_ROWS})
fn copy_transpose_{suf}(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{
    let t = wid.y * {GRID_LIMIT}u + wid.x;
    if (t >= params.tiles) {{ return; }}
    let c0 = (t % params.col_tiles) * {TRANSPOSE_TILE}u;
    let r0 = (t / params.col_tiles % params.row_tiles) * {TRANSPOSE_TILE}u;
    let b = t / params.col_tiles / params.row_tiles;
    let base_in = params.off_in + b * params.in_batch_stride;
    let base_out = params.off_out + b * params.out_batch_stride;
    for (var j = lid.y; j < {TRANSPOSE_TILE}u; j += {TRANSPOSE_ROWS}u) {{
        let r = r0 + lid.x;
        let c = c0 + j;
        if (r < params.rows && c < params.cols) {{
            tile[j][lid.x] = inp[base_in + r + c * params.in_col_stride];
        }}
    }}
    workgroupBarrier();
    for (var j = lid.y; j < {TRANSPOSE_TILE}u; j += {TRANSPOSE_ROWS}u) {{
        let r = r0 + j;
        let c = c0 + lid.x;
        if (r < params.rows && c < params.cols) {{
            outp[base_out + r * params.out_row_stride + c] = tile[lid.x][j];
        }}
    }}
}}
"#,
        TRANSPOSE_TILE_PADDED = TRANSPOSE_TILE + 1,
    ));
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;
    use tract_gpu::tensor::{DeviceTensor, IntoDevice};

    use super::wgpu_copy_nd_dispatch;
    use crate::test_utils::close;
    use crate::with_wgpu_queue;

    #[test]
    fn copy_contiguous_preserves_offsets_tails_and_special_values() -> TractResult<()> {
        crate::wgpu_context();
        for dt in [DatumType::F32, DatumType::F16] {
            let mut values: Vec<f32> = (0..600).map(|i| (i % 113) as f32 - 55.0).collect();
            values[8..12].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]);
            let source = Tensor::from_shape(&[600], &values)?.cast_to_dt(dt)?.into_owned();
            let src = source.into_device()?;
            for (start, end, len) in [(0, 0, 512), (4, 8, 260), (1, 4, 64), (4, 1, 64), (4, 8, 259)]
            {
                let mut expected = vec![-999f32; 600];
                let dst = Tensor::from_shape(&[600], &expected)?
                    .cast_to_dt(dt)?
                    .into_owned()
                    .into_device()?;
                expected[end..end + len].copy_from_slice(&values[start..start + len]);
                wgpu_copy_nd_dispatch(
                    &src,
                    start * dt.size_of(),
                    &[1],
                    &dst,
                    end * dt.size_of(),
                    &[len],
                    &[1],
                )?;
                let actual = dst.to_host()?.into_tensor().cast_to::<f32>()?.into_owned();
                for (actual, expected) in
                    actual.try_as_plain_ram()?.as_slice::<f32>()?.iter().zip(expected)
                {
                    assert!(*actual == expected || (actual.is_nan() && expected.is_nan()));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn copy_contiguous_vectors_cross_grid_dimension() -> TractResult<()> {
        crate::wgpu_context();
        use crate::kernels::shaders::GRID_LIMIT;
        use crate::kernels::shaders::WORKGROUP;
        let len = GRID_LIMIT as usize * WORKGROUP as usize * 4 + 4;
        let values: Vec<f16> = (0..len).map(|i| f16::from_f32((i % 251) as f32)).collect();
        let source = Tensor::from_shape(&[len], &values)?;
        let src = source.clone().into_device()?;
        let dst = DeviceTensor::uninitialized_dt(DatumType::F16, &[len])?;
        wgpu_copy_nd_dispatch(&src, 0, &[1], &dst, 0, &[len], &[1])?;
        assert_eq!(dst.to_host()?.into_tensor(), source);
        Ok(())
    }

    #[test]
    fn copy_nd_transposed_matches_cpu() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let t = Tensor::from_shape(&[2, 3], &(0..6).map(|i| i as f32).collect::<Vec<_>>())?;
            let src = t.clone().into_device()?;
            let dst = DeviceTensor::uninitialized_dt(DatumType::F32, &[3, 2])?;
            wgpu_copy_nd_dispatch(&src, 0, &[1, 3], &dst, 0, &[3, 2], &[2, 1])?;
            q.flush()?;
            close(&dst.to_host()?.into_tensor(), &t.clone().permute_axes(&[1, 0])?)
        })
    }

    /// A transpose with ragged tiles on both of its transposed axes.
    #[test]
    fn copy_nd_tiled_transpose_matches_cpu() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let (b, r, c) = (3, 45, 70);
            let t = Tensor::from_shape(
                &[b, r, c],
                &(0..b * r * c).map(|i| i as f32).collect::<Vec<_>>(),
            )?;
            let src = t.clone().into_device()?;
            let dst = DeviceTensor::uninitialized_dt(DatumType::F32, &[b, c, r])?;
            let (r, c) = (r as isize, c as isize);
            wgpu_copy_nd_dispatch(
                &src,
                0,
                &[r * c, 1, c],
                &dst,
                0,
                &[b, c as usize, r as usize],
                &[r * c, r, 1],
            )?;
            q.flush()?;
            close(&dst.to_host()?.into_tensor(), &t.permute_axes(&[0, 2, 1])?)
        })
    }

    /// More transpose tiles than one grid dimension holds, folded into a second.
    #[test]
    fn copy_nd_tiled_transpose_past_one_grid_dimension() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let (rows, cols) = (32, 2_097_184);
            let t = Tensor::from_shape(
                &[cols, rows],
                &(0..rows * cols).map(|i| (i % 251) as f32).collect::<Vec<_>>(),
            )?;
            let src = t.clone().into_device()?;
            let dst = DeviceTensor::uninitialized_dt(DatumType::F32, &[rows, cols])?;
            wgpu_copy_nd_dispatch(
                &src,
                0,
                &[1, rows as isize],
                &dst,
                0,
                &[rows, cols],
                &[cols as isize, 1],
            )?;
            q.flush()?;
            close(&dst.to_host()?.into_tensor(), &t.permute_axes(&[1, 0])?)
        })
    }

    /// Nine axes, more than the shader takes, of which the extent-one ones merge
    /// away.
    #[test]
    fn copy_nd_merges_past_the_shader_rank() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let shape = [2, 1, 3, 1, 1, 2, 1, 4, 5];
            let t = Tensor::from_shape(&shape, &(0..240).map(|i| i as f32).collect::<Vec<_>>())?;
            let src = t.clone().into_device()?;
            let dst = DeviceTensor::uninitialized_dt(DatumType::F32, &shape)?;
            wgpu_copy_nd_dispatch(&src, 0, src.strides(), &dst, 0, &shape, dst.strides())?;
            q.flush()?;
            close(&dst.to_host()?.into_tensor(), &t)
        })
    }
    /// Padded rows: last axis unit-stride and 4-aligned, outer stride larger
    /// than the row, so the geometry stays rank 2 and takes copy_vec4_nd.
    #[test]
    fn copy_nd_padded_rows_vec4_matches_cpu() -> TractResult<()> {
        with_wgpu_queue(|q| {
            let (rows, cols, stride) = (48usize, 256usize, 320usize);
            let values: Vec<f32> = (0..rows * stride).map(|i| (i % 251) as f32).collect();
            let src = Tensor::from_shape(&[rows * stride], &values)?.into_device()?;
            let mut expected = vec![-1f32; rows * stride];
            let dst = Tensor::from_shape(&[rows * stride], &expected)?.into_device()?;
            for r in 0..rows {
                expected[r * stride..r * stride + cols]
                    .copy_from_slice(&values[r * stride..r * stride + cols]);
            }
            wgpu_copy_nd_dispatch(
                &src,
                0,
                &[stride as isize, 1],
                &dst,
                0,
                &[rows, cols],
                &[stride as isize, 1],
            )?;
            q.flush()?;
            assert_eq!(
                dst.to_host()?.into_tensor(),
                Tensor::from_shape(&[rows * stride], &expected)?
            );
            Ok(())
        })
    }

    #[test]
    fn profile_copy_vec4_nd() -> TractResult<()> {
        crate::wgpu_context();
        let (rows, cols, stride) = (128usize, 1024usize, 1280usize);
        let values: Vec<f32> = (0..rows * stride).map(|i| (i % 251) as f32).collect();
        let src = Tensor::from_shape(&[rows * stride], &values)?.into_device()?;
        let dst = DeviceTensor::uninitialized_dt(DatumType::F32, &[rows * stride])?;
        let iters = 16u32;
        for _ in 0..2 {
            wgpu_copy_nd_dispatch(
                &src,
                0,
                &[stride as isize, 1],
                &dst,
                0,
                &[rows, cols],
                &[stride as isize, 1],
            )?;
        }
        crate::with_wgpu_queue(|q| q.flush())?;
        let (_r, profile) = crate::with_wgpu_queue(|q| {
            q.profile(|| {
                for _ in 0..iters {
                    wgpu_copy_nd_dispatch(
                        &src,
                        0,
                        &[stride as isize, 1],
                        &dst,
                        0,
                        &[rows, cols],
                        &[stride as isize, 1],
                    )?;
                }
                Ok(())
            })
        })?;
        let mut lines =
            vec![format!("timestamps rows={rows} cols={cols} stride={stride} iters={iters}")];
        for (label, time) in &profile {
            let us = time.nanos / time.calls.max(1) as f64 / 1_000.0;
            lines.push(format!("{label}: {us:.1} us/call calls={}", time.calls));
        }
        std::fs::write("/tmp/wgpu-copy-vec4-nd.txt", lines.join("\n")).unwrap();
        Ok(())
    }

    #[test]
    fn copy_nd_offsets_strides_and_singletons() -> TractResult<()> {
        with_wgpu_queue(|q| {
            type CopyCase = (usize, &'static [usize], &'static [isize], &'static [isize]);
            let cases: &[CopyCase] = &[
                (3, &[1, 2, 1, 7], &[999, 7, 777, 1], &[9999, 11, 888, 1]),
                (3, &[1, 1, 1], &[999, 777, 1], &[9999, 888, 1]),
                (3, &[1, 3, 7], &[999, 0, 1], &[9999, 7, 1]),
                (3, &[1, 3, 7], &[999, 7, 1], &[9999, 7, 1]),
            ];
            for &(offset, shape, input_strides, output_strides) in cases {
                let values: Vec<f32> = (0..80).map(|i| i as f32).collect();
                let src = Tensor::from_shape(&[80], &values)?.into_device()?;
                let mut expected = vec![-999f32; 160];
                let dst = Tensor::from_shape(&[160], &expected)?.into_device()?;
                for i in 0..shape.iter().product::<usize>() {
                    let mut rest = i;
                    let (mut src_at, mut dst_at) = (offset as isize, 5isize);
                    for axis in (0..shape.len()).rev() {
                        let coordinate = (rest % shape[axis]) as isize;
                        rest /= shape[axis];
                        src_at += coordinate * input_strides[axis];
                        dst_at += coordinate * output_strides[axis];
                    }
                    expected[dst_at as usize] = values[src_at as usize];
                }
                wgpu_copy_nd_dispatch(
                    &src,
                    offset * 4,
                    input_strides,
                    &dst,
                    5 * 4,
                    shape,
                    output_strides,
                )?;
                q.flush()?;
                assert_eq!(dst.to_host()?.into_tensor(), Tensor::from_shape(&[160], &expected)?);
            }
            Ok(())
        })
    }
}
