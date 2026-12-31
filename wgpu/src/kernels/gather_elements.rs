use tract_core::internal::*;
use tract_core::ops::array::GatherElements;
use tract_gpu::ops::gather_elements::{GpuGatherElements, MAX_RANK};
use tract_gpu::sync::{DeviceSyncKind, sync_inputs_if_required};
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{
    EntryPoint, GRID_LIMIT, LayoutKind, ShaderDtype, WORKGROUP, pack_u32s, preamble,
};
use crate::transform::Mapping;
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::with_wgpu_queue;

pub fn wgpu_gather_elements_dispatch(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let rank = data.rank();
    ensure!(axis < rank && rank <= MAX_RANK);
    ensure!(indices.datum_type() == i64::datum_type());
    ensure!(output.datum_type() == data.datum_type());
    ensure!(indices.rank() == rank && output.shape() == indices.shape());
    ensure!(
        (0..rank).all(|ax| ax == axis || output.shape()[ax] <= data.shape()[ax]),
        "GatherElements indices {:?} reach out of data {:?} off axis {axis}",
        output.shape(),
        data.shape()
    );
    let axis_len = data.shape()[axis];
    ensure!(axis_len <= i32::MAX as usize, "gather axis too long for 32-bit indices");
    let u32_of = |x: isize| u32::try_from(x).context("GatherElements stride out of 32 bits");
    let padding = MAX_RANK - rank;
    let mut dims = [1u32; MAX_RANK + 2];
    let mut data_strides = [0u32; MAX_RANK + 2];
    let mut index_strides = [0u32; MAX_RANK + 2];
    for ax in 0..rank {
        dims[padding + ax] = u32::try_from(output.shape()[ax])?;
        if ax != axis {
            data_strides[padding + ax] = u32_of(data.strides()[ax])?;
        }
        index_strides[padding + ax] = u32_of(indices.strides()[ax])?;
    }
    let len = u32::try_from(output.len())?;
    with_wgpu_queue(|q| {
        for t in [data, indices, output] {
            q.retain_tensor(t);
        }
        let dt = ShaderDtype::from_datum(data.datum_type())?;
        let layout = LayoutKind::Chain(3);
        let pipeline = q.context().chain_pipeline(
            ("gather_elements", dt),
            layout,
            EntryPoint::typed("gather_elements", dt),
            || gather_elements_module(dt),
        )?;
        let bg = q.context().bind_group(
            layout,
            &[get_wgpu_buffer(data), get_wgpu_buffer(indices), get_wgpu_buffer(output)],
            q.uniform(),
        )?;
        let mut params = vec![
            element_offset(data, 0) as u32,
            element_offset(indices, 0) as u32,
            element_offset(output, 0) as u32,
            len,
            axis_len as u32,
            u32_of(data.strides()[axis])?,
            0,
            0,
        ];
        params.extend_from_slice(&dims);
        params.extend_from_slice(&data_strides);
        params.extend_from_slice(&index_strides);
        let dyn_off = q.alloc_uniform(&pack_u32s(&params))?;
        q.dispatch("gather_elements", &pipeline, &bg, dyn_off, len as u64)
    })
}

/// A `GatherElements` of f16/f32 data by i64 indices. It sits outside the per-op registry because
/// the backend's dtype gate keeps every i64 input on the CPU; the kernel reads the indices' words
/// without any 64-bit arithmetic.
pub fn wgpu_gather_elements(
    source: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<GpuGatherElements>> {
    rule_if_some!(op = node.op_as::<GatherElements>());
    let facts = source.node_input_facts(node.id)?;
    rule_if!(crate::utils::is_supported_fact(facts[0]));
    rule_if!(GpuGatherElements::is_supported(&facts));
    Ok(Some(GpuGatherElements::new(op.axis, "Wgpu", wgpu_gather_elements_dispatch)))
}

/// Translates the `GatherElements` [`wgpu_gather_elements`] takes, both of its inputs moved to the
/// device.
pub fn translate_gather_elements(
    source: &TypedModel,
    node: &TypedNode,
    target: &mut TypedModel,
    mapping: &Mapping,
) -> TractResult<Option<TVec<OutletId>>> {
    rule_if_some!(op = wgpu_gather_elements(source, node)?);
    let device_inputs = sync_inputs_if_required(target, node, mapping, DeviceSyncKind::ToDevice)?;
    target.wire_node(node.name.clone(), op, &device_inputs).map(Some)
}

/// One thread per output element: at coordinates `c` of the output, it copies the element of data
/// at `c`, but for the gathered axis, which has a data stride of 0 and where it is at the index
/// found at `c` in indices, `axis_stride` apart. `dims` is the output shape padded with ones in
/// front. The i64 indices are read as pairs of u32 words, low word first. A negative index counts
/// from the end of the axis; one still outside the axis, or not fitting in 32 bits, yields 0.
pub fn gather_elements_module(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_data: u32,
    off_idx: u32,
    off_out: u32,
    len: u32,
    axis_len: u32,
    axis_stride: u32,
    _pad0: u32,
    _pad1: u32,
    dims: array<vec4<u32>, 2>,
    data_strides: array<vec4<u32>, 2>,
    index_strides: array<vec4<u32>, 2>,
}}

@group(0) @binding(0) var<storage, read> data: array<{t}>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> outp: array<{t}>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size({WORKGROUP})
fn gather_elements_{suf}(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.y * {GRID_LIMIT}u * {WORKGROUP}u + gid.x;
    if (i >= params.len) {{ return; }}
    var rest = i;
    var src = params.off_data;
    var idx = params.off_idx;
    for (var a = {MAX_RANK}u; a > 0u; a--) {{
        let v = (a - 1u) / 4u;
        let l = (a - 1u) % 4u;
        let dim = params.dims[v][l];
        let c = rest % dim;
        rest = rest / dim;
        src += c * params.data_strides[v][l];
        idx += c * params.index_strides[v][l];
    }}
    var ix = bitcast<i32>(indices[2u * idx]);
    let high = bitcast<i32>(indices[2u * idx + 1u]);
    if (high != (ix >> 31u)) {{
        outp[params.off_out + i] = {t}(0);
        return;
    }}
    if (ix < 0) {{ ix += i32(params.axis_len); }}
    if (ix < 0 || ix >= i32(params.axis_len)) {{
        outp[params.off_out + i] = {t}(0);
        return;
    }}
    outp[params.off_out + i] = data[src + u32(ix) * params.axis_stride];
}}
"#
    ));
    s
}

#[cfg(test)]
mod tests {
    use tract_core::internal::*;
    use tract_core::ops::array::GatherElements;
    use tract_gpu::ops::gather_elements::GpuGatherElements;

    use crate::test_utils::{fill, gpu_vs_cpu, transformed};

    fn gather_on_device(
        dt: DatumType,
        data_shape: &[usize],
        indices_shape: &[usize],
        axis: usize,
    ) -> TractResult<()> {
        let len = data_shape.iter().product();
        let data = Tensor::from_shape(data_shape, &fill(3, len))?.cast_to_dt(dt)?.into_owned();
        let mut model = TypedModel::default();
        let indices = model.add_source("indices", i64::fact(indices_shape))?;
        let data = model.add_const("data", data)?;
        let y = model.wire_node("gather", GatherElements::new(axis), &[data, indices])?[0];
        model.select_output_outlets(&[y])?;
        let gpu = transformed(model.clone())?;
        crate::ensure_wgpu_coverage(&gpu)?;
        ensure!(
            gpu.nodes().iter().any(|n| n.op_is::<GpuGatherElements>()),
            "gather_elements stayed on the CPU"
        );
        let axis_len = data_shape[axis] as i64;
        let indices: Vec<i64> = (0..indices_shape.iter().product::<usize>() as i64)
            .map(|i| (i * 7 + i / 5) % (2 * axis_len) - axis_len)
            .collect();
        gpu_vs_cpu(model, Tensor::from_shape(indices_shape, &indices)?)
            .with_context(|| format!("{dt:?} {data_shape:?} {indices_shape:?} axis {axis}"))
    }

    #[test]
    fn gather_elements_runs_on_device() -> TractResult<()> {
        for dt in [f32::datum_type(), f16::datum_type()] {
            gather_on_device(dt, &[2, 12, 40, 63], &[2, 12, 40, 40], 3)?;
            gather_on_device(dt, &[4, 5, 6], &[3, 9, 2], 1)?;
            gather_on_device(dt, &[17], &[1000], 0)?;
            gather_on_device(dt, &[2, 1, 2, 3, 1, 5], &[2, 1, 2, 2, 1, 7], 5)?;
        }
        Ok(())
    }

    #[test]
    fn gather_elements_out_of_range_indices_yield_zeros() -> TractResult<()> {
        crate::context::wgpu_context();
        let mut model = TypedModel::default();
        let indices = model.add_source("indices", i64::fact([2, 4]))?;
        let data = model.add_const("data", tensor2(&[[1f32, 2., 3.], [4., 5., 6.]]))?;
        let y = model.wire_node("gather", GatherElements::new(1), &[data, indices])?[0];
        model.select_output_outlets(&[y])?;
        let rt = tract_core::runtime::runtime_for_name("wgpu")?
            .context("wgpu runtime not registered")?;
        let indices = tensor2(&[[3i64, -4, 1, i64::MAX], [-1, 1 << 40, i64::MIN, 0]]);
        let out = rt.prepare(model)?.run(tvec!(indices.into()))?.remove(0).into_tensor();
        tensor2(&[[0f32, 0., 2., 0.], [6., 0., 0., 4.]]).close_enough(&out, Approximation::Exact)
    }
}
