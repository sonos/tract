use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::cast::GpuCast;
use tract_gpu::ops::change_axes::GpuAxisOp;
use tract_gpu::ops::reduce::GpuReduce;
use tract_gpu::ops::reduce::Reducer as GpuReducer;
use tract_gpu::ops::resize::GpuResize;
use tract_gpu::ops::slice::GpuSlice;
use tract_gpu::rule_ensure;
use tract_gpu::sync::DeviceSync;
use tract_gpu::tensor::DeviceTensorExt;

use crate::ops::guided_upsample::MetalGuidedUpsample;

/// Fuses the specialized RVM refiner tail.
///
/// The archives already slice each 4-channel bilinear map into rgb and matte.
/// Rgb is multiplied by the image, matte by the image mean, the image is added
/// back onto rgb, and both results are clipped. That is the same arithmetic as
/// the unsplit `A * [rgb, mean] + b` tail, so one launch replaces the two
/// resizes, the mean, and the elementwise chain. A conv of a different shape
/// is left alone: the slices have to be channels 0..3 and 3..4 of one resize.
pub fn fuse_guided_upsample(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    resize_a: &GpuResize,
) -> TractResult<Option<TypedModelPatch>> {
    let Some(matched) = match_tail(model, node, resize_a)? else { return Ok(None) };

    let (indices, weights) = pack_plans(resize_a, matched.y_axis)?;
    let mut patch = TypedModelPatch::default();
    let src = patch.tap_model(model, matched.src)?;
    let coeff_a = patch.tap_model(model, node.inputs[0])?;
    let coeff_b = patch.tap_model(model, matched.coeff_b)?;
    let indices = device_const(&mut patch, format!("{name}.idx"), indices)?;
    let weights = device_const(&mut patch, format!("{name}.wt"), weights)?;
    let op = MetalGuidedUpsample {
        channel_axis: matched.channel_axis,
        y_axis: matched.y_axis,
        x_axis: matched.x_axis,
        lo_bits: matched.lo.to_bits(),
        hi_bits: matched.hi.to_bits(),
    };
    let outs = patch.wire_node(
        format!("{name}.guided"),
        op,
        &[src, coeff_a, coeff_b, indices, weights],
    )?;
    patch.shunt_outside(model, matched.fgr, outs[0])?;
    patch.shunt_outside(model, matched.pha, outs[1])?;
    Ok(Some(patch))
}

struct Tail {
    src: OutletId,
    coeff_b: OutletId,
    fgr: OutletId,
    pha: OutletId,
    channel_axis: usize,
    y_axis: usize,
    x_axis: usize,
    lo: f32,
    hi: f32,
}

fn match_tail(
    model: &TypedModel,
    node: &TypedNode,
    resize_a: &GpuResize,
) -> TractResult<Option<Tail>> {
    if resize_a.windows.as_slice() != [2, 2] || resize_a.axes.len() != 2 || node.inputs.len() != 1 {
        return Ok(None);
    }
    let succs = model.outlet_successors(node.id.into());
    if succs.len() != 2 {
        return Ok(None);
    }
    let left = model.node(succs[0].node);
    let right = model.node(succs[1].node);
    let (fgr_slice, pha_slice) = match (slice_range(left), slice_range(right)) {
        (Some((axis, 0, 3)), Some((axis_b, 3, 4))) if axis == axis_b => (left, right),
        (Some((axis, 3, 4)), Some((axis_b, 0, 3))) if axis == axis_b => (right, left),
        _ => return Ok(None),
    };
    let channel_axis = fgr_slice.op_as::<GpuSlice>().unwrap().inner.axis;
    let axes = spatial_axes(resize_a, channel_axis);
    let Some((y_axis, x_axis)) = axes else { return Ok(None) };
    rule_ensure!(resize_a.output_shape.len() == 4);
    rule_ensure!(resize_a.output_shape[channel_axis] == 4);

    let Some(fgr_mul) = model.single_succ(fgr_slice.id)? else { return Ok(None) };
    let Some(pha_mul) = model.single_succ(pha_slice.id)? else { return Ok(None) };
    if !is_bin(fgr_mul, "mul") || !is_bin(pha_mul, "mul") {
        return Ok(None);
    }
    let Some(src) = other_inlet(fgr_mul, fgr_slice.id.into()) else { return Ok(None) };
    let Some(mean_out) = other_inlet(pha_mul, pha_slice.id.into()) else { return Ok(None) };
    let mean = model.node(mean_out.node);
    let Some(mean_op) = mean.op_as::<GpuReduce>() else { return Ok(None) };
    if mean_op.reducer != GpuReducer::Mean || mean_op.axes.as_slice() != [channel_axis] {
        return Ok(None);
    }
    if mean.inputs.len() != 1 || image_root(model, mean.inputs[0]) != image_root(model, src) {
        return Ok(None);
    }
    let Some(src_shape) = concrete(model, src)? else { return Ok(None) };
    if src_shape.len() != 4
        || src_shape[channel_axis] != 3
        || src_shape[y_axis] != resize_a.output_shape[y_axis]
        || src_shape[x_axis] != resize_a.output_shape[x_axis]
    {
        return Ok(None);
    }
    let coeff_a_shape = concrete(model, node.inputs[0])?;
    if coeff_a_shape.as_deref().is_none_or(|shape| shape.len() != 4 || shape[channel_axis] != 4) {
        return Ok(None);
    }
    let dt = model.outlet_fact(src)?.datum_type;
    if !matches!(dt, DatumType::F16 | DatumType::F32) {
        return Ok(None);
    }
    if model.outlet_fact(node.inputs[0])?.datum_type != dt {
        return Ok(None);
    }

    let Some(fgr_add) = model.single_succ(fgr_mul.id)? else { return Ok(None) };
    let Some(pha_add) = model.single_succ(pha_mul.id)? else { return Ok(None) };
    if !is_bin(fgr_add, "add") || !is_bin(pha_add, "add") {
        return Ok(None);
    }
    let Some(b_fgr) = other_inlet(fgr_add, fgr_mul.id.into()) else { return Ok(None) };
    let Some(b_pha) = other_inlet(pha_add, pha_mul.id.into()) else { return Ok(None) };
    let b_fgr_slice = model.node(b_fgr.node);
    let b_pha_slice = model.node(b_pha.node);
    let Some((b_axis, 0, 3)) = slice_range(b_fgr_slice) else { return Ok(None) };
    let Some((b_axis_pha, 3, 4)) = slice_range(b_pha_slice) else { return Ok(None) };
    if b_axis != channel_axis || b_axis_pha != channel_axis || b_fgr_slice.inputs.len() != 1 {
        return Ok(None);
    }
    if b_fgr_slice.inputs[0].node != b_pha_slice.inputs[0].node {
        return Ok(None);
    }
    let resize_b = model.node(b_fgr_slice.inputs[0].node);
    let Some(resize_b_op) = resize_b.op_as::<GpuResize>() else { return Ok(None) };
    if !plans_match(resize_a, resize_b_op) || resize_b.inputs.len() != 1 {
        return Ok(None);
    }
    if model.outlet_successors(resize_b.id.into()).len() != 2 {
        return Ok(None);
    }
    if model.outlet_fact(resize_b.inputs[0])?.datum_type != dt {
        return Ok(None);
    }
    let Some(coeff_b_shape) = concrete(model, resize_b.inputs[0])? else { return Ok(None) };
    if coeff_b_shape.len() != 4 || coeff_b_shape[channel_axis] != 4 {
        return Ok(None);
    }

    let Some(residual) = model.single_succ(fgr_add.id)? else { return Ok(None) };
    if !is_bin(residual, "add") {
        return Ok(None);
    }
    let Some(residual_src) = other_inlet(residual, fgr_add.id.into()) else { return Ok(None) };
    if image_root(model, residual_src) != image_root(model, src) {
        return Ok(None);
    }
    let Some((fgr, lo, hi)) = clipped(model, residual.id)? else { return Ok(None) };
    let Some((pha, pha_lo, pha_hi)) = clipped(model, pha_add.id)? else { return Ok(None) };
    if pha_lo != lo || pha_hi != hi {
        return Ok(None);
    }
    // The replaced nodes have no other readers. The image and the clip bounds do.
    if model.single_succ(mean.id)?.is_none()
        || model.single_succ(fgr_slice.id)?.is_none()
        || model.single_succ(pha_slice.id)?.is_none()
        || model.single_succ(b_fgr_slice.id)?.is_none()
        || model.single_succ(b_pha_slice.id)?.is_none()
    {
        return Ok(None);
    }
    Ok(Some(Tail {
        src,
        coeff_b: resize_b.inputs[0],
        fgr,
        pha,
        channel_axis,
        y_axis,
        x_axis,
        lo,
        hi,
    }))
}

/// Channel axis plus the two resampled axes, lower axis first, must be the
/// resize. Rank 4 leaves the batch axis, which has to be 1.
fn spatial_axes(resize: &GpuResize, channel_axis: usize) -> Option<(usize, usize)> {
    if resize.output_shape.len() != 4 || channel_axis >= 4 {
        return None;
    }
    let mut axes = resize.axes.to_vec();
    axes.sort_unstable();
    if axes.len() != 2 || axes.contains(&channel_axis) {
        return None;
    }
    let batch = (0..4).find(|axis| *axis != channel_axis && !axes.contains(axis))?;
    if resize.output_shape[batch] != 1 {
        return None;
    }
    Some((axes[0], axes[1]))
}

fn pack_plans(resize: &GpuResize, y_axis: usize) -> TractResult<(Tensor, Tensor)> {
    let mut order: Vec<usize> = (0..resize.axes.len()).collect();
    order.sort_by_key(|&step| resize.axes[step]);
    ensure!(resize.axes[order[0]] == y_axis);
    let mut indices = Vec::<i32>::new();
    let mut weights = Vec::<f32>::new();
    for step in order {
        ensure!(resize.windows[step] == 2);
        let (idx, weight) = &resize.plans[step];
        indices.extend_from_slice(idx.try_as_plain_ram()?.as_slice::<i32>()?);
        weights.extend_from_slice(weight.try_as_plain_ram()?.as_slice::<f32>()?);
    }
    Ok((
        Tensor::from_shape(&[indices.len()], &indices)?,
        Tensor::from_shape(&[weights.len()], &weights)?,
    ))
}

fn plans_match(a: &GpuResize, b: &GpuResize) -> bool {
    a.axes == b.axes
        && a.windows == b.windows
        && a.output_shape == b.output_shape
        && a.plans.len() == b.plans.len()
        && a.plans.iter().zip(&b.plans).all(|((ai, aw), (bi, bw))| {
            ai.close_enough(bi, Approximation::Close).is_ok()
                && aw.close_enough(bw, Approximation::Close).is_ok()
        })
}

fn is_bin(node: &TypedNode, name: &str) -> bool {
    node.op_as::<GpuBinOp>().is_some_and(|op| op.mini_op.name().eq_ignore_ascii_case(name))
}

fn other_inlet(node: &TypedNode, known: OutletId) -> Option<OutletId> {
    let [a, b] = node.inputs.as_slice() else { return None };
    if *a == known {
        Some(*b)
    } else if *b == known {
        Some(*a)
    } else {
        None
    }
}

fn concrete(model: &TypedModel, id: OutletId) -> TractResult<Option<TVec<usize>>> {
    Ok(model.outlet_fact(id)?.shape.as_concrete().map(|shape| shape.into()))
}

/// `(axis, start, end)` for a channel slice with concrete bounds.
fn slice_range(node: &TypedNode) -> Option<(usize, i64, i64)> {
    let op = node.op_as::<GpuSlice>()?;
    Some((op.inner.axis, op.inner.start.to_i64().ok()?, op.inner.end.to_i64().ok()?))
}

/// The tensor a cast, a host/device sync, or an axis move was made from.
fn image_root(model: &TypedModel, mut id: OutletId) -> OutletId {
    loop {
        let node = model.node(id.node);
        if id.slot != 0 || node.inputs.len() != 1 {
            return id;
        }
        if node.op_is::<GpuCast>() || node.op_is::<DeviceSync>() || node.op_is::<GpuAxisOp>() {
            id = node.inputs[0];
            continue;
        }
        return id;
    }
}

/// `max(value, lo)` then `min(_, hi)`. The returned outlet is the clip result.
fn clipped(model: &TypedModel, value: usize) -> TractResult<Option<(OutletId, f32, f32)>> {
    let Some(max_node) = model.single_succ(value)? else { return Ok(None) };
    if !is_bin(max_node, "max") {
        return Ok(None);
    }
    let Some(lo_id) = other_inlet(max_node, value.into()) else { return Ok(None) };
    let Some(lo) = scalar_f32(model, lo_id)? else { return Ok(None) };
    let Some(min_node) = model.single_succ(max_node.id)? else { return Ok(None) };
    if !is_bin(min_node, "min") {
        return Ok(None);
    }
    let Some(hi_id) = other_inlet(min_node, max_node.id.into()) else { return Ok(None) };
    let Some(hi) = scalar_f32(model, hi_id)? else { return Ok(None) };
    Ok(Some((min_node.id.into(), lo, hi)))
}

fn scalar_f32(model: &TypedModel, id: OutletId) -> TractResult<Option<f32>> {
    let Some(host) = host_const(model, id)? else { return Ok(None) };
    if host.len() != 1 {
        return Ok(None);
    }
    Ok(host.cast_to_scalar::<f32>().ok())
}

fn host_const(model: &TypedModel, id: OutletId) -> TractResult<Option<Arc<Tensor>>> {
    if id.slot != 0 {
        return Ok(None);
    }
    let Some(op) = model.node(id.node).op_as::<Const>() else { return Ok(None) };
    if let Some(device) = op.val().as_device_tensor() {
        return Ok(Some(device.to_host()?));
    }
    Ok(Some(op.val().clone()))
}

fn device_const(
    patch: &mut TypedModelPatch,
    name: String,
    tensor: Tensor,
) -> TractResult<OutletId> {
    let host = Const::new(tensor.into_arc_tensor())?;
    let device = crate::transform::convert_const(&host)?;
    Ok(patch.wire_node(name, device, &[])?[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalTransform;
    use tract_core::ops::array::Slice;
    use tract_core::ops::math::add;
    use tract_core::ops::math::max;
    use tract_core::ops::math::min;
    use tract_core::ops::math::mul;
    use tract_core::ops::nn::Reduce;
    use tract_core::ops::nn::Reducer;
    use tract_core::ops::nn::resize::CoordTransformer;
    use tract_core::ops::nn::resize::Interpolator;
    use tract_core::ops::nn::resize::Nearest;
    use tract_core::ops::nn::resize::Resize;
    use tract_core::transform::ModelTransform;

    /// The split tail from the specialized RVM archive, at a tiny size.
    /// The reference accumulates in f32 from the values the GPU actually loads.
    #[test]
    fn guided_upsample_fuses_the_split_refiner_tail() -> TractResult<()> {
        run(DatumType::F32)?;
        run(DatumType::F16)
    }

    fn run(dt: DatumType) -> TractResult<()> {
        let (n, c, h, w) = (1usize, 3usize, 8usize, 12usize);
        let (ah, aw) = (4usize, 6usize);
        let src_f = seq(n * c * h * w, 1.0);
        let a_f = seq(n * 4 * ah * aw, 0.8);
        let b_f = seq(n * 4 * ah * aw, 0.6);
        let src = Tensor::from_shape(&[n, c, h, w], &src_f)?.cast_to_dt(dt)?.into_owned();
        let coeff_a = Tensor::from_shape(&[n, 4, ah, aw], &a_f)?.cast_to_dt(dt)?.into_owned();
        let coeff_b = Tensor::from_shape(&[n, 4, ah, aw], &b_f)?.cast_to_dt(dt)?.into_owned();
        let model = tail(dt)?;
        let metal = MetalTransform::default().transform_into(model)?;
        let guided: Vec<_> =
            metal.nodes().iter().filter(|node| node.op_is::<MetalGuidedUpsample>()).collect();
        ensure!(guided.len() == 1, "expected one guided upsample, got {}", guided.len());
        ensure!(metal.nodes().iter().all(|node| !node.op_is::<GpuResize>()));

        let reference_inputs = tvec![
            src.cast_to_dt(DatumType::F32)?.into_owned().into_tvalue(),
            coeff_a.cast_to_dt(DatumType::F32)?.into_owned().into_tvalue(),
            coeff_b.cast_to_dt(DatumType::F32)?.into_owned().into_tvalue(),
        ];
        let cpu = SimplePlan::new(tail(DatumType::F32)?)?.run(reference_inputs)?;
        let got = metal.into_runnable()?.run(tvec![
            src.into_tvalue(),
            coeff_a.into_tvalue(),
            coeff_b.into_tvalue()
        ])?;
        ensure!(got.len() == 2);
        ensure!(got[0].shape() == [n, c, h, w]);
        ensure!(got[1].shape() == [n, 1, h, w]);
        for slot in 0..2 {
            let reference = cpu[slot].clone().into_tensor().cast_to_dt(dt)?.into_owned();
            reference
                .close_enough(&got[slot].clone().into_tensor(), Approximation::Approximate)
                .with_context(|| format!("{dt:?} output {slot}"))?;
        }
        Ok(())
    }

    fn tail(dt: DatumType) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let src = model.add_source("src", dt.fact([1, 3, 8, 12]))?;
        let coeff_a = model.add_source("a", dt.fact([1, 4, 4, 6]))?;
        let coeff_b = model.add_source("b", dt.fact([1, 4, 4, 6]))?;
        let scales = model.add_const("scales", tensor1(&[1f32, 1.0, 2.0, 2.0]))?;
        let resize = Resize {
            coord_transformer: CoordTransformer::PytorchHalfPixel,
            interpolator: Interpolator::Linear,
            nearest: Nearest::Floor,
            optional_scales_input: Some(1),
            optional_sizes_input: None,
        };
        let up_a = model.wire_node("ra", resize.clone(), &[coeff_a, scales])?[0];
        let up_b = model.wire_node("rb", resize, &[coeff_b, scales])?[0];
        let a_rgb = model.wire_node("a_rgb", Slice::new(1, 0, 3), &[up_a])?[0];
        let a_pha = model.wire_node("a_pha", Slice::new(1, 3, 4), &[up_a])?[0];
        let b_rgb = model.wire_node("b_rgb", Slice::new(1, 0, 3), &[up_b])?[0];
        let b_pha = model.wire_node("b_pha", Slice::new(1, 3, 4), &[up_b])?[0];
        let mean = model.wire_node("mean", Reduce::new(tvec!(1), Reducer::Mean), &[src])?[0];
        let mul_rgb = model.wire_node("mul_rgb", mul(), &[a_rgb, src])?[0];
        let mul_pha = model.wire_node("mul_pha", mul(), &[a_pha, mean])?[0];
        let add_rgb = model.wire_node("add_rgb", add(), &[mul_rgb, b_rgb])?[0];
        let add_pha = model.wire_node("add_pha", add(), &[mul_pha, b_pha])?[0];
        let residual = model.wire_node("residual", add(), &[add_rgb, src])?[0];
        let zero = model.add_const("zero", scalar(dt, 0.0)?)?;
        let one = model.add_const("one", scalar(dt, 1.0)?)?;
        let fgr = model.wire_node("fgr_lo", max(), &[residual, zero])?[0];
        let fgr = model.wire_node("fgr", min(), &[fgr, one])?[0];
        let pha = model.wire_node("pha_lo", max(), &[add_pha, zero])?[0];
        let pha = model.wire_node("pha", min(), &[pha, one])?[0];
        model.select_output_outlets(&[fgr, pha])?;
        Ok(model)
    }

    fn scalar(dt: DatumType, value: f32) -> TractResult<Tensor> {
        Ok(Tensor::from_shape(&[1, 1, 1, 1], &[value])?.cast_to_dt(dt)?.into_owned())
    }

    fn seq(len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|i| ((i * 17) % 100) as f32 / 100.0 * scale - scale / 2.0).collect()
    }
}
