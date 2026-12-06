use tract_core::internal::*;
use tract_core::ops::konst::Const;
use tract_gpu::ops::binary::GpuBinOp;
use tract_gpu::ops::concat::GpuConcat;
use tract_gpu::ops::reduce::GpuReduce;
use tract_gpu::ops::reduce::Reducer;
use tract_gpu::ops::slice::GpuSlice;
use tract_gpu::sync::DeviceSync;
use tract_gpu::tensor::DeviceTensorExt;

use crate::ops::guided_upsample::WgpuGuidedUpsample;
use crate::ops::resize2d::WgpuResize2d;

macro_rules! guided_ensure {
    ($model:expr, $node:expr, $cond:expr) => {
        if !$cond {
            return miss($model, $node, stringify!($cond));
        }
    };
}

/// Fuses the RVM refiner tail. One bilinear resize feeds `A * [rgb, mean]`, the
/// other is `b`, the image is added back onto the first three channels, and
/// both results are clipped. The sizes are whatever the two resizes already
/// computed, so an Auto-R capture and a fixed ratio take the same kernel.
pub fn fuse_guided_upsample(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    resize_a: &WgpuResize2d,
) -> TractResult<Option<TypedModelPatch>> {
    if crate::kernels::TRACT_DISABLE_WGPU_GUIDED_UPSAMPLE.get() {
        return Ok(None);
    }
    if resize_a.window_h != 2 || resize_a.window_w != 2 {
        return miss(model, node, "window");
    }
    let Some(mul) = model.single_succ(node.id)? else { return miss(model, node, "no single succ") };
    if !is_bin(mul, "mul") {
        return miss(model, node, &format!("succ {} is {}", mul.name, mul.op().name()));
    }
    let resize_out = node.id.into();
    let Some(fine) = other_inlet(mul, resize_out) else { return miss(model, node, "mul inlet") };
    let concat = model.node(fine.node);
    let Some(concat_op) = concat.op_as::<GpuConcat>() else {
        return miss(model, node, &format!("fine {} is {}", concat.name, concat.op().name()));
    };
    guided_ensure!(model, node, concat_op.axis == 1 && concat.inputs.len() == 2);
    guided_ensure!(model, node, fine == concat.id.into());
    let Some(src) = inlet_with_channels(model, &concat.inputs, 3)? else {
        return miss(model, node, "no 3-ch concat input");
    };
    let Some(mean_out) = inlet_with_channels(model, &concat.inputs, 1)? else {
        return miss(model, node, "no 1-ch concat input");
    };
    guided_ensure!(model, node, concat.inputs[0] == src && concat.inputs[1] == mean_out);
    let mean = model.node(mean_out.node);
    let Some(mean_op) = mean.op_as::<GpuReduce>() else {
        return miss(model, node, &format!("mean {} is {}", mean.name, mean.op().name()));
    };
    guided_ensure!(model, node, mean_op.reducer == Reducer::Mean && mean_op.axes.as_slice() == [1]);
    guided_ensure!(
        model,
        node,
        mean.inputs.len() == 1 && image_root(model, mean.inputs[0]) == image_root(model, src)
    );
    let Some(add) = model.single_succ(mul.id)? else { return miss(model, node, "mul succ") };
    guided_ensure!(model, node, is_bin(add, "add"));
    let Some(resize_b_out) = other_inlet(add, mul.id.into()) else {
        return miss(model, node, "add inlet");
    };
    let resize_b = model.node(resize_b_out.node);
    let Some(resize_b_op) = resize_b.op_as::<WgpuResize2d>() else {
        return miss(model, node, &format!("b {} is {}", resize_b.name, resize_b.op().name()));
    };
    guided_ensure!(model, node, resize_b_op.window_h == 2 && resize_b_op.window_w == 2);
    guided_ensure!(model, node, resize_b_op.output_shape == resize_a.output_shape);
    guided_ensure!(model, node, resize_b_out == resize_b.id.into());
    let a_in = node.inputs[0];
    let b_in = resize_b.inputs[0];
    let src_shape = concrete(model, src)?;
    let a_shape = concrete(model, a_in)?;
    let b_shape = concrete(model, b_in)?;
    let Some([1, 3, h, w]) = src_shape.as_deref() else {
        return miss(model, node, &format!("src shape {src_shape:?}"));
    };
    let Some([1, 4, _, _]) = a_shape.as_deref() else {
        return miss(model, node, &format!("a shape {a_shape:?}"));
    };
    guided_ensure!(model, node, b_shape.as_deref() == a_shape.as_deref());
    guided_ensure!(model, node, resize_a.output_shape.as_slice() == [1, 4, *h, *w]);
    let dt = model.outlet_fact(src)?.datum_type;
    guided_ensure!(model, node, matches!(dt, DatumType::F32 | DatumType::F16));
    guided_ensure!(model, node, model.outlet_fact(a_in)?.datum_type == dt);
    guided_ensure!(model, node, model.outlet_fact(b_in)?.datum_type == dt);
    for (left, right) in node.inputs[1..5].iter().zip(&resize_b.inputs[1..5]) {
        if !consts_match(model, *left, *right)? {
            return miss(model, node, "plans differ");
        }
    }
    let succs = model.outlet_successors(add.id.into());
    guided_ensure!(model, node, succs.len() == 2);
    let left = model.node(succs[0].node);
    let right = model.node(succs[1].node);
    let (fgr_slice, pha_slice) = match (slice_range(left), slice_range(right)) {
        (Some((0, 3)), Some((3, 4))) => (left, right),
        (Some((3, 4)), Some((0, 3))) => (right, left),
        _ => {
            return miss(
                model,
                node,
                &format!(
                    "slices {} {} and {} {}",
                    left.name,
                    left.op().name(),
                    right.name,
                    right.op().name()
                ),
            );
        }
    };
    guided_ensure!(model, node, fgr_slice.inputs.as_slice() == [add.id.into()]);
    guided_ensure!(model, node, pha_slice.inputs.as_slice() == [add.id.into()]);
    let Some(fgr_add) = model.single_succ(fgr_slice.id)? else {
        return miss(model, node, "fgr slice succ");
    };
    guided_ensure!(model, node, is_bin(fgr_add, "add"));
    guided_ensure!(
        model,
        node,
        other_inlet(fgr_add, fgr_slice.id.into())
            .is_some_and(|other| image_root(model, other) == image_root(model, src))
    );
    let Some((fgr_clip, lo, hi)) = clipped(model, fgr_add.id)? else {
        return miss(model, node, "fgr clip");
    };
    let Some(pha_clip) = clipped(model, pha_slice.id)? else {
        return miss(model, node, "pha clip");
    };
    guided_ensure!(model, node, pha_clip.1 == lo && pha_clip.2 == hi);
    guided_ensure!(model, node, model.single_succ(concat.id)?.is_some());
    guided_ensure!(model, node, model.single_succ(mean.id)?.is_some());
    guided_ensure!(model, node, model.single_succ(resize_b.id)?.is_some());

    let mut patch = TypedModelPatch::default();
    let mut taps = tvec![];
    for inlet in [src, a_in, b_in] {
        taps.push(patch.tap_model(model, inlet)?);
    }
    let (indices, weights) = packed_plans(model, &node.inputs[1..5])?;
    taps.push(device_const(&mut patch, format!("{node_name}.idx"), indices)?);
    taps.push(device_const(&mut patch, format!("{node_name}.wt"), weights)?);
    let op = WgpuGuidedUpsample { lo_bits: lo.to_bits(), hi_bits: hi.to_bits() };
    let outs = patch.wire_node(format!("{node_name}.guided"), op, &taps)?;
    patch.shunt_outside(model, fgr_clip, outs[0])?;
    patch.shunt_outside(model, pha_clip.0, outs[1])?;
    Ok(Some(patch))
}

fn miss(model: &TypedModel, node: &TypedNode, why: &str) -> TractResult<Option<TypedModelPatch>> {
    let _ = (model, node, why);
    Ok(None)
}

/// The host tensor a device copy was made from. Sync nodes are not part of the tail.
fn image_root(model: &TypedModel, mut id: OutletId) -> OutletId {
    loop {
        let node = model.node(id.node);
        if id.slot == 0
            && node.op_is::<DeviceSync>()
            && let [input] = node.inputs.as_slice()
        {
            id = *input;
            continue;
        }
        return id;
    }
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
    Ok(model.outlet_fact(id)?.shape.as_concrete().map(|s| s.into()))
}

fn inlet_with_channels(
    model: &TypedModel,
    inlets: &[OutletId],
    channels: usize,
) -> TractResult<Option<OutletId>> {
    for inlet in inlets {
        if let Some(shape) = concrete(model, *inlet)?
            && shape.len() == 4
            && shape[1] == channels
        {
            return Ok(Some(*inlet));
        }
    }
    Ok(None)
}

fn slice_range(node: &TypedNode) -> Option<(i64, i64)> {
    let op = node.op_as::<GpuSlice>()?;
    if op.inner.axis != 1 {
        return None;
    }
    Some((op.inner.start.to_i64().ok()?, op.inner.end.to_i64().ok()?))
}

/// `max(value, lo)` then `min(_, hi)`, either operand order. The returned
/// outlet is the clip result.
fn clipped(model: &TypedModel, value: usize) -> TractResult<Option<(OutletId, f32, f32)>> {
    let Some(max_node) = model.single_succ(value)? else { return Ok(None) };
    if !is_bin(max_node, "max") {
        return Ok(None);
    }
    let Some(max_src) = other_inlet(max_node, value.into()) else { return Ok(None) };
    let Some(lo) = scalar_f32(model, max_src)? else { return Ok(None) };
    let Some(min_node) = model.single_succ(max_node.id)? else { return Ok(None) };
    if !is_bin(min_node, "min") {
        return Ok(None);
    }
    let Some(min_src) = other_inlet(min_node, max_node.id.into()) else { return Ok(None) };
    let Some(hi) = scalar_f32(model, min_src)? else { return Ok(None) };
    Ok(Some((min_node.id.into(), lo, hi)))
}

fn scalar_f32(model: &TypedModel, id: OutletId) -> TractResult<Option<f32>> {
    let Some(host) = host_const(model, id)? else { return Ok(None) };
    if host.len() != 1 {
        return Ok(None);
    }
    Ok(host.cast_to_scalar::<f32>().ok())
}

fn consts_match(model: &TypedModel, a: OutletId, b: OutletId) -> TractResult<bool> {
    if a == b {
        return Ok(true);
    }
    let (Some(left), Some(right)) = (host_const(model, a)?, host_const(model, b)?) else {
        return Ok(false);
    };
    Ok(left.close_enough(&right, Approximation::Close).is_ok())
}

fn packed_plans(model: &TypedModel, plans: &[OutletId]) -> TractResult<(Tensor, Tensor)> {
    let [ih, wh, iw, ww] = plans else { bail!("a resize plan has four tables") };
    let ih = host_const(model, *ih)?.context("row indices")?;
    let wh = host_const(model, *wh)?.context("row weights")?;
    let iw = host_const(model, *iw)?.context("column indices")?;
    let ww = host_const(model, *ww)?.context("column weights")?;
    Ok((pack_pair::<i32>(&ih, &iw)?, pack_pair::<f32>(&wh, &ww)?))
}

fn pack_pair<T: Datum + Copy>(left: &Tensor, right: &Tensor) -> TractResult<Tensor> {
    let mut values = left.try_as_plain_ram()?.as_slice::<T>()?.to_vec();
    values.extend_from_slice(right.try_as_plain_ram()?.as_slice::<T>()?);
    Tensor::from_shape(&[values.len()], &values)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::resize2d::WgpuResize2d;
    use crate::test_utils::{fill, transformed};
    use tract_core::ops::array::Slice;
    use tract_core::ops::array::TypedConcat;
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

    #[test]
    fn guided_upsample_matches_the_unfused_tail() -> TractResult<()> {
        let mut model = TypedModel::default();
        let src = model.add_source("src", f32::fact([1, 3, 8, 12]))?;
        let a = model.add_source("a", f32::fact([1, 4, 4, 6]))?;
        let b = model.add_source("b", f32::fact([1, 4, 4, 6]))?;
        let scales = model.add_const("scales", tensor1(&[1f32, 1.0, 2.0, 2.0]))?;
        let resize = Resize {
            coord_transformer: CoordTransformer::PytorchHalfPixel,
            interpolator: Interpolator::Linear,
            nearest: Nearest::Floor,
            optional_scales_input: Some(1),
            optional_sizes_input: None,
        };
        let ra = model.wire_node("ra", resize.clone(), &[a, scales])?[0];
        let rb = model.wire_node("rb", resize, &[b, scales])?[0];
        let mean =
            model.wire_node("mean", Reduce { axes: tvec!(1), reducer: Reducer::Mean }, &[src])?[0];
        let fine = model.wire_node("fine", TypedConcat::new(1), &[src, mean])?[0];
        let prod = model.wire_node("prod", mul(), &[ra, fine])?[0];
        let sum = model.wire_node("sum", add(), &[prod, rb])?[0];
        let fgr_s = model.wire_node("fgr_s", Slice::new(1, 0, 3), &[sum])?[0];
        let pha_s = model.wire_node("pha_s", Slice::new(1, 3, 4), &[sum])?[0];
        let zero = model.add_const("zero", Tensor::from_shape(&[1, 1, 1, 1], &[0f32])?)?;
        let one = model.add_const("one", Tensor::from_shape(&[1, 1, 1, 1], &[1f32])?)?;
        let fgr = model.wire_node("fgr_add", add(), &[fgr_s, src])?[0];
        let fgr = model.wire_node("fgr_lo", max(), &[fgr, zero])?[0];
        let fgr = model.wire_node("fgr", min(), &[fgr, one])?[0];
        let pha = model.wire_node("pha_lo", max(), &[pha_s, zero])?[0];
        let pha = model.wire_node("pha", min(), &[pha, one])?[0];
        model.select_output_outlets(&[fgr, pha])?;

        let fused = transformed(model.clone())?;
        ensure!(fused.nodes().iter().any(|n| n.op_is::<WgpuGuidedUpsample>()));
        ensure!(fused.nodes().iter().all(|n| !n.op_is::<WgpuResize2d>()));

        let src_t = Tensor::from_shape(&[1, 3, 8, 12], &fill(1, 3 * 8 * 12))?;
        let a_t = Tensor::from_shape(&[1, 4, 4, 6], &fill(2, 4 * 4 * 6))?;
        let b_t = Tensor::from_shape(&[1, 4, 4, 6], &fill(3, 4 * 4 * 6))?;
        let cpu = SimplePlan::new(model.clone())?;
        crate::context::wgpu_context();
        let rt = tract_core::runtime::runtime_for_name("wgpu")?
            .context("wgpu runtime not registered")?;
        let gpu = rt.prepare(model)?;
        let inputs = tvec!(src_t.clone().into(), a_t.clone().into(), b_t.clone().into());
        let g = gpu.run(inputs.clone())?;
        let c = cpu.run(inputs)?;
        g[0].clone()
            .into_tensor()
            .close_enough(&c[0].clone().into_tensor(), Approximation::Approximate)?;
        g[1].clone()
            .into_tensor()
            .close_enough(&c[1].clone().into_tensor(), Approximation::Approximate)?;
        Ok(())
    }
}
