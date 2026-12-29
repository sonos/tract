use crate::model::{OnnxOpRegister, ParsingContext};
use crate::pb::NodeProto;
use tract_core::ops::cast::cast;
use tract_hir::internal::*;
use tract_hir::ops::quant::*;

pub fn register_all_ops(reg: &mut OnnxOpRegister) {
    reg.insert("QuantizeLinear", quantize_linear);
    reg.insert("DequantizeLinear", dequantize_linear);
    reg.insert("DynamicQuantizeLinear", dynamic_quantize_linear);
    reg.insert("DynQuantLinear", dyn_quant_linear);
}

fn dyn_quant_linear(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let has_bias = node.input.len() > 3 && !node.input[3].is_empty();
    let has_offset = node.input.len() > 4 && !node.input[4].is_empty();
    ensure!(!has_offset || has_bias, "DynQuantLinear: w_offset (input 4) requires bias (input 3)");
    let op = DynQuantLinearExpansion { k_axis: node.get_attr("k_axis")?, has_bias, has_offset };
    Ok((expand(op), vec![]))
}

fn normalize_k_axis(k_axis: i64, rank: usize) -> TractResult<usize> {
    let axis = if k_axis < 0 { k_axis + rank as i64 } else { k_axis };
    ensure!(
        (0..rank as i64).contains(&axis),
        "DynQuantLinear: k_axis {k_axis} out of range for rank {rank}"
    );
    Ok(axis as usize)
}

/// `DynQuantLinear(x, wq, w_scale[, bias[, w_offset]])`: `wq` is a constant i8 `[m, k]` matrix,
/// `w_scale`, `bias` and `w_offset` constant `[m]` vectors, `w_offset` requiring `bias`. Row `i` of
/// the weights is `w_scale[i] * wq[i] + w_offset[i]`; `x` is quantised on the fly, see
/// [`tract_core::ops::matmul::dyn_quant::DynQuantLinear`]. This is a tract-specific custom ONNX
/// node (bare `DynQuantLinear`, not standard ONNX).
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct DynQuantLinearExpansion {
    k_axis: i64,
    has_bias: bool,
    has_offset: bool,
}

impl Expansion for DynQuantLinearExpansion {
    fn name(&self) -> StaticName {
        "DynQuantLinear".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> TractResult<()> {
        check_input_arity(inputs, 3 + self.has_bias as usize + self.has_offset as usize)?;
        check_output_arity(outputs, 1)?;
        // The activation may be f32 or f16; the output has the same element type.
        s.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        s.equals(&inputs[0].rank, &outputs[0].rank)?;
        let k_axis = self.k_axis;
        s.given_2(&inputs[0].shape, &inputs[1].shape, move |s, x, w| {
            ensure!(!w.is_empty(), "DynQuantLinear: weights shape is unknown");
            let mut shape: TVec<TDim> = x.iter().cloned().collect();
            let axis = normalize_k_axis(k_axis, shape.len())?;
            ensure!(w.len() == 2, "DynQuantLinear: weights shape {w:?} is not a matrix");
            ensure!(
                x[axis] == w[1],
                "DynQuantLinear: input dimension {:?} on k_axis {axis} differs from weights dimension {:?}",
                x[axis],
                w[1]
            );
            shape[axis] = w[0].clone();
            s.equals(&outputs[0].shape, ShapeFactoid::from(shape))
        })
    }

    fn wire(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        use tract_core::ops::matmul::dyn_quant::DynQuantLinear;
        let konst = |ix: usize| -> TractResult<Arc<Tensor>> {
            target
                .outlet_fact(inputs[ix])?
                .konst
                .clone()
                .with_context(|| format!("{prefix}: input {ix} must be constant"))
        };
        let (wq, scale) = (konst(1)?, konst(2)?);
        ensure!(wq.rank() == 2, "{prefix}: weights must be a matrix");
        let (m, k) = (wq.shape()[0], wq.shape()[1]);
        let bias = if self.has_bias {
            Some(konst(3)?.try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
        } else {
            None
        };
        let offset = if self.has_offset {
            Some(konst(4)?.try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
        } else {
            None
        };
        let rank = target.outlet_fact(inputs[0])?.rank();
        let k_axis = normalize_k_axis(self.k_axis, rank)?;
        let mut gemm = tract_linalg::dyn_quant::DynQuantGemm::new(
            wq.try_as_plain_ram()?.as_slice::<i8>()?,
            m,
            k,
            scale.try_as_plain_ram()?.as_slice::<f32>()?.to_vec(),
            bias,
        )?;
        if let Some(offset) = offset {
            gemm = gemm.with_offset(offset)?;
        }
        target.wire_node(prefix, DynQuantLinear { gemm: Arc::new(gemm), k_axis }, &[inputs[0]])
    }
}

fn quantize_linear(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let axis = quantization_axis(node)?;
    let op = QuantizeLinear::new((node.input.len() == 3).then_some(2), axis);
    Ok((expand(op), vec![]))
}

fn dequantize_linear(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let axis = quantization_axis(node)?;
    let op = DequantizeLinear::new((node.input.len() == 3).then_some(2), axis);
    Ok((expand(op), vec![]))
}

fn quantization_axis(node: &NodeProto) -> TractResult<i64> {
    let block_size = node.get_attr_opt::<i64>("block_size")?.unwrap_or(0);
    ensure!(block_size == 0, "{}: blocked quantization is not supported", node.op_type);
    Ok(node.get_attr_opt("axis")?.unwrap_or(1))
}

/// Reshapes a per-axis scale or zero point so that it broadcasts along `axis` of a rank `rank`
/// tensor, as f32.
fn per_axis_param(param: &Tensor, axis: i64, rank: usize) -> TractResult<Tensor> {
    let axis = resolve_axis(axis, rank)?;
    let mut shape = tvec![1; rank];
    shape[axis] = param.len();
    param.cast_to::<f32>()?.into_owned().into_shape(&shape)
}

fn dynamic_quantize_linear(
    _ctx: &ParsingContext,
    _node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let op = DynamicQuantizeLinear::new();
    Ok((expand(op), vec![]))
}

#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
pub struct QuantizeLinear {
    optional_zero_point_input: Option<usize>,
    axis: i64,
}

impl Expansion for QuantizeLinear {
    fn name(&self) -> StaticName {
        "QuantizeLinear".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> TractResult<()> {
        check_input_arity(inputs, 2 + self.optional_zero_point_input.is_some() as usize)?;
        check_output_arity(outputs, 1)?;
        //         s.equals(&inputs[1].rank, 0)?; broken in Onnx test suite
        s.equals(&inputs[1].datum_type, f32::datum_type())?;
        if self.optional_zero_point_input.is_some() {
            s.equals(&outputs[0].datum_type, &inputs[2].datum_type)?;
        //            s.equals(&inputs[2].rank, 0)?; // broken in Onnx test suite
        } else {
            s.equals(&outputs[0].datum_type, u8::datum_type())?;
        }
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        use tract_hir::ops::quant::*;
        let scales =
            target.outlet_fact(inputs[1])?.konst.clone().context("y_scale must be a const")?;
        let zero_point = if self.optional_zero_point_input.is_some() {
            target
                .outlet_fact(inputs[2])?
                .konst
                .as_ref()
                .context("y_zero_point must be a const")?
                .clone()
        } else {
            rctensor0(0u8)
        };
        if scales.len() > 1 || zero_point.len() > 1 {
            return self.wire_per_axis(prefix, target, inputs[0], &scales, &zero_point);
        }
        let scale = scales.try_as_plain_ram()?.as_slice::<f32>()?[0].recip();
        let op: Box<dyn TypedOp> = if zero_point.datum_type() == u8::datum_type() {
            Box::new(quantize_linear_u8(scale, zero_point.try_as_plain_ram()?.as_slice::<u8>()?[0]))
        } else {
            Box::new(quantize_linear_i8(scale, zero_point.try_as_plain_ram()?.as_slice::<i8>()?[0]))
        };
        target.wire_node(prefix, op, &[inputs[0]])
    }
}

impl QuantizeLinear {
    /// `saturate(round_half_to_even(x / scale) + zero_point)` with scale and zero point
    /// broadcast along `axis`.
    fn wire_per_axis(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        x: OutletId,
        scales: &Tensor,
        zero_point: &Tensor,
    ) -> TractResult<TVec<OutletId>> {
        use tract_core::ops::math::{add, div, max, min, round_half_to_even};
        let dt = zero_point.datum_type();
        let (lo, hi) = match dt {
            DatumType::U8 => (u8::MIN as f32, u8::MAX as f32),
            DatumType::I8 => (i8::MIN as f32, i8::MAX as f32),
            _ => bail!("QuantizeLinear: unsupported per-axis output type {dt:?}"),
        };
        let rank = target.outlet_fact(x)?.rank();
        let scale = per_axis_param(scales, self.axis, rank)?;
        let scale = target.add_const(format!("{prefix}.scale"), scale)?;
        let zero_point = per_axis_param(zero_point, self.axis, rank)?;
        let zero_point = target.add_const(format!("{prefix}.zero_point"), zero_point)?;
        let lo =
            target.add_const(format!("{prefix}.lo"), tensor0(lo).broadcast_into_rank(rank)?)?;
        let hi =
            target.add_const(format!("{prefix}.hi"), tensor0(hi).broadcast_into_rank(rank)?)?;
        let mut wire = target.wire_node(format!("{prefix}.cast"), cast(f32::datum_type()), &[x])?;
        wire = target.wire_node(format!("{prefix}.div"), div(), &[wire[0], scale])?;
        wire = target.wire_node(format!("{prefix}.round"), round_half_to_even(), &wire)?;
        wire = target.wire_node(format!("{prefix}.add"), add(), &[wire[0], zero_point])?;
        wire = target.wire_node(format!("{prefix}.max"), max(), &[wire[0], lo])?;
        wire = target.wire_node(format!("{prefix}.min"), min(), &[wire[0], hi])?;
        target.wire_node(prefix, cast(dt), &wire)
    }
}

#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
pub struct DequantizeLinear {
    optional_zero_point_input: Option<usize>,
    axis: i64,
}

impl Expansion for DequantizeLinear {
    fn name(&self) -> StaticName {
        "DequantizeLinear".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> TractResult<()> {
        check_input_arity(inputs, 2 + self.optional_zero_point_input.is_some() as usize)?;
        check_output_arity(outputs, 1)?;
        //         s.equals(&inputs[1].rank, 0)?; broken in Onnx test suite
        s.equals(&inputs[1].datum_type, f32::datum_type())?;
        s.equals(&outputs[0].datum_type, f32::datum_type())?;
        if self.optional_zero_point_input.is_some() {
            s.equals(&inputs[0].datum_type, &inputs[2].datum_type)?;
            //            s.equals(&inputs[2].rank, 0)?; // broken in Onnx test suite
        }
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let scales =
            target.outlet_fact(inputs[1])?.konst.clone().context("y_scale must be a const")?;
        let zero_point = if self.optional_zero_point_input.is_some() {
            target
                .outlet_fact(inputs[2])?
                .konst
                .as_ref()
                .context("y_zero_point must be a const")?
                .clone()
        } else {
            rctensor0(0u8)
        };
        if scales.len() > 1 || zero_point.len() > 1 {
            use tract_core::ops::math::{mul, sub};
            let rank = target.outlet_fact(inputs[0])?.rank();
            let scale = per_axis_param(&scales, self.axis, rank)?;
            let scale = target.add_const(format!("{prefix}.scale"), scale)?;
            let zero_point = per_axis_param(&zero_point, self.axis, rank)?;
            let zero_point = target.add_const(format!("{prefix}.zero_point"), zero_point)?;
            let x = target.wire_node(
                format!("{prefix}.cast"),
                cast(f32::datum_type()),
                &[inputs[0]],
            )?;
            let x = target.wire_node(format!("{prefix}.sub"), sub(), &[x[0], zero_point])?;
            return target.wire_node(prefix, mul(), &[x[0], scale]);
        }
        let scale = scales.try_as_plain_ram()?.as_slice::<f32>()?[0];
        let op: Box<dyn TypedOp> = if zero_point.datum_type() == u8::datum_type() {
            Box::new(DequantizeLinearF32::new(
                scale,
                zero_point.try_as_plain_ram()?.as_slice::<u8>()?[0] as i32,
            ))
        } else if zero_point.datum_type() == i8::datum_type() {
            Box::new(DequantizeLinearF32::new(
                scale,
                zero_point.try_as_plain_ram()?.as_slice::<i8>()?[0] as i32,
            ))
        } else {
            Box::new(DequantizeLinearF32::new(
                scale,
                zero_point.try_as_plain_ram()?.as_slice::<i32>()?[0],
            ))
        };
        target.wire_node(prefix, op, &[inputs[0]])
    }
}

#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
pub struct DynamicQuantizeLinear {}

impl Expansion for DynamicQuantizeLinear {
    fn name(&self) -> StaticName {
        "DynamicQuantizeLinear".into()
    }

    fn nboutputs(&self) -> TractResult<usize> {
        Ok(3)
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> TractResult<()> {
        check_input_arity(inputs, 1)?;
        check_output_arity(outputs, 3)?;
        s.equals(&inputs[0].datum_type, f32::datum_type())?;
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        s.equals(&outputs[0].datum_type, u8::datum_type())?;
        s.equals(&outputs[1].datum_type, f32::datum_type())?;
        s.equals(&outputs[1].rank, 0)?;
        s.equals(&outputs[2].datum_type, u8::datum_type())?;
        s.equals(&outputs[2].rank, 0)?;

        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let op: Box<dyn TypedOp> = Box::new(DynamicQuantizeLinearU8::new());
        target.wire_node(format!("{prefix}.dynamic_quantize"), op, &[inputs[0]])
    }
}

fn dynamic_quantize_linear_f32_u8(x: f32, scale: f32, zero_point: u8) -> u8 {
    // Next to 1.5 * 2^23 an f32 has no fraction: adding it rounds the ties to even as
    // `round_ties_even` does, and leaves the integer in the low bits. On x86-64 without SSE4.1, the
    // default target, `round_ties_even` is a call to libm, and a cast to i32 is not vectorised.
    const SHIFT: f32 = 12_582_912.;
    let x = x / scale;
    // Values further away end up at the same bound of u8. A NaN gives the zero point.
    let x = if x.is_nan() { 0. } else { x.clamp(-256., 256.) };
    let rounded = (x + SHIFT).to_bits() as i32 - SHIFT.to_bits() as i32;
    (rounded + zero_point as i32).clamp(u8::MIN as i32, u8::MAX as i32) as u8
}

fn dynamic_quantize_linear_u8(scale: f32, zero_point: u8, xs: &[f32], ys: &mut [u8]) {
    xs.iter()
        .zip(ys.iter_mut())
        .for_each(|(x, y)| *y = dynamic_quantize_linear_f32_u8(*x, scale, zero_point));
}

/// The min and max of `xs` together with 0, which the quantized range must include.
///
/// Folded in sixteen independent lanes so the loop carries no element-to-element dependency.
/// Each lane keeps the compare-and-select `if v < acc { v } else { acc }`: a NaN never replaces
/// a lane and -0.0 never replaces the +0.0 seed, so the result matches a single scalar fold.
fn min_max_with_zero(xs: &[f32]) -> (f32, f32) {
    const LANES: usize = 16;
    let mut lo = [0f32; LANES];
    let mut hi = [0f32; LANES];
    let mut chunks = xs.chunks_exact(LANES);
    for c in &mut chunks {
        for ((l, h), &v) in lo.iter_mut().zip(hi.iter_mut()).zip(c) {
            *l = if v < *l { v } else { *l };
            *h = if v > *h { v } else { *h };
        }
    }
    let (mut min, mut max) = (0f32, 0f32);
    for &v in lo.iter().chain(chunks.remainder()) {
        min = if v < min { v } else { min };
    }
    for &v in hi.iter().chain(chunks.remainder()) {
        max = if v > max { v } else { max };
    }
    (min, max)
}

fn scale_and_zero_point(xs: &[f32]) -> (f32, u8) {
    let (min, max) = min_max_with_zero(xs);

    // quantize range
    let min_t = u8::MIN as f32;
    let max_t = u8::MAX as f32;

    let scale = (max - min) / max_t;

    let zero_point = -min / scale;
    let zero_point = zero_point.round_ties_even();
    // clipping to [0, 255]
    let zero_point = zero_point.max(min_t);
    let zero_point = zero_point.min(max_t);

    let zero_point: u8 = zero_point as u8;

    (scale, zero_point)
}

#[derive(Clone, Debug, new, Hash, PartialEq, Eq)]
pub struct DynamicQuantizeLinearU8;

impl Op for DynamicQuantizeLinearU8 {
    fn name(&self) -> StaticName {
        "DynamicQuantizeLinearU8".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![])
    }

    fn validation(&self) -> Validation {
        Validation::Accurate
    }

    op_as_typed_op!();
}

impl EvalOp for DynamicQuantizeLinearU8 {
    op_out_of_plan!();
    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = &inputs[0];
        let input = input.cast_to::<f32>()?;
        let (scale, zero_point) =
            scale_and_zero_point(input.try_as_plain_ram()?.as_slice::<f32>()?);

        let mut dst = unsafe { Tensor::uninitialized_dt(u8::datum_type(), input.shape())? };
        // We cannot use quantize_linear_u8 here because it does `x * scale.recip()`
        // instead of `x / scale`. This change some number enough to be rounded to another integer.
        dynamic_quantize_linear_u8(
            scale,
            zero_point,
            input.try_as_plain_ram()?.as_slice::<f32>()?,
            dst.try_as_plain_ram_mut()?.as_slice_mut::<u8>()?,
        );

        let quantized_tensor = dst.into_tvalue();
        let scale_tensor = tensor0(scale).into();
        let zero_point_tensor = tensor0(zero_point).into();

        Ok(tvec!(quantized_tensor, scale_tensor, zero_point_tensor))
    }
}

impl TypedOp for DynamicQuantizeLinearU8 {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut quantized_fact = inputs[0].clone();
        quantized_fact.datum_type = u8::datum_type();
        let scale_fact = f32::fact([0; 0]);
        let zero_fact = u8::fact([0; 0]);
        Ok(tvec!(quantized_fact, scale_fact, zero_fact))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_ndarray::arr1;

    // Data for tests is from:
    // https://github.com/onnx/onnx/blob/master/docs/Operators.md#DynamicQuantizeLinear
    #[test]
    fn test_scale_and_zero_point() {
        let data: [(&[f32], f32, u8); 3] = [
            (&[0., 2., -3., -2.5, 1.34, 0.5], 0.019_607_844, 153),
            (&[-1., -2.1, -1.3, -2.5, -3.34, -4.], 0.015_686_275, 255),
            (&[1., 2.1, 1.3, 2.5, 3.34, 4., 1.5, 2.6, 3.9, 4., 3., 2.345], 0.015_686_275, 0),
        ];

        let epsilon = 0.00000001;
        for (v, scale_ok, zero_point_ok) in &data {
            let (scale, zero_point) = scale_and_zero_point(v);
            assert!((scale - scale_ok).abs() < epsilon);
            assert_eq!(zero_point, *zero_point_ok);
        }
    }

    #[test]
    fn test_dynamic_quantize_linear_u8() {
        let data: [(&[f32], &[u8]); 3] = [
            (&[0., 2., -3., -2.5, 1.34, 0.5], &[153, 255, 0, 26, 221, 179]),
            (&[-1., -2.1, -1.3, -2.5, -3.34, -4.], &[191, 121, 172, 96, 42, 0]),
            (
                &[1., 2.1, 1.3, 2.5, 3.34, 4., 1.5, 2.6, 3.9, 4., 3., 2.345],
                &[64, 134, 83, 159, 213, 255, 96, 166, 249, 255, 191, 149],
            ),
        ];

        for (v, quantized_ok) in &data {
            let v = arr1(v).into_dyn();
            let (scale, zero_point) = scale_and_zero_point(v.as_slice().unwrap());

            // same shape of v but with u8 type, values will be overwritten
            let mut quantized = v.mapv(|_| 0_u8);
            dynamic_quantize_linear_u8(
                scale,
                zero_point,
                v.as_slice().unwrap(),
                quantized.as_slice_mut().unwrap(),
            );
            assert_eq!(quantized.as_slice().unwrap(), *quantized_ok);
        }
    }

    /// The lane fold against the scalar fold it replaced, across lengths that leave every
    /// remainder size, with NaN, signed zeros and infinities mixed in.
    #[test]
    fn min_max_with_zero_matches_scalar_fold() {
        fn scalar(xs: &[f32]) -> (f32, f32) {
            xs.iter().fold((0., 0.), |(a_min, a_max), &v| {
                if v < a_min {
                    (v, a_max)
                } else if v > a_max {
                    (a_min, v)
                } else {
                    (a_min, a_max)
                }
            })
        }
        let specials = [f32::NAN, -0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, -1e-30, 1e30];
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for len in 0..80 {
            for _ in 0..50 {
                let xs: Vec<f32> = (0..len)
                    .map(|_| {
                        let r = next();
                        if r % 7 == 0 {
                            specials[(r >> 8) as usize % specials.len()]
                        } else {
                            (r as i32 as f32) / 1e7
                        }
                    })
                    .collect();
                let (a, b) = (min_max_with_zero(&xs), scalar(&xs));
                assert_eq!(
                    (a.0.to_bits(), a.1.to_bits()),
                    (b.0.to_bits(), b.1.to_bits()),
                    "{xs:?}"
                );
            }
        }
    }

    #[cfg(test)]
    mod dyn_quant_linear_tests {
        use crate::pb::*;
        use prost::Message;
        use tract_hir::internal::*;

        const SHAPE: [usize; 4] = [1, 4, 3, 5];
        const K_AXIS: usize = 1;
        const M: usize = 6;

        fn value_info(name: &str, dims: &[i64], elem_type: i32) -> ValueInfoProto {
            let dim = dims
                .iter()
                .map(|d| tensor_shape_proto::Dimension {
                    denotation: String::new(),
                    value: Some(tensor_shape_proto::dimension::Value::DimValue(*d)),
                })
                .collect();
            ValueInfoProto {
                name: name.to_string(),
                r#type: Some(TypeProto {
                    denotation: String::new(),
                    value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                        elem_type,
                        shape: Some(TensorShapeProto { dim }),
                    })),
                }),
                doc_string: String::new(),
            }
        }

        fn raw_tensor(name: &str, dims: &[i64], data_type: i32, bytes: &[u8]) -> TensorProto {
            TensorProto {
                dims: dims.to_vec(),
                data_type,
                name: name.to_string(),
                raw_data: bytes.to_vec(),
                ..TensorProto::default()
            }
        }

        fn f32_bytes(v: &[f32]) -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        }

        fn params() -> (Vec<i8>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let k = SHAPE[K_AXIS];
            let w: Vec<i8> = (0..M * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let scale: Vec<f32> = (0..M).map(|i| 0.011 + i as f32 * 0.0017).collect();
            let bias: Vec<f32> = (0..M).map(|i| i as f32 * 0.07 - 0.4).collect();
            let offset: Vec<f32> = (0..M).map(|i| 0.13 - i as f32 * 0.011).collect();
            (w, scale, bias, offset)
        }

        fn load(
            k_axis: i64,
            with_bias: bool,
            with_offset: bool,
            offset_without_bias: bool,
            elem_type: i32,
        ) -> TractResult<std::sync::Arc<crate::TypedRunnableModel>> {
            let (w, scale, bias, offset) = params();
            let k = SHAPE[K_AXIS] as i64;
            let mut initializer = vec![
                raw_tensor(
                    "wq",
                    &[M as i64, k],
                    tensor_proto::DataType::Int8 as i32,
                    &w.iter().map(|&v| v as u8).collect::<Vec<_>>(),
                ),
                raw_tensor(
                    "scale",
                    &[M as i64],
                    tensor_proto::DataType::Float as i32,
                    &f32_bytes(&scale),
                ),
            ];
            if with_bias {
                initializer.push(raw_tensor(
                    "bias",
                    &[M as i64],
                    tensor_proto::DataType::Float as i32,
                    &f32_bytes(&bias),
                ));
            }
            if with_offset {
                initializer.push(raw_tensor(
                    "woff",
                    &[M as i64],
                    tensor_proto::DataType::Float as i32,
                    &f32_bytes(&offset),
                ));
            }
            let mut inputs = vec!["x".to_string(), "wq".to_string(), "scale".to_string()];
            if offset_without_bias && !with_bias {
                inputs.push(String::new());
                inputs.push("woff".to_string());
            } else if with_bias {
                inputs.push("bias".to_string());
                if with_offset {
                    inputs.push("woff".to_string());
                }
            }
            let node = NodeProto {
                name: "dql".to_string(),
                op_type: "DynQuantLinear".to_string(),
                input: inputs,
                output: vec!["y".to_string()],
                attribute: vec![AttributeProto {
                    name: "k_axis".to_string(),
                    r#type: attribute_proto::AttributeType::Int as i32,
                    i: k_axis,
                    ..AttributeProto::default()
                }],
                ..NodeProto::default()
            };
            let mut out_shape: Vec<i64> = SHAPE.iter().map(|&d| d as i64).collect();
            out_shape[K_AXIS] = M as i64;
            let graph = GraphProto {
                node: vec![node],
                name: "g".to_string(),
                input: vec![value_info(
                    "x",
                    &SHAPE.iter().map(|&d| d as i64).collect::<Vec<_>>(),
                    elem_type,
                )],
                output: vec![value_info("y", &out_shape, elem_type)],
                initializer,
                ..GraphProto::default()
            };
            let model = ModelProto {
                ir_version: 8,
                opset_import: vec![OperatorSetIdProto { domain: String::new(), version: 18 }],
                graph: Some(graph),
                ..ModelProto::default()
            };
            let mut buf = vec![];
            model.encode(&mut buf).unwrap();
            crate::onnx().model_for_read(&mut &*buf)?.into_optimized()?.into_runnable()
        }

        fn spec(x: &[f32], with_bias: bool, with_offset: bool) -> Vec<f32> {
            let (w, scale, bias, offset) = params();
            let k = SHAPE[K_AXIS];
            let mut out_shape = SHAPE.to_vec();
            out_shape[K_AXIS] = M;
            let strides = |s: &[usize]| -> Vec<usize> {
                let mut st = vec![1usize; s.len()];
                for i in (0..s.len().saturating_sub(1)).rev() {
                    st[i] = st[i + 1] * s[i + 1];
                }
                st
            };
            let (in_st, out_st) = (strides(&SHAPE), strides(&out_shape));
            let no: usize = out_shape.iter().product();
            let mut y = vec![0f32; no];
            for idx in 0..no {
                let mut coords = vec![0usize; SHAPE.len()];
                let mut rem = idx;
                for a in 0..SHAPE.len() {
                    coords[a] = rem / out_st[a];
                    rem %= out_st[a];
                }
                let mi = coords[K_AXIS];
                let col: Vec<f32> = (0..k)
                    .map(|r| {
                        let mut c = coords.clone();
                        c[K_AXIS] = r;
                        x[c.iter().zip(&in_st).map(|(c, s)| c * s).sum::<usize>()]
                    })
                    .collect();
                let (mut lo, mut hi) = (
                    col.iter().cloned().fold(f32::INFINITY, f32::min),
                    col.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
                );
                if lo == hi {
                    lo = lo.min(0.0);
                    hi = hi.max(0.0);
                }
                let (qs, zp, sx) = if hi > lo {
                    let qs = 255.0 / (hi - lo);
                    (qs, (-lo * qs).round() - 128.0, (hi - lo) / 255.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let sum: f64 = (0..k)
                    .map(|r| {
                        let q = (col[r] * qs + zp).round_ties_even().clamp(-128.0, 127.0);
                        let off = if with_offset { offset[mi] as f64 } else { 0.0 };
                        (scale[mi] as f64 * w[mi * k + r] as f64 + off)
                            * sx as f64
                            * (q as f64 - zp as f64)
                    })
                    .sum();
                y[idx] = (sum + if with_bias { bias[mi] as f64 } else { 0.0 }) as f32;
            }
            y
        }

        fn run_case(
            k_axis: i64,
            with_bias: bool,
            with_offset: bool,
            elem_type: i32,
        ) -> TractResult<()> {
            let runnable = load(k_axis, with_bias, with_offset, false, elem_type)?;
            let nx: usize = SHAPE.iter().product();
            let xv: Vec<f32> = (0..nx).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let (input_f32, tol) = if elem_type == tensor_proto::DataType::Float16 as i32 {
                let h: Vec<_> = xv.iter().map(|&v| f16::from_f32(v)).collect();
                (h.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), 2e-2)
            } else {
                (xv.clone(), 1e-4)
            };
            let input = Tensor::from_shape(&SHAPE, &xv)?
                .cast_to_dt(if elem_type == tensor_proto::DataType::Float16 as i32 {
                    DatumType::F16
                } else {
                    DatumType::F32
                })?
                .into_owned();
            let out = runnable.run(tvec!(input.into_tvalue()))?;
            let got = out[0].cast_to::<f32>()?;
            let want = spec(&input_f32, with_bias, with_offset);
            let want_shape = [SHAPE[0], M, SHAPE[2], SHAPE[3]];
            assert_eq!(got.shape(), &want_shape[..]);
            for (g, w) in got.try_as_plain_ram()?.as_slice::<f32>()?.iter().zip(&want) {
                assert!((g - w).abs() <= tol * w.abs().max(1.0), "{g} != {w}");
            }
            Ok(())
        }

        #[test]
        fn loads_and_runs() -> TractResult<()> {
            let f32t = tensor_proto::DataType::Float as i32;
            run_case(1, false, false, f32t)?;
            run_case(1, true, false, f32t)?;
            run_case(1, true, true, f32t)?;
            run_case(-3, true, true, f32t)?;
            run_case(1, true, true, tensor_proto::DataType::Float16 as i32)
        }

        #[test]
        fn bad_axis_is_an_error_not_a_panic() {
            let f32t = tensor_proto::DataType::Float as i32;
            for k_axis in [9i64, -9] {
                match load(k_axis, true, false, false, f32t) {
                    Err(e) => assert!(format!("{e:?}").contains("k_axis"), "{e:?}"),
                    Ok(_) => panic!("k_axis {k_axis} loaded"),
                }
            }
        }

        #[test]
        fn offset_without_bias_is_an_error() {
            let f32t = tensor_proto::DataType::Float as i32;
            match load(1, false, true, true, f32t) {
                Err(e) => assert!(format!("{e:?}").contains("requires bias"), "{e:?}"),
                Ok(_) => panic!("offset without bias loaded"),
            }
        }
    }

    // https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html specifies
    // `y = saturate(round(x / y_scale) + y_zero_point)` with rounding to nearest, ties to even.
    // `f32::round` rounds ties away from zero, which differs on every tie whose integer part is
    // even. Both roundings in this file are affected: the value, and the zero point itself.
    #[test]
    fn test_dynamic_quantize_linear_u8_rounds_ties_to_even() {
        // The value on a tie. scale is exactly 1, so 0.5 survives the division as a tie.
        // round_ties_even(0.5) = 0, so y = 0 + 127; rounding away from zero would give 128.
        let v = arr1(&[-127f32, 128., 0.5]).into_dyn();
        let (scale, zero_point) = scale_and_zero_point(v.as_slice().unwrap());
        assert_eq!(scale, 1.0);
        assert_eq!(zero_point, 127);
        let mut quantized = v.mapv(|_| 0_u8);
        dynamic_quantize_linear_u8(
            scale,
            zero_point,
            v.as_slice().unwrap(),
            quantized.as_slice_mut().unwrap(),
        );
        assert_eq!(quantized.as_slice().unwrap(), &[0, 255, 127]);

        // The zero point on a tie: -min/scale is exactly 126.5, whose integer part is even.
        // round_ties_even gives 126; rounding away from zero would give 127 and shift every
        // output by one.
        let v = arr1(&[-253f32, 257.]).into_dyn();
        let (scale, zero_point) = scale_and_zero_point(v.as_slice().unwrap());
        assert_eq!(scale, 2.0);
        assert_eq!(zero_point, 126);
        let mut quantized = v.mapv(|_| 0_u8);
        dynamic_quantize_linear_u8(
            scale,
            zero_point,
            v.as_slice().unwrap(),
            quantized.as_slice_mut().unwrap(),
        );
        assert_eq!(quantized.as_slice().unwrap(), &[0, 254]);
    }

    #[test]
    fn dynamic_quantize_linear_matches_round_ties_even() {
        let steps = (-3000..3000).map(|i| i as f32 / 8.);
        let far = [f32::MIN, -1e10, 1e10, f32::MAX, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        for x in steps.flat_map(|x| [x.next_down(), x, x.next_up()]).chain(far) {
            for scale in [1f32, 0.37, 1e-3] {
                for zero_point in [0u8, 1, 128, 254, 255] {
                    let expected = (((x / scale).round_ties_even() as i32 as i64)
                        + zero_point as i64)
                        .clamp(0, 255) as u8;
                    let found = dynamic_quantize_linear_f32_u8(x, scale, zero_point);
                    assert_eq!(found, expected, "{x} / {scale} + {zero_point}");
                }
            }
        }
    }
}
