#![allow(clippy::unnecessary_cast)]

use crate::internal::*;
use crate::ops::cast::Cast;
use crate::ops::element_wise::ElementWiseOp;
use crate::ops::identity::Identity;
use crate::ops::math::QScale;
use num_traits::{AsPrimitive, Bounded};
use tract_linalg::Scaler;
use tract_linalg::lut::Lut;
use tract_linalg::mmm::RoundingPolicy;

use super::binary::{BinMiniOp, OptBinByScalar, TypedBinOp};
use super::math::{Add, Max, Min, round_ties_to_even};

pub fn quantize_linear_f32_u8(x: f32, scale: f32, zero_point: i32) -> u8 {
    ((round_ties_to_even(x * scale) as i32) + zero_point).clamp(u8::MIN as i32, u8::MAX as i32)
        as u8
}

pub fn quantize_linear_f32_i8(x: f32, scale: f32, zero_point: i32) -> i8 {
    ((round_ties_to_even(x * scale) as i32) + zero_point).clamp(i8::MIN as i32, i8::MAX as i32)
        as i8
}

element_wise_oop!(quantize_linear_u8,
 QuantizeLinearU8 {
     scale: f32,
     zero_point: u8
 },
 [f16] => u8 |op, xs, ys| {
     xs.iter().zip(ys.iter_mut()).for_each(|(x,y)|
                                           *y = quantize_linear_f32_u8(x.to_f32(), op.scale, op.zero_point as i32)
                                          );
     Ok(())
 },
 [f32,i32] => u8 |op, xs, ys| {
     xs.iter().zip(ys.iter_mut()).for_each(|(x,y)|
                                           *y = quantize_linear_f32_u8(*x as f32, op.scale, op.zero_point as i32)
                                          );
     Ok(())
 };
 info: info_quantize_linear_u8
);

fn info_quantize_linear_u8(q: &QuantizeLinearU8) -> TractResult<Vec<String>> {
    Ok(vec![format!(
        "scale: {} zero_point: {} 1/scale: {}",
        q.scale,
        q.zero_point,
        q.scale.recip()
    )])
}

element_wise_oop!(quantize_linear_i8,
 QuantizeLinearI8 {
     scale: f32,
     zero_point: i8
 },
 [f32,i32] => i8 |op, xs, ys| {
     xs.iter().zip(ys.iter_mut()).for_each(|(x,y)|
                                           *y = quantize_linear_f32_i8(*x as f32, op.scale, op.zero_point as i32)
                                          );
     Ok(())
 };
 info: info_quantize_linear_i8
);

fn info_quantize_linear_i8(q: &QuantizeLinearI8) -> TractResult<Vec<String>> {
    Ok(vec![format!(
        "scale: {} zero_point: {} 1/scale: {}",
        q.scale,
        q.zero_point,
        q.scale.recip()
    )])
}

#[derive(Clone, Debug, new, PartialEq)]
pub struct DequantizeLinearF32 {
    pub scale: f32,
    pub zero_point: i32,
}

impl Eq for DequantizeLinearF32 {}

impl DequantizeLinearF32 {
    fn eval_t<T: Datum + AsPrimitive<i32>>(&self, input: &Tensor) -> TractResult<Tensor> {
        let mut output = unsafe { Tensor::uninitialized::<f32>(input.shape())? };
        input
            .try_as_plain_ram()?
            .as_slice::<T>()?
            .iter()
            .zip(output.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?.iter_mut())
            .for_each(|(x, y)| *y = (x.as_() - self.zero_point) as f32 * self.scale);
        Ok(output)
    }
}

impl Op for DequantizeLinearF32 {
    fn name(&self) -> StaticName {
        "DequantizeLinearF32".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scale: {} zero_point: {}", self.scale, self.zero_point)])
    }

    fn validation(&self) -> Validation {
        Validation::Accurate
    }

    op_as_typed_op!();
}

impl EvalOp for DequantizeLinearF32 {
    op_out_of_plan!();
    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let output = match inputs[0].datum_type() {
            DatumType::I8 => self.eval_t::<i8>(&inputs[0])?,
            DatumType::I32 => self.eval_t::<i32>(&inputs[0])?,
            DatumType::U8 => self.eval_t::<u8>(&inputs[0])?,
            dt => bail!("Unsupported type {:?}", dt),
        };
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for DequantizeLinearF32 {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(f32::datum_type().fact(inputs[0].shape.clone())))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        AxesMapping::natural(inputs, outputs)
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        Ok(Some(AxisChangeConsequence::new(model, node, None, change)))
    }

    fn declutter(
        &self,
        model: &TypedModel,
        dequant: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let mut current = dequant;
        let incoming_dt = model.node_input_facts(dequant.id)?[0].datum_type;
        while let Some(quant) = model.single_succ(current.id)? {
            let q_params = if let Some(op) = quant.op_as::<ElementWiseOp>() {
                if let Some(mop) = op.0.downcast_ref::<QuantizeLinearU8>() {
                    Some((mop.scale, mop.zero_point as i32, u8::datum_type()))
                } else {
                    op.0.downcast_ref::<QuantizeLinearI8>()
                        .map(|mop| (mop.scale, mop.zero_point as i32, i8::datum_type()))
                }
            } else {
                None
            };
            if let Some((scale, zero_point, dt)) = q_params {
                // first, try Op::quantize() on all ops in the chain
                let mut patch = TypedModelPatch::default();
                let mut wire: OutletId = patch.tap_model(model, dequant.inputs[0])?;
                let mut next = model.single_succ(dequant.id)?.unwrap();
                loop {
                    if let Some(op) = next
                        .op
                        .quantize(model, dequant, dt, scale, zero_point)
                        .with_context(|| format!("Quantizing {next}"))?
                    {
                        wire = patch.wire_node(&*next.name, op, [wire].as_ref())?[0];
                    } else {
                        break;
                    }
                    if next.id == current.id {
                        patch.shunt_outside(model, OutletId::new(quant.id, 0), wire)?;
                        return Ok(Some(patch));
                    } else {
                        next = model.single_succ(next.id)?.unwrap();
                    }
                }
                // or else make a lookup table
                if incoming_dt == DatumType::I8 || incoming_dt == DatumType::U8 {
                    let mut adhoc_model = TypedModel::default();
                    let mut wire = adhoc_model.add_source("ad-hoc", dt.fact([256]))?;
                    let mut next = model.single_succ(dequant.id)?.unwrap();
                    let mut name = None;
                    // plug in dequant
                    wire = adhoc_model.wire_node(
                        &*dequant.name,
                        dequant.op.clone(),
                        [wire].as_ref(),
                    )?[0];
                    while next.id != quant.id {
                        name.get_or_insert(&*next.name);
                        wire =
                            adhoc_model.wire_node(&*next.name, next.op.clone(), [wire].as_ref())?
                                [0];
                        next = model.single_succ(next.id)?.unwrap();
                    }
                    // plug in quant
                    wire =
                        adhoc_model.wire_node(&*quant.name, quant.op.clone(), [wire].as_ref())?[0];
                    adhoc_model.select_output_outlets(&[wire])?;
                    let input = (0u8..=255).collect::<Vec<u8>>();
                    let input = match dt {
                        DatumType::I8 => unsafe {
                            tensor1(std::mem::transmute::<&[u8], &[i8]>(&*input))
                        },
                        DatumType::U8 => tensor1(&input),
                        _ => unreachable!(),
                    };
                    let output =
                        SimplePlan::new(adhoc_model)?.run(tvec!(input.into_tvalue()))?.remove(0);
                    let table: &[u8] = match dt {
                        DatumType::I8 => unsafe {
                            std::mem::transmute::<&[i8], &[u8]>(
                                output.try_as_plain_ram()?.as_slice::<i8>()?,
                            )
                        },
                        DatumType::U8 => output.try_as_plain_ram()?.as_slice::<u8>()?,
                        _ => unreachable!(),
                    };
                    let op = lookup_table(tract_linalg::routines::LUT_U8.lut(table.try_into()?));
                    let mut patch = TypedModelPatch::default();
                    let mut wire: OutletId = patch.tap_model(model, dequant.inputs[0])?;

                    wire = patch.wire_node(name.unwrap_or(&*dequant.name), op, [wire].as_ref())?[0];
                    patch.shunt_outside(model, OutletId::new(quant.id, 0), wire)?;
                    return Ok(Some(patch));
                }
            }
            // A lookup table needs each output to depend on only its corresponding input.
            if !quant.op_is::<ElementWiseOp>()
                && !quant.op_is::<Cast>()
                && !quant.op_is::<Identity>()
            {
                break;
            }
            current = quant;
        }
        Ok(None)
    }

    as_op!();
}

element_wise_oop!(lookup_table,
 LookupTable {
     table: Box<dyn Lut>
 },
 [i8] => i8 |op, xs, ys| {
     ys.copy_from_slice(xs);
     unsafe {
         let casted = std::slice::from_raw_parts_mut(ys.as_mut_ptr() as *mut u8, ys.len());
         op.table.run(casted);
     }
     Ok(())
 },
 [u8] => u8 |op, xs, ys| {
     ys.copy_from_slice(xs);
     op.table.run(ys);
     Ok(())
 }
);

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Scale;

impl crate::ops::binary::BinMiniOp for Scale {
    fn name(&self) -> &'static str {
        "Scale"
    }
    fn result_datum_type(&self, a: DatumType, b: DatumType) -> TractResult<DatumType> {
        if !a.is_float() {
            bail!("Scale left operand must be float, got {:?}", a);
        }
        Ok(b)
    }

    fn operating_datum_type(&self, a: DatumType, b: DatumType) -> TractResult<DatumType> {
        if !a.is_float() {
            bail!("Scale left operand must be float, got {:?}", a);
        }
        Ok(b)
    }

    fn eval_out_of_place(&self, c: &mut Tensor, a: &Tensor, b: &Tensor) -> TractResult<()> {
        let a = a.cast_to::<f32>()?;
        let a = a.to_plain_array_view::<f32>()?;
        unsafe fn eval_out_of_place_t<T: Datum + AsPrimitive<f32>>(
            c: &mut Tensor,
            a: &ndarray::ArrayViewD<f32>,
            b: &Tensor,
        ) where
            f32: AsPrimitive<T>,
        {
            let b = unsafe { b.to_array_view_unchecked::<T>() };
            let mut c = unsafe { c.to_array_view_mut_unchecked::<T>() };
            ndarray::Zip::from(&mut c)
                .and_broadcast(a)
                .and_broadcast(b)
                .for_each(|c, a, b| *c = scale_by(*b, *a))
        }
        unsafe { dispatch_numbers!(eval_out_of_place_t(b.datum_type())(c, &a, b)) }
        Ok(())
    }

    fn eval_in_a(&self, a: &mut Tensor, b: &Tensor) -> TractResult<()> {
        let mut a_plain = a.try_as_plain_ram_mut()?;
        let a = a_plain.to_array_view_mut::<f32>()?;
        let b = b.to_plain_array_view::<f32>()?;
        ndarray::Zip::from(a).and_broadcast(b).for_each(|a, b| *a = scale_by(*b, *a));
        Ok(())
    }

    fn is_commutative(&self) -> bool {
        false
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let a = model.outlet_fact(node.inputs[0])?;
        if let Some(a) = &a.uniform {
            if a.cast_to_scalar::<f32>()? == 1. {
                return Ok(Some(TypedModelPatch::rewire(
                    model,
                    &node.inputs[1..2],
                    &[node.id.into()],
                    &|_p, x| Ok(x.into()),
                )?));
            } else if node.outputs[0].fact.datum_type == DatumType::I32 {
                let factor = a.cast_to_scalar::<f32>()?;
                let scaler = Scaler::new(factor, RoundingPolicy::Even);

                let op = ElementWiseOp(Box::new(QScale { scaler }), None);
                let patch =
                    TypedModelPatch::replace_single_op(model, node, &node.inputs[1..2], op)?;

                return Ok(Some(patch));
            }
        }
        Ok(None)
    }
}

/// Requantizes i32 accumulators to i8 or u8 with one scale per index of `axis`, in one pass:
/// scale rounding half to even, add `zero_point`, saturate to the range of `dt`.
///
/// Wired by the fusion of a [`Scale`] by a constant vector with the zero point addition, the
/// clamping and the cast that follow it. A uniform scale becomes a [`QScale`] instead.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Requantize {
    pub axis: usize,
    pub scales: Arc<Tensor>,
    pub zero_point: i32,
    pub dt: DatumType,
}

impl Op for Requantize {
    fn name(&self) -> StaticName {
        "Requantize".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axis: {}, zero point: {}", self.axis, self.zero_point)])
    }

    op_as_typed_op!();
}

impl EvalOp for Requantize {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut output = Tensor::zero_dt(self.dt, input.shape())?;
        if self.dt.unquantized() == u8::datum_type() {
            self.eval_t::<u8>(&input, &mut output)?;
        } else {
            self.eval_t::<i8>(&input, &mut output)?;
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

impl Requantize {
    fn eval_t<T>(&self, input: &Tensor, output: &mut Tensor) -> TractResult<()>
    where
        T: Datum + Copy + Bounded + AsPrimitive<i32>,
        i32: AsPrimitive<T>,
    {
        let scales = self.scales.try_as_plain_ram()?;
        let scales = scales.as_slice::<f32>()?;
        ensure!(input.shape()[self.axis] == scales.len());
        let repeat: usize = input.shape()[self.axis + 1..].iter().product();
        if input.len() == 0 {
            return Ok(());
        }
        let input = input.try_as_plain_ram()?;
        let input = input.as_slice::<i32>()?;
        let mut output = output.try_as_plain_ram_mut()?;
        let output = output.as_slice_mut::<T>()?;
        let (lo, hi): (i32, i32) = (T::min_value().as_(), T::max_value().as_());
        let one = |x: i32, scale: f32| -> T {
            let scaled = (x as f32 * scale).round_ties_even() as i32;
            scaled.wrapping_add(self.zero_point).min(hi).max(lo).as_()
        };
        let row = if repeat == 1 { scales.len() } else { repeat };
        tract_linalg::multithread::par_chunks_mut(output, row, input.len(), |first, output| {
            let input = &input[first * row..][..output.len()];
            for (ix, (ys, xs)) in output.chunks_mut(row).zip(input.chunks(row)).enumerate() {
                if repeat == 1 {
                    for ((y, x), scale) in ys.iter_mut().zip(xs).zip(scales) {
                        *y = one(*x, *scale);
                    }
                } else {
                    let scale = scales[(first + ix) % scales.len()];
                    for (y, x) in ys.iter_mut().zip(xs) {
                        *y = one(*x, scale);
                    }
                }
            }
            Ok(())
        })
    }
}

impl TypedOp for Requantize {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type == i32::datum_type());
        ensure!(
            self.dt.unquantized() == i8::datum_type() || self.dt.unquantized() == u8::datum_type()
        );
        ensure!(inputs[0].shape[self.axis] == self.scales.len().to_dim());
        Ok(tvec!(self.dt.fact(inputs[0].shape.clone())))
    }

    as_op!();
}

/// The only successor of `node`, unless the model also outputs `node`.
fn only_succ<'m>(model: &'m TypedModel, node: &TypedNode) -> TractResult<Option<&'m TypedNode>> {
    rule_if!(!model.output_outlets()?.contains(&node.id.into()));
    model.single_succ(node.id)
}

/// The only successor of `node`, if it combines it with a constant scalar through `O`, and that
/// scalar.
fn succ_by_scalar<'m, O: BinMiniOp>(
    model: &'m TypedModel,
    node: &TypedNode,
) -> TractResult<Option<(&'m TypedNode, i32)>> {
    rule_if_some!(succ = only_succ(model, node)?);
    let binop = if let Some(op) = succ.op_as::<TypedBinOp>() {
        &op.0
    } else if let Some(op) = succ.op_as::<OptBinByScalar>() {
        &op.binop
    } else {
        return Ok(None);
    };
    rule_if!(binop.is::<O>());
    rule_if!(succ.outputs[0].fact.without_value() == node.outputs[0].fact.without_value());
    let other = succ.inputs[1 - node.outputs[0].successors[0].slot];
    rule_if_some!(konst = &model.outlet_fact(other)?.konst);
    rule_if!(konst.len() == 1);
    Ok(Some((succ, konst.cast_to_scalar::<i32>()?)))
}

/// Fuses a [`Scale`] of i32 values by a constant vector and the rest of the requantization
/// (zero point, saturation bounds, cast to a 8-bit type) into a [`Requantize`].
pub(crate) fn fuse_requantize(
    model: &TypedModel,
    node: &TypedNode,
) -> TractResult<Option<TypedModelPatch>> {
    let fact = &node.outputs[0].fact;
    rule_if!(fact.datum_type == i32::datum_type());
    rule_if!(model.outlet_fact(node.inputs[1])?.without_value() == fact.without_value());
    rule_if_some!(scales = &model.outlet_fact(node.inputs[0])?.konst);
    rule_if!(scales.datum_type() == f32::datum_type());
    rule_if_some!(axis = scales.shape().iter().position(|d| *d > 1));
    rule_if!(scales.shape()[axis] == scales.len());

    rule_if_some!((add, zero_point) = succ_by_scalar::<Add>(model, node)?);
    rule_if_some!((min, hi) = succ_by_scalar::<Min>(model, add)?);
    rule_if_some!((max, lo) = succ_by_scalar::<Max>(model, min)?);
    rule_if_some!(cast = only_succ(model, max)?);
    rule_if_some!(op = cast.op_as::<Cast>());
    let dt = op.to;
    let raw = dt.unquantized();
    rule_if!(raw == i8::datum_type() || raw == u8::datum_type());
    rule_if!(lo == raw.min_value().cast_to_scalar::<i32>()?);
    rule_if!(hi == raw.max_value().cast_to_scalar::<i32>()?);

    let scales = scales.clone().into_tensor().into_shape(&[scales.len()])?.into_arc_tensor();
    let op = Requantize { axis, scales, zero_point, dt };
    let mut patch = TypedModelPatch::new("fusing requantization");
    let input = patch.tap_model(model, node.inputs[1])?;
    let output = patch.wire_node(&node.name, op, &[input])?;
    patch.shunt_outside(model, cast.id.into(), output[0])?;
    Ok(Some(patch))
}

#[inline]
pub(crate) fn scale_by<T: Datum + AsPrimitive<f32>>(b: T, a: f32) -> T
where
    f32: AsPrimitive<T>,
{
    let b = b.as_();
    (round_ties_to_even(b.abs() * a) * b.signum()).as_()
}

pub fn scale() -> TypedBinOp {
    TypedBinOp(Box::new(Scale), None)
}

/// Offsets i8 integers as u8 integers.
pub(crate) fn offset_i8_as_u8_elementwise(x: i8) -> u8 {
    (x as u8).wrapping_add(128)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffsetI8asU8;
impl ElementWiseMiniOp for OffsetI8asU8 {
    fn name(&self) -> String {
        format!("{}{}", self.prefix(), stringify!(OffsetI8asU8))
    }
    fn output_type(&self, input_type: DatumType) -> Option<DatumType> {
        Some(if let DatumType::QI8(qp) = input_type {
            let (zp, scale) = qp.zp_scale();
            DatumType::QU8(QParams::ZpScale { zero_point: zp + 128, scale })
        } else if input_type == DatumType::I8 {
            DatumType::U8
        } else {
            input_type
        })
    }
    fn eval_out_of_place(&self, t: &Tensor, out_dt: Option<DatumType>) -> TractResult<Tensor> {
        let output_type = out_dt.unwrap_or(self.output_type(t.datum_type()).unwrap());
        let mut dst = unsafe { Tensor::uninitialized_dt(output_type, t.shape())? };
        if t.datum_type().unquantized() == i8::datum_type() {
            t.try_as_plain_ram()?
                .as_slice::<i8>()?
                .iter()
                .zip(dst.try_as_plain_ram_mut()?.as_slice_mut::<u8>()?.iter_mut())
                .for_each(|(x, y)| *y = offset_i8_as_u8_elementwise(*x));
            return Ok(dst);
        }

        bail!("{} does not support {:?}", self.name(), t.datum_type());
    }
}

pub fn offset_i8_as_u8() -> ElementWiseOp {
    ElementWiseOp(Box::new(OffsetI8asU8 {}), None)
}

/// Offsets u8 integers as i8 integers.
pub(crate) fn offset_u8_as_i8_elementwise(x: u8) -> i8 {
    x.wrapping_sub(128) as i8
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffsetU8asI8;
impl ElementWiseMiniOp for OffsetU8asI8 {
    fn name(&self) -> String {
        format!("{}{}", self.prefix(), stringify!(OffsetU8asI8))
    }
    fn output_type(&self, input_type: DatumType) -> Option<DatumType> {
        Some(if let DatumType::QU8(qp) = input_type {
            let (zp, scale) = qp.zp_scale();
            DatumType::QI8(QParams::ZpScale { zero_point: zp - 128, scale })
        } else if input_type == DatumType::U8 {
            DatumType::I8
        } else {
            input_type
        })
    }
    fn eval_out_of_place(&self, t: &Tensor, out_dt: Option<DatumType>) -> TractResult<Tensor> {
        let output_type = out_dt.unwrap_or(self.output_type(t.datum_type()).unwrap());
        let mut dst = unsafe { Tensor::uninitialized_dt(output_type, t.shape())? };
        if t.datum_type().unquantized() == u8::datum_type() {
            t.try_as_plain_ram()?
                .as_slice::<u8>()?
                .iter()
                .zip(dst.try_as_plain_ram_mut()?.as_slice_mut::<i8>()?.iter_mut())
                .for_each(|(x, y)| *y = offset_u8_as_i8_elementwise(*x));
            return Ok(dst);
        }

        bail!("{} does not support {:?}", self.name(), t.datum_type());
    }
}
pub fn offset_u8_as_i8() -> ElementWiseOp {
    ElementWiseOp(Box::new(OffsetU8asI8 {}), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::{Conv, KernelFormat, PaddingSpec, PoolSpec};
    use crate::ops::math::floor;
    use crate::ops::nn::DataFormat;
    use crate::ops::nn::Softmax;
    use crate::ops::nn::SoftmaxKind;

    fn quantized_unary_model(op: impl TypedOp, output_multiplier: f32) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let input = model.add_source("input", u8::fact([2, 4]))?;
        let dequantized =
            model.wire_node("dequantize", DequantizeLinearF32::new(0.05, 128), &[input])?;
        let result = model.wire_node("unary", op, &dequantized)?;
        let quantized =
            model.wire_node("quantize", quantize_linear_u8(output_multiplier, 0), &result)?;
        model.select_output_outlets(&quantized)?;
        Ok(model)
    }

    fn per_channel_conv(
        fmt: DataFormat,
        idt: DatumType,
        odt: DatumType,
    ) -> TractResult<(TypedModel, Tensor)> {
        let (ic, oc) = (5, 19);
        let shape = fmt.from_n_c_hw(2, ic, [7, 9])?.shape;
        let bytes: Vec<u8> = (0..2 * ic * 7 * 9).map(|i| (i * 31 % 251) as u8).collect();
        let weights: Vec<i8> = (0..ic * oc).map(|i| (i * 37 % 255) as u8 as i8).collect();
        let scales: Vec<f32> = (0..oc).map(|i| 0.013 + 0.0007 * i as f32).collect();
        let input = tensor1(&bytes).cast_to_dt(idt)?.into_owned().into_shape(&shape)?;
        let mut model = TypedModel::default();
        let mut inputs = tvec!(model.add_source("x", idt.fact(&shape))?);
        for (name, konst) in [
            ("k", tensor1(&weights).into_shape(&[oc, ic, 1, 1])?),
            ("bias", tensor1(&(0..oc as i32).map(|i| 100 * i - 700).collect::<Vec<_>>())),
            ("x0", tensor0(4i32)),
            ("x_scale", tensor0(0.02f32)),
            ("k0", tensor0(0i32)),
            ("k_scale", tensor1(&scales)),
            ("y0", tensor0(7i32)),
            ("y_scale", tensor0(0.05f32)),
        ] {
            inputs.push(model.add_const(name, konst)?);
        }
        let pool = PoolSpec::new(fmt, tvec!(1, 1), PaddingSpec::Valid, None, None, ic, oc);
        let conv = Conv::newq(pool, KernelFormat::OIHW, 1, odt);
        let output = model.wire_node("conv", conv, &inputs)?;
        model.select_output_outlets(&output)?;
        Ok((model, input))
    }

    /// A convolution with one kernel scale per output channel requantizes in one op, whatever
    /// the side of the channel axis, and gives the result of the separate ops.
    #[test]
    fn per_channel_requantization_is_one_op() -> TractResult<()> {
        for fmt in [DataFormat::NCHW, DataFormat::NHWC] {
            for (idt, odt) in
                [(i8::datum_type(), i8::datum_type()), (u8::datum_type(), u8::datum_type())]
            {
                let (model, input) = per_channel_conv(fmt, idt, odt)?;
                let input = tvec!(input.into_tvalue());
                let reference = model.clone().into_runnable()?.run(input.clone())?;
                let model = model.into_optimized()?;
                assert!(model.nodes().iter().any(|n| n.op_is::<Requantize>()), "{model}");
                assert!(!model.nodes().iter().any(|n| n.op().name() == "Scale"), "{model}");
                assert_eq!(model.into_runnable()?.run(input)?, reference);
            }
        }
        Ok(())
    }

    /// Accumulators the model also outputs stay available.
    #[test]
    fn requantization_keeps_intermediate_outputs() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", i32::fact([2, 3]))?;
        let scales = model.add_const("scales", tensor2(&[[0.5f32, 0.25, 0.1]]))?;
        let scaled = model.wire_node("scale", scale(), &[scales, x])?[0];
        let mut wire = scaled;
        for (name, op, konst) in [
            ("add", crate::ops::math::add(), 3i32),
            ("min", crate::ops::math::min(), 127),
            ("max", crate::ops::math::max(), -128),
        ] {
            let konst = model.add_const(format!("{name}.k"), tensor2(&[[konst]]))?;
            wire = model.wire_node(name, op, &[wire, konst])?[0];
        }
        let cast = crate::ops::cast::cast(i8::datum_type());
        let quantized = model.wire_node("cast", cast, &[wire])?[0];
        model.select_output_outlets(&[quantized, scaled])?;
        let input = tvec!(tensor2(&[[1i32, 2, 5], [-3, 1000, -5000]]).into_tvalue());
        let reference = model.clone().into_runnable()?.run(input.clone())?;
        assert_eq!(model.into_optimized()?.into_runnable()?.run(input)?, reference);
        Ok(())
    }

    #[test]
    fn quantized_softmax_preserves_axis_reduction() -> TractResult<()> {
        let model =
            quantized_unary_model(Softmax::new(tvec!(1), None, SoftmaxKind::Softmax), 255.0)?;
        let input = tensor2(&[[148u8, 168, 188, 208], [128, 128, 128, 128]]);
        let outputs = model.into_optimized()?.into_runnable()?.run(tvec!(input.into_tvalue()))?;

        assert_eq!(
            outputs[0].try_as_plain_ram()?.as_slice::<u8>()?,
            &[8, 22, 60, 164, 64, 64, 64, 64]
        );
        Ok(())
    }

    #[test]
    fn quantized_elementwise_chain_still_folds_to_lookup_table() -> TractResult<()> {
        let model = quantized_unary_model(floor(), 1.0)?.into_optimized()?;
        let output = model.output_outlets()?[0];
        let op =
            model.node(output.node).op_as::<ElementWiseOp>().context("Expected elementwise op")?;

        assert!(op.0.is::<LookupTable>());
        Ok(())
    }
}

#[cfg(test)]
pub mod scale {
    use crate::internal::*;
    use crate::ops::einsum::EinSum;
    use crate::ops::math::round_ties_to_even;
    use proptest::prelude::*;

    fn test_scale(a: i8, b: i8, scale: f32) {
        let expected = (((a as i32) * (b as i32)) as f32) / scale;
        let expected = round_ties_to_even(expected.abs()) * expected.signum();
        let expected = (expected as i32).clamp(-128, 127);

        let input = tvec!(tensor2(&[[b]]).into_tvalue());
        let mut model = TypedModel::default();
        let a = model.add_const("a", tensor2(&[[a]])).unwrap();
        let b = model.add_source("b", i8::fact([1, 1])).unwrap();
        let bias = model.add_const("bias", tensor0(0i32)).unwrap();
        let a0 = model.add_const("a0", tensor0(0i8)).unwrap();
        let a_scale = model.add_const("a_scale", tensor0(1f32)).unwrap();
        let b0 = model.add_const("b0", tensor0(0i8)).unwrap();
        let b_scale = model.add_const("b_scale", tensor0(1f32)).unwrap();
        let c0 = model.add_const("c0", tensor0(0i8)).unwrap();
        let c_scale = model.add_const("c_scale", tensor0(scale)).unwrap();
        let op = EinSum {
            axes: "mk,kn,,,,,,,->mn".parse().unwrap(),
            compute_dt: Some(i32::datum_type()),
            out_dt: i8::datum_type(),
            quantized: true,
        };
        let output = model
            .wire_node("mmm", op, &[a, b, bias, a0, a_scale, b0, b_scale, c0, c_scale])
            .unwrap();
        model.select_output_outlets(&output).unwrap();

        let plain = model.clone().into_runnable().unwrap().run(input.clone()).unwrap();
        let optim = model.into_optimized().unwrap().into_runnable().unwrap().run(input).unwrap();

        // The reference divides in f32, the plain path multiplies by the folded f32 scale, the
        // optimized one by its Q0_31 fixed-point form: three roundings that can straddle a tie.
        for (label, found) in [("plain", &plain[0]), ("optimized", &optim[0])] {
            let found = found.cast_to_scalar::<i32>().unwrap();
            assert!((found - expected).abs() <= 1, "{label}: expected {expected}, found {found}");
        }
    }

    proptest! {
        #[test]
        fn prop(a in any::<i8>(), b in any::<i8>(), scale in 0.00001f32..1000.) {
            test_scale(a, b, scale);
        }
    }

    #[test]
    fn t1() {
        test_scale(-117, 15, 37.753822);
    }

    #[test]
    fn t2() {
        test_scale(-4, -60, 475.21674);
    }

    #[test]
    fn t3() {
        test_scale(120, 101, 692.5715);
    }
}
