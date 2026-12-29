use crate::internal::*;
use ndarray::prelude::*;

use crate::ops::cnn::pools::{ConcretePoolGeometry, PoolGeometry, PoolSpec};

#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct MaxPool {
    pub pool_spec: PoolSpec,
    pub with_index_outputs: Option<DatumType>,
}

impl Op for MaxPool {
    fn name(&self) -> StaticName {
        "MaxPool".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(self.pool_spec.info())
    }

    op_as_typed_op!();
}

impl EvalOp for MaxPool {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let shape: TVec<TDim> = inputs[0].shape().iter().map(|d| d.to_dim()).collect();
        self.to_optimized(&shape)?.eval(_ctx, inputs)
    }
}

impl TypedOp for MaxPool {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut facts = self.pool_spec.output_facts(inputs)?;
        if let Some(idt) = self.with_index_outputs {
            facts.push(facts[0].clone());
            facts[1].datum_type = idt;
        }
        Ok(facts)
    }

    /// Channel moves and batch-axis changes go through `PoolSpec::change_axes`. A pool with
    /// index outputs refuses: its indices are flat offsets in the input layout.
    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        rule_if!(self.with_index_outputs.is_none());
        let shape = model.outlet_fact(node.inputs[0])?.shape.to_tvec();
        rule_if_some!(pool_spec = self.pool_spec.change_axes(&shape, change)?);
        let op = MaxPool { pool_spec, ..self.clone() };
        Ok(Some(AxisChangeConsequence::new(model, node, Some(Box::new(op)), change)))
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.with_index_outputs.is_some()
            && node.outputs[1].successors.len() == 0
            && !model.output_outlets()?.contains(&OutletId::new(node.id, 1))
        {
            let op = Self { with_index_outputs: None, ..self.clone() };
            let mut patch = TypedModelPatch::default();
            let mut wire = patch.tap_model(model, node.inputs[0])?;
            wire = patch.wire_node(&node.name, op, &[wire])?[0];
            patch.shunt_outside(model, node.id.into(), wire)?;
            return Ok(Some(patch));
        }
        let fact = model.outlet_fact(node.inputs[0])?;
        if let Some(pool_spec) = self.pool_spec.declutter(&fact.shape)? {
            return Ok(Some(TypedModelPatch::replace_single_op(
                model,
                node,
                &node.inputs,
                Self { pool_spec, ..self.clone() },
            )?));
        }
        Ok(None)
    }

    /// Lower to `OptMaxPool` with the geometry pre-resolved to `Concrete` when the
    /// input shape is fixed, so the `Patch` is built once here rather than per eval.
    /// Symbolic shapes are left as `MaxPool`.
    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let fact = model.outlet_fact(node.inputs[0])?;
        if fact.shape.as_concrete().is_none() {
            return Ok(None);
        }
        let mut op = self.to_optimized(&fact.shape.to_tvec())?;
        op.geometry = op.geometry.optimize_if(fact.shape.as_concrete())?;
        Ok(Some(TypedModelPatch::replace_single_op(model, node, &node.inputs, op)?))
    }

    as_op!();
}

impl MaxPool {
    fn to_optimized(&self, input_shape: &[TDim]) -> TractResult<OptMaxPool> {
        Ok(OptMaxPool {
            pool_spec: self.pool_spec.clone(),
            with_index_outputs: self.with_index_outputs,
            geometry: self.pool_spec.compute_geo(input_shape)?,
        })
    }
}

#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct OptMaxPool {
    pub pool_spec: PoolSpec,
    pub with_index_outputs: Option<DatumType>,
    pub geometry: PoolGeometry,
}

impl Op for OptMaxPool {
    fn name(&self) -> StaticName {
        "OptMaxPool".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(self.pool_spec.info())
    }

    op_as_typed_op!();
}

impl EvalOp for OptMaxPool {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let geo = self.geometry.to_concrete(input.shape())?;
        dispatch_numbers!(Self::eval_t(input.datum_type())(self, &*input, geo.as_ref()))
    }
}

impl TypedOp for OptMaxPool {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut facts = self.pool_spec.output_facts(inputs)?;
        if let Some(idt) = self.with_index_outputs {
            facts.push(facts[0].clone());
            facts[1].datum_type = idt;
        }
        Ok(facts)
    }

    as_op!();
}

impl OptMaxPool {
    fn eval_t<T: Datum + Copy + num_traits::Bounded + PartialOrd>(
        &self,
        input: &Tensor,
        geo: &ConcretePoolGeometry,
    ) -> TractResult<TVec<TValue>> {
        let input_dt = input.datum_type();

        if self.with_index_outputs.is_none()
            && let Some(values) = self.try_nchw_2x2_f32::<T>(input, geo)?
        {
            return Ok(tvec!(values.into_tvalue()));
        }
        if self.with_index_outputs.is_none() {
            let values = if input_dt == DatumType::F16 {
                self.try_row_spans_f16(input, geo)?
            } else {
                self.try_row_spans::<T>(input, geo, T::min_value())?
            };
            if let Some(values) = values {
                return Ok(tvec!(values.into_tvalue()));
            }
        }

        let input_plain = input.try_as_plain_ram()?;
        let input: ArrayViewD<T> = input_plain.to_array_view()?;
        let input_ptr = input.as_ptr();

        let mut values = unsafe { ArrayD::<T>::uninit(&*geo.output_shape.shape).assume_init() };
        let mut indices = if self.with_index_outputs.is_some() {
            Some(unsafe { ArrayD::<i32>::uninit(&*geo.output_shape.shape).assume_init() })
        } else {
            None
        };
        let n = *geo.input_shape.n().unwrap_or(&1);
        let n_stride_i = geo.input_shape.n_stride().unwrap_or(&0);
        let n_stride_o = geo.output_shape.n_stride().unwrap_or(&0);
        unsafe {
            geo.patch.visit_output(|visitor| {
                for n in 0..n {
                    let input_offset = n * n_stride_i;
                    let output_offset = n * n_stride_o;
                    for c in 0..*geo.input_shape.c() {
                        let input_offset = input_offset + geo.input_shape.c_stride() * c;
                        let output_offset = output_offset + geo.output_shape.c_stride() * c;
                        let max = visitor
                            .valid_offsets()
                            .map(|v| (v, *input_ptr.offset(v + input_offset as isize)))
                            .fold((0, T::min_value()), |acc, v| if acc.1 < v.1 { v } else { acc });
                        *values
                            .as_mut_ptr()
                            .offset(output_offset as isize + visitor.output_offset) = max.1;
                        if let Some(ref mut indices) = indices {
                            *indices
                                .as_mut_ptr()
                                .offset(output_offset as isize + visitor.output_offset) =
                                max.0 as i32 / geo.patch.spec.output_inner_stride as i32;
                        }
                    }
                }
            });
        }
        let mut values = values.into_tensor();
        unsafe {
            values.set_datum_type(input_dt);
        }
        if let Some(dt) = self.with_index_outputs {
            Ok(tvec!(
                values.into_tvalue(),
                indices.unwrap().into_tensor().cast_to_dt(dt)?.into_owned().into_tvalue()
            ))
        } else {
            Ok(tvec!(values.into_tvalue()))
        }
    }

    /// 2x2 f32 NCHW, walked (n, c, y, x) so W is contiguous and the stride-1
    /// interior vectorises along x. Every other pool keeps `visit_output`.
    fn try_nchw_2x2_f32<T: Datum>(
        &self,
        input: &Tensor,
        geo: &ConcretePoolGeometry,
    ) -> TractResult<Option<Tensor>> {
        let patch = &geo.patch;
        if T::datum_type() != f32::datum_type()
            || self.pool_spec.data_format != crate::ops::nn::DataFormat::NCHW
            || patch.rank() != 2
            || *geo.input_shape.w_stride() != 1
            || patch.spec.kernel_shape[..] != [2, 2]
            || patch.spec.dilations[..] != [1, 1]
        {
            return Ok(None);
        }
        let mut values =
            unsafe { Tensor::uninitialized_dt(input.datum_type(), &geo.output_shape.shape)? };
        unsafe {
            maxpool_2x2_f32(
                input.as_ptr::<f32>()? as usize,
                values.as_slice_mut_unchecked::<f32>(),
                geo,
            )?;
        }
        Ok(Some(values))
    }

    /// [`Self::try_row_spans`] over [`f16_to_key`] keys.
    fn try_row_spans_f16(
        &self,
        input: &Tensor,
        geo: &ConcretePoolGeometry,
    ) -> TractResult<Option<Tensor>> {
        #[cfg(target_arch = "aarch64")]
        if let Some(out) = self.try_2x2_s1_f16_nchw(input, geo)? {
            return Ok(Some(out));
        }
        let input_plain = input.try_as_plain_ram()?;
        let keys: Vec<i16> =
            input_plain.as_slice::<f16>()?.iter().map(|x| f16_to_key(*x)).collect();
        let keys = Tensor::from_shape(input.shape(), &keys)?;
        let Some(keys) = self.try_row_spans::<i16>(&keys, geo, f16_to_key(f16::MIN))? else {
            return Ok(None);
        };
        let keys_plain = keys.try_as_plain_ram()?;
        let values: Vec<f16> =
            keys_plain.as_slice::<i16>()?.iter().map(|k| key_to_f16(*k)).collect();
        Ok(Some(Tensor::from_shape(keys.shape(), &values)?))
    }

    /// Unpadded 2x2 stride-1 NCHW f16 pool over contiguous planes. Keys are made and folded one
    /// input row at a time in NEON registers, with two key rows and one vertical-max row as
    /// scratch, so no full-image key copies are allocated.
    #[cfg(target_arch = "aarch64")]
    fn try_2x2_s1_f16_nchw(
        &self,
        input: &Tensor,
        geo: &ConcretePoolGeometry,
    ) -> TractResult<Option<Tensor>> {
        let patch = &geo.patch;
        let ish = &geo.input_shape;
        let osh = &geo.output_shape;
        if self.pool_spec.data_format != crate::ops::nn::DataFormat::NCHW
            || patch.rank() != 2
            || patch.spec.kernel_shape[..] != [2, 2]
            || patch.spec.strides[..] != [1, 1]
            || patch.spec.dilations[..] != [1, 1]
            || patch.pad_before[..] != [0, 0]
            || patch.pad_after[..] != [0, 0]
        {
            return Ok(None);
        }
        let (h, w) = (ish.hw_dims()[0], ish.hw_dims()[1]);
        let (oh, ow) = (patch.output_shape[0], patch.output_shape[1]);
        let (n, c) = (*ish.n().unwrap_or(&1), *ish.c());
        if h < 2
            || w < 9
            || oh != h - 1
            || ow != w - 1
            || *ish.w_stride() != 1
            || *ish.h_stride() != w
            || *ish.c_stride() != h * w
            || *osh.w_stride() != 1
            || *osh.h_stride() != ow
            || *osh.c_stride() != oh * ow
            || (n > 1
                && (*ish.n_stride().unwrap_or(&0) != c * h * w
                    || *osh.n_stride().unwrap_or(&0) != c * oh * ow))
        {
            return Ok(None);
        }
        let src = input.try_as_plain_ram()?;
        let src = src.as_slice::<f16>()?;
        let mut output = unsafe { Tensor::uninitialized_dt(input.datum_type(), &osh.shape)? };
        let dst = unsafe { output.as_slice_mut_unchecked::<f16>() };
        unsafe {
            maxpool_2x2_s1_f16_nchw(src.as_ptr(), dst.as_mut_ptr(), h, w, oh, ow, n * c);
        }
        Ok(Some(output))
    }

    /// Any 2D pool, walked one output row at a time over images of contiguous pixels: a
    /// channel plane of 1-element pixels when channels come first, a whole image of
    /// C-element pixels when they come last. Each kernel tap folds into the row over the
    /// span of pixels where it lands in bounds, so a stride-1 tap reduces two contiguous
    /// slices. Taps fold from `init` with the generic walk's comparison, so both pick equal
    /// values. Where it takes fewer folds, kernel rows fold first, each input row once, and
    /// kernel columns then fold those; only which of two equal taps wins may differ.
    fn try_row_spans<T: Datum + Copy + PartialOrd>(
        &self,
        input: &Tensor,
        geo: &ConcretePoolGeometry,
        init: T,
    ) -> TractResult<Option<Tensor>> {
        let patch = &geo.patch;
        let ish = &geo.input_shape;
        if patch.rank() != 2 {
            return Ok(None);
        }
        let (h, w, c) = (ish.hw_dims()[0], ish.hw_dims()[1], *ish.c());
        let px = if self.pool_spec.data_format.c_is_last() { c } else { 1 };
        let contiguous = if px == 1 {
            *ish.w_stride() == 1 && *ish.h_stride() == w && *ish.c_stride() == h * w
        } else {
            *ish.c_stride() == 1 && *ish.w_stride() == c && *ish.h_stride() == w * c
        };
        if !contiguous {
            return Ok(None);
        }
        let (oh, ow) = (patch.output_shape[0], patch.output_shape[1]);
        let spec = &patch.spec;
        let (kh, kw) = (spec.kernel_shape[0], spec.kernel_shape[1]);
        let (sh, sw) = (spec.strides[0], spec.strides[1]);
        let (dh, dw) = (spec.dilations[0], spec.dilations[1]);
        let (pt, pl) = (patch.pad_before[0] as isize, patch.pad_before[1] as isize);
        let mut output = Tensor::zero_dt(input.datum_type(), &geo.output_shape.shape)?;
        let mut output_plain = output.try_as_plain_ram_mut()?;
        let output_slice = output_plain.as_slice_mut::<T>()?;
        output_slice.fill(init);
        let input_plain = input.try_as_plain_ram()?;
        let input_slice = input_plain.as_slice::<T>()?;
        let column_spans: TVec<(usize, usize, usize)> = (0..kw)
            .filter_map(|kx| {
                let offset = (kx * dw) as isize - pl;
                let last = w as isize - 1 - offset;
                if last < 0 {
                    return None;
                }
                let lo = if offset >= 0 { 0 } else { (-offset as usize).div_ceil(sw) };
                let hi = (last as usize / sw + 1).min(ow);
                (lo < hi).then(|| (lo, hi, ((lo * sw) as isize + offset) as usize))
            })
            .collect();
        let (in_image_len, out_image_len) = (h * w * px, oh * ow * px);
        // Folds the kernel row of input row `irow` into an output-wide row.
        let fold_row = |row: &mut [T], irow: &[T]| {
            for &(lo, hi, start) in &column_spans {
                let (row, taps) = (&mut row[lo * px..hi * px], &irow[start * px..]);
                if sw == 1 {
                    fold_max(row, taps.iter());
                } else if px == 1 {
                    fold_max(row, taps.iter().step_by(sw));
                } else {
                    for (pixel, taps) in row.chunks_exact_mut(px).zip(taps.chunks(sw * px)) {
                        fold_max(pixel, taps.iter());
                    }
                }
            }
        };
        let (irow_len, orow_len) = (w * px, ow * px);
        let folded_rows = sh * kw + kh < kh * kw;
        let work = output_slice.len() * kh * kw;
        tract_linalg::multithread::par_chunks_mut(
            output_slice,
            out_image_len,
            work,
            |first, out_images| {
                let images = input_slice[first * in_image_len..].chunks_exact(in_image_len);
                let mut rows = vec![init; if folded_rows { h * orow_len } else { 0 }];
                for (image, out_image) in images.zip(out_images.chunks_exact_mut(out_image_len)) {
                    if folded_rows {
                        rows.fill(init);
                        for (row, irow) in
                            rows.chunks_exact_mut(orow_len).zip(image.chunks_exact(irow_len))
                        {
                            fold_row(row, irow);
                        }
                    }
                    for ky in 0..kh {
                        let offset = (ky * dh) as isize - pt;
                        if folded_rows && sh == 1 {
                            let lo = (-offset).max(0) as usize;
                            let hi = (h as isize - offset).clamp(0, oh as isize) as usize;
                            if lo < hi {
                                let from = (lo as isize + offset) as usize * orow_len;
                                fold_max(
                                    &mut out_image[lo * orow_len..hi * orow_len],
                                    rows[from..].iter(),
                                );
                            }
                            continue;
                        }
                        for (oy, row) in out_image.chunks_exact_mut(orow_len).enumerate() {
                            let iy = (oy * sh) as isize + offset;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            if folded_rows {
                                fold_max(row, rows[iy as usize * orow_len..][..orow_len].iter());
                            } else {
                                fold_row(row, &image[iy as usize * irow_len..][..irow_len]);
                            }
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok(Some(output))
    }
}

/// An integer ordered as the f16 it encodes, so a fold of keys vectorises where one of f16 does
/// not. NaN encodes as `f16::MIN`, the value the fold starts from: it is never picked.
/// [`key_to_f16`] inverts it on everything else.
fn f16_to_key(x: f16) -> i16 {
    let bits = x.to_bits();
    let bits = if bits & 0x7fff > 0x7c00 { f16::MIN.to_bits() } else { bits } as i16;
    bits ^ ((bits >> 15) & 0x7fff)
}

fn key_to_f16(key: i16) -> f16 {
    f16::from_bits((key ^ ((key >> 15) & 0x7fff)) as u16)
}

fn fold_max<'a, T: Copy + PartialOrd + 'a>(row: &mut [T], taps: impl Iterator<Item = &'a T>) {
    for (o, &v) in row.iter_mut().zip(taps) {
        *o = if *o < v { v } else { *o };
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16_bits_to_key(bits: std::arch::aarch64::uint16x8_t) -> std::arch::aarch64::int16x8_t {
    use std::arch::aarch64::*;
    unsafe {
        let abs = vandq_u16(bits, vdupq_n_u16(0x7fff));
        let is_nan = vcgtq_u16(abs, vdupq_n_u16(0x7c00));
        let neg = vceqq_u16(vandq_u16(bits, vdupq_n_u16(0x8000)), vdupq_n_u16(0x8000));
        let key = veorq_u16(bits, vandq_u16(neg, vdupq_n_u16(0x7fff)));
        let key = vbslq_u16(is_nan, vdupq_n_u16(0x8400), key);
        std::mem::transmute(key)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn key_to_f16_bits(key: std::arch::aarch64::int16x8_t) -> std::arch::aarch64::uint16x8_t {
    use std::arch::aarch64::*;
    unsafe {
        let bits: uint16x8_t = std::mem::transmute(key);
        let neg = vceqq_u16(vandq_u16(bits, vdupq_n_u16(0x8000)), vdupq_n_u16(0x8000));
        veorq_u16(bits, vandq_u16(neg, vdupq_n_u16(0x7fff)))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn f16_row_keys(src: *const f16, dst: *mut i16, w: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let mut x = 0;
        while x + 8 <= w {
            let bits = vld1q_u16(src.add(x) as *const u16);
            vst1q_s16(dst.add(x), f16_bits_to_key(bits));
            x += 8;
        }
        if x < w {
            let at = w - 8;
            let bits = vld1q_u16(src.add(at) as *const u16);
            vst1q_s16(dst.add(at), f16_bits_to_key(bits));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn max_key_rows(a: *const i16, b: *const i16, dst: *mut i16, w: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let mut x = 0;
        while x + 8 <= w {
            let v = vmaxq_s16(vld1q_s16(a.add(x)), vld1q_s16(b.add(x)));
            vst1q_s16(dst.add(x), v);
            x += 8;
        }
        if x < w {
            let at = w - 8;
            let v = vmaxq_s16(vld1q_s16(a.add(at)), vld1q_s16(b.add(at)));
            vst1q_s16(dst.add(at), v);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn max_key_pairs_f16(v: *const i16, dst: *mut f16, ow: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let mut x = 0;
        while x + 8 <= ow {
            let m = vmaxq_s16(vld1q_s16(v.add(x)), vld1q_s16(v.add(x + 1)));
            vst1q_u16(dst.add(x) as *mut u16, key_to_f16_bits(m));
            x += 8;
        }
        if x < ow {
            let at = ow - 8;
            let m = vmaxq_s16(vld1q_s16(v.add(at)), vld1q_s16(v.add(at + 1)));
            vst1q_u16(dst.add(at) as *mut u16, key_to_f16_bits(m));
        }
    }
}

/// 2x2 stride-1 valid max pool of `planes` contiguous NCHW f16 planes. Each input row is
/// turned into order-preserving keys once, vertically maxed against the row before, then
/// horizontally against its neighbour one lane over, so the work is a single pass over the
/// input and output.
///
/// # Safety
/// `input` holds `planes * h * w` f16 values and `output` has room for `planes * (h - 1) * (w - 1)`
/// values; both slices must not overlap.
#[cfg(target_arch = "aarch64")]
unsafe fn maxpool_2x2_s1_f16_nchw(
    input: *const f16,
    output: *mut f16,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    planes: usize,
) {
    unsafe {
        let mut row_a = vec![0i16; w];
        let mut row_b = vec![0i16; w];
        let mut vrow = vec![0i16; w];
        for p in 0..planes {
            let src = input.add(p * h * w);
            let dst = output.add(p * oh * ow);
            f16_row_keys(src, row_a.as_mut_ptr(), w);
            for y in 0..oh {
                f16_row_keys(src.add((y + 1) * w), row_b.as_mut_ptr(), w);
                max_key_rows(row_a.as_ptr(), row_b.as_ptr(), vrow.as_mut_ptr(), w);
                max_key_pairs_f16(vrow.as_ptr(), dst.add(y * ow), ow);
                std::mem::swap(&mut row_a, &mut row_b);
            }
        }
    }
}

unsafe fn maxpool_2x2_f32(
    i_base: usize,
    out: &mut [f32],
    geo: &ConcretePoolGeometry,
) -> TractResult<()> {
    let ish = &geo.input_shape;
    let osh = &geo.output_shape;
    let (h, w) = (ish.hw_dims()[0] as isize, ish.hw_dims()[1] as isize);
    let (oh, ow) = (geo.patch.output_shape[0], geo.patch.output_shape[1]);
    let sh = geo.patch.spec.strides[0] as isize;
    let sw = geo.patch.spec.strides[1] as isize;
    let pt = geo.patch.pad_before[0] as isize;
    let pl = geo.patch.pad_before[1] as isize;
    let ih_stride = *ish.h_stride() as isize;
    let oh_stride = *osh.h_stride() as isize;
    let n = *ish.n().unwrap_or(&1) as isize;
    let in_stride = *ish.n_stride().unwrap_or(&0) as isize;
    let on_stride = *osh.n_stride().unwrap_or(&0) as isize;
    let c = *ish.c() as isize;
    let ic_stride = *ish.c_stride() as isize;
    let oc_stride = *osh.c_stride() as isize;
    // Fully-valid 2×2 windows (both taps in-bounds). SameUpper 2×2 s=1
    // keeps H/W and pads after, so the last row/col are partial.
    let simd_s1 = sh == 1 && sw == 1;
    let y0 = pt.max(0) as usize;
    let y1 = ((h - 1 + pt).max(0) as usize).min(oh);
    let x0 = pl.max(0) as usize;
    let x1 = ((w - 1 + pl).max(0) as usize).min(ow);
    let plane_len = oh * ow;
    let one_plane = |p: isize, plane_out: *mut f32| unsafe {
        let iptr = i_base as *const f32;
        let nn = p / c;
        let cc = p % c;
        let in_base = nn * in_stride + cc * ic_stride;
        if simd_s1 && y1 > y0 && x1 > x0 {
            maxpool_2x2_s1_valid_f32(
                iptr.offset(in_base + (y0 as isize - pt) * ih_stride + (x0 as isize - pl)),
                plane_out.offset(y0 as isize * oh_stride + x0 as isize),
                y1 - y0,
                x1 - x0,
                ih_stride,
                oh_stride,
            );
        }
        for oy in 0..oh {
            let interior_y = simd_s1 && oy >= y0 && oy < y1 && x1 > x0;
            let border = if interior_y { (0..x0).chain(x1..ow) } else { (0..ow).chain(0..0) };
            for ox in border {
                let mut m = f32::MIN;
                for ky in 0..2 {
                    let iy = oy as isize * sh + ky - pt;
                    if iy < 0 || iy >= h {
                        continue;
                    }
                    let row = iptr.offset(in_base + iy * ih_stride);
                    for kx in 0..2 {
                        let ix = ox as isize * sw + kx - pl;
                        if ix < 0 || ix >= w {
                            continue;
                        }
                        m = m.max(*row.offset(ix));
                    }
                }
                *plane_out.offset(oy as isize * oh_stride + ox as isize) = m;
            }
        }
    };
    if oc_stride == plane_len as isize && on_stride == c * oc_stride {
        tract_linalg::multithread::par_chunks_mut(out, plane_len, out.len(), |first, chunk| {
            for (i, plane_out) in chunk.chunks_mut(plane_len).enumerate() {
                one_plane(first as isize + i as isize, plane_out.as_mut_ptr());
            }
            Ok(())
        })
    } else {
        for p in 0..(n * c) {
            let out_base = (p / c) * on_stride + (p % c) * oc_stride;
            unsafe { one_plane(p, out.as_mut_ptr().offset(out_base)) };
        }
        Ok(())
    }
}

unsafe fn maxpool_2x2_s1_valid_f32(
    iptr: *const f32,
    optr: *mut f32,
    oh: usize,
    ow: usize,
    ih_stride: isize,
    oh_stride: isize,
) {
    unsafe {
        for oy in 0..oh {
            let row0 = iptr.offset(oy as isize * ih_stride);
            let row1 = iptr.offset((oy as isize + 1) * ih_stride);
            let dst = optr.offset(oy as isize * oh_stride);
            let mut ox = 0usize;
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                while ox + 4 <= ow {
                    let a = vld1q_f32(row0.add(ox));
                    let b = vld1q_f32(row0.add(ox + 1));
                    let c = vld1q_f32(row1.add(ox));
                    let d = vld1q_f32(row1.add(ox + 1));
                    vst1q_f32(dst.add(ox), vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
                    ox += 4;
                }
            }
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx") {
                ox = maxpool_2x2_s1_row_avx(row0, row1, dst, ow);
            }
            while ox < ow {
                let m = (*row0.add(ox))
                    .max(*row0.add(ox + 1))
                    .max(*row1.add(ox))
                    .max(*row1.add(ox + 1));
                *dst.add(ox) = m;
                ox += 1;
            }
        }
    }
}

/// The 8-wide stretch of a 2x2 stride-1 row, compiled for AVX so the intrinsics inline.
/// Returns the first output point left to the caller.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn maxpool_2x2_s1_row_avx(
    row0: *const f32,
    row1: *const f32,
    dst: *mut f32,
    ow: usize,
) -> usize {
    use std::arch::x86_64::*;
    let mut ox = 0;
    unsafe {
        while ox + 8 <= ow {
            let a = _mm256_loadu_ps(row0.add(ox));
            let b = _mm256_loadu_ps(row0.add(ox + 1));
            let c = _mm256_loadu_ps(row1.add(ox));
            let d = _mm256_loadu_ps(row1.add(ox + 1));
            _mm256_storeu_ps(dst.add(ox), _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d)));
            ox += 8;
        }
    }
    ox
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::PaddingSpec;
    use crate::ops::nn::DataFormat;

    fn test_case() -> (TypedModel, TVec<TValue>) {
        let mut model = TypedModel::default();
        let source = model.add_source("data", f32::fact([1, 3, 8, 8])).unwrap();
        let pool_spec = PoolSpec::new(
            DataFormat::NCHW,
            tvec![2, 2],
            PaddingSpec::Valid,
            None,
            Some(tvec![2, 2]),
            3,
            3,
        );
        let op = MaxPool { pool_spec, with_index_outputs: None };
        let out = model.wire_node("pool", op, &[source]).unwrap();
        model.select_output_outlets(&out).unwrap();
        let input = ndarray::Array4::from_shape_fn((1, 3, 8, 8), |(_, c, y, x)| {
            (c * 64 + y * 8 + x) as f32
        })
        .into_tensor()
        .into_tvalue();
        (model, tvec!(input))
    }

    #[test]
    fn maxpool_multithreaded_matches_reference() {
        let cases = [
            ((1usize, 24, 320, 320), tvec![2usize, 2], PaddingSpec::SameUpper, tvec![1usize, 1]),
            ((2, 8, 33, 17), tvec![2, 2], PaddingSpec::Valid, tvec![2, 2]),
            ((1, 128, 20, 20), tvec![5, 5], PaddingSpec::SameUpper, tvec![1, 1]),
            ((2, 16, 41, 37), tvec![5, 3], PaddingSpec::Valid, tvec![2, 3]),
        ];
        for (shape, kernel, padding, strides) in cases {
            let c = shape.1;
            let pool_spec =
                PoolSpec::new(DataFormat::NCHW, kernel, padding, None, Some(strides), c, c);
            let input = ndarray::Array4::from_shape_fn(shape, |(n, c, y, x)| {
                ((n * 31 + c * 7 + y * 13 + x * 3) % 97) as f32 * 0.25 - 12.0
            })
            .into_tensor()
            .into_tvalue();
            // The index-outputs variant never takes the 2x2 fast path, so its
            // output 0 is the visit_output reference.
            let reference =
                MaxPool { pool_spec: pool_spec.clone(), with_index_outputs: Some(DatumType::I32) }
                    .eval(&EvalContext::out_of_plan(), tvec!(input.clone()))
                    .unwrap();
            let op = MaxPool { pool_spec, with_index_outputs: None };
            let pool = tract_linalg::multithread::Executor::multithread(4);
            let fast = tract_linalg::multithread::multithread_tract_scope(pool, || {
                op.eval(&EvalContext::out_of_plan(), tvec!(input))
            })
            .unwrap();
            assert_eq!(*fast[0], *reference[0]);
        }
    }

    #[test]
    fn f16_keys_order_and_round_trip() {
        let mut finite: Vec<f16> =
            (0..=u16::MAX).map(f16::from_bits).filter(|x| !x.is_nan()).collect();
        for x in &finite {
            assert_eq!(key_to_f16(f16_to_key(*x)).to_bits(), x.to_bits());
        }
        finite.sort_by_key(|x| f16_to_key(*x));
        assert!(finite.windows(2).all(|w| w[0] <= w[1]));
        for nan in [f16::NAN, -f16::NAN, f16::from_bits(0x7c01), f16::from_bits(0xffff)] {
            assert_eq!(key_to_f16(f16_to_key(nan)), f16::MIN);
        }
    }

    #[test]
    fn maxpool_f16_matches_reference() {
        let specials =
            [f16::NAN, f16::INFINITY, f16::NEG_INFINITY, f16::ZERO, f16::NEG_ZERO, f16::MIN];
        let cases = [
            (tvec![5usize, 5], PaddingSpec::SameUpper, tvec![1usize, 1]),
            (tvec![2, 2], PaddingSpec::Valid, tvec![2, 2]),
            (tvec![2, 2], PaddingSpec::Valid, tvec![1, 1]),
            (tvec![5, 3], PaddingSpec::Valid, tvec![2, 3]),
            (tvec![7, 4], PaddingSpec::SameLower, tvec![1, 2]),
            (tvec![3, 5], PaddingSpec::SameUpper, tvec![3, 1]),
            (tvec![30, 30], PaddingSpec::SameUpper, tvec![1, 1]),
        ];
        for (kernel, padding, strides) in cases {
            for format in [DataFormat::NCHW, DataFormat::NHWC] {
                for special_every in [usize::MAX, 5, 1] {
                    let shape =
                        if format == DataFormat::NCHW { [2, 9, 21, 19] } else { [2, 21, 19, 9] };
                    let data: Vec<f16> = (0..shape.iter().product::<usize>())
                        .map(|i| {
                            if i % special_every == special_every - 1 {
                                specials
                                    [(i / special_every) % if special_every == 1 { 1 } else { 6 }]
                            } else {
                                f16::from_f32((i * 7919 % 1009) as f32 * 0.5 - 250.0)
                            }
                        })
                        .collect();
                    let input = Tensor::from_shape(&shape, &data).unwrap().into_tvalue();
                    let pool_spec = PoolSpec::new(
                        format,
                        kernel.clone(),
                        padding.clone(),
                        None,
                        Some(strides.clone()),
                        9,
                        9,
                    );
                    let run = |with_index_outputs| {
                        MaxPool { pool_spec: pool_spec.clone(), with_index_outputs }
                            .eval(&EvalContext::out_of_plan(), tvec!(input.clone()))
                            .unwrap()
                            .remove(0)
                    };
                    let (fast, reference) = (run(None), run(Some(DatumType::I32)));
                    assert_eq!(fast.shape(), reference.shape());
                    let (fast, reference) =
                        (fast.try_as_plain_ram().unwrap(), reference.try_as_plain_ram().unwrap());
                    assert_eq!(
                        fast.as_slice::<f16>().unwrap(),
                        reference.as_slice::<f16>().unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn maxpool_f16_2x2_s1_matches_reference_at_kernel_widths() {
        let specials =
            [f16::NAN, f16::INFINITY, f16::NEG_INFINITY, f16::ZERO, f16::NEG_ZERO, f16::MIN];
        for w in [8usize, 9, 10, 16, 17] {
            let shape = [1usize, 2, 3, w];
            let data: Vec<f16> = (0..shape.iter().product::<usize>())
                .map(|i| {
                    if i % 7 == 6 {
                        specials[(i / 7) % specials.len()]
                    } else {
                        f16::from_f32((i * 104729 % 2003) as f32 * 0.25 - 250.0)
                    }
                })
                .collect();
            let input = Tensor::from_shape(&shape, &data).unwrap().into_tvalue();
            let pool_spec = PoolSpec::new(
                DataFormat::NCHW,
                tvec![2usize, 2],
                PaddingSpec::Valid,
                None,
                Some(tvec![1usize, 1]),
                2,
                2,
            );
            let run = |with_index_outputs| {
                MaxPool { pool_spec: pool_spec.clone(), with_index_outputs }
                    .eval(&EvalContext::out_of_plan(), tvec!(input.clone()))
                    .unwrap()
                    .remove(0)
            };
            let (fast, reference) = (run(None), run(Some(DatumType::I32)));
            assert_eq!(fast.shape(), reference.shape(), "w {w}");
            let (fast, reference) =
                (fast.try_as_plain_ram().unwrap(), reference.try_as_plain_ram().unwrap());
            assert_eq!(
                fast.as_slice::<f16>().unwrap(),
                reference.as_slice::<f16>().unwrap(),
                "w {w}"
            );
        }
    }

    #[test]
    fn optimized_maxpool_has_concrete_geometry() {
        let (model, input) = test_case();
        let plain = model.clone().into_runnable().unwrap().run(input.clone()).unwrap();

        let optimized = model.into_optimized().unwrap();
        let pool = optimized
            .nodes
            .iter()
            .find_map(|n| n.op_as::<OptMaxPool>())
            .expect("optimized model should contain an OptMaxPool");
        assert!(
            pool.geometry.is_concrete(),
            "OptMaxPool geometry should be concrete after optimization"
        );

        let opt = optimized.into_runnable().unwrap().run(input).unwrap();
        assert_eq!(*opt[0], *plain[0]);
    }

    #[test]
    fn opt_maxpool_rejects_mismatched_input_shape() {
        let spec =
            PoolSpec::new(DataFormat::NCHW, tvec![2, 2], PaddingSpec::Valid, None, None, 1, 1);
        let geo = spec
            .compute_geo(&[1.into(), 1.into(), 4.into(), 4.into()])
            .unwrap()
            .optimize_if(Some(&[1, 1, 4, 4]))
            .unwrap();
        let op = OptMaxPool::new(spec, None, geo);
        let input = Tensor::zero::<f32>(&[1, 1, 1, 1]).unwrap();
        assert!(op.eval(&EvalContext::out_of_plan(), tvec![input.into_tvalue()]).is_err());
    }
}
