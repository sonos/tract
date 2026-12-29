#![allow(dead_code)]

use std::ops::AddAssign;

use crate::internal::*;
use crate::ops::cnn::padding::ComputedPaddedDim;
use crate::ops::cnn::{KernelFormat, PoolSpec};
use crate::ops::nn::DataShape;
use tract_ndarray::prelude::*;
use tract_num_traits::Float;

/*
(N) (G) C   H   W
Reshaped Input (N) (G) C   HW
Kernel         (N) (G) OHkWk   C
Gemm           (N) (G) OHkWk   HW              (Gemm: m: OHkWk k:C n:HW)
DeconvSum      (N) (G) O   H'  W'
*/

// f32, ndarray::indices in order

/// Scatters a deconvolution's `(N) C HkWk HW` gemm into its output and adds the bias.
///
/// The bias has the output's rank and broadcasts to it, unit or full on each axis: a
/// scalar or per-channel bias is never materialised to the output shape when every output
/// pixel receives exactly one tap.
#[derive(Clone, Debug, new, Hash, PartialEq, Eq)]
pub struct DeconvSum {
    pub pool_spec: PoolSpec,
    pub kernel_format: KernelFormat,
    /// shape of the deconvolution input
    pub input_shape: ShapeFact,
    pub adjustments: TVec<usize>,
    pub group: usize,
}

impl Op for DeconvSum {
    fn name(&self) -> StaticName {
        "DeconvSum".into()
    }

    op_as_typed_op!();
}

impl EvalOp for DeconvSum {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.eval_with_values(inputs, ctx.symbols)
    }
}

impl DeconvSum {
    fn eval_with_values(
        &self,
        inputs: TVec<TValue>,
        values: &SymbolValues,
    ) -> TractResult<TVec<TValue>> {
        let (gemm, bias) = args_2!(inputs);
        let input_shape = self.input_shape.eval_to_usize(values)?.into_owned();
        let input_shape = self.pool_spec.data_format.shape(input_shape)?;
        let output_shape =
            super::output_shape(&self.pool_spec, &input_shape.shape, &self.adjustments)?;
        let output_shape = self.pool_spec.data_format.shape(output_shape)?;
        let spatial_output_details = self.pool_spec.padding.compute_for_deconv(
            input_shape.hw_dims(),
            &self.pool_spec.kernel_shape,
            &self.pool_spec.dilations(),
            &self.pool_spec.strides(),
            &self.adjustments,
        )?;
        let hw = *gemm.shape().last().unwrap();
        let n = *output_shape.n().unwrap_or(&1);
        let n_o_hkwk_hw = gemm.into_tensor().into_shape(&[
            n,
            *output_shape.c(),
            self.pool_spec.kernel_shape.iter().product(),
            hw,
        ])?;
        let per_channel_bias = bias.len() == 1 || bias.len() == *output_shape.c();
        let geometry =
            non_overlapping_geometry(self, &input_shape, &output_shape, &spatial_output_details);
        let mut tensor = if let (Some((input_hw, strides)), true) = (geometry, per_channel_bias) {
            let mut tensor = Tensor::zero_dt(n_o_hkwk_hw.datum_type(), &output_shape.shape)?;
            if !self.pool_spec.data_format.has_n() {
                tensor.insert_axis(0)?;
            }
            eval_non_overlapping(
                &n_o_hkwk_hw,
                &bias,
                &mut tensor,
                *output_shape.c(),
                input_hw,
                strides,
                self.pool_spec.data_format.c_is_last(),
            )?;
            tensor
        } else {
            let mut tensor = if bias.shape() == &*output_shape.shape {
                bias.into_tensor()
            } else {
                bias.broadcast_to_shape(&output_shape.shape)?
            };
            if !self.pool_spec.data_format.has_n() {
                tensor.insert_axis(0)?;
            }
            eval(
                self,
                &input_shape,
                &output_shape,
                &spatial_output_details,
                &n_o_hkwk_hw,
                &mut tensor,
            )?;
            tensor
        };
        if !self.pool_spec.data_format.has_n() {
            tensor.remove_axis(0)?;
        }
        Ok(tvec!(tensor.into_tvalue()))
    }
}

impl TypedOp for DeconvSum {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 2);
        let shape = super::output_shape(&self.pool_spec, &self.input_shape, &self.adjustments)?;
        ensure!(inputs[1].rank() == shape.len());
        ensure!(
            inputs[1].shape.iter().zip(shape.iter()).all(|(b, o)| b.is_one() || b == o),
            "DeconvSum bias {:?} does not broadcast to output {:?}",
            inputs[1].shape,
            shape
        );
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    fn set_symbols(
        &self,
        _source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
        subs: &HashMap<Symbol, TDim>,
    ) -> TractResult<TVec<OutletId>> {
        target.wire_node(
            &node.name,
            Self { input_shape: self.input_shape.substitute(subs)?.into_owned(), ..self.clone() },
            &[mapping[&node.inputs[0]], mapping[&node.inputs[1]]],
        )
    }

    as_op!();
}

/// The input extents and strides, rank 1 padded to rank 2 with a leading unit axis, of a
/// deconvolution whose kernel taps never share an output pixel: on every spatial axis the
/// kernel extent equals the stride, with no dilation, no leading padding and an output
/// exactly `input * stride` long. Each output pixel is then one gemm value plus bias.
fn non_overlapping_geometry(
    op: &DeconvSum,
    input_shape: &DataShape,
    output_shape: &DataShape,
    spatial_output_details: &[ComputedPaddedDim<usize>],
) -> Option<([usize; 2], [usize; 2])> {
    let rank = input_shape.hw_rank();
    if rank == 0 || rank > 2 {
        return None;
    }
    let strides = op.pool_spec.strides();
    let dilations = op.pool_spec.dilations();
    let input_hw = input_shape.hw_dims();
    for ax in 0..rank {
        if op.pool_spec.kernel_shape[ax] != strides[ax]
            || dilations[ax] != 1
            || spatial_output_details[ax].pad_before != 0
            || output_shape.hw_dims()[ax] != input_hw[ax] * strides[ax]
        {
            return None;
        }
    }
    Some(if rank == 1 {
        ([1, input_hw[0]], [1, strides[0]])
    } else {
        ([input_hw[0], input_hw[1]], [strides[0], strides[1]])
    })
}

/// Write the output of a deconvolution [`non_overlapping_geometry`] accepts from its
/// `N C HkWk HW` gemm and a bias of one value or one per channel, each pixel once.
/// `output` carries the N axis and is fully overwritten.
fn eval_non_overlapping(
    gemm: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
    channels: usize,
    input_hw: [usize; 2],
    strides: [usize; 2],
    c_is_last: bool,
) -> TractResult<()> {
    ensure!(bias.len() == 1 || bias.len() == channels);
    let dt = output.datum_type();
    dispatch_floatlike!(write_non_overlapping(dt)(
        gemm,
        bias,
        output,
        channels,
        input_hw,
        strides,
        c_is_last,
        |a, b| a + b
    ))
}

#[allow(clippy::too_many_arguments)]
fn write_non_overlapping<T: Datum + Copy>(
    gemm: &Tensor,
    bias: &Tensor,
    output: &mut Tensor,
    channels: usize,
    input_hw: [usize; 2],
    strides: [usize; 2],
    c_is_last: bool,
    add: impl Fn(T, T) -> T + Copy,
) -> TractResult<()> {
    let gemm_view = gemm.try_as_plain_ram()?;
    let gemm = gemm_view.as_slice::<T>()?;
    let bias_view = bias.try_as_plain_ram()?;
    let bias = bias_view.as_slice::<T>()?;
    let mut output_view = output.try_as_plain_ram_mut()?;
    let output = output_view.as_slice_mut::<T>()?;
    let bias_at = |c: usize| if bias.len() == 1 { bias[0] } else { bias[c] };
    let [ih, iw] = input_hw;
    let [sh, sw] = strides;
    let (oh, ow) = (ih * sh, iw * sw);
    let plane = ih * iw;
    let taps = sh * sw;
    if c_is_last {
        for (gemm_n, output_n) in gemm
            .chunks_exact(channels * taps * plane)
            .zip(output.chunks_exact_mut(oh * ow * channels))
        {
            for (oy, row) in output_n.chunks_exact_mut(ow * channels).enumerate() {
                let (iy, ky) = (oy / sh, oy % sh);
                for (ox, pixel) in row.chunks_exact_mut(channels).enumerate() {
                    let (ix, kx) = (ox / sw, ox % sw);
                    let tap = (ky * sw + kx) * plane + iy * iw + ix;
                    for (c, out) in pixel.iter_mut().enumerate() {
                        *out = add(gemm_n[c * taps * plane + tap], bias_at(c));
                    }
                }
            }
        }
    } else {
        for (nc, (gemm_nc, output_nc)) in
            gemm.chunks_exact(taps * plane).zip(output.chunks_exact_mut(oh * ow)).enumerate()
        {
            let b = bias_at(nc % channels);
            for (oy, row) in output_nc.chunks_exact_mut(ow).enumerate() {
                let (iy, ky) = (oy / sh, oy % sh);
                let tap_row = |kx: usize| &gemm_nc[(ky * sw + kx) * plane + iy * iw..][..iw];
                if sw == 2 {
                    for (pair, (&even, &odd)) in
                        row.chunks_exact_mut(2).zip(tap_row(0).iter().zip(tap_row(1)))
                    {
                        pair[0] = add(even, b);
                        pair[1] = add(odd, b);
                    }
                } else {
                    for kx in 0..sw {
                        for (out, &g) in row[kx..].iter_mut().step_by(sw).zip(tap_row(kx)) {
                            *out = add(g, b);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn eval(
    op: &DeconvSum,
    input_shape: &DataShape,
    output_shape: &DataShape,
    spatial_output_details: &[ComputedPaddedDim<usize>],
    n_o_hkwk_hw: &Tensor,
    output: &mut Tensor,
) -> TractResult<()> {
    let dt = output.datum_type();
    unsafe {
        if dt == f16::datum_type()
            && let Some(add) = tract_linalg::routines::ADD_STRIDED_F16.best_here()
        {
            return eval_t_generic::<f16>(
                op,
                input_shape,
                output_shape,
                spatial_output_details,
                n_o_hkwk_hw,
                output,
                move |o, os, i, is, len| add(o, os, i, is, len),
            );
        }
        dispatch_floatlike!(eval_t_generic(dt)(
            op,
            input_shape,
            output_shape,
            spatial_output_details,
            n_o_hkwk_hw,
            output,
            |o, os, i, is, len| add_strided(o, os, i, is, len)
        ))
    }
}

/// `output[k * output_stride] += input[k * input_stride]` for every `k < len`: the portable
/// form of [`tract_linalg::routines::AddStridedF16`].
///
/// # Safety
/// Both runs must be valid for `len` points at their strides, and must not overlap.
unsafe fn add_strided<T: Float>(
    output: *mut T,
    output_stride: isize,
    input: *const T,
    input_stride: isize,
    len: usize,
) {
    unsafe {
        if input_stride == 1 {
            let input = std::slice::from_raw_parts(input, len);
            if output_stride == 1 {
                let output = std::slice::from_raw_parts_mut(output, len);
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = *output + input;
                }
                return;
            }
            if len == 0 {
                return;
            }
            let stride = output_stride as usize;
            let output = std::slice::from_raw_parts_mut(output, (len - 1) * stride + 1);
            let blocks = (len - 1) / 8;
            let (input_head, input_tail) = input.split_at(blocks * 8);
            let (output_head, output_tail) = output.split_at_mut(blocks * 8 * stride);
            for (output, input) in
                output_head.chunks_exact_mut(8 * stride).zip(input_head.chunks_exact(8))
            {
                for i in 0..8 {
                    output[i * stride] = output[i * stride] + input[i];
                }
            }
            for (output, &input) in output_tail.iter_mut().step_by(stride).zip(input_tail) {
                *output = *output + input;
            }
            return;
        }
        let mut k = 0;
        let mut left = output;
        let mut right = input;
        while k + 8 < len {
            let l: [T; 8] = std::array::from_fn(|j| *left.offset(j as isize * output_stride));
            let r: [T; 8] = std::array::from_fn(|j| *right.offset(j as isize * input_stride));
            for j in 0..8 {
                *left.offset(j as isize * output_stride) = l[j] + r[j];
            }
            k += 8;
            left = left.offset(8 * output_stride);
            right = right.offset(8 * input_stride);
        }
        for k in k..len {
            let o = output.offset(k as isize * output_stride);
            *o = *o + *input.offset(k as isize * input_stride);
        }
    }
}

macro_rules! impl_eval {
        ($(#[$meta: meta])* $suffix: ident) => {
            pastey::paste! {
                $(#[$meta])*
                    unsafe fn [<eval_t_ $suffix>]<T: Datum + Float + Copy + AddAssign<T>>(
                        op: &DeconvSum,
                        input_shape: &DataShape,
                        output_shape: &DataShape,
                        spatial_output_details: &[ComputedPaddedDim<usize>],
                        n_o_hkwk_hw: &Tensor,
                        output: &mut Tensor,
                        acc: impl Fn(*mut T, isize, *const T, isize, usize) + Copy + 'static,
                        ) -> TractResult<()> {
                        let mut output_plain = output.try_as_plain_ram_mut()?;
                        let output = output_plain.to_array_view_mut::<T>()?;
                        let n_o_hkwk_hw: ArrayView4<T> = n_o_hkwk_hw.to_plain_array_view::<T>()?.into_dimensionality()?;
                        match input_shape.hw_rank() {
                            1 => [<main_loop_1d_ $suffix>](
                                op,
                                input_shape,
                                output_shape,
                                spatial_output_details,
                                &n_o_hkwk_hw,
                                &mut output.into_dimensionality().unwrap(),
                                acc,
                                ),
                            2 => [<main_loop_2d_ $suffix>](
                                op,
                                input_shape,
                                output_shape,
                                spatial_output_details,
                                &n_o_hkwk_hw,
                                &mut output.into_dimensionality().unwrap(),
                                acc,
                                ),
                            3 => [<main_loop_3d_ $suffix>](
                                op,
                                input_shape,
                                output_shape,
                                spatial_output_details,
                                &n_o_hkwk_hw,
                                &mut output.into_dimensionality().unwrap(),
                                acc,
                                ),
                            _ => [<main_loop_ $suffix>](
                                op,
                                input_shape,
                                output_shape,
                                spatial_output_details,
                                &n_o_hkwk_hw,
                                &mut output.into_dimensionality().unwrap(),
                                acc,
                                ),
                        }
                    }

                pub fn [<main_loop_1d_ $suffix>]<T: Datum + Float>(
                    op: &DeconvSum,
                    input_shape: &DataShape,
                    output_shape: &DataShape,
                    spatial_output_details: &[ComputedPaddedDim<usize>],
                    n_o_hkwk_hw: &ArrayView4<T>,
                    output: &mut ArrayViewMut3<T>,
                    acc: impl Fn(*mut T, isize, *const T, isize, usize) + Copy + 'static,
                    ) -> TractResult<()> {
                    let n = *output_shape.n().unwrap_or(&1);
                    let kernel_len = op.pool_spec.kernel_shape[0];
                    let geo_input_len = input_shape.hw_dims()[0];
                    let geo_output_len = output_shape.hw_dims()[0];
                    let x_stride = op.pool_spec.strides().as_ref()[0];
                    let x_dil = op.pool_spec.dilations().as_ref()[0];
                    let x_pad = spatial_output_details[0].pad_before as isize;
                    let s = output.strides();
                    let (o_n, o_c, o_x) = if op.pool_spec.data_format.c_is_last() {
                        (s[0], s[2], s[1])
                    } else {
                        (s[0], s[1], s[2])
                    };
                    let t = n_o_hkwk_hw.strides();
                    let optr = output.as_mut_ptr();
                    let tptr = n_o_hkwk_hw.as_ptr();
                    for n in 0..n as isize {
                        for o in 0..*output_shape.c() as isize {
                            for kx in 0..kernel_len {
                                let x_base = (kx * x_dil) as isize - x_pad;
                                let gx_start = ((-x_base).max(0) as usize).div_ceil(x_stride);
                                let gx_end = ((geo_output_len as isize - x_base).max(0) as usize)
                                    .div_ceil(x_stride)
                                    .min(geo_input_len);
                                if gx_start >= gx_end {
                                    continue;
                                }
                                let x = x_base + (gx_start * x_stride) as isize;
                                unsafe {
                                    acc(
                                        optr.offset(n * o_n + o * o_c + x * o_x),
                                        x_stride as isize * o_x,
                                        tptr.offset(n * t[0] + o * t[1] + kx as isize * t[2] + gx_start as isize * t[3]),
                                        t[3],
                                        gx_end - gx_start,
                                    )
                                };
                            }
                        }
                    }
                    Ok(())
                }

                pub fn [<main_loop_2d_ $suffix>]<T: Datum + Float>(
                    op: &DeconvSum,
                    input_shape: &DataShape,
                    output_shape: &DataShape,
                    spatial_output_details: &[ComputedPaddedDim<usize>],
                    n_o_hkwk_hw: &ArrayView4<T>,
                    output: &mut ArrayViewMut4<T>,
                    acc: impl Fn(*mut T, isize, *const T, isize, usize) + Copy + 'static,
                    ) -> TractResult<()> {
                    let n = *output_shape.n().unwrap_or(&1);
                    let x_stride = op.pool_spec.strides().as_ref()[0];
                    let y_stride = op.pool_spec.strides().as_ref()[1];
                    let x_dil = op.pool_spec.dilations().as_ref()[0];
                    let y_dil = op.pool_spec.dilations().as_ref()[1];
                    let x_pad = spatial_output_details[0].pad_before as isize;
                    let y_pad = spatial_output_details[1].pad_before as isize;
                    let output_c = *output_shape.c();
                    let output_c_stride = *output_shape.c_stride() as isize;
                    let output_x_stride = output_shape.hw_strides()[0] as isize;
                    let output_y_stride = output_shape.hw_strides()[1] as isize;
                    let temp_n_stride = n_o_hkwk_hw.strides()[0];
                    let temp_o_stride = n_o_hkwk_hw.strides()[1];
                    let temp_k_stride = n_o_hkwk_hw.strides()[2];
                    let temp_i_stride = n_o_hkwk_hw.strides()[3];
                    let ox_len = output_shape.hw_dims()[0];
                    let oy_len = output_shape.hw_dims()[1];
                    let ix_len = input_shape.hw_dims()[0];
                    let iy_len = input_shape.hw_dims()[1];
                    let kx_len = op.pool_spec.kernel_shape[0];
                    let ky_len = op.pool_spec.kernel_shape[1];
                    if !op.pool_spec.data_format.c_is_last()
                        && iy_len >= 16
                        && let Some(temp) = n_o_hkwk_hw.as_slice()
                        && let Some(output) = output.as_slice_mut()
                    {
                        for n in 0..n {
                            for o in 0..output_c {
                                let output_base = n * *output_shape.n_stride().unwrap_or(&0)
                                    + o * output_c_stride as usize;
                                let temp_base = n * temp_n_stride as usize + o * temp_o_stride as usize;
                                for kx in 0..kx_len {
                                    let x_base = (kx * x_dil) as isize - x_pad;
                                    let ix_start = ((-x_base).max(0) as usize).div_ceil(x_stride);
                                    let ix_end = ((ox_len as isize - x_base).max(0) as usize).div_ceil(x_stride).min(ix_len);
                                    for ky in 0..ky_len {
                                        let y_base = (ky * y_dil) as isize - y_pad;
                                        let iy_start = ((-y_base).max(0) as usize).div_ceil(y_stride);
                                        let iy_end = ((oy_len as isize - y_base).max(0) as usize).div_ceil(y_stride).min(iy_len);
                                        if iy_start >= iy_end {
                                            continue;
                                        }
                                        for ix in ix_start..ix_end {
                                            let ox = (x_base + (ix * x_stride) as isize) as usize;
                                            let oy = (y_base + (iy_start * y_stride) as isize) as usize;
                                            let input_start = temp_base + (kx * ky_len + ky) * temp_k_stride as usize
                                                + ix * iy_len + iy_start;
                                            let output_start = output_base + ox * output_x_stride as usize + oy;
                                            let input = &temp[input_start..input_start + iy_end - iy_start];
                                            let output = &mut output[output_start..output_start + (input.len() - 1) * y_stride + 1];
                                            acc(output.as_mut_ptr(), y_stride as isize, input.as_ptr(), 1, input.len());
                                        }
                                    }
                                }
                            }
                        }
                        return Ok(());
                    }
                    unsafe {
                        for n in 0..n {
                            let output = output.as_mut_ptr().add(n * *output_shape.n_stride().unwrap_or(&0));
                            let temp = n_o_hkwk_hw.as_ptr().offset(n as isize * temp_n_stride);
                            for kx in 0..kx_len {
                                let temp = temp.offset((kx * ky_len) as isize * temp_k_stride);
                                for ix in 0..ix_len {
                                    let ox = (kx * x_dil + ix * x_stride) as isize - x_pad;
                                    if ox < 0 || ox >= ox_len as isize {
                                        continue;
                                    }
                                    let temp = temp.offset((ix * iy_len) as isize * temp_i_stride);
                                    let output = output.offset(ox * output_x_stride);
                                    for ky in 0..ky_len {
                                        let temp = temp.offset(ky as isize * temp_k_stride);
                                        let oy = (ky * y_dil) as isize - y_pad;
                                        for iy in 0..iy_len {
                                            let oy = oy + (iy * y_stride) as isize;
                                            if oy < 0 || oy >= oy_len as isize {
                                                continue;
                                            }
                                            let temp = temp.offset(iy as isize * temp_i_stride);
                                            let output = output.offset(oy * output_y_stride);
                                            acc(output, output_c_stride, temp, temp_o_stride, output_c)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }

                pub fn [<main_loop_3d_ $suffix>]<T: Datum + Float>(
                    op: &DeconvSum,
                    input_shape: &DataShape,
                    output_shape: &DataShape,
                    spatial_output_details: &[ComputedPaddedDim<usize>],
                    n_o_hkwk_hw: &ArrayView4<T>,
                    output: &mut ArrayViewMut5<T>,
                    acc: impl Fn(*mut T, isize, *const T, isize, usize) + Copy + 'static,
                    ) -> TractResult<()> {
                    let n = *output_shape.n().unwrap_or(&1);
                    let [kx_len, ky_len, kz_len] =
                        [op.pool_spec.kernel_shape[0], op.pool_spec.kernel_shape[1], op.pool_spec.kernel_shape[2]];
                    let [gx_len, gy_len, gz_len] =
                        [input_shape.hw_dims()[0], input_shape.hw_dims()[1], input_shape.hw_dims()[2]];
                    let [ox_len, oy_len, oz_len] =
                        [output_shape.hw_dims()[0], output_shape.hw_dims()[1], output_shape.hw_dims()[2]];
                    let x_stride = op.pool_spec.strides().as_ref()[0];
                    let y_stride = op.pool_spec.strides().as_ref()[1];
                    let z_stride = op.pool_spec.strides().as_ref()[2];
                    let x_dil = op.pool_spec.dilations().as_ref()[0];
                    let y_dil = op.pool_spec.dilations().as_ref()[1];
                    let z_dil = op.pool_spec.dilations().as_ref()[2];
                    let x_pad = spatial_output_details[0].pad_before as isize;
                    let y_pad = spatial_output_details[1].pad_before as isize;
                    let z_pad = spatial_output_details[2].pad_before as isize;
                    let s = output.strides();
                    let (o_n, o_c, o_x, o_y, o_z) = if op.pool_spec.data_format.c_is_last() {
                        (s[0], s[4], s[1], s[2], s[3])
                    } else {
                        (s[0], s[1], s[2], s[3], s[4])
                    };
                    let t = n_o_hkwk_hw.strides();
                    let optr = output.as_mut_ptr();
                    let tptr = n_o_hkwk_hw.as_ptr();
                    for n in 0..n as isize {
                        for o in 0..*output_shape.c() as isize {
                            for kx in 0..kx_len {
                                for ky in 0..ky_len {
                                    for kz in 0..kz_len {
                                        let kix = ((kx * ky_len + ky) * kz_len + kz) as isize;
                                        let z_base = (kz * z_dil) as isize - z_pad;
                                        let gz_start = ((-z_base).max(0) as usize).div_ceil(z_stride);
                                        let gz_end = ((oz_len as isize - z_base).max(0) as usize)
                                            .div_ceil(z_stride)
                                            .min(gz_len);
                                        if gz_start >= gz_end {
                                            continue;
                                        }
                                        let z = z_base + (gz_start * z_stride) as isize;
                                        for gx in 0..gx_len {
                                            let x = (kx * x_dil + gx * x_stride) as isize - x_pad;
                                            if x < 0 || x >= ox_len as isize {
                                                continue;
                                            }
                                            for gy in 0..gy_len {
                                                let y = (ky * y_dil + gy * y_stride) as isize - y_pad;
                                                if y < 0 || y >= oy_len as isize {
                                                    continue;
                                                }
                                                let gix = ((gx * gy_len + gy) * gz_len + gz_start) as isize;
                                                unsafe {
                                                    acc(
                                                        optr.offset(n * o_n + o * o_c + x * o_x + y * o_y + z * o_z),
                                                        z_stride as isize * o_z,
                                                        tptr.offset(n * t[0] + o * t[1] + kix * t[2] + gix * t[3]),
                                                        t[3],
                                                        gz_end - gz_start,
                                                    )
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }

                pub fn [<main_loop_ $suffix>]<T: Datum + Float>(
                    op: &DeconvSum,
                    input_shape: &DataShape,
                    output_shape: &DataShape,
                    spatial_output_details: &[ComputedPaddedDim<usize>],
                    n_o_hkwk_hw: &ArrayView4<T>,
                    output: &mut ArrayViewMutD<T>,
                    acc: impl Fn(*mut T, isize, *const T, isize, usize) + Copy + 'static,
                    ) -> TractResult<()> {
                    let n = *output_shape.n().unwrap_or(&1);
                    let strides = op.pool_spec.strides();
                    let dilations = op.pool_spec.dilations();
                    for n in 0..n {
                        for o in 0..*output_shape.c() {
                            for (kix, kcoords) in
                                tract_ndarray::indices(&*op.pool_spec.kernel_shape).into_iter().enumerate()
                                {
                                    for (gix, gcoords) in
                                        tract_ndarray::indices(input_shape.hw_dims()).into_iter().enumerate()
                                        {
                                            // h' = stride * hg + dil * hk
                                            let ocoord: TVec<isize> = tract_itertools::izip!(
                                                kcoords.slice(),
                                                gcoords.slice(),
                                                strides.as_ref(),
                                                dilations.as_ref(),
                                                spatial_output_details
                                                )
                                                .map(|(k, g, s, d, details)| {
                                                    (k * d + g * s) as isize - details.pad_before as isize
                                                })
                                            .collect();
                                            if ocoord
                                                .iter()
                                                    .zip(output_shape.hw_dims().iter())
                                                    .all(|(x, dim)| *x >= 0 && (*x as usize) < *dim)
                                                    {
                                                        let ocoord = ocoord.iter().map(|x| *x as usize).collect::<TVec<_>>();
                                                        let ocoord = op.pool_spec.data_format.with_n().from_n_c_hw(n, o, ocoord)?;
                                                        let value = n_o_hkwk_hw[(n, o, kix, gix)];
                                                        let slot: *mut T = &mut output[&*ocoord.shape];
                                                        acc(slot, 1, &value, 1, 1);
                                                    }
                                        }
                                }
                        }
                    }
                    Ok(())
                }
            }
        }
    }

impl_eval!(generic);

crate::declare_knob!(
    prepare TRACT_DISABLE_DEPTHWISE_DECONV,
    bool,
    false,
    "Disable the fused depthwise-deconvolution path, falling back to einsum + DeconvSum."
);

/// Fused depthwise deconvolution: `kernel * input` accumulated straight into the
/// output, instead of `EinSum` materialising `[N, C, HkWk, HW]` for `DeconvSum` to
/// scatter.
///
/// For a depthwise ConvTranspose the einsum's contraction dim is 1, so it degenerates
/// to an outer product whose result is larger than either operand — and most of it is
/// discarded: GTCRN materialises `[1, 16, 9, 363]` (3267 products per channel) to
/// produce `[1, 16, 1, 33]` (33 per channel). Roughly 91% of those products fall
/// outside the output and are thrown away. Folding the multiply inside the bounds test
/// skips them and never allocates the intermediate.
///
/// Inputs: `kernel` `[C, HkWk, 1]`, `input` `[N, C, 1, HW]`, `bias` (output-shaped).
#[derive(Clone, Debug, new, Hash, PartialEq, Eq)]
pub struct DepthwiseDeconv {
    pub pool_spec: PoolSpec,
    pub kernel_format: KernelFormat,
    pub input_shape: ShapeFact,
    pub adjustments: TVec<usize>,
    pub group: usize,
}

impl Op for DepthwiseDeconv {
    fn name(&self) -> StaticName {
        "DepthwiseDeconv".into()
    }
    op_as_typed_op!();
}

impl EvalOp for DepthwiseDeconv {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (kernel, input, bias) = args_3!(inputs);
        let input_shape = self.input_shape.eval_to_usize(ctx.symbols)?.into_owned();
        let input_shape = self.pool_spec.data_format.shape(input_shape)?;
        let output_shape =
            super::output_shape(&self.pool_spec, &input_shape.shape, &self.adjustments)?;
        let output_shape = self.pool_spec.data_format.shape(output_shape)?;
        let spatial_output_details = self.pool_spec.padding.compute_for_deconv(
            input_shape.hw_dims(),
            &self.pool_spec.kernel_shape,
            &self.pool_spec.dilations(),
            &self.pool_spec.strides(),
            &self.adjustments,
        )?;
        let mut tensor = bias.into_tensor();
        if !self.pool_spec.data_format.has_n() {
            tensor.insert_axis(0)?;
        }
        dispatch_floatlike!(Self::eval_t(tensor.datum_type())(
            self,
            &input_shape,
            &output_shape,
            &spatial_output_details,
            &kernel,
            &input,
            &mut tensor
        ))?;
        if !self.pool_spec.data_format.has_n() {
            tensor.remove_axis(0)?;
        }
        Ok(tvec!(tensor.into_tvalue()))
    }
}

impl DepthwiseDeconv {
    /// Rank-2 fused path, mirroring `main_loop_2d`'s pointer walk: the geometry
    /// bounds are tested once per (kx, ix, ky, iy) as there, and the innermost loop
    /// runs over channels, where kernel and input are both contiguous.
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_t_2d<T: Datum + Float + Copy + AddAssign<T>>(
        &self,
        input_shape: &DataShape,
        output_shape: &DataShape,
        spatial_output_details: &[ComputedPaddedDim<usize>],
        kernel: &[T],
        input: &[T],
        output: &mut Tensor,
    ) -> TractResult<()> {
        let n_batch = *output_shape.n().unwrap_or(&1);
        let x_stride = self.pool_spec.strides().as_ref()[0];
        let y_stride = self.pool_spec.strides().as_ref()[1];
        let x_dil = self.pool_spec.dilations().as_ref()[0];
        let y_dil = self.pool_spec.dilations().as_ref()[1];
        let x_pad = spatial_output_details[0].pad_before as isize;
        let y_pad = spatial_output_details[1].pad_before as isize;
        let output_c = *output_shape.c();
        let output_c_stride = *output_shape.c_stride() as isize;
        let output_x_stride = output_shape.hw_strides()[0] as isize;
        let output_y_stride = output_shape.hw_strides()[1] as isize;
        let ox_len = output_shape.hw_dims()[0];
        let oy_len = output_shape.hw_dims()[1];
        let ix_len = input_shape.hw_dims()[0];
        let iy_len = input_shape.hw_dims()[1];
        let kx_len = self.pool_spec.kernel_shape[0];
        let ky_len = self.pool_spec.kernel_shape[1];
        let kvol = kx_len * ky_len;
        let ihw = ix_len * iy_len;
        let mut output_view = output.to_plain_array_view_mut::<T>()?;
        let out_base = output_view.as_mut_ptr();
        unsafe {
            for n in 0..n_batch {
                let out_n = out_base.add(n * *output_shape.n_stride().unwrap_or(&0));
                let in_n = input.as_ptr().add(n * output_c * ihw);
                for kx in 0..kx_len {
                    for ix in 0..ix_len {
                        let ox = (kx * x_dil + ix * x_stride) as isize - x_pad;
                        if ox < 0 || ox >= ox_len as isize {
                            continue;
                        }
                        let out_x = out_n.offset(ox * output_x_stride);
                        for ky in 0..ky_len {
                            let kix = kx * ky_len + ky;
                            let oy0 = (ky * y_dil) as isize - y_pad;
                            // Channels outer, the contiguous axis inner. The output's
                            // channel stride is the whole spatial plane (12.8 KB on
                            // DeepFilterNet3's [1, 64, 100, 32]), so a channel-innermost
                            // loop walks past L1 on every step; oy is stride-1.
                            for c in 0..output_c {
                                let kv = *kernel.get_unchecked(c * kvol + kix);
                                let in_c = in_n.add(c * ihw + ix * iy_len);
                                let out_c = out_x.offset(c as isize * output_c_stride);
                                for iy in 0..iy_len {
                                    let oy = oy0 + (iy * y_stride) as isize;
                                    if oy < 0 || oy >= oy_len as isize {
                                        continue;
                                    }
                                    *out_c.offset(oy * output_y_stride) += kv * *in_c.add(iy);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn eval_t<T: Datum + Float + Copy + AddAssign<T>>(
        &self,
        input_shape: &DataShape,
        output_shape: &DataShape,
        spatial_output_details: &[ComputedPaddedDim<usize>],
        kernel: &TValue,
        input: &TValue,
        output: &mut Tensor,
    ) -> TractResult<()> {
        let c = *output_shape.c();
        let hw: usize = input_shape.hw_dims().iter().product();
        let kernel_vol: usize = self.pool_spec.kernel_shape.iter().product();
        let kernel = kernel.to_plain_array_view::<T>()?;
        let kernel = kernel.as_slice().context("depthwise deconv kernel must be contiguous")?;
        let input = input.to_plain_array_view::<T>()?;
        let input = input.as_slice().context("depthwise deconv input must be contiguous")?;
        ensure!(kernel.len() == c * kernel_vol);
        let n = *output_shape.n().unwrap_or(&1);
        ensure!(input.len() == n * c * hw);
        // The wiring only selects this op at rank 2 (see wire_with_deconv_sum); the
        // generic loop below stays as a reference implementation for the tests.
        if input_shape.hw_rank() == 2 {
            return unsafe {
                self.eval_t_2d::<T>(
                    input_shape,
                    output_shape,
                    spatial_output_details,
                    kernel,
                    input,
                    output,
                )
            };
        }
        let strides = self.pool_spec.strides();
        let dilations = self.pool_spec.dilations();
        let mut output_plain = output.try_as_plain_ram_mut()?;
        let mut output = output_plain.to_array_view_mut::<T>()?;
        for n in 0..n {
            for o in 0..c {
                for (kix, kcoords) in
                    tract_ndarray::indices(&*self.pool_spec.kernel_shape).into_iter().enumerate()
                {
                    // Hoisted out of the geometry loop: one load per (channel, tap).
                    let kv = kernel[o * kernel_vol + kix];
                    for (gix, gcoords) in
                        tract_ndarray::indices(input_shape.hw_dims()).into_iter().enumerate()
                    {
                        let ocoord: TVec<isize> = tract_itertools::izip!(
                            kcoords.slice(),
                            gcoords.slice(),
                            strides.as_ref(),
                            dilations.as_ref(),
                            spatial_output_details
                        )
                        .map(|(k, g, s, d, details)| {
                            (k * d + g * s) as isize - details.pad_before as isize
                        })
                        .collect();
                        if ocoord
                            .iter()
                            .zip(output_shape.hw_dims().iter())
                            .all(|(x, dim)| *x >= 0 && (*x as usize) < *dim)
                        {
                            // The multiply lives here, inside the bounds test, so the
                            // ~91% of products that fall outside are never computed.
                            let value = kv * input[(n * c + o) * hw + gix];
                            let ocoord = ocoord.iter().map(|x| *x as usize).collect::<TVec<_>>();
                            let ocoord =
                                self.pool_spec.data_format.with_n().from_n_c_hw(n, o, ocoord)?;
                            output[&*ocoord.shape] += value;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl TypedOp for DepthwiseDeconv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 3);
        let shape = super::output_shape(&self.pool_spec, &self.input_shape, &self.adjustments)?;
        ensure!(*inputs[2].shape == *shape);
        Ok(tvec!(inputs[1].datum_type.fact(shape)))
    }

    fn set_symbols(
        &self,
        _source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
        subs: &HashMap<Symbol, TDim>,
    ) -> TractResult<TVec<OutletId>> {
        target.wire_node(
            &node.name,
            Self { input_shape: self.input_shape.substitute(subs)?.into_owned(), ..self.clone() },
            &[mapping[&node.inputs[0]], mapping[&node.inputs[1]], mapping[&node.inputs[2]]],
        )
    }

    as_op!();
}
