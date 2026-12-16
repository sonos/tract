use crate::internal::*;
use crate::ops::cnn::Patch;
use crate::ops::cnn::PoolSpec;
use crate::ops::cnn::patches::Zone;
use crate::ops::cnn::pools::PoolGeometry;
use num_traits::{AsPrimitive, Bounded};
use tract_linalg::Scaler;
use tract_linalg::mmm::RoundingPolicy;

/// Outputs computed together: channels in NHWC, points of a row in NCHW.
const BLOCK: usize = 16;

/// How the i32 accumulators scale to the output: one fixed point factor for every channel, or
/// one f32 per channel. Both round half to even.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub enum Requant {
    Uniform(Scaler),
    PerChannel(Arc<Tensor>),
}

/// Quantized depthwise convolution of an i8 input, with as many output channels as input ones
/// and everything but the input constant. It accumulates in i32, then adds the bias, scales,
/// adds the output zero point and saturates to `out_dt` (i8 or u8) in the same pass.
///
/// `kernel` is i16 with its zero point already subtracted, tap-major (`[HW, C]`). `bias` is one
/// i32 per channel. Padding reads as the input zero point `x0`, so padded taps are left out of
/// the sums.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct DepthWiseQ {
    pub pool_spec: PoolSpec,
    pub geometry: PoolGeometry,
    pub kernel: Arc<Tensor>,
    pub bias: Arc<Tensor>,
    pub x0: i8,
    pub requant: Requant,
    pub y0: i32,
    pub out_dt: DatumType,
}

impl Op for DepthWiseQ {
    fn name(&self) -> StaticName {
        "DepthWiseConvQ".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("{:?}", self.geometry)])
    }

    op_as_typed_op!();
}

impl TypedOp for DepthWiseQ {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1);
        ensure!(inputs[0].datum_type.unquantized() == i8::datum_type());
        let shape = self.pool_spec.output_shape(&inputs[0].shape)?;
        Ok(tvec!(self.out_dt.fact(&shape.shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let output = self.pool_spec.output_shape(&inputs[0].shape)?;
        let points: TDim = output.hw_dims().iter().product();
        let n = output.n().cloned().unwrap_or_else(|| 1.to_dim());
        Ok(tvec!((Cost::FMA(i8::datum_type()), points * n * self.kernel.len())))
    }

    as_op!();
}

impl EvalOp for DepthWiseQ {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let output = if self.out_dt.unquantized() == u8::datum_type() {
            self.eval_t::<u8>(&input)?
        } else {
            self.eval_t::<i8>(&input)?
        };
        Ok(tvec!(output.into_tvalue()))
    }
}

impl DepthWiseQ {
    fn eval_t<T>(&self, input: &Tensor) -> TractResult<Tensor>
    where
        T: Datum + Copy + Bounded + AsPrimitive<i32>,
        i32: AsPrimitive<T>,
    {
        let geo = self.geometry.to_concrete(input.shape())?;
        let mut output = Tensor::zero_dt(self.out_dt, &geo.output_shape.shape)?;
        if output.len() == 0 {
            return Ok(output);
        }
        let x = input.try_as_plain_ram()?;
        let x = x.as_slice::<i8>()?;
        let kernel = self.kernel.try_as_plain_ram()?;
        let bias = self.bias.try_as_plain_ram()?;
        let scales = match &self.requant {
            Requant::Uniform(_) => None,
            Requant::PerChannel(scales) => Some(scales.try_as_plain_ram()?),
        };
        let run = Run {
            kernel: kernel.as_slice::<i16>()?,
            bias: bias.as_slice::<i32>()?,
            x0: self.x0,
            y0: self.y0,
            channels: *geo.input_shape.c(),
            c_stride_i: *geo.input_shape.c_stride(),
            c_stride_o: *geo.output_shape.c_stride(),
        };
        let n = *geo.input_shape.n().unwrap_or(&1);
        let n_stride_i = *geo.input_shape.n_stride().unwrap_or(&0);
        let n_stride_o = *geo.output_shape.n_stride().unwrap_or(&0);
        let c_is_last = geo.input_shape.fmt.c_is_last();
        let mut y = output.try_as_plain_ram_mut()?;
        let y = y.as_slice_mut::<T>()?;
        for ni in 0..n {
            let (x, y) = (&x[ni * n_stride_i..], &mut y[ni * n_stride_o..]);
            for zone in &geo.patch.zones {
                match (&self.requant, &scales) {
                    (Requant::PerChannel(_), Some(scales)) => {
                        let scales = scales.as_slice::<f32>()?;
                        if c_is_last {
                            run.channels_last(&geo.patch, zone, x, y, |acc, c| {
                                let mut s = [0f32; BLOCK];
                                let len = BLOCK.min(scales.len() - c);
                                s[..len].copy_from_slice(&scales[c..][..len]);
                                run.by_f32(acc, &s)
                            })
                        } else {
                            run.channels_first(&geo.patch, zone, x, y, |acc, c| {
                                run.by_f32(acc, &[scales[c]; BLOCK])
                            })
                        }
                    }
                    (Requant::Uniform(scaler), _) => {
                        let scale = |acc: &[i32; BLOCK], _: usize| run.by_scaler(acc, scaler);
                        if c_is_last {
                            run.channels_last(&geo.patch, zone, x, y, scale)
                        } else {
                            run.channels_first(&geo.patch, zone, x, y, scale)
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok(output)
    }
}

/// The constants of one evaluation.
struct Run<'a> {
    kernel: &'a [i16],
    bias: &'a [i32],
    x0: i8,
    y0: i32,
    channels: usize,
    c_stride_i: usize,
    c_stride_o: usize,
}

impl Run<'_> {
    /// Channels are contiguous: each output point goes by blocks of channels.
    #[inline(always)]
    fn channels_last<T: Datum + Copy + Bounded + AsPrimitive<i32>>(
        &self,
        patch: &Patch,
        zone: &Zone,
        x: &[i8],
        y: &mut [T],
        requant: impl Fn(&[i32; BLOCK], usize) -> [T; BLOCK],
    ) {
        let channels = self.channels;
        zone.visit_output(patch, |point| {
            let center = point.input_center_offset;
            let y = &mut y[point.output_offset as usize..][..channels];
            for (block, y) in y.chunks_mut(BLOCK).enumerate() {
                let c = block * BLOCK;
                let taps = zone.values_offsets.iter().map(|&(tap, offset)| {
                    (&x[(center + offset) as usize + c..], &self.kernel[tap * channels + c..])
                });
                let acc = if y.len() == BLOCK {
                    let taps = taps.map(|(x, k)| (head(x), head(k)));
                    accumulate(head(&self.bias[c..]), taps, self.x0)
                } else {
                    let mut acc = [0i32; BLOCK];
                    acc[..y.len()].copy_from_slice(&self.bias[c..]);
                    for (x, k) in taps {
                        let (mut xs, mut ks) = ([0i8; BLOCK], [0i16; BLOCK]);
                        xs[..y.len()].copy_from_slice(&x[..y.len()]);
                        ks[..y.len()].copy_from_slice(&k[..y.len()]);
                        acc = accumulate(&acc, std::iter::once((&xs, &ks)), self.x0);
                    }
                    acc
                };
                y.copy_from_slice(&requant(&acc, c)[..y.len()]);
            }
        });
    }

    /// Each channel is a plane of its own: each goes by blocks of points along the longest axis
    /// of the zone.
    #[inline(always)]
    fn channels_first<T: Datum + Copy + Bounded + AsPrimitive<i32>>(
        &self,
        patch: &Patch,
        zone: &Zone,
        x: &[i8],
        y: &mut [T],
        requant: impl Fn(&[i32; BLOCK], usize) -> [T; BLOCK],
    ) {
        let (mut rows, mut len, mut stride_i, mut stride_o) = (vec![], 0, 0, 0);
        zone.visit_output(patch, |point| {
            if point.output_coords[point.inner_loop_axis] == point.inner_loop_output_range.start {
                rows.push((point.input_center_offset, point.output_offset as usize));
            }
            len = point.inner_loop_len;
            stride_i = point.inner_loop_input_full_stride as usize;
            stride_o = point.inner_loop_output_stride as usize;
        });
        for c in 0..self.channels {
            let (x, y) = (&x[c * self.c_stride_i..], &mut y[c * self.c_stride_o..]);
            for &(center, output) in &rows {
                for start in (0..len).step_by(BLOCK) {
                    let points = BLOCK.min(len - start);
                    let mut acc = [self.bias[c]; BLOCK];
                    let taps = zone.values_offsets.iter().map(|&(tap, offset)| {
                        let x = &x[(center + offset) as usize + start * stride_i..];
                        (x, self.kernel[tap * self.channels + c])
                    });
                    let whole = (stride_i == 1 || stride_i == 2)
                        && taps.clone().all(|(x, _)| x.len() >= stride_i * BLOCK);
                    if whole && stride_i == 1 {
                        let taps = taps.map(|(x, k)| (head(x), k));
                        acc = accumulate_row::<1, { BLOCK }>(self.bias[c], taps, self.x0);
                    } else if whole {
                        let taps = taps.map(|(x, k)| (head(x), k));
                        acc = accumulate_row::<2, { 2 * BLOCK }>(self.bias[c], taps, self.x0);
                    } else {
                        for (x, k) in taps {
                            let mut xs = [0i8; BLOCK];
                            for (i, xs) in xs[..points].iter_mut().enumerate() {
                                *xs = x[i * stride_i];
                            }
                            acc = accumulate(&acc, std::iter::once((&xs, &[k; BLOCK])), self.x0);
                        }
                    }
                    let out = requant(&acc, c);
                    let y = &mut y[output + start * stride_o..];
                    for (i, out) in out[..points].iter().enumerate() {
                        y[i * stride_o] = *out;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn saturate<T>(&self, scaled: i32) -> T
    where
        T: Datum + Copy + Bounded + AsPrimitive<i32>,
        i32: AsPrimitive<T>,
    {
        let (lo, hi): (i32, i32) = (T::min_value().as_(), T::max_value().as_());
        scaled.wrapping_add(self.y0).min(hi).max(lo).as_()
    }

    #[inline(always)]
    fn by_f32<T>(&self, acc: &[i32; BLOCK], scales: &[f32; BLOCK]) -> [T; BLOCK]
    where
        T: Datum + Copy + Bounded + AsPrimitive<i32>,
        i32: AsPrimitive<T>,
    {
        let mut out = [T::min_value(); BLOCK];
        for i in 0..BLOCK {
            out[i] = self.saturate((acc[i] as f32 * scales[i]).round_ties_even() as i32);
        }
        out
    }

    #[inline(always)]
    fn by_scaler<T>(&self, acc: &[i32; BLOCK], scaler: &Scaler) -> [T; BLOCK]
    where
        T: Datum + Copy + Bounded + AsPrimitive<i32>,
        i32: AsPrimitive<T>,
    {
        let shift = scaler.shift + 31;
        let mut out = [T::min_value(); BLOCK];
        if let Some(mult) = scaler.mult
            && scaler.policy == RoundingPolicy::Even
            && (1..63).contains(&shift)
        {
            let half = 1i64 << (shift - 1);
            for i in 0..BLOCK {
                let magnitude = (acc[i] as i64).abs() * mult as i64;
                let nudge = ((magnitude >> shift) & 1) - 1;
                let rounded = ((magnitude + half + nudge) >> shift) as i32;
                out[i] = self.saturate(if acc[i] < 0 { rounded.wrapping_neg() } else { rounded });
            }
        } else {
            for i in 0..BLOCK {
                out[i] = self.saturate(*scaler * acc[i]);
            }
        }
        out
    }
}

#[inline(always)]
fn head<T, const N: usize>(slice: &[T]) -> &[T; N] {
    slice.first_chunk().expect("depthwise tap out of bounds")
}

/// `acc + sum((x - x0) * k)` over the taps, lane by lane.
#[inline(always)]
fn accumulate<'a>(
    acc: &[i32; BLOCK],
    taps: impl Iterator<Item = (&'a [i8; BLOCK], &'a [i16; BLOCK])>,
    x0: i8,
) -> [i32; BLOCK] {
    let mut acc = *acc;
    for (x, k) in taps {
        for i in 0..BLOCK {
            acc[i] = acc[i].wrapping_add((x[i] as i16 - x0 as i16) as i32 * k[i] as i32);
        }
    }
    acc
}

/// [`accumulate`] along one channel, points being `STRIDE` apart and sharing the tap's weight.
#[inline(always)]
fn accumulate_row<'a, const STRIDE: usize, const SPAN: usize>(
    bias: i32,
    taps: impl Iterator<Item = (&'a [i8; SPAN], i16)>,
    x0: i8,
) -> [i32; BLOCK] {
    let mut acc = [bias; BLOCK];
    for (x, k) in taps {
        for i in 0..BLOCK {
            acc[i] = acc[i].wrapping_add((x[i * STRIDE] as i16 - x0 as i16) as i32 * k as i32);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::{Conv, KernelFormat, PaddingSpec};
    use crate::ops::nn::DataFormat;
    use tract_data::knobs::KnobScope;

    struct Case {
        fmt: DataFormat,
        channels: usize,
        stride: usize,
        padding: PaddingSpec,
        per_channel: bool,
        dt: DatumType,
    }

    impl Case {
        fn model(&self) -> TractResult<(TypedModel, Tensor)> {
            let c = self.channels;
            let shape = self.fmt.from_n_c_hw(2, c, [19, 37])?.shape;
            let bytes: Vec<u8> =
                (0..shape.iter().product()).map(|i: usize| (i * 31 % 251) as u8).collect();
            let weights: Vec<i8> = (0..9 * c).map(|i| (i * 37 % 255) as u8 as i8).collect();
            let k_scale = if self.per_channel {
                tensor1(&(0..c).map(|i| 0.011 + 0.0003 * i as f32).collect::<Vec<_>>())
            } else {
                tensor0(0.0113f32)
            };
            let mut input = tensor1(&bytes).into_shape(&shape)?;
            if self.dt == i8::datum_type() {
                input = tensor1(&bytes.iter().map(|b| *b as i8).collect::<Vec<_>>())
                    .into_shape(&shape)?;
            }
            let mut model = TypedModel::default();
            let mut inputs = tvec!(model.add_source("x", self.dt.fact(&shape))?);
            for (name, konst) in [
                ("k", tensor1(&weights).into_shape(&[c, 1, 3, 3])?),
                ("bias", tensor1(&(0..c as i32).map(|i| 137 * i - 900).collect::<Vec<_>>())),
                ("x0", tensor0(5i32)),
                ("x_scale", tensor0(0.0213f32)),
                ("k0", tensor0(2i32)),
                ("k_scale", k_scale),
                ("y0", tensor0(7i32)),
                ("y_scale", tensor0(0.5f32)),
            ] {
                inputs.push(model.add_const(name, konst)?);
            }
            let strides = Some(tvec!(self.stride, self.stride));
            let pool =
                PoolSpec::new(self.fmt, tvec!(3, 3), self.padding.clone(), None, strides, c, c);
            let conv = Conv::newq(pool, KernelFormat::OIHW, c, self.dt);
            let output = model.wire_node("conv", conv, &inputs)?;
            model.select_output_outlets(&output)?;
            Ok((model, input))
        }

        /// The output, and whether [`DepthWiseQ`] computed it.
        fn run(&self) -> TractResult<(TValue, bool)> {
            let (model, input) = self.model()?;
            let model = model.into_optimized()?;
            let direct = model.nodes().iter().any(|n| n.op_is::<DepthWiseQ>());
            Ok((model.into_runnable()?.run(tvec!(input.into_tvalue()))?.remove(0), direct))
        }
    }

    /// One matrix product per channel gives the same bytes, over whole blocks and remainders,
    /// borders, strides, scales and both 8-bit types.
    #[test]
    fn matches_im2col() -> TractResult<()> {
        let im2col = KnobScope::new([("TRACT_DISABLE_DEPTHWISE_Q", "1")])?;
        for fmt in [DataFormat::NCHW, DataFormat::NHWC] {
            for channels in [3, 16, 37] {
                for stride in [1, 2, 3] {
                    for padding in [PaddingSpec::Valid, PaddingSpec::SameUpper] {
                        for per_channel in [false, true] {
                            for dt in [i8::datum_type(), u8::datum_type()] {
                                let padding = padding.clone();
                                let case = Case { fmt, channels, stride, padding, per_channel, dt };
                                let (found, direct) = case.run()?;
                                assert!(direct);
                                let (expected, direct) = im2col.enter(|| case.run())?;
                                assert!(!direct);
                                assert_eq!(found, expected, "{fmt:?} c{channels} s{stride}");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
