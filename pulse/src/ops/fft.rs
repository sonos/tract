use crate::fact::StreamInfo;
use crate::internal::*;
use num_complex::Complex;
use rustfft::FftNum;
use rustfft::num_traits::Float;
use rustfft::num_traits::FromPrimitive;
use std::ops::AddAssign;
use tract_core::ops::fft::Istft;
use tract_core::ops::fft::IstftNorm;
use tract_core::ops::fft::IstftWindow;
use tract_core::ops::fft::Stft;
use tract_core::tract_data::internal::tract_num_traits::Zero;
use tract_pulse_opl::ops::Delay;

register_all!(Stft: stft_pulsify, Istft: istft_pulsify);

// `Fft` needs no dedicated pulsifier. Its `axes_mapping` declares the
// FFT axis and the trailing complex axis as input-only / output-only
// (they do not map 1-to-1), so the generic pulse fallback in `model.rs`
// automatically refuses to track a streaming axis through them and
// handles streaming on any genuine batch axis with `PulseWrappingOp`.

fn stft_pulsify(
    op: &Stft,
    _source: &TypedModel,
    node: &TypedNode,
    target: &mut PulsedModel,
    mapping: &HashMap<OutletId, OutletId>,
    _symbol: &Symbol,
    _pulse: &TDim,
) -> TractResult<Option<TVec<OutletId>>> {
    let mut wire = mapping[&node.inputs[0]];
    let input_fact = target.outlet_fact(wire)?.clone();

    let stream = match &input_fact.stream {
        Some(s) => s.clone(),
        None => return Ok(None),
    };

    rule_if!(stream.axis == op.axis);

    let overlap = op.frame - op.stride;

    // Compute extra delay so that (stream.delay + overlap + extra_delay) % stride == 0
    let delayed = stream.delay + overlap;
    let misalignment = delayed % op.stride;
    let extra_delay = if misalignment > 0 { op.stride - misalignment } else { 0 };

    if overlap > 0 || extra_delay > 0 {
        wire = target.wire_node(
            format!("{}.delay", node.name),
            Delay::new_typed(&(&input_fact).into(), stream.axis, extra_delay, overlap),
            &[wire],
        )?[0];
    }

    Ok(Some(target.wire_node(&node.name, op.clone(), &[wire])?))
}

impl PulsedOp for Stft {
    fn pulsed_output_facts(&self, inputs: &[&PulsedFact]) -> TractResult<TVec<PulsedFact>> {
        let input = inputs[0];
        let stream = input.stream.as_ref().unwrap();

        // pulse after delay = original_pulse + overlap
        let pulse = &input.shape[stream.axis];
        let out_pulse = (pulse.clone() - self.frame) / self.stride + 1;

        let mut shape = input.shape.to_tvec();
        shape[self.axis] = out_pulse;
        shape.insert(self.axis + 1, self.frame.to_dim());

        Ok(tvec!(PulsedFact {
            datum_type: input.datum_type,
            shape: shape.into(),
            stream: Some(StreamInfo {
                axis: self.axis,
                dim: (stream.dim.clone() - self.frame) / self.stride + 1,
                delay: stream.delay / self.stride,
            }),
        }))
    }

    as_op!();
    pulsed_op_to_typed_op!();
}

/// Pulsify ISTFT. Batch-axis streaming keeps the typed op; frames-axis streaming
/// becomes [`PulsedIstft`] with an OpState OLA tail of length `frame - stride`.
fn istft_pulsify(
    op: &Istft,
    _source: &TypedModel,
    node: &TypedNode,
    target: &mut PulsedModel,
    mapping: &HashMap<OutletId, OutletId>,
    _symbol: &Symbol,
    _pulse: &TDim,
) -> TractResult<Option<TVec<OutletId>>> {
    let wire = mapping[&node.inputs[0]];
    let input_fact = target.outlet_fact(wire)?.clone();
    let stream = match &input_fact.stream {
        Some(s) => s.clone(),
        None => return Ok(None),
    };
    if stream.axis == op.axis {
        return Ok(Some(target.wire_node(
            &node.name,
            PulsedIstft {
                axis: op.axis,
                frame: op.frame,
                stride: op.stride,
                window: op.window.clone(),
                onesided: op.onesided,
                norm: op.norm,
            },
            &[wire],
        )?));
    }
    rule_if!(stream.axis != op.axis + 1);
    Ok(Some(target.wire_node(&node.name, op.clone(), &[wire])?))
}

impl PulsedOp for Istft {
    fn pulsed_output_facts(&self, inputs: &[&PulsedFact]) -> TractResult<TVec<PulsedFact>> {
        let input = inputs[0];
        let stream = input.stream.as_ref().context("Istft pulse needs a stream")?;
        let mut shape = input.shape.to_tvec();
        let frames = shape[self.axis].clone();
        let time = (frames - 1) * self.stride + self.frame;
        shape.remove(self.axis + 1);
        shape[self.axis] = time;
        let out_axis = if stream.axis <= self.axis { stream.axis } else { stream.axis - 1 };
        Ok(tvec!(PulsedFact {
            datum_type: input.datum_type,
            shape: shape.into(),
            stream: Some(StreamInfo {
                axis: out_axis,
                dim: stream.dim.clone(),
                delay: stream.delay,
            }),
        }))
    }

    as_op!();
    pulsed_op_to_typed_op!();
}

/// Streaming ISTFT: `P` frames per pulse → `P * stride` time samples, keeping
/// an overlap tail of length `frame - stride` (and WindowProduct weights) in
/// [`OpState`]. Matches the FX SDK `ModelPath` hop OLA.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PulsedIstft {
    pub axis: usize,
    pub frame: usize,
    pub stride: usize,
    pub window: IstftWindow,
    pub onesided: bool,
    pub norm: IstftNorm,
}

impl PulsedIstft {
    fn overlap(&self) -> usize {
        self.frame.saturating_sub(self.stride)
    }

    fn bins(&self) -> usize {
        if self.onesided { self.frame / 2 + 1 } else { self.frame }
    }
}

impl Op for PulsedIstft {
    fn name(&self) -> StaticName {
        "PulsedIstft".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "frame={} stride={} onesided={} norm={:?} overlap={}",
            self.frame,
            self.stride,
            self.onesided,
            self.norm,
            self.overlap()
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for PulsedIstft {
    not_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, _inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        unreachable!("PulsedIstft is stateful")
    }

    fn state(&self, _ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(PulsedIstftState::default())))
    }
}

impl TypedOp for PulsedIstft {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].rank() >= 3, "PulsedIstft expects rank >= 3");
        ensure!(
            inputs[0].shape.last().unwrap() == &2.to_dim(),
            "PulsedIstft expects trailing complex axis of length 2"
        );
        let mut shape = inputs[0].shape.to_tvec();
        let frames = shape[self.axis].clone();
        shape.remove(self.axis + 1);
        shape[self.axis] = frames * self.stride;
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    as_op!();
}

impl PulsedOp for PulsedIstft {
    fn pulsed_output_facts(&self, inputs: &[&PulsedFact]) -> TractResult<TVec<PulsedFact>> {
        let input = inputs[0];
        let stream = input.stream.as_ref().context("PulsedIstft needs a stream")?;
        ensure!(stream.axis == self.axis, "PulsedIstft streams on the frames axis");
        let mut shape = input.shape.to_tvec();
        let frames = shape[self.axis].clone();
        shape.remove(self.axis + 1);
        shape[self.axis] = frames * self.stride;
        Ok(tvec!(PulsedFact {
            datum_type: input.datum_type,
            shape: shape.into(),
            stream: Some(StreamInfo {
                axis: self.axis,
                dim: stream.dim.clone() * self.stride,
                delay: stream.delay * self.stride,
            }),
        }))
    }

    as_op!();
    pulsed_op_to_typed_op!();
}

#[derive(Debug, Clone, Default)]
struct PulsedIstftState {
    /// Flat overlap of complex samples: `outer * overlap * 2`.
    acc: Option<Tensor>,
    /// Flat WindowProduct weights: `outer * overlap`.
    wacc: Option<Tensor>,
    outer: usize,
    overlap: usize,
}

impl OpState for PulsedIstftState {
    fn eval(
        &mut self,
        _ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let op = op.downcast_ref::<PulsedIstft>().context("Wrong op")?;
        let input = args_1!(inputs);
        let output = match input.datum_type() {
            DatumType::F16 => {
                let temp = input.cast_to::<f32>()?;
                self.eval_t::<f32>(op, &temp)?.cast_to::<f16>()?.into_owned()
            }
            DatumType::F32 => self.eval_t::<f32>(op, &input)?,
            DatumType::F64 => self.eval_t::<f64>(op, &input)?,
            dt => bail!("PulsedIstft not implemented for {dt:?}"),
        };
        Ok(tvec!(output.into_tvalue()))
    }

    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        if let Some(acc) = &self.acc {
            states.push(acc.clone().into_tvalue());
            states.push(tensor0(self.outer as i64).into_tvalue());
            states.push(tensor0(self.overlap as i64).into_tvalue());
            if let Some(w) = &self.wacc {
                states.push(w.clone().into_tvalue());
            }
        }
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        *self = PulsedIstftState::default();
        if let Some(acc) = states.next() {
            self.acc = Some(acc.into_tensor());
            let outer = states.next().context("PulsedIstft state: missing outer")?;
            self.outer = outer.cast_to_scalar::<i64>()? as usize;
            let overlap = states.next().context("PulsedIstft state: missing overlap")?;
            self.overlap = overlap.cast_to_scalar::<i64>()? as usize;
            self.wacc = states.next().map(|w| w.into_tensor());
        }
        Ok(())
    }

    fn reset_lanes(&mut self, _lanes: &[LaneId]) -> TractResult<()> {
        self.acc = None;
        self.wacc = None;
        self.outer = 0;
        self.overlap = 0;
        Ok(())
    }
}

impl PulsedIstftState {
    fn eval_t<T: Datum + FftNum + FromPrimitive + Float + AddAssign + Zero>(
        &mut self,
        op: &PulsedIstft,
        input: &Tensor,
    ) -> TractResult<Tensor> {
        let rank = input.rank();
        ensure!(rank >= 3, "PulsedIstft expects [..., frames, bins, 2]");
        ensure!(input.shape()[rank - 1] == 2, "trailing complex axis");
        let frames = input.shape()[op.axis];
        let bins = input.shape()[op.axis + 1];
        ensure!(bins == op.bins(), "bins {bins} != expected {}", op.bins());
        let overlap = op.overlap();
        let emit = frames * op.stride;
        let work_len = emit + overlap;

        let mut out_shape: TVec<usize> = input.shape().into();
        out_shape.remove(op.axis + 1);
        out_shape[op.axis] = emit;

        let inner_after_bins: usize = input.shape()[op.axis + 2..rank - 1].iter().product();
        // We only support the common layout where nothing sits between bins and
        // the complex axis (inner_after_bins == 1), matching offline Istft.
        ensure!(
            inner_after_bins == 1,
            "PulsedIstft: unexpected axes between bins and complex ({inner_after_bins})"
        );
        let mut iter_shape: TVec<usize> = input.shape().into();
        iter_shape[op.axis] = 1;
        iter_shape[op.axis + 1] = 1;
        iter_shape[rank - 1] = 1;
        let n_outer: usize = iter_shape.iter().product();

        if self.acc.is_none() || self.outer != n_outer || self.overlap != overlap {
            self.outer = n_outer;
            self.overlap = overlap;
            if overlap > 0 {
                self.acc = Some(Tensor::zero::<T>(&[n_outer * overlap * 2])?);
                if matches!(op.norm, IstftNorm::WindowProduct) {
                    self.wacc = Some(Tensor::zero::<T>(&[n_outer * overlap])?);
                } else {
                    self.wacc = None;
                }
            } else {
                self.acc = None;
                self.wacc = None;
            }
        }

        let mut output = Tensor::zero::<T>(&out_shape)?;
        let win_f32 = op.window.generate_f32(op.frame)?;
        let window: Vec<T> =
            win_f32.iter().map(|w| T::from_f32(*w).expect("window cast")).collect();
        let ifft_scale = if matches!(op.norm, IstftNorm::ScaleN) {
            T::one()
        } else {
            T::from_usize(op.frame).unwrap().recip()
        };
        let fft = rustfft::FftPlanner::new().plan_fft_inverse(op.frame);

        let in_strides: TVec<usize> = input.strides().iter().map(|s| *s as usize).collect();
        let out_strides: TVec<usize> = output.strides().iter().map(|s| *s as usize).collect();
        let frame_in_stride = in_strides[op.axis];
        let bin_in_stride = in_strides[op.axis + 1];
        let time_out_stride = out_strides[op.axis];

        let input_plain = input.try_as_plain_ram()?;
        let data = input_plain.as_slice::<T>()?;
        let mut output_plain = output.try_as_plain_ram_mut()?;
        let out = output_plain.as_slice_mut::<T>()?;

        let mut acc_guard = self.acc.as_mut().map(|t| t.try_as_plain_ram_mut().unwrap());
        let mut acc_slice: Option<&mut [T]> =
            acc_guard.as_mut().map(|g| g.as_slice_mut::<T>().unwrap());
        let mut wacc_guard = self.wacc.as_mut().map(|t| t.try_as_plain_ram_mut().unwrap());
        let mut wacc_slice: Option<&mut [T]> =
            wacc_guard.as_mut().map(|g| g.as_slice_mut::<T>().unwrap());

        let mut spectrum = vec![Complex::new(T::zero(), T::zero()); op.frame];
        let mut work_re = vec![T::zero(); work_len];
        let mut work_im = vec![T::zero(); work_len];
        let mut work_w = vec![T::zero(); work_len];

        let mut outer_ix = 0usize;
        for coords in tract_ndarray::indices(&*iter_shape) {
            let mut in_base = 0;
            let mut out_base = 0;
            for i in 0..rank {
                if i == op.axis || i == op.axis + 1 || i == rank - 1 {
                    continue;
                }
                let out_i = if i > op.axis + 1 { i - 1 } else { i };
                in_base += coords[i] * in_strides[i];
                out_base += coords[i] * out_strides[out_i];
            }

            work_re.fill(T::zero());
            work_im.fill(T::zero());
            work_w.fill(T::zero());

            if overlap > 0 {
                let acc = acc_slice.as_mut().unwrap();
                let base = outer_ix * overlap * 2;
                for t in 0..overlap {
                    work_re[t] = acc[base + t * 2];
                    work_im[t] = acc[base + t * 2 + 1];
                }
                if let Some(w) = wacc_slice.as_mut() {
                    let wb = outer_ix * overlap;
                    work_w[..overlap].copy_from_slice(&w[wb..wb + overlap]);
                }
            }

            for f in 0..frames {
                let src = in_base + f * frame_in_stride;
                spectrum.fill(Complex::new(T::zero(), T::zero()));
                if op.onesided {
                    for (k, value) in spectrum.iter_mut().enumerate().take(bins) {
                        let o = src + k * bin_in_stride;
                        *value = Complex::new(data[o], data[o + 1]);
                    }
                    for k in 1..bins.saturating_sub(1) {
                        let mirror = op.frame - k;
                        if mirror < op.frame && mirror != k {
                            spectrum[mirror] = spectrum[k].conj();
                        }
                    }
                } else {
                    for (k, value) in spectrum.iter_mut().enumerate().take(op.frame) {
                        let o = src + k * bin_in_stride;
                        *value = Complex::new(data[o], data[o + 1]);
                    }
                }
                fft.process(&mut spectrum);
                let dst0 = f * op.stride;
                for (k, c) in spectrum.iter().enumerate() {
                    let w = window[k];
                    work_re[dst0 + k] += c.re * ifft_scale * w;
                    work_im[dst0 + k] += c.im * ifft_scale * w;
                    if matches!(op.norm, IstftNorm::WindowProduct) {
                        work_w[dst0 + k] += w * w;
                    }
                }
            }

            for t in 0..emit {
                let o = out_base + t * time_out_stride;
                if matches!(op.norm, IstftNorm::WindowProduct) {
                    let n = work_w[t];
                    if n > T::zero() {
                        out[o] = work_re[t] / n;
                        out[o + 1] = work_im[t] / n;
                    } else {
                        out[o] = work_re[t];
                        out[o + 1] = work_im[t];
                    }
                } else {
                    out[o] = work_re[t];
                    out[o + 1] = work_im[t];
                }
            }

            if overlap > 0 {
                let acc = acc_slice.as_mut().unwrap();
                let base = outer_ix * overlap * 2;
                for t in 0..overlap {
                    acc[base + t * 2] = work_re[emit + t];
                    acc[base + t * 2 + 1] = work_im[emit + t];
                }
                if let Some(w) = wacc_slice.as_mut() {
                    let wb = outer_ix * overlap;
                    w[wb..wb + overlap].copy_from_slice(&work_w[emit..emit + overlap]);
                }
            }
            outer_ix += 1;
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use tract_core::ops::fft::Istft;

    fn sine_frames(n_frames: usize, frame: usize, stride: usize) -> (Tensor, Tensor) {
        let n = (n_frames - 1) * stride + frame;
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f32 / 16_000.0;
                [(2. * std::f32::consts::PI * 440.0 * t).sin(), 0.0]
            })
            .collect();
        let signal = Tensor::from_shape(&[n, 2], &data).unwrap();
        let win = IstftWindow::HannPeriodic.generate_f32(frame).unwrap();
        let stft = Stft {
            axis: 0,
            frame,
            stride,
            window: Some(std::sync::Arc::new(Tensor::from_shape(&[frame], &win).unwrap())),
        };
        let frames = stft
            .eval(&EvalContext::out_of_plan(), tvec!(signal.clone().into_tvalue()))
            .unwrap()
            .remove(0)
            .into_tensor();
        (frames, signal)
    }

    #[test]
    fn pulsed_istft_matches_offline_hann() {
        let frame = 64usize;
        let stride = 32usize;
        let n_frames = 16usize;
        let (spec, _signal) = sine_frames(n_frames, frame, stride);

        let offline = Istft {
            axis: 0,
            frame,
            stride,
            window: IstftWindow::HannPeriodic,
            onesided: false,
            norm: IstftNorm::WindowProduct,
        };
        let offline_out = offline
            .eval(&EvalContext::out_of_plan(), tvec!(spec.clone().into_tvalue()))
            .unwrap()
            .remove(0)
            .into_tensor();

        let pulsed = PulsedIstft {
            axis: 0,
            frame,
            stride,
            window: IstftWindow::HannPeriodic,
            onesided: false,
            norm: IstftNorm::WindowProduct,
        };
        let mut state = PulsedIstftState::default();
        let mut emitted = Vec::new();
        for f in 0..n_frames {
            let slice = spec.slice(0, f, f + 1).unwrap();
            let hop = state
                .eval(&EvalContext::out_of_plan(), &pulsed, tvec!(slice.into_tvalue()))
                .unwrap()
                .remove(0)
                .into_tensor();
            let plain = hop.try_as_plain_ram().unwrap();
            emitted.extend_from_slice(plain.as_slice::<f32>().unwrap());
        }

        // Pulsed path emits n_frames * stride samples; offline is longer by overlap.
        let offline_plain = offline_out.try_as_plain_ram().unwrap();
        let off = offline_plain.as_slice::<f32>().unwrap();
        let compare = (n_frames * stride - frame) * 2; // skip warm-up / trailing edge
        let start = frame * 2;
        for i in 0..compare {
            assert_relative_eq!(emitted[start + i], off[start + i], epsilon = 2e-4);
        }
    }

    #[test]
    fn pulsed_istft_state_round_trips() {
        let (spec, _) = sine_frames(6, 32, 16);
        let op = PulsedIstft {
            axis: 0,
            frame: 32,
            stride: 16,
            window: IstftWindow::HannPeriodic,
            onesided: false,
            norm: IstftNorm::WindowProduct,
        };
        let hop = |state: &mut PulsedIstftState, f: usize| {
            let slice = spec.slice(0, f, f + 1).unwrap().into_tvalue();
            state.eval(&EvalContext::out_of_plan(), &op, tvec!(slice)).unwrap().remove(0)
        };
        let mut a = PulsedIstftState::default();
        for f in 0..3 {
            hop(&mut a, f);
        }
        let mut saved = vec![];
        a.save_to(&mut saved).unwrap();
        let mut b = PulsedIstftState::default();
        b.load_from(&mut TurnState::default(), &mut saved.into_iter()).unwrap();
        for f in 3..6 {
            assert_eq!(hop(&mut a, f), hop(&mut b, f));
        }
    }

    #[test]
    fn pulsed_istft_vorbis_pulse_model() {
        let frame = 32usize;
        let stride = 16usize;
        let n_frames = 8usize;
        let (spec, _) = sine_frames(n_frames, frame, stride);

        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let bins = frame; // onesided=false
        let src = model.add_source("spec", f32::fact(dims!(s, bins, 2))).unwrap();
        model
            .wire_node(
                "istft",
                Istft {
                    axis: 0,
                    frame,
                    stride,
                    window: IstftWindow::Vorbis,
                    onesided: false,
                    norm: IstftNorm::None,
                },
                &[src],
            )
            .unwrap();
        model.auto_outputs().unwrap();

        let pulsed = PulsedModel::new(&model, s, &1.to_dim()).unwrap();
        let plan = SimplePlan::new(pulsed.into_typed().unwrap()).unwrap();
        let mut state = SimpleState::new(&plan).unwrap();

        let offline = Istft {
            axis: 0,
            frame,
            stride,
            window: IstftWindow::Vorbis,
            onesided: false,
            norm: IstftNorm::None,
        };
        let offline_out = offline
            .eval(&EvalContext::out_of_plan(), tvec!(spec.clone().into_tvalue()))
            .unwrap()
            .remove(0)
            .into_tensor();

        let mut emitted = Vec::new();
        for f in 0..n_frames {
            let slice = spec.slice(0, f, f + 1).unwrap();
            let out = state.run(tvec!(slice.into_tvalue())).unwrap();
            let plain = out[0].to_plain_array_view::<f32>().unwrap();
            emitted.extend(plain.iter().copied());
        }
        let off = offline_out.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().to_vec();
        let start = frame * 2;
        let n = (n_frames * stride - frame) * 2;
        for i in 0..n {
            assert_relative_eq!(emitted[start + i], off[start + i], epsilon = 2e-4);
        }
    }
}
