use crate::fact::StreamInfo;
use crate::internal::*;
use tract_core::ops::fft::{Istft, Stft};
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

/// Pulsify ISTFT when a *batch* axis streams (not the frames axis). The frames
/// axis still needs an OpState OLA path; that lands with the AudioWorklet ABI.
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
    // Refuse to stream the frames axis until the stateful OLA path exists.
    rule_if!(stream.axis != op.axis && stream.axis != op.axis + 1);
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
