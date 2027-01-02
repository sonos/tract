#![allow(unpredictable_function_pointer_comparisons)]
use crate::device::{DeviceContext, get_context};
use crate::ops::binary::GpuBinOp;
use crate::ops::change_axes::GpuAxisOp;
use crate::ops::fused_output::make_fused_output_for_node;
use crate::tensor::{DeviceTensor, DeviceTensorExt, IntoDevice};
use crate::turn_handler::make_tensor_for_node;
use crate::utils::compute_broadcast_strides;
use std::ops::Range;
use tract_core::internal::*;
use tract_core::ops::array::PadMode;
use tract_pulse_opl::ops::{AffineChunkTrim, DeconvDelay, Delay, PulseMask, PulsePad};

// ─── GpuDelay ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpuDelay {
    pub inner: Delay,
    /// The layout its consumer wants the window written in.
    pub out_axis_ops: TVec<GpuAxisOp>,
}

impl GpuDelay {
    pub fn new(inner: &Delay) -> Self {
        Self { inner: inner.clone(), out_axis_ops: tvec!() }
    }
}

impl crate::ops::fused_output::FusedOutputLayout for GpuDelay {
    fn out_axis_ops(&self) -> &[GpuAxisOp] {
        &self.out_axis_ops
    }

    fn with_out_axis_ops(&self, ops: TVec<GpuAxisOp>) -> Box<dyn TypedOp> {
        Box::new(Self { out_axis_ops: ops, ..self.clone() })
    }
}

impl Op for GpuDelay {
    fn name(&self) -> StaticName {
        "GpuDelay".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = self.inner.info()?;
        if !self.out_axis_ops.is_empty() {
            info.push(format!(
                "writes through: {:?}",
                self.out_axis_ops.iter().map(|o| &o.inner).collect::<Vec<_>>()
            ));
        }
        Ok(info)
    }

    op_as_typed_op!();
}

impl EvalOp for GpuDelay {
    not_out_of_plan!();

    fn state(&self, ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(GpuDelayState {
            node_id: ctx.node_id,
            buffer: None,
            heads: tvec!(),
            lanes: 0,
        })))
    }
}

impl TypedOp for GpuDelay {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            let mut facts = self.inner.output_facts(facts)?;
            for op in &self.out_axis_ops {
                op.inner.change_shape(&mut facts[0].shape, false)?;
            }
            Ok(facts)
        })
        .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        crate::utils::get_device_facts(inputs, |facts| self.inner.cost(facts))
    }

    as_op!();
}

/// Copy `len` steps along `axis` from `src` into `dst`, addressing one lane of
/// each: axis 0 is the lane axis, or the copy spans it when the lanes are absent
/// and the tensors carry a single stream's state.
#[allow(clippy::too_many_arguments)]
pub fn copy_lane(
    ctx: &dyn DeviceContext,
    dst: &DeviceTensor,
    dst_lane: Option<usize>,
    dst_start: usize,
    src: &DeviceTensor,
    src_lane: Option<usize>,
    src_start: usize,
    axis: usize,
    len: usize,
) -> TractResult<()> {
    let mut zone: TVec<usize> = src.shape().into();
    zone[axis] = len;
    let mut dst_origin = tvec!(0; dst.rank());
    let mut src_origin = tvec!(0; src.rank());
    if let (Some(dst_lane), Some(src_lane)) = (dst_lane, src_lane) {
        zone[0] = 1;
        dst_origin[0] = dst_lane;
        src_origin[0] = src_lane;
    }
    dst_origin[axis] = dst_start;
    src_origin[axis] = src_start;
    ctx.copy_with_origins(&zone, dst, &dst_origin, dst.strides(), src, &src_origin, src.strides())
}

/// Zero each of `lanes` whole, or the whole tensor when it holds a single
/// stream's state and has no lane axis.
pub fn zero_lanes(
    ctx: &dyn DeviceContext,
    dst: &DeviceTensor,
    lanes: &[LaneId],
    laned: bool,
) -> TractResult<()> {
    let zero = Tensor::zero_dt(dst.datum_type(), &[])?.into_device()?;
    let flat: TVec<usize> = tvec!(0; dst.rank());
    let broadcast: TVec<isize> = tvec!(0; dst.rank());
    let mut zone: TVec<usize> = dst.shape().into();
    if laned {
        zone[0] = 1;
    }
    for lane in lanes {
        let mut origin = tvec!(0; dst.rank());
        if laned {
            origin[0] = lane.0;
        }
        ctx.copy_with_origins(&zone, dst, &origin, dst.strides(), &zero, &flat, &broadcast)?;
    }
    Ok(())
}

/// Broadcast `value` over `range` along `axis` of one lane of `dst`.
fn fill_lane(
    ctx: &dyn DeviceContext,
    dst: &DeviceTensor,
    lane: Option<usize>,
    axis: usize,
    range: Range<usize>,
    value: &DeviceTensor,
) -> TractResult<()> {
    let mut zone: TVec<usize> = dst.shape().into();
    zone[axis] = range.len();
    let mut origin = tvec!(0; dst.rank());
    if let Some(lane) = lane {
        zone[0] = 1;
        origin[0] = lane;
    }
    origin[axis] = range.start;
    ctx.copy_with_origins(
        &zone,
        dst,
        &origin,
        dst.strides(),
        value,
        &tvec!(0; dst.rank()),
        &tvec!(0; dst.rank()),
    )
}

/// Per-lane frame positions as an exported state carries them.
fn positions_to_tensor(positions: &[usize]) -> Tensor {
    tensor1(&positions.iter().map(|&p| p as i64).collect::<Vec<_>>())
}

fn positions_from(tensor: &Tensor) -> TractResult<TVec<usize>> {
    Ok(tensor.try_as_plain_ram()?.as_slice::<i64>()?.iter().map(|&p| p as usize).collect())
}

/// The streaming context preceding the current pulse, held as a ring: `heads`
/// is each lane's ring index of the oldest buffered frame, so a turn overwrites
/// the frames it retires instead of shifting the whole buffer down. `lanes` is
/// the extent of the buffer's lane axis, 1 when the state serves a single
/// stream and the buffer has no lane axis at all.
#[derive(Debug)]
pub struct GpuDelayState {
    pub node_id: usize,
    pub buffer: Option<DeviceTensor>,
    heads: TVec<usize>,
    lanes: usize,
}

impl Clone for GpuDelayState {
    fn clone(&self) -> Self {
        GpuDelayState {
            node_id: self.node_id,
            buffer: self.buffer.as_ref().map(|b| b.deep_clone().expect("cloning a delay buffer")),
            heads: self.heads.clone(),
            lanes: self.lanes,
        }
    }
}

impl GpuDelayState {
    /// One seat's delay: `seat` indexes the batch axis of `input` and `output`,
    /// `lane` the lane axis of the buffer. Both are absent when the state serves
    /// a single stream.
    fn delay_seat(
        &mut self,
        ctx: &dyn DeviceContext,
        op: &Delay,
        input: &DeviceTensor,
        output: &mut DeviceTensor,
        seat: Option<usize>,
        lane: Option<usize>,
    ) -> TractResult<()> {
        let axis = op.axis;
        let input_pulse = input.shape()[axis];
        let output_pulse = input_pulse + op.overlap;
        let from_input = input_pulse.saturating_sub(op.delay);
        let from_buffer = output_pulse - from_input;
        let head = self.heads[lane.unwrap_or(0)];
        let buffer = self.buffer.as_ref().unwrap();

        for (at, run) in op.ring_runs(head, from_buffer) {
            copy_lane(ctx, output, seat, at, buffer, lane, run.start, axis, run.len())?;
        }
        copy_lane(ctx, output, seat, from_buffer, input, seat, 0, axis, from_input)?;

        let fresh = input_pulse.min(op.buffered());
        for (at, run) in op.ring_runs(op.ring_index(head + input_pulse - fresh), fresh) {
            let from = input_pulse - fresh + at;
            copy_lane(ctx, buffer, lane, run.start, input, seat, from, axis, run.len())?;
        }
        self.heads[lane.unwrap_or(0)] = op.ring_index(head + input_pulse);
        Ok(())
    }
}

impl OpState for GpuDelayState {
    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        if let Some(buffer) = &self.buffer {
            states.push(buffer.to_host()?.into_tvalue());
            states.push(positions_to_tensor(&self.heads).into());
        }
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        self.buffer = states.next().map(|t| t.into_tensor().into_device()).transpose()?;
        self.heads = if self.buffer.is_some() {
            let heads = states.next().context("GpuDelay state: missing heads")?;
            positions_from(&heads)?
        } else {
            tvec!()
        };
        self.lanes = self.heads.len();
        Ok(())
    }

    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let gpu_op = op.downcast_ref::<GpuDelay>().ok_or_else(|| format_err!("Wrong Op type"))?;
        let op = &gpu_op.inner;
        let device_input = input.as_device_tensor().context("Expected a GPU tensor")?;
        let mut output_shape: TVec<usize> = device_input.shape().into();
        output_shape[op.axis] = device_input.shape()[op.axis] + op.overlap;
        let dt = device_input.datum_type();
        let device = get_context()?;
        let max_lanes = ctx.seating.max_lanes();
        if self.buffer.is_none() {
            let mut shape: TVec<usize> = device_input.shape().into();
            shape[op.axis] = op.delay + op.overlap;
            if max_lanes > 1 {
                ensure!(op.axis > 0, "GpuDelay on axis 0 leaves no axis 0 for the lanes");
                shape[0] = max_lanes;
            }
            self.buffer = Some(Tensor::zero_dt(dt, &shape)?.into_device()?);
            self.lanes = max_lanes;
            self.heads = tvec!(0; max_lanes);
        }
        ensure!(
            self.lanes == max_lanes,
            "GpuDelay buffer holds {} lanes, this turn seats {max_lanes} of them",
            self.lanes
        );
        let (mut output, published) =
            make_fused_output_for_node(ctx, dt, &output_shape, &gpu_op.out_axis_ops)?;
        if max_lanes > 1 {
            ensure!(
                device_input.shape()[0] == ctx.seating.occupancy(),
                "GpuDelay input carries {} streams, this turn seats {}",
                device_input.shape()[0],
                ctx.seating.occupancy()
            );
        }
        for ix in 0..ctx.seating.occupancy() {
            let (seat, lane) = ctx.seating.address(ix);
            self.delay_seat(&*device, op, device_input, &mut output, seat, lane)?;
        }
        Ok(tvec!(published.into_tensor().into()))
    }

    fn reset_lanes(&mut self, lanes: &[LaneId]) -> TractResult<()> {
        let Some(buffer) = self.buffer.as_ref() else { return Ok(()) };
        ensure!(
            lanes.iter().all(|l| l.0 < self.lanes),
            "GpuDelay buffer holds {} lanes, asked to reset {lanes:?}",
            self.lanes
        );
        for lane in lanes {
            self.heads[lane.0] = 0;
        }
        zero_lanes(&*get_context()?, buffer, lanes, self.lanes > 1)
    }
}

// ─── GpuPulsePad ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPulsePad {
    pub op: PulsePad,
    pub device_cst: Option<DeviceTensor>,
}

impl GpuPulsePad {
    pub fn new(op: &PulsePad, dt: DatumType) -> TractResult<Self> {
        let device_cst = if let PadMode::Constant(c) = &op.mode {
            Some(c.cast_to_dt(dt)?.into_owned().into_device()?)
        } else {
            None
        };
        Ok(Self { op: op.clone(), device_cst })
    }
}

impl std::hash::Hash for GpuPulsePad {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.op.hash(state);
    }
}

impl Op for GpuPulsePad {
    fn name(&self) -> StaticName {
        "GpuPulsePad".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        self.op.info()
    }

    op_as_typed_op!();
}

impl EvalOp for GpuPulsePad {
    not_out_of_plan!();

    fn state(&self, ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(GpuPulsePadState {
            node_id: ctx.node_id,
            current_pos: tvec!(),
            last_valid_frame: None,
            lanes: 0,
        })))
    }
}

impl TypedOp for GpuPulsePad {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| self.op.output_facts(facts))
            .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        crate::utils::get_device_facts(inputs, |facts| self.op.cost(facts))
    }

    as_op!();
}

/// One padding state per lane: `current_pos` is each lane's position in its own
/// stream and `last_valid_frame` each lane's last frame of valid input, for edge
/// padding. `lanes` is the extent of their lane axis, 1 when the state serves a
/// single stream and they have no lane axis at all.
#[derive(Debug, Hash, PartialEq, Eq)]
struct GpuPulsePadState {
    node_id: usize,
    current_pos: TVec<usize>,
    last_valid_frame: Option<DeviceTensor>,
    lanes: usize,
}

impl Clone for GpuPulsePadState {
    fn clone(&self) -> Self {
        GpuPulsePadState {
            node_id: self.node_id,
            current_pos: self.current_pos.clone(),
            last_valid_frame: self
                .last_valid_frame
                .as_ref()
                .map(|f| f.deep_clone().expect("cloning a pulse pad frame")),
            lanes: self.lanes,
        }
    }
}

/// Repeat one frame of `src` over `range` along `axis` of one lane of `dst`.
/// The frame index has to go into the source offset rather than an origin: the
/// axis stride is zeroed to broadcast the frame, and an origin term on that axis
/// is scaled by that same stride.
#[allow(clippy::too_many_arguments)]
fn repeat_frame(
    ctx: &dyn DeviceContext,
    dst: &DeviceTensor,
    dst_lane: Option<usize>,
    axis: usize,
    range: Range<usize>,
    src: &DeviceTensor,
    src_lane: Option<usize>,
    frame: usize,
) -> TractResult<()> {
    let mut zone: TVec<usize> = dst.shape().into();
    zone[axis] = range.len();
    let mut dst_offset = range.start * dst.strides()[axis] as usize;
    let mut src_offset = frame * src.strides()[axis] as usize;
    if let (Some(dst_lane), Some(src_lane)) = (dst_lane, src_lane) {
        zone[0] = 1;
        dst_offset += dst_lane * dst.strides()[0] as usize;
        src_offset += src_lane * src.strides()[0] as usize;
    }
    if zone.iter().product::<usize>() == 0 {
        return Ok(());
    }
    let size = dst.datum_type().size_of();
    let mut src_strides: TVec<isize> = src.strides().into();
    src_strides[axis] = 0;
    ctx.copy_nd(src, src_offset * size, &src_strides, dst, dst_offset * size, &zone, dst.strides())
}

impl GpuPulsePadState {
    fn save_frame(
        &mut self,
        ctx: &dyn DeviceContext,
        op: &PulsePad,
        input: &DeviceTensor,
        frame: usize,
        seat: Option<usize>,
        lane: Option<usize>,
    ) -> TractResult<()> {
        let frames = match self.last_valid_frame.as_ref() {
            Some(frames) => frames,
            None => {
                let mut shape: TVec<usize> = input.shape().into();
                shape[op.axis] = 1;
                if lane.is_some() {
                    shape[0] = self.lanes;
                }
                let frames = Tensor::zero_dt(input.datum_type(), &shape)?.into_device()?;
                self.last_valid_frame.insert(frames)
            }
        };
        copy_lane(ctx, frames, lane, 0, input, seat, frame, op.axis, 1)
    }

    fn pad(
        &mut self,
        ctx: &EvalContext,
        gpu_op: &GpuPulsePad,
        input: &DeviceTensor,
    ) -> TractResult<DeviceTensor> {
        let device = get_context()?;
        let op = &gpu_op.op;
        let pulse = input.shape()[op.axis];
        let end_input = op.end_input.eval(ctx.symbols).to_usize().unwrap_or(usize::MAX);
        let after = op.after.eval(ctx.symbols).to_usize().unwrap_or(usize::MAX);
        let max_lanes = ctx.seating.max_lanes();
        if self.lanes == 0 {
            self.lanes = max_lanes;
            self.current_pos = tvec!(0; max_lanes);
        }
        ensure!(
            self.lanes == max_lanes,
            "GpuPulsePad holds {} lanes, this turn seats {max_lanes} of them",
            self.lanes
        );
        let occupancy = ctx.seating.occupancy();
        if max_lanes > 1 {
            ensure!(op.axis > 0, "GpuPulsePad on axis 0 leaves no axis 0 for the lanes");
            ensure!(
                input.shape()[0] == occupancy,
                "GpuPulsePad input carries {} streams, this turn seats {occupancy}",
                input.shape()[0]
            );
        }
        // Seats whose pulse is neither entirely valid input nor entirely outside
        // it, with the stream position they start at. Every other seat is copied
        // over unchanged.
        let mut to_pad: TVec<(Option<usize>, Option<usize>, usize)> = tvec!();
        for ix in 0..occupancy {
            let (seat, lane) = ctx.seating.address(ix);
            let pulse_begin = self.current_pos[lane.unwrap_or(0)];
            let pulse_end = pulse_begin + pulse;
            self.current_pos[lane.unwrap_or(0)] += pulse - op.overlap;
            if let PadMode::Edge = op.mode
                && after != 0
                && pulse_begin < end_input
            {
                let latest_valid_frame = (end_input - pulse_begin).min(pulse) - 1;
                self.save_frame(&*device, op, input, latest_valid_frame, seat, lane)?;
            }
            let valid = pulse_begin >= op.begin_input && pulse_end <= end_input;
            let outside = pulse_end <= op.begin_input - op.before
                || pulse_begin >= end_input.saturating_add(after);
            if !valid && !outside {
                to_pad.push((seat, lane, pulse_begin));
            }
        }

        // Start with a copy of input.  The fused-axis-op chain may have
        // installed a non-contiguous view (Move only permutes strides,
        // never materialises), so a flat memcpy would read the buffer in
        // pre-Move order; copy_nd honours `input.strides()` instead.
        let output = make_tensor_for_node(ctx, input.datum_type(), input.shape())?;
        device.copy_nd(input, 0, input.strides(), &output, 0, input.shape(), output.strides())?;

        for (seat, lane, pulse_begin) in to_pad {
            if pulse_begin < op.begin_input {
                let fill_up_to = (op.begin_input - pulse_begin).min(pulse);
                match &op.mode {
                    PadMode::Constant(_) => fill_lane(
                        &*device,
                        &output,
                        seat,
                        op.axis,
                        0..fill_up_to,
                        gpu_op.device_cst.as_ref().unwrap(),
                    )?,
                    PadMode::Edge => repeat_frame(
                        &*device,
                        &output,
                        seat,
                        op.axis,
                        0..fill_up_to,
                        input,
                        seat,
                        fill_up_to,
                    )?,
                    _ => unimplemented!(),
                }
            }

            if pulse_begin + pulse > end_input && after > 0 {
                let fill_from = pulse - (pulse_begin + pulse - end_input).min(pulse);
                match &op.mode {
                    PadMode::Constant(_) => fill_lane(
                        &*device,
                        &output,
                        seat,
                        op.axis,
                        fill_from..pulse,
                        gpu_op.device_cst.as_ref().unwrap(),
                    )?,
                    PadMode::Edge => repeat_frame(
                        &*device,
                        &output,
                        seat,
                        op.axis,
                        fill_from..pulse,
                        self.last_valid_frame.as_ref().unwrap(),
                        lane,
                        0,
                    )?,
                    _ => unimplemented!(),
                }
            }
        }
        Ok(output)
    }
}

impl OpState for GpuPulsePadState {
    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        if self.lanes > 0 {
            states.push(positions_to_tensor(&self.current_pos).into());
            if let Some(frames) = &self.last_valid_frame {
                states.push(frames.to_host()?.into_tvalue());
            }
        }
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        self.current_pos =
            states.next().map(|t| positions_from(&t)).transpose()?.unwrap_or_default();
        self.lanes = self.current_pos.len();
        self.last_valid_frame = states.next().map(|t| t.into_tensor().into_device()).transpose()?;
        Ok(())
    }

    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let gpu_op =
            op.downcast_ref::<GpuPulsePad>().ok_or_else(|| format_err!("Wrong Op type"))?;
        let device_input = input.as_device_tensor().context("Expected a GPU tensor")?;
        let output = self.pad(ctx, gpu_op, device_input)?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }

    fn reset_lanes(&mut self, lanes: &[LaneId]) -> TractResult<()> {
        if self.lanes == 0 {
            return Ok(());
        }
        ensure!(
            lanes.iter().all(|l| l.0 < self.lanes),
            "GpuPulsePad holds {} lanes, asked to reset {lanes:?}",
            self.lanes
        );
        for lane in lanes {
            self.current_pos[lane.0] = 0;
        }
        if let Some(frames) = self.last_valid_frame.as_ref() {
            zero_lanes(&*get_context()?, frames, lanes, self.lanes > 1)?;
        }
        Ok(())
    }
}

// ─── GpuAffineChunkTrim ──────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpuAffineChunkTrim {
    pub inner: AffineChunkTrim,
}

impl GpuAffineChunkTrim {
    pub fn new(inner: &AffineChunkTrim) -> Self {
        Self { inner: inner.clone() }
    }
}

impl Op for GpuAffineChunkTrim {
    fn name(&self) -> StaticName {
        "GpuAffineChunkTrim".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        self.inner.info()
    }

    op_as_typed_op!();
}

impl EvalOp for GpuAffineChunkTrim {
    op_out_of_plan!();

    fn forwards_input(&self) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input_value = args_1!(inputs);
        let input = input_value.to_device_tensor()?;
        let axis = self.inner.axis;
        let n = input.shape()[axis];
        let take = if n.saturating_sub(self.inner.typed_trim) >= self.inner.target_per_pulse {
            n - self.inner.typed_trim
        } else {
            n
        };
        if take == n {
            return Ok(tvec!(input_value));
        }
        let mut o_shape: TVec<usize> = input.shape().into();
        o_shape[axis] = take;
        let output = make_tensor_for_node(ctx, input.datum_type(), &o_shape)?;
        let broadcast_strides = compute_broadcast_strides(&o_shape, input.strides())?;
        let device = get_context()?;
        device.copy_nd(
            input,
            0,
            &broadcast_strides,
            &output,
            0,
            output.shape(),
            output.strides(),
        )?;
        Ok(tvec![output.into_tensor().into_tvalue()])
    }
}

impl TypedOp for GpuAffineChunkTrim {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| self.inner.output_facts(facts))
            .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    as_op!();
}

/// Device counterpart of [`DeconvDelay`]: the overlap-add a pulsed transposed
/// convolution needs across pulses.  Each pulse's deconv output carries
/// `overlap` trailing frames that belong to the next pulse's head; the state
/// keeps them on the device and adds them in with the backend's `add`.
///
/// Serves a single stream, as [`DeconvDelay`] does.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpuDeconvDelay {
    pub inner: DeconvDelay,
    pub add: GpuBinOp,
}

impl GpuDeconvDelay {
    pub fn new(inner: &DeconvDelay, add: GpuBinOp) -> Self {
        Self { inner: inner.clone(), add }
    }
}

impl Op for GpuDeconvDelay {
    fn name(&self) -> StaticName {
        "GpuDeconvDelay".into()
    }

    op_as_typed_op!();
}

impl EvalOp for GpuDeconvDelay {
    not_out_of_plan!();

    fn state(&self, _ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(GpuDeconvDelayState {
            valid_inputed: -(self.inner.delay as isize),
            buffer: None,
        })))
    }
}

impl TypedOp for GpuDeconvDelay {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| self.inner.output_facts(facts))
            .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    as_op!();
}

#[derive(Debug)]
struct GpuDeconvDelayState {
    valid_inputed: isize,
    buffer: Option<DeviceTensor>,
}

impl Clone for GpuDeconvDelayState {
    fn clone(&self) -> Self {
        GpuDeconvDelayState {
            valid_inputed: self.valid_inputed,
            buffer: self
                .buffer
                .as_ref()
                .map(|b| b.deep_clone().expect("cloning a deconv delay buffer")),
        }
    }
}

impl OpState for GpuDeconvDelayState {
    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        states.push(tensor0(self.valid_inputed as i64).into());
        if let Some(buffer) = &self.buffer {
            states.push(buffer.to_host()?.into_tvalue());
        }
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        let valid = states.next().context("GpuDeconvDelay state: missing valid_inputed")?;
        self.valid_inputed = valid.cast_to_scalar::<i64>()? as isize;
        self.buffer = states.next().map(|t| t.into_tensor().into_device()).transpose()?;
        Ok(())
    }

    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let gpu_op =
            op.downcast_ref::<GpuDeconvDelay>().ok_or_else(|| format_err!("Wrong Op type"))?;
        let op = &gpu_op.inner;
        ensure!(ctx.seating.max_lanes() <= 1, "GpuDeconvDelay is not lane-aware");
        let input = input.as_device_tensor().context("Expected a GPU tensor")?;
        let device = get_context()?;
        let (axis, overlap) = (op.axis, op.overlap);
        let input_pulse = input.shape()[axis];
        let output_pulse = input_pulse - overlap;
        let dt = input.datum_type();
        let mut overlap_shape: TVec<usize> = input.shape().into();
        overlap_shape[axis] = overlap;
        if self.buffer.is_none() {
            self.buffer = Some(Tensor::zero_dt(dt, &overlap_shape)?.into_device()?);
        }
        let buffer = self.buffer.as_ref().unwrap();

        let acc = DeviceTensor::uninitialized_dt(dt, input.shape())?;
        copy_lane(&*device, &acc, None, 0, input, None, 0, axis, input_pulse)?;
        self.valid_inputed += output_pulse as isize;
        if let Ok(input_dim) = op.deconv_input_dim.eval(ctx.symbols).to_isize()
            && self.valid_inputed > input_dim
        {
            let zeroed = ((self.valid_inputed - input_dim) as usize).min(input_pulse);
            let zero = Tensor::zero_dt(dt, &[])?.into_device()?;
            fill_lane(&*device, &acc, None, axis, input_pulse - zeroed..input_pulse, &zero)?;
        }

        if overlap > 0 {
            let head = DeviceTensor::uninitialized_dt(dt, &overlap_shape)?;
            copy_lane(&*device, &head, None, 0, &acc, None, 0, axis, overlap)?;
            let sum = DeviceTensor::uninitialized_dt(dt, &overlap_shape)?;
            (gpu_op.add.dispatch)(&*gpu_op.add.mini_op, &head, buffer, &sum)?;
            copy_lane(&*device, &acc, None, 0, &sum, None, 0, axis, overlap)?;
        }

        let mut output_shape: TVec<usize> = input.shape().into();
        output_shape[axis] = output_pulse;
        let output = make_tensor_for_node(ctx, dt, &output_shape)?;
        copy_lane(&*device, &output, None, 0, &acc, None, 0, axis, output_pulse)?;
        copy_lane(&*device, buffer, None, 0, &acc, None, output_pulse, axis, overlap)?;
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }

    fn reset_lanes(&mut self, _lanes: &[LaneId]) -> TractResult<()> {
        bail!("GpuDeconvDelay is not lane-aware: buffer has no lane axis")
    }
}

/// Device counterpart of [`PulseMask`]: fills the frames of each pulse that
/// lie before `begin` or past `end` of the stream with `value`, forwarding
/// pulses that lie wholly inside it.
///
/// Serves a single stream, as [`PulseMask`] does.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GpuPulseMask {
    pub inner: PulseMask,
}

impl GpuPulseMask {
    pub fn new(inner: &PulseMask) -> Self {
        Self { inner: inner.clone() }
    }
}

impl Op for GpuPulseMask {
    fn name(&self) -> StaticName {
        "GpuPulseMask".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        self.inner.info()
    }

    op_as_typed_op!();
}

impl EvalOp for GpuPulseMask {
    not_out_of_plan!();

    fn forwards_input(&self) -> Option<usize> {
        Some(0)
    }

    fn state(&self, _ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(GpuPulseMaskState { current_pos: 0 })))
    }
}

impl TypedOp for GpuPulseMask {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| self.inner.output_facts(facts))
            .with_context(|| format!("Error while computing output facts for {}", self.name()))
    }

    as_op!();
}

#[derive(Debug, Clone)]
struct GpuPulseMaskState {
    current_pos: usize,
}

impl OpState for GpuPulseMaskState {
    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        states.push(tensor0(self.current_pos as i64).into());
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        let pos = states.next().context("GpuPulseMask state: missing current_pos")?;
        self.current_pos = pos.cast_to_scalar::<i64>()? as usize;
        Ok(())
    }

    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let input_value = args_1!(inputs);
        let op =
            &op.downcast_ref::<GpuPulseMask>().ok_or_else(|| format_err!("Wrong Op type"))?.inner;
        ensure!(ctx.seating.max_lanes() <= 1, "GpuPulseMask is not lane-aware");
        let input = input_value.as_device_tensor().context("Expected a GPU tensor")?;
        let pulse = input.shape()[op.axis];
        let pulse_begin = self.current_pos;
        let pulse_end = self.current_pos + pulse;
        self.current_pos += pulse;
        let end = op.end.eval(ctx.symbols).to_usize().unwrap_or(usize::MAX);
        if pulse_begin >= op.begin && pulse_end <= end {
            return Ok(tvec!(input_value));
        }
        let device = get_context()?;
        let output = make_tensor_for_node(ctx, input.datum_type(), input.shape())?;
        copy_lane(&*device, &output, None, 0, input, None, 0, op.axis, pulse)?;
        let value = op.value.cast_to_dt(input.datum_type())?.into_owned().into_device()?;
        if pulse_begin < op.begin {
            let fill_up_to = (op.begin - pulse_begin).min(pulse);
            fill_lane(&*device, &output, None, op.axis, 0..fill_up_to, &value)?;
        }
        if pulse_end > end {
            let fill_from = pulse - (pulse_end - end).min(pulse);
            fill_lane(&*device, &output, None, op.axis, fill_from..pulse, &value)?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }

    fn reset_lanes(&mut self, _lanes: &[LaneId]) -> TractResult<()> {
        bail!("GpuPulseMask is not lane-aware: current_pos has no lane axis")
    }
}
