use crate::internal::*;
use crate::ops::array::MultiBroadcastTo;
use tract_linalg::half_slice::f16_to_f32;
use tract_linalg::half_slice::f32_to_f16;

/// Maps an output coordinate back to the input axis. The ONNX coordinate
/// transformation modes that have a well-defined inverse without an input ROI.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum CoordTransformer {
    HalfPixel,
    AlignCorners,
    Asymmetric,
    PytorchHalfPixel,
    HalfPixelSymmetric,
    TfHalfPixelForNn,
}

/// `x / scale`. When `scale` is the `len_out / len_in` ratio rounded to `f32`, as
/// it is whenever the output size drives the resize, the ratio is taken exactly so
/// that source coordinates landing on a tie between two pixels stay on it.
fn unscale(x: f32, scale: f32, len_in: usize, len_out: usize) -> f32 {
    if scale == len_out as f32 / len_in as f32 {
        (x as f64 * len_in as f64 / len_out as f64) as f32
    } else {
        x / scale
    }
}

impl CoordTransformer {
    pub fn transform(&self, x_out: usize, scale: f32, len_in: usize, len_out: usize) -> f32 {
        match self {
            CoordTransformer::HalfPixel => {
                unscale(x_out as f32 + 0.5, scale, len_in, len_out) - 0.5
            }
            CoordTransformer::AlignCorners => {
                if len_out == 1 {
                    0.0
                } else {
                    (x_out as f32 * (len_in as f32 - 1.0)) / (len_out as f32 - 1.0)
                }
            }
            CoordTransformer::Asymmetric => unscale(x_out as f32, scale, len_in, len_out),
            CoordTransformer::PytorchHalfPixel => {
                if len_out > 1 {
                    unscale(x_out as f32 + 0.5, scale, len_in, len_out) - 0.5
                } else {
                    0.0
                }
            }
            CoordTransformer::HalfPixelSymmetric => {
                let adjustment = len_out as f32 / (scale * len_in as f32);
                let offset = len_in as f32 / 2.0 * (1.0 - adjustment);
                offset + (x_out as f32 + 0.5) / scale - 0.5
            }
            CoordTransformer::TfHalfPixelForNn => (x_out as f32 + 0.5) / scale,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            CoordTransformer::HalfPixel => "half_pixel",
            CoordTransformer::AlignCorners => "align_corners",
            CoordTransformer::Asymmetric => "asymmetric",
            CoordTransformer::PytorchHalfPixel => "pytorch_half_pixel",
            CoordTransformer::HalfPixelSymmetric => "half_pixel_symmetric",
            CoordTransformer::TfHalfPixelForNn => "tf_half_pixel_for_nn",
        }
    }

    pub fn parse(s: &str) -> TractResult<Self> {
        Ok(match s {
            "half_pixel" => CoordTransformer::HalfPixel,
            "align_corners" => CoordTransformer::AlignCorners,
            "asymmetric" => CoordTransformer::Asymmetric,
            "pytorch_half_pixel" => CoordTransformer::PytorchHalfPixel,
            "half_pixel_symmetric" => CoordTransformer::HalfPixelSymmetric,
            "tf_half_pixel_for_nn" => CoordTransformer::TfHalfPixelForNn,
            s => bail!("coordinate_transformation_mode: {s}"),
        })
    }
}

/// Interpolation kernel. `Linear` and `Nearest` use a 2-tap path; `Cubic` uses
/// a 4-tap kernel with the standard `a = -0.75` coefficient.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum Interpolator {
    Linear,
    Nearest,
    Cubic,
}

impl Interpolator {
    pub fn as_str(&self) -> &'static str {
        match self {
            Interpolator::Linear => "linear",
            Interpolator::Nearest => "nearest",
            Interpolator::Cubic => "cubic",
        }
    }

    pub fn parse(s: &str) -> TractResult<Self> {
        Ok(match s {
            "linear" => Interpolator::Linear,
            "nearest" => Interpolator::Nearest,
            "cubic" => Interpolator::Cubic,
            s => bail!("mode: {s}"),
        })
    }
}

/// Number of input taps feeding one output element. Antialiasing widens the
/// footprint of `Linear` and `Cubic` by `1/scale` when downscaling, which is
/// what turns the interpolation into a low-pass filter.
pub fn window_size(interpolator: &Interpolator, antialias: bool, scale: f32) -> usize {
    let support = match interpolator {
        Interpolator::Nearest | Interpolator::Linear => 1.0f32,
        Interpolator::Cubic => 2.0,
    };
    if !antialias || scale >= 1.0 || matches!(interpolator, Interpolator::Nearest) {
        return 2 * support as usize;
    }
    let first = (-support / scale).floor() as isize + 1;
    (2 - 2 * first) as usize
}

/// Triangular kernel, low-passed by `scale` when antialiasing.
pub fn linear_weights(r: f32, scale: f32, antialias: bool, weights: &mut [f32]) {
    let scale = if antialias { scale.min(1.0) } else { 1.0 };
    fill_weights(r, scale, weights, |x| (1.0 - x.abs()).clamp(0.0, 1.0));
}

/// Cubic convolution kernel of coefficient `a`, low-passed by `scale` when
/// antialiasing.
pub fn cubic_weights(r: f32, scale: f32, a: f32, antialias: bool, weights: &mut [f32]) {
    let scale = if antialias { scale.min(1.0) } else { 1.0 };
    fill_weights(r, scale, weights, |x| cubic_kernel(x, a));
}

/// Evaluates `kernel` at the offset of each tap in the window from the source
/// coordinate, then renormalizes when the kernel was stretched by `scale`.
fn fill_weights(r: f32, scale: f32, weights: &mut [f32], kernel: impl Fn(f32) -> f32) {
    let first = 1.0 - (weights.len() / 2) as f32;
    for (k, w) in weights.iter_mut().enumerate() {
        *w = kernel((first + k as f32 - r) * scale);
    }
    if scale != 1.0 {
        let sum: f32 = weights.iter().sum();
        weights.iter_mut().for_each(|w| *w /= sum);
    }
}

/// Standard Catmull-Rom-family cubic convolution kernel with coefficient `a`.
pub fn cubic_kernel(s: f32, a: f32) -> f32 {
    let abs_s = s.abs();
    if abs_s <= 1.0 {
        (a + 2.0) * abs_s * abs_s * abs_s - (a + 3.0) * abs_s * abs_s + 1.0
    } else if abs_s <= 2.0 {
        a * abs_s * abs_s * abs_s - 5.0 * a * abs_s * abs_s + 8.0 * a * abs_s - 4.0 * a
    } else {
        0.0
    }
}

/// Nearest-neighbour tie-breaking. Restricted to the two modes tract-core
/// supports: `Floor` (PyTorch `upsample_nearest`) and `RoundPreferCeil`
/// (`_upsample_nearest_exact`). The other ONNX modes stay in the ONNX op.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Nearest {
    Floor,
    RoundPreferCeil,
}

impl Nearest {
    /// True when the right (ceil) neighbour wins for a fractional offset.
    pub fn prefers_right(&self, x_ratio: f32) -> bool {
        match self {
            Nearest::Floor => false,
            Nearest::RoundPreferCeil => x_ratio >= 0.5,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Nearest::Floor => "floor",
            Nearest::RoundPreferCeil => "round_prefer_ceil",
        }
    }

    pub fn parse(s: &str) -> TractResult<Self> {
        Ok(match s {
            "floor" => Nearest::Floor,
            "round_prefer_ceil" => Nearest::RoundPreferCeil,
            s => bail!("nearest_mode: {s}"),
        })
    }
}

/// Resampling plan for one axis: for each output index, the `window` input taps
/// it reads (already clamped into the axis) and their weights. `extrapolated`
/// flags output indices that map outside the input, which are filled with a
/// constant instead of being interpolated.
#[derive(Clone, Debug)]
pub struct AxisPlan {
    pub window: usize,
    pub indices: Vec<usize>,
    pub weights: Vec<f32>,
    pub extrapolated: Vec<bool>,
}

/// Builds the resampling plan for one axis. `coord` maps an output index to a
/// source coordinate, or `None` when it falls outside the input. `weights`
/// fills a window for a fractional offset in `(0, 1]`, the tap at index `k`
/// sitting `k + 1 - window / 2` cells right of the source cell. With
/// `exclude_outside` the taps falling off the axis are dropped and the
/// remaining weights renormalized; otherwise they read the edge value.
pub fn plan_axis(
    len_in: usize,
    len_out: usize,
    window: usize,
    exclude_outside: bool,
    coord: impl Fn(usize) -> Option<f32>,
    weights: impl Fn(f32, &mut [f32]),
) -> AxisPlan {
    let mut plan = AxisPlan {
        window,
        indices: vec![0; window * len_out],
        weights: vec![0.0; window * len_out],
        extrapolated: vec![false; len_out],
    };
    for x in 0..len_out {
        let Some(x_in) = coord(x) else {
            plan.extrapolated[x] = true;
            continue;
        };
        let cell = x_in.ceil() - 1.0;
        let taps = &mut plan.weights[x * window..][..window];
        weights(x_in - cell, taps);
        let first = cell as isize + 1 - (window / 2) as isize;
        for (k, tap) in taps.iter_mut().enumerate() {
            let raw = first + k as isize;
            if exclude_outside && (raw < 0 || raw >= len_in as isize) {
                *tap = 0.0;
            }
            plan.indices[x * window + k] = raw.clamp(0, len_in as isize - 1) as usize;
        }
        if exclude_outside {
            let sum: f32 = taps.iter().sum();
            if sum != 0.0 {
                taps.iter_mut().for_each(|w| *w /= sum);
            }
        }
    }
    plan
}

/// Whether `plan` is exactly pixel replication — every output reading the
/// single input `x / scale` — which is the pattern
/// [`lower_nearest_integer_upsample`] produces. Only some coordinate transform
/// and tie-break pairs round that way, so the plan itself is the arbiter.
pub fn is_pixel_replication(plan: &AxisPlan, scale: usize) -> bool {
    !plan.extrapolated.contains(&true)
        && plan
            .indices
            .chunks_exact(plan.window)
            .zip(plan.weights.chunks_exact(plan.window))
            .enumerate()
            .all(|(x, (indices, weights))| {
                let mut taps = indices.iter().zip(weights).filter(|(_, w)| **w != 0.0);
                taps.next().is_some_and(|(i, w)| *w == 1.0 && *i == x / scale)
                    && taps.next().is_none()
            })
}

/// Resamples `axis` of a row-major `input` of shape `shape` into `output`,
/// which must be sized for the same shape with `axis` set to the plan length.
pub fn resample_axis(
    input: &[f32],
    shape: &[usize],
    axis: usize,
    plan: &AxisPlan,
    extrapolation_value: f32,
    output: &mut [f32],
) {
    let len_in = shape[axis];
    let len_out = plan.extrapolated.len();
    let inner: usize = shape[axis + 1..].iter().product();
    let window = plan.window;
    if len_in * inner == 0 || len_out * inner == 0 {
        return;
    }
    for (src, dst) in
        input.chunks_exact(len_in * inner).zip(output.chunks_exact_mut(len_out * inner))
    {
        if inner == 1 {
            let cells = plan.indices.chunks_exact(window).zip(plan.weights.chunks_exact(window));
            for (((indices, weights), &extrapolated), dst) in
                cells.zip(&plan.extrapolated).zip(dst.iter_mut())
            {
                *dst = if extrapolated {
                    extrapolation_value
                } else {
                    let mut acc = 0.0f32;
                    for (&i, &w) in indices.iter().zip(weights) {
                        if w != 0.0 {
                            acc += w * src[i];
                        }
                    }
                    acc
                };
            }
            continue;
        }
        let cells = plan.indices.chunks_exact(window).zip(plan.weights.chunks_exact(window));
        for (((indices, weights), &extrapolated), dst) in
            cells.zip(&plan.extrapolated).zip(dst.chunks_exact_mut(inner))
        {
            if extrapolated {
                dst.fill(extrapolation_value);
                continue;
            }
            let mut taps = indices.iter().zip(weights).filter(|(_, w)| **w != 0.0);
            if let (Some((&i, &w)), Some((&j, &v)), None) = (taps.next(), taps.next(), taps.next())
            {
                let (a, b) = (&src[i * inner..][..inner], &src[j * inner..][..inner]);
                for ((d, a), b) in dst.iter_mut().zip(a).zip(b) {
                    *d = 0.0 + w * a + v * b;
                }
                continue;
            }
            dst.fill(0.0);
            for (&i, &w) in indices.iter().zip(weights) {
                if w == 0.0 {
                    continue;
                }
                for (d, s) in dst.iter_mut().zip(&src[i * inner..][..inner]) {
                    *d += w * s;
                }
            }
        }
    }
}

/// An [`AxisPlan`] whose every output cell reads one or two non-zero taps.
struct TwoTaps {
    first: Vec<usize>,
    first_weight: Vec<f32>,
    second: Vec<Option<(usize, f32)>>,
}

impl TwoTaps {
    fn new(plan: &AxisPlan) -> Option<TwoTaps> {
        if plan.extrapolated.contains(&true) {
            return None;
        }
        let mut taps = TwoTaps { first: vec![], first_weight: vec![], second: vec![] };
        for (indices, weights) in
            plan.indices.chunks_exact(plan.window).zip(plan.weights.chunks_exact(plan.window))
        {
            let mut live = indices.iter().zip(weights).filter(|(_, w)| **w != 0.0);
            let (Some((&i, &w)), second, None) = (live.next(), live.next(), live.next()) else {
                return None;
            };
            taps.first.push(i);
            taps.first_weight.push(w);
            taps.second.push(second.map(|(&j, &v)| (j, v)));
        }
        Some(taps)
    }
}

/// An element type the fused resample reads and writes through F32 rows.
trait ResampleElement: Datum + Copy {
    fn widen<'a>(src: &'a [Self], scratch: &'a mut [f32]) -> &'a [f32];
    fn narrow(src: &[f32], dst: &mut [Self]);
}

impl ResampleElement for f32 {
    fn widen<'a>(src: &'a [f32], _: &'a mut [f32]) -> &'a [f32] {
        src
    }

    fn narrow(src: &[f32], dst: &mut [f32]) {
        dst.copy_from_slice(src)
    }
}

impl ResampleElement for f16 {
    fn widen<'a>(src: &'a [f16], scratch: &'a mut [f32]) -> &'a [f32] {
        let scratch = &mut scratch[..src.len()];
        f16_to_f32(src, scratch);
        scratch
    }

    fn narrow(src: &[f32], dst: &mut [f16]) {
        f32_to_f16(src, dst)
    }
}

/// Resamples the trailing `(height, width)` planes of `input` into `output` through one F32
/// row of the vertical result at a time.
fn resample_two_tap<T: ResampleElement>(
    input: &[T],
    output: &mut [T],
    (h_in, w_in): (usize, usize),
    (h_out, w_out): (usize, usize),
    rows: &TwoTaps,
    cols: &TwoTaps,
) {
    let (mut scratch_a, mut scratch_b) = (vec![0f32; w_in], vec![0f32; w_in]);
    let (mut mid, mut line) = (vec![0f32; w_in], vec![0f32; w_out]);
    for (src, dst) in input.chunks_exact(h_in * w_in).zip(output.chunks_exact_mut(h_out * w_out)) {
        let row_cells = rows.first_weight.iter().zip(&rows.first).zip(&rows.second);
        for (((&w, &i), second), dst) in row_cells.zip(dst.chunks_exact_mut(w_out)) {
            let a = T::widen(&src[i * w_in..][..w_in], &mut scratch_a);
            if let Some((j, v)) = *second {
                let b = T::widen(&src[j * w_in..][..w_in], &mut scratch_b);
                for ((m, a), b) in mid.iter_mut().zip(a).zip(b) {
                    *m = 0.0 + w * a + v * b;
                }
            } else {
                for (m, a) in mid.iter_mut().zip(a) {
                    *m = 0.0 + w * a;
                }
            }
            let col_cells = cols.first_weight.iter().zip(&cols.first).zip(&cols.second);
            for (((&first_weight, &first), second), l) in col_cells.zip(line.iter_mut()) {
                let mut acc = 0.0 + first_weight * mid[first];
                if let Some((j, v)) = *second {
                    acc += v * mid[j];
                }
                *l = acc;
            }
            T::narrow(&line, dst);
        }
    }
}

/// Resamples `input` along the axes given by `scales`/`sizes`, the clean subset
/// of ONNX Resize: `interpolator` × `coord_transformer` × `nearest`, fixed
/// `cubic_coeff_a = -0.75`, no ROI and no `exclude_outside`. The ONNX op carries
/// the remaining edge cases and decltters into this op when it fits the subset.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct Resize {
    pub coord_transformer: CoordTransformer,
    pub interpolator: Interpolator,
    pub nearest: Nearest,
    pub optional_scales_input: Option<usize>,
    pub optional_sizes_input: Option<usize>,
}

/// ONNX Resize length: `floor(input * scale)` for a positive finite scale.
///
/// An integer scale multiplies. A fractional scale that is a ratio of integers
/// `p/q` — one for which `floor(n * scale)` equals `(n * p) / q` up to 4096 —
/// stays symbolic: `(input * p) / q` is an integer division. A concrete input
/// keeps the f32 product, which is what the ONNX op evaluates.
pub fn scale_floor_dim<D: DimLike>(input: &D, scale: f32) -> TractResult<D> {
    if !scale.is_finite() || scale <= 0.0 {
        bail!("Resize scale must be positive and finite, got {scale}");
    }
    if let Some(n) = input.as_usize() {
        return Ok(((n as f32 * scale) as usize).into());
    }
    if scale.round() == scale {
        return Ok(input.clone() * (scale as usize));
    }
    let (p, q) = f32_scale_ratio(scale)?;
    Ok((input.clone() * p) / q)
}

/// Smallest denominator `q <= 2048` whose nearest numerator matches ONNX's
/// f32 floor product for every length up to 4096.
fn f32_scale_ratio(scale: f32) -> TractResult<(usize, usize)> {
    for q in 1..=2048usize {
        let p = (scale * q as f32).round() as usize;
        if p == 0 {
            continue;
        }
        let matches =
            (1..=4096usize).all(|n| (n as f32 * scale) as usize == n.saturating_mul(p) / q);
        if matches {
            return Ok((p, q));
        }
    }
    bail!(
        "Resize scale {scale} is not a ratio of integers that matches floor(n * scale) up to 4096"
    )
}

impl Resize {
    pub fn compute_output_shape<D: DimLike>(
        &self,
        input_shape: &[D],
        input_scale: Option<&Tensor>,
        input_sizes: Option<&Tensor>,
    ) -> TractResult<TVec<D>> {
        if let Some(scale) = input_scale
            && scale.len() == input_shape.len()
        {
            let mut shape = tvec!();
            for (i, s) in input_shape
                .iter()
                .zip(scale.cast_to::<f32>()?.try_as_plain_ram()?.as_slice::<f32>()?.iter())
            {
                shape.push(scale_floor_dim(i, *s)?);
            }
            return Ok(shape);
        }
        if let Some(sizes) = input_sizes
            && sizes.len() == input_shape.len()
        {
            return sizes
                .cast_to::<TDim>()?
                .try_as_plain_ram()?
                .as_slice::<TDim>()?
                .iter()
                .map(|i| i.try_into())
                .collect();
        }
        bail!(
            "Neither sizes nor scales makes sense: input_shape: {:?}, scale: {:?}, sizes: {:?}",
            input_shape,
            input_scale,
            input_sizes,
        );
    }

    /// Whether the output is the input: the same concrete shape, every axis
    /// planned as each output cell reading its own input cell.
    fn is_identity(&self, model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
        let input_shape = &model.outlet_fact(node.inputs[0])?.shape;
        let output_shape = &node.outputs[0].fact.shape;
        let (Some(input_shape), Some(output_shape)) =
            (input_shape.as_concrete(), output_shape.as_concrete())
        else {
            return Ok(false);
        };
        Ok(input_shape == output_shape
            && input_shape
                .iter()
                .all(|&len| is_pixel_replication(&self.plan_axis(1.0, len, len), 1)))
    }

    /// Resamples the last two axes of an F32 or F16 tensor in one fused pass when every other
    /// axis is left alone and no output cell of either axis reads more than two taps. The
    /// arithmetic is that of the per-axis passes: rows first, then columns, computed in F32.
    fn resample_two_tap(
        &self,
        input: &Tensor,
        output_shape: &[usize],
        scales: &[f32],
    ) -> TractResult<Option<Tensor>> {
        let (shape, rank, dt) = (input.shape(), input.rank(), input.datum_type());
        if rank < 2 || !(dt == f32::datum_type() || dt == f16::datum_type()) {
            return Ok(None);
        }
        let untouched = |axis: usize| shape[axis] == output_shape[axis] && scales[axis] == 1.0;
        if !(0..rank - 2).all(untouched)
            || untouched(rank - 2)
            || untouched(rank - 1)
            || shape.iter().chain(output_shape).any(|d| *d == 0)
        {
            return Ok(None);
        }
        let (h, w) = (rank - 2, rank - 1);
        let (Some(rows), Some(cols)) = (
            TwoTaps::new(&self.plan_axis(scales[h], shape[h], output_shape[h])),
            TwoTaps::new(&self.plan_axis(scales[w], shape[w], output_shape[w])),
        ) else {
            return Ok(None);
        };
        let mut output = Tensor::zero_dt(dt, output_shape)?;
        let (dims_in, dims_out) = ((shape[h], shape[w]), (output_shape[h], output_shape[w]));
        if dt == f32::datum_type() {
            let src = input.try_as_plain_ram()?.as_slice::<f32>()?;
            let mut dst = output.try_as_plain_ram_mut()?;
            let dst = dst.as_slice_mut::<f32>()?;
            resample_two_tap(src, dst, dims_in, dims_out, &rows, &cols);
        } else {
            let src = input.try_as_plain_ram()?.as_slice::<f16>()?;
            let mut dst = output.try_as_plain_ram_mut()?;
            let dst = dst.as_slice_mut::<f16>()?;
            resample_two_tap(src, dst, dims_in, dims_out, &rows, &cols);
        }
        Ok(Some(output))
    }

    /// The resampling plan for one axis under this op's interpolator.
    pub fn plan_axis(&self, scale: f32, len_in: usize, len_out: usize) -> AxisPlan {
        let window = window_size(&self.interpolator, false, scale);
        let coord = |x| Some(self.coord_transformer.transform(x, scale, len_in, len_out));
        match self.interpolator {
            Interpolator::Linear => plan_axis(len_in, len_out, window, false, coord, |r, w| {
                linear_weights(r, scale, false, w)
            }),
            Interpolator::Cubic => plan_axis(len_in, len_out, window, false, coord, |r, w| {
                cubic_weights(r, scale, -0.75, false, w)
            }),
            Interpolator::Nearest => plan_axis(len_in, len_out, window, false, coord, |r, w| {
                let right = r == 1.0 || self.nearest.prefers_right(r);
                w[0] = !right as u8 as f32;
                w[1] = right as u8 as f32;
            }),
        }
    }
}

impl Op for Resize {
    fn name(&self) -> StaticName {
        "Resize".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Resize {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, mut inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input_dt = inputs[0].datum_type();
        let scales = self.optional_scales_input.and_then(|ix| inputs.get(ix));
        let sizes = self.optional_sizes_input.and_then(|ix| inputs.get(ix));
        let output_shape = self.compute_output_shape(
            inputs[0].shape(),
            scales.map(|t| &**t),
            sizes.map(|t| &**t),
        )?;
        let scales: TVec<f32> = if let Some(scales) = scales.filter(|s| s.len() == inputs[0].rank())
        {
            scales.try_as_plain_ram()?.as_slice::<f32>()?.into()
        } else {
            output_shape.iter().zip(inputs[0].shape()).map(|(o, i)| *o as f32 / *i as f32).collect()
        };
        if let Some(out) = self.resample_two_tap(&inputs[0], &output_shape, &scales)? {
            return Ok(tvec!(out.into_tvalue()));
        }
        let input = inputs.remove(0).into_tensor();
        let input = input.cast_to::<f32>()?;
        let mut shape: TVec<usize> = input.shape().into();
        let source = input.try_as_plain_ram()?.as_slice::<f32>()?;
        let mut data: Option<Vec<f32>> = None;
        for (axis, scale) in scales.into_iter().enumerate() {
            let (len_in, len_out) = (shape[axis], output_shape[axis]);
            if len_in == len_out && scale == 1.0 {
                continue;
            }
            let plan = self.plan_axis(scale, len_in, len_out);
            let src = data.as_deref().unwrap_or(source);
            let mut resampled = vec![0f32; src.len() / len_in * len_out];
            resample_axis(src, &shape, axis, &plan, 0.0, &mut resampled);
            data = Some(resampled);
            shape[axis] = len_out;
        }
        let data = data.unwrap_or_else(|| source.to_vec());
        let out = tract_ndarray::ArrayD::from_shape_vec(&*shape, data)?.into_tensor();
        let out =
            if out.datum_type() == input_dt { out } else { out.cast_to_dt(input_dt)?.into_owned() };
        Ok(tvec!(out.into_tvalue()))
    }
}

impl TypedOp for Resize {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let scales = self.optional_scales_input.and_then(|ix| inputs.get(ix));
        let sizes = self.optional_sizes_input.and_then(|ix| inputs.get(ix));
        let output_shape = self.compute_output_shape(
            &inputs[0].shape,
            scales.and_then(|f| f.konst.as_deref()),
            sizes.and_then(|f| f.konst.as_deref()),
        )?;
        Ok(tvec!(inputs[0].datum_type.fact(&output_shape)))
    }

    /// Axis moves, added axes, and removing an axis the resize leaves alone. Data and output take
    /// the change; constant scales or sizes are rewritten to follow it (`input_values`), an added
    /// axis getting scale or size 1. A scales or sizes input that is not constant refuses.
    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        rule_if!(io == InOut::In(0) || io == InOut::Out(0));
        let rank = model.outlet_fact(node.inputs[0])?.rank();
        let mut consequence =
            AxisChangeConsequence::substitute(self.clone()).wire_in(0, change).wire_out(0, change);
        for slot in [self.optional_scales_input, self.optional_sizes_input].into_iter().flatten() {
            rule_if_some!(input = node.inputs.get(slot));
            rule_if_some!(values = &model.outlet_fact(*input)?.konst);
            if values.len() == 0 {
                continue;
            }
            rule_if!(values.rank() == 1 && values.len() == rank);
            rule_if_some!(values = per_axis_values_follow(values, change)?);
            consequence = consequence.input_value(slot, values.into_arc_tensor());
        }
        Ok(Some(consequence))
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.is_identity(model, node)? {
            return TypedModelPatch::rewire(
                model,
                &node.inputs[..1],
                &[node.id.into()],
                &|_, xs| Ok(xs.into()),
            )
            .map(Some);
        }
        rule_if!(matches!(self.interpolator, Interpolator::Nearest));
        rule_if_some!(scales_input = self.optional_scales_input);
        let scales_fact = model.outlet_fact(node.inputs[scales_input])?;
        rule_if_some!(scales_tensor = &scales_fact.konst);
        let scales: Vec<f32> =
            scales_tensor.cast_to::<f32>()?.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
        let int_scales: Vec<usize> = scales.iter().map(|&s| s.round() as usize).collect();
        rule_if!(
            scales.iter().zip(&int_scales).all(|(&s, &i)| (s - i as f32).abs() <= 1e-5 && i != 0)
        );
        rule_if!(int_scales.iter().any(|&s| s != 1));
        let input_shape = &model.outlet_fact(node.inputs[0])?.shape;
        for (axis, &scale) in int_scales.iter().enumerate().filter(|&(_, &s)| s > 1) {
            let Some(len_in) = probe_length(&self.coord_transformer, &input_shape[axis]) else {
                return Ok(None);
            };
            rule_if!(is_pixel_replication(
                &self.plan_axis(scale as f32, len_in, len_in * scale),
                scale
            ));
        }

        lower_nearest_integer_upsample(model, node, &int_scales)
    }
}

/// A vector of one scale or size per axis, after `change` applies to those axes: a move permutes
/// it, an added axis gets 1, a removed axis must hold 1. `None` for other changes.
fn per_axis_values_follow(values: &Tensor, change: &AxisOp) -> TractResult<Option<Tensor>> {
    let one = tensor1(&[1i64]).cast_to_dt(values.datum_type())?.into_owned();
    let mut items: Vec<Tensor> =
        (0..values.len()).map(|i| values.nth(i)?.into_shape(&[1])).collect::<TractResult<_>>()?;
    match *change {
        AxisOp::Move(from, to) if from < items.len() && to < items.len() => {
            let item = items.remove(from);
            items.insert(to, item);
        }
        AxisOp::Add(at) if at <= items.len() => items.insert(at, one),
        AxisOp::Rm(at) if at < items.len() && items[at] == one => {
            items.remove(at);
        }
        _ => return Ok(None),
    }
    Tensor::stack_tensors(0, &items).map(Some)
}

/// Integer nearest upsample, one scale per input axis. Output axis `a` has
/// length `input[a] * scales[a]` and `out[.., i, ..] = in[.., i / scales[a], ..]`.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct NearestUpsample {
    pub scales: TVec<usize>,
}

impl Op for NearestUpsample {
    fn name(&self) -> StaticName {
        "NearestUpsample".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scales:{:?}", self.scales)])
    }

    op_as_typed_op!();
}

impl EvalOp for NearestUpsample {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        ensure!(input.rank() == self.scales.len());
        let out_shape: TVec<usize> =
            input.shape().iter().zip(self.scales.iter()).map(|(d, s)| d * s).collect();
        let fast = match input.datum_type() {
            DatumType::F32 => nearest_hw::<f32>(&input, &self.scales, &out_shape, double_row_f32)?,
            DatumType::F16 => nearest_hw::<f16>(&input, &self.scales, &out_shape, double_row_f16)?,
            _ => None,
        };
        if let Some(out) = fast {
            return Ok(tvec!(out.into_tvalue()));
        }
        dispatch_copy!(nearest_generic(input.datum_type())(&input, &self.scales, &out_shape))
    }
}

impl TypedOp for NearestUpsample {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].rank() == self.scales.len());
        let shape: TVec<TDim> =
            inputs[0].shape.iter().zip(self.scales.iter()).map(|(d, s)| d.clone() * *s).collect();
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    /// Any axis move or added axis, and removing an axis that is not upsampled: the scales
    /// follow the axes, input and output take the same change.
    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        rule_if!(!matches!(change, AxisOp::Reshape(..)));
        if let AxisOp::Rm(axis) = change {
            rule_if!(self.scales.get(*axis) == Some(&1));
        }
        let mut scales = self.scales.clone();
        rule_if!(change.change_shape_array(&mut scales, false).is_ok());
        let op = NearestUpsample { scales };
        Ok(Some(AxisChangeConsequence::new(model, node, Some(Box::new(op)), change)))
    }

    as_op!();
}

/// Writes a prefix of `w` pixels of `src` twice each to `dst`, returning its
/// length; the caller writes the rest.
type DoubleRow<T> = unsafe fn(src: *const T, dst: *mut T, w: usize) -> usize;

fn nearest_hw<T: Datum + Copy>(
    input: &Tensor,
    scales: &[usize],
    out_shape: &[usize],
    double_row: DoubleRow<T>,
) -> TractResult<Option<Tensor>> {
    if scales.len() < 2 || input.len() == 0 {
        return Ok(None);
    }
    if scales[..scales.len() - 2].iter().any(|&s| s != 1) {
        return Ok(None);
    }
    let sh = scales[scales.len() - 2];
    let sw = scales[scales.len() - 1];
    if sh == 1 && sw == 1 {
        return Ok(None);
    }
    if *input.strides().last().unwrap_or(&1) != 1 {
        return Ok(None);
    }
    let h = input.shape()[input.rank() - 2];
    let w = input.shape()[input.rank() - 1];
    let planes = input.len() / (h * w);
    let mut output = unsafe { Tensor::uninitialized::<T>(out_shape)? };
    unsafe {
        let ip = input.as_ptr::<T>()?;
        let op = output.as_ptr_mut::<T>()?;
        let ow = w * sw;
        for p in 0..planes {
            let src = ip.add(p * h * w);
            let dst = op.add(p * h * sh * ow);
            for y in 0..h {
                let srow = src.add(y * w);
                let drow = dst.add(y * sh * ow);
                expand_row(srow, drow, w, sw, double_row);
                for ry in 1..sh {
                    std::ptr::copy_nonoverlapping(drow, drow.add(ry * ow), ow);
                }
            }
        }
    }
    Ok(Some(output))
}

unsafe fn expand_row<T: Copy>(
    src: *const T,
    dst: *mut T,
    w: usize,
    sw: usize,
    double_row: DoubleRow<T>,
) {
    unsafe {
        if sw == 2 {
            for x in double_row(src, dst, w)..w {
                let v = *src.add(x);
                *dst.add(2 * x) = v;
                *dst.add(2 * x + 1) = v;
            }
            return;
        }
        for x in 0..w {
            let v = *src.add(x);
            for rx in 0..sw {
                *dst.add(x * sw + rx) = v;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn double_row_f32(src: *const f32, dst: *mut f32, w: usize) -> usize {
    use std::arch::aarch64::*;
    let mut x = 0;
    unsafe {
        while x + 4 <= w {
            let v = vld1q_f32(src.add(x));
            vst2q_f32(dst.add(2 * x), float32x4x2_t(v, v));
            x += 4;
        }
    }
    x
}

#[cfg(target_arch = "aarch64")]
unsafe fn double_row_f16(src: *const f16, dst: *mut f16, w: usize) -> usize {
    use std::arch::aarch64::*;
    let mut x = 0;
    unsafe {
        while x + 8 <= w {
            let v = vld1q_u16(src.add(x) as *const u16);
            vst2q_u16(dst.add(2 * x) as *mut u16, uint16x8x2_t(v, v));
            x += 8;
        }
    }
    x
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn double_row_f32(_src: *const f32, _dst: *mut f32, _w: usize) -> usize {
    0
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn double_row_f16(_src: *const f16, _dst: *mut f16, _w: usize) -> usize {
    0
}

fn nearest_generic<T: Datum + Copy>(
    input: &Tensor,
    scales: &[usize],
    out_shape: &[usize],
) -> TractResult<TVec<TValue>> {
    let plain = input.try_as_plain_ram()?;
    let src = plain.as_slice::<T>()?;
    let mut out = Vec::with_capacity(out_shape.iter().product());
    nearest_into(src, input.shape(), scales, &mut out);
    Ok(tvec!(tract_ndarray::ArrayD::from_shape_vec(out_shape, out)?.into_tensor().into_tvalue()))
}

/// Appends `src`, of row-major `shape`, upsampled by `scales` to `out`: each
/// innermost element is repeated, then each upsampled block of an outer axis is
/// copied whole.
fn nearest_into<T: Copy>(src: &[T], shape: &[usize], scales: &[usize], out: &mut Vec<T>) {
    if shape.is_empty() {
        out.extend_from_slice(src);
        return;
    }
    if shape.len() == 1 {
        let start = out.len();
        let Some(&first) = src.first() else { return };
        out.resize(start + src.len() * scales[0], first);
        for (dst, v) in out[start..].chunks_exact_mut(scales[0]).zip(src) {
            dst.fill(*v);
        }
        return;
    }
    let inner: usize = shape[1..].iter().product();
    if inner == 0 {
        return;
    }
    for block in src.chunks_exact(inner) {
        let start = out.len();
        nearest_into(block, &shape[1..], &scales[1..], out);
        let end = out.len();
        for _ in 1..scales[0] {
            out.extend_from_within(start..end);
        }
    }
}

/// An axis length to build a probe plan on. `HalfPixel`, `Asymmetric` and
/// `TfHalfPixelForNn` map coordinates without consulting the axis lengths, so a
/// symbolic axis can still be probed on a stand-in; the others cannot.
pub fn probe_length(coord_transformer: &CoordTransformer, len: &TDim) -> Option<usize> {
    len.to_usize().ok().or(match coord_transformer {
        CoordTransformer::HalfPixel
        | CoordTransformer::Asymmetric
        | CoordTransformer::TfHalfPixelForNn => Some(4),
        _ => None,
    })
}

/// Lowers a nearest-neighbour integer upsample to [`NearestUpsample`]. Shared
/// by the core and ONNX Resize declutters.
pub fn lower_nearest_integer_upsample(
    model: &TypedModel,
    node: &TypedNode,
    int_scales: &[usize],
) -> TractResult<Option<TypedModelPatch>> {
    let op = NearestUpsample { scales: int_scales.iter().cloned().collect() };
    TypedModelPatch::replace_single_op(model, node, &node.inputs[..1], op).map(Some)
}

/// Expands [`NearestUpsample`] into Reshape → MultiBroadcastTo → Reshape: each
/// upsampled axis is split into a size-1 axis, broadcast to its scale, then
/// merged back. For the targets that take a broadcast but have no upsample of
/// their own.
pub fn rewrite_nearest_upsample_to_broadcast(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _name: &str,
    op: &NearestUpsample,
) -> TractResult<Option<TypedModelPatch>> {
    let input_shape = &model.outlet_fact(node.inputs[0])?.shape;

    let mut patch = TypedModelPatch::default();
    let mut wire = patch.tap_model(model, node.inputs[0])?;

    let mut from_dims: TVec<TDim> = tvec![];
    let mut to_dims: TVec<TDim> = tvec![];
    let mut first_upsampled = None;

    for (i, &scale) in op.scales.iter().enumerate() {
        from_dims.push(input_shape[i].clone());
        to_dims.push(input_shape[i].clone());
        if scale > 1 {
            if first_upsampled.is_none() {
                first_upsampled = Some(i);
            }
            to_dims.push(1.into());
        }
    }

    let Some(first) = first_upsampled else { return Ok(None) };

    wire = patch.wire_node(
        format!("{}.reshape_pre", node.name),
        AxisOp::Reshape(first, from_dims[first..].into(), to_dims[first..].into()),
        &[wire],
    )?[0];

    let tiled_shape: TVec<TDim> = to_dims
        .iter()
        .zip(op.scales.iter().flat_map(|&s| if s > 1 { vec![1usize, s] } else { vec![1] }))
        .map(|(d, s)| d.clone() * s)
        .collect();

    wire = patch.wire_node(
        format!("{}.broadcast", node.name),
        MultiBroadcastTo { shape: tiled_shape.clone().into() },
        &[wire],
    )?[0];
    let mut final_dims: TVec<TDim> = tvec![];
    let mut idx = 0;
    for &scale in &op.scales {
        if scale > 1 {
            final_dims.push(tiled_shape[idx].clone() * tiled_shape[idx + 1].clone());
            idx += 2;
        } else {
            final_dims.push(tiled_shape[idx].clone());
            idx += 1;
        }
    }

    wire = patch.wire_node(
        format!("{}.reshape_post", node.name),
        AxisOp::Reshape(first, tiled_shape[first..].into(), final_dims[first..].into()),
        &[wire],
    )?[0];

    patch.shunt_outside(model, node.id.into(), wire)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_kernel_properties() {
        let a = -0.75f32;
        assert!((cubic_kernel(0.0, a) - 1.0).abs() < 1e-6);
        assert!(cubic_kernel(2.0, a).abs() < 1e-6);
        assert!(cubic_kernel(3.0, a).abs() < 1e-6);

        for t_int in 0..=100 {
            let t = t_int as f32 / 100.0;
            let sum = cubic_kernel(t + 1.0, a)
                + cubic_kernel(t, a)
                + cubic_kernel(1.0 - t, a)
                + cubic_kernel(2.0 - t, a);
            assert!((sum - 1.0).abs() < 1e-5, "kernel weights must sum to 1.0, got {sum} at t={t}");
        }
    }

    #[test]
    fn nearest_upsample_2x2_replicates_pixels() {
        let src = Tensor::from_shape(&[1, 1, 2, 2], &[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let op = NearestUpsample { scales: tvec![1, 1, 2, 2] };
        let out = op.eval(&EvalContext::out_of_plan(), tvec!(src.into_tvalue())).unwrap().remove(0);
        let v = out.to_plain_array_view::<f32>().unwrap();
        assert_eq!(v.shape(), &[1, 1, 4, 4]);
        assert_eq!(v[[0, 0, 0, 0]], 1.0);
        assert_eq!(v[[0, 0, 0, 1]], 1.0);
        assert_eq!(v[[0, 0, 1, 0]], 1.0);
        assert_eq!(v[[0, 0, 1, 1]], 1.0);
        assert_eq!(v[[0, 0, 2, 2]], 4.0);
        assert_eq!(v[[0, 0, 3, 3]], 4.0);
        assert_eq!(v[[0, 0, 0, 2]], 2.0);
        assert_eq!(v[[0, 0, 2, 0]], 3.0);
    }

    #[test]
    fn nearest_upsample_generic_replicates_every_axis() {
        let shape = [2usize, 3, 4];
        let scales = [3usize, 1, 2];
        let src: Vec<i32> = (0..24).collect();
        let input = Tensor::from_shape(&shape, &src).unwrap();
        let op = NearestUpsample { scales: scales.iter().copied().collect() };
        let out =
            op.eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue())).unwrap().remove(0);
        let v = out.to_plain_array_view::<i32>().unwrap();
        assert_eq!(v.shape(), &[6, 3, 8]);
        for ((a, b, c), x) in v.indexed_iter().map(|(ix, x)| ((ix[0], ix[1], ix[2]), *x)) {
            assert_eq!(x, ((a / 3) * 12 + b * 4 + c / 2) as i32);
        }
    }

    fn check_nearest_hw<T: Datum + Copy>(value: impl Fn(usize) -> T) {
        for w in [0usize, 1, 3, 4, 7, 8, 9, 17] {
            for (sh, sw) in [(1, 2), (2, 1), (2, 2), (3, 2), (2, 3)] {
                let shape = [1usize, 2, 3, w];
                let data: Vec<T> = (0..6 * w).map(&value).collect();
                let input = Tensor::from_shape(&shape, &data).unwrap();
                let op = NearestUpsample { scales: tvec![1, 1, sh, sw] };
                let out = op
                    .eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue()))
                    .unwrap()
                    .remove(0);
                let v = out.to_plain_array_view::<T>().unwrap();
                assert_eq!(v.shape(), &[1, 2, 3 * sh, w * sw]);
                for (ix, x) in v.indexed_iter() {
                    let expected = data[(ix[1] * 3 + ix[2] / sh) * w + ix[3] / sw];
                    assert_eq!(*x, expected, "w:{w} sh:{sh} sw:{sw} at {ix:?}");
                }
            }
        }
    }

    #[test]
    fn nearest_upsample_hw_f32() {
        check_nearest_hw(|i| i as f32);
    }

    #[test]
    fn nearest_upsample_hw_f16() {
        check_nearest_hw(|i| f16::from_f32(i as f32));
    }

    fn cubic_resize(input: Tensor, scales: &[f32]) -> Tensor {
        let scales = tract_ndarray::Array1::from(scales.to_vec()).into_tensor();
        let op = Resize {
            coord_transformer: CoordTransformer::HalfPixel,
            interpolator: Interpolator::Cubic,
            nearest: Nearest::Floor,
            optional_scales_input: Some(1),
            optional_sizes_input: None,
        };
        op.eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue(), scales.into_tvalue()))
            .unwrap()
            .remove(0)
            .into_tensor()
    }

    #[test]
    fn cubic_resize_1d_upsample() {
        let out = cubic_resize(tract_ndarray::arr1(&[0.0f32, 1.0, 2.0, 3.0]).into_tensor(), &[2.0]);
        let plain = out.try_as_plain_ram().unwrap();
        let output = plain.as_slice::<f32>().unwrap();
        assert_eq!(output.len(), 8);
        assert!((output[0] - (-0.10546875)).abs() < 1e-4, "got {}", output[0]);
    }

    #[test]
    fn cubic_resize_2d_upsample() {
        let out = cubic_resize(
            tract_ndarray::arr2(&[[1.0f32, 2.0], [3.0, 4.0]]).into_tensor(),
            &[2.0, 2.0],
        );
        assert_eq!(out.shape(), &[4, 4]);
    }

    fn replicates(coord_transformer: CoordTransformer, nearest: Nearest, scale: usize) -> bool {
        let op = Resize {
            coord_transformer,
            interpolator: Interpolator::Nearest,
            nearest,
            optional_scales_input: Some(1),
            optional_sizes_input: None,
        };
        is_pixel_replication(&op.plan_axis(scale as f32, 4, 4 * scale), scale)
    }

    fn nearest_indices(
        coord_transformer: CoordTransformer,
        nearest: Nearest,
        len_in: usize,
        len_out: usize,
    ) -> Vec<usize> {
        let op = Resize {
            coord_transformer,
            interpolator: Interpolator::Nearest,
            nearest,
            optional_scales_input: None,
            optional_sizes_input: Some(1),
        };
        let plan = op.plan_axis(len_out as f32 / len_in as f32, len_in, len_out);
        plan.indices
            .iter()
            .zip(&plan.weights)
            .filter(|(_, w)| **w == 1.0)
            .map(|(i, _)| *i)
            .collect()
    }

    #[test]
    fn nearest_from_sizes_keeps_exact_ties() {
        assert_eq!(
            nearest_indices(CoordTransformer::Asymmetric, Nearest::RoundPreferCeil, 7, 2),
            [0, 4]
        );
        assert_eq!(
            nearest_indices(CoordTransformer::HalfPixel, Nearest::RoundPreferCeil, 14, 1),
            [7]
        );
        assert_eq!(nearest_indices(CoordTransformer::Asymmetric, Nearest::Floor, 14, 2), [0, 7]);
        assert_eq!(nearest_indices(CoordTransformer::Asymmetric, Nearest::Floor, 224, 256)[8], 7);
    }

    #[test]
    fn only_some_nearest_modes_replicate_pixels() {
        assert!(replicates(CoordTransformer::Asymmetric, Nearest::Floor, 2));
        assert!(replicates(CoordTransformer::HalfPixel, Nearest::RoundPreferCeil, 2));
        assert!(replicates(CoordTransformer::HalfPixel, Nearest::RoundPreferCeil, 3));
        assert!(!replicates(CoordTransformer::HalfPixel, Nearest::Floor, 2));
        assert!(!replicates(CoordTransformer::Asymmetric, Nearest::RoundPreferCeil, 2));
    }

    #[test]
    fn channel_move_folds_into_nearest_upsample() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 5, 7, 3]))?;
        let nchw = model.wire_node("to_nchw", AxisOp::Move(3, 1), &[x])?;
        let up = model.wire_node("up", NearestUpsample { scales: tvec![1, 1, 2, 3] }, &nchw)?;
        let nhwc = model.wire_node("to_nhwc", AxisOp::Move(1, 3), &up)?;
        model.select_output_outlets(&nhwc)?;
        let input =
            Tensor::from_shape(&[1, 5, 7, 3], &(0..105).map(|i| i as f32).collect::<Vec<_>>())?;
        let reference = model.clone().into_runnable()?.run(tvec!(input.clone().into_tvalue()))?;
        let decluttered = model.into_decluttered()?;
        ensure!(!decluttered.nodes().iter().any(|n| n.op_is::<AxisOp>()), "{decluttered}");
        let scales: Vec<_> =
            decluttered.nodes().iter().filter_map(|n| n.op_as::<NearestUpsample>()).collect();
        ensure!(scales.len() == 1 && *scales[0].scales == [1, 2, 3, 1], "{decluttered}");
        let found = decluttered.into_runnable()?.run(tvec!(input.into_tvalue()))?;
        found[0].close_enough(&reference[0], Approximation::Exact)
    }

    #[test]
    fn channel_move_folds_into_resize() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 5, 6, 3]))?;
        let nchw = model.wire_node("to_nchw", AxisOp::Move(3, 1), &[x])?[0];
        let scales = model.add_const("scales", tensor1(&[1f32, 1.0, 2.0, 1.5]))?;
        let op = Resize {
            coord_transformer: CoordTransformer::HalfPixel,
            interpolator: Interpolator::Linear,
            nearest: Nearest::Floor,
            optional_scales_input: Some(1),
            optional_sizes_input: None,
        };
        let resized = model.wire_node("resize", op, &[nchw, scales])?;
        let nhwc = model.wire_node("to_nhwc", AxisOp::Move(1, 3), &resized)?;
        model.select_output_outlets(&nhwc)?;
        let input = Tensor::from_shape(
            &[1, 5, 6, 3],
            &(0..90).map(|i| (i % 11) as f32).collect::<Vec<_>>(),
        )?;
        let reference = model.clone().into_runnable()?.run(tvec!(input.clone().into_tvalue()))?;
        let decluttered = model.into_decluttered()?;
        ensure!(!decluttered.nodes().iter().any(|n| n.op_is::<AxisOp>()), "{decluttered}");
        let resize =
            decluttered.nodes().iter().find(|n| n.op_is::<Resize>()).context("no resize")?;
        let scales = decluttered.outlet_fact(resize.inputs[1])?.konst.clone().context("scales")?;
        ensure!(*scales == tensor1(&[1f32, 2.0, 1.5, 1.0]), "{decluttered}");
        let found = decluttered.into_runnable()?.run(tvec!(input.into_tvalue()))?;
        found[0].close_enough(&reference[0], Approximation::Close)
    }

    /// A fractional scale of a symbol is `floor(n * scale)`, the same truncation
    /// ONNX uses for a concrete length.
    #[test]
    fn symbolic_scale_matches_onnx_f32_floor() -> TractResult<()> {
        let scope = SymbolScope::default();
        let h = scope.sym("H");
        let scales = [0.4f32, 0.5, 0.8, 2.0, 0.26666668, 0.53333336];
        for scale in scales {
            let sym = scale_floor_dim(&h.to_dim(), scale)?;
            for n in
                [1usize, 2, 17, 45, 180, 320, 360, 512, 540, 640, 720, 960, 1080, 1280, 1920, 2048]
            {
                let values = SymbolValues::default().with(&h, n as i64);
                let got = sym.eval_to_i64(&values)? as usize;
                let expect = (n as f32 * scale) as usize;
                ensure!(got == expect, "n={n} scale={scale} symbolic {got} onnx {expect}");
            }
        }
        Ok(())
    }
}
