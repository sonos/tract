use super::conv::axis_tap_masks;
use super::conv::mostly_interior;
use super::conv::unpadded_planes_alias_with_min;
use super::im2col::Im2Col;
use crate::internal::*;
use crate::ops::array::Pad;
use crate::ops::array::PadMode;
use crate::ops::cnn::PaddingSpec;
use crate::ops::cnn::pools::PoolGeometry;
use crate::ops::cnn::pools::PoolSpec;
use crate::ops::matmul::ModePicker;
use crate::ops::matmul::pack::DynPackedExoticFact;
use std::fmt::{Debug, Display};
use std::ops::Range;
use tract_linalg::WeightType;
use tract_linalg::mmm::{MMMInputFormat, MMMInputValue, PackedMatrixStorage};
use tract_linalg::pack::{PackedFormat, PackingWriter};

/// The gather plan of a lazy im2col: value `(k, n)` is read at
/// `k_byte_offsets[k] + n_byte_offsets[n]` from the convolution input.
///
/// A padded convolution reads its unpadded input directly. `axis_tap_masks[ax][o]` then holds,
/// bit `t` set, the kernel taps whose coordinate along spatial axis `ax` lands inside the input
/// for output coordinate `o`, the output points `n` running row-major over those axes. A tap is
/// inside for a point when it is inside along every axis, and row `k` is tap `k % taps`. A tap
/// outside reads as zero and its offset is never dereferenced. An empty `axis_tap_masks` means
/// every tap of every point is inside, as for an unpadded input.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct LazyIm2colParams {
    pub packer: PackedFormat,
    pub n_byte_offsets: Vec<isize>,
    pub k_byte_offsets: Vec<isize>,
    pub taps: usize,
    pub axis_tap_masks: Vec<Vec<u64>>,
    /// Per spatial axis, the output coordinates whose every tap is inside along that axis.
    pub axis_interior: Vec<Range<usize>>,
}

impl LazyIm2colParams {
    /// Whether every tap of every point of `n_range` is inside the input, answered from the
    /// first point's coordinates when the range stays within one run of the last axis.
    fn interior(&self, n_range: Range<usize>) -> bool {
        let Some((last, outer)) = self.axis_tap_masks.split_last() else { return true };
        let mut rest = n_range.start / last.len();
        let first = n_range.start % last.len();
        for (axis, inside) in outer.iter().zip(&self.axis_interior).rev() {
            if !inside.contains(&(rest % axis.len())) {
                return false;
            }
            rest /= axis.len();
        }
        let inside = self.axis_interior.last().unwrap();
        inside.start <= first && first + n_range.len() <= inside.end
    }
}

/// The tap masks of output points `n_range`, one per point into `masks`, from the per-axis
/// masks of [`LazyIm2colParams::axis_tap_masks`]; whether one of the points misses a tap.
pub(crate) fn point_tap_masks(
    axis_tap_masks: &[Vec<u64>],
    taps: usize,
    n_range: Range<usize>,
    masks: &mut [u64],
) -> bool {
    let all = u64::MAX >> (64 - taps);
    let mut coords = [0usize; 8];
    let mut rest = n_range.start;
    for (ax, axis) in axis_tap_masks.iter().enumerate().rev() {
        coords[ax] = rest % axis.len();
        rest /= axis.len();
    }
    let mut border = false;
    for mask in masks.iter_mut().take(n_range.len()) {
        *mask = axis_tap_masks.iter().zip(&coords).fold(all, |m, (axis, &c)| m & axis[c]);
        border |= *mask != all;
        for (ax, axis) in axis_tap_masks.iter().enumerate().rev() {
            coords[ax] += 1;
            if coords[ax] < axis.len() {
                break;
            }
            coords[ax] = 0;
        }
    }
    border
}

impl MMMInputFormat for LazyIm2colParams {
    fn r(&self) -> usize {
        self.packer.r
    }

    fn precursor(&self) -> WeightType {
        self.packer.precursor()
    }

    fn prepare_tensor(&self, _t: &Tensor, _k_axis: usize, _mn_axis: usize) -> TractResult<Tensor> {
        bail!("Unexpected call to prepare_tensor on LazyIm2Col")
    }

    fn k_alignment(&self) -> usize {
        1
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        k * mn * self.packer.dt.size_of()
    }

    fn extract_at_mn_f16(
        &self,
        _data: &tract_linalg::mmm::EagerPackedInput,
        _mn: usize,
        _slice: &mut [f16],
    ) -> TractResult<()> {
        unimplemented!()
    }
    fn extract_at_mn_f32(
        &self,
        _data: &tract_linalg::mmm::EagerPackedInput,
        _mn: usize,
        _slice: &mut [f32],
    ) -> TractResult<()> {
        unimplemented!()
    }

    fn prepare_one_view(
        &self,
        _t: &TensorView,
        _k_axis: usize,
        _mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        bail!("Unexpected call to prepare_one_view on LazyIm2Col")
    }

    fn prepare_one(
        &self,
        _t: &Tensor,
        _k_axis: usize,
        _mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        bail!("Unexpected call to prepare_one on LazyIm2Col")
    }
}

impl Display for LazyIm2colParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LazyIm2Col")
    }
}

impl ExoticFact for LazyIm2colParams {
    fn buffer_sizes(&self) -> TVec<TDim> {
        tvec!(MMMInputFormat::mem_size(
            self,
            self.k_byte_offsets.len().to_dim(),
            self.n_byte_offsets.len().to_dim(),
        ))
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct LazyIm2Col {
    pub params: Arc<LazyIm2colParams>,
    /// Number of groups for grouped convolution (1 if ungrouped). The output is then a
    /// `[1, group]`-batched packed tensor; each group reads from a different slice of the
    /// input via a per-group offset of `g * ci_per_group * c_stride * size_of`.
    pub group: usize,
    /// Byte stride between consecutive groups in the input tensor's flat byte buffer.
    /// Equal to `ci_per_group * c_stride * size_of(input)`. Unused (0) when `group == 1`.
    pub group_stride_bytes: isize,
}

impl Op for LazyIm2Col {
    fn name(&self) -> StaticName {
        "LazyIm2col".into()
    }

    op_as_typed_op!();
}

impl EvalOp for LazyIm2Col {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let tensor = args_1!(inputs);
        let dt = tensor.datum_type();
        let mut values: TVec<Box<dyn MMMInputValue>> = TVec::with_capacity(self.group);
        let k_max = self.params.k_byte_offsets.iter().copied().max().unwrap_or(0);
        #[cfg(target_arch = "aarch64")]
        let prefetch = tract_linalg::arm64::cpu_kind() != tract_linalg::arm64::Kind::AppleM;
        #[cfg(not(target_arch = "aarch64"))]
        let prefetch = false;
        // Prefetching only pays when the input streams from beyond L2; smaller inputs are
        // already cache-resident and the per-panel hint costs more than the loads it saves.
        let prefetch = prefetch
            && tensor.len() * dt.size_of() > tract_linalg::cache::cache_info().l2_or_default();
        let mut prefetch_offsets = Vec::new();
        if prefetch {
            for &offset in &self.params.k_byte_offsets {
                if prefetch_offsets.last().is_none_or(|&last: &isize| (offset - last).abs() >= 64) {
                    prefetch_offsets.push(offset);
                }
            }
        }
        let r = self.params.packer.r;
        let step = (r > 1 && r <= self.params.n_byte_offsets.len())
            .then(|| {
                let offsets = &self.params.n_byte_offsets[..r];
                let step = offsets[1] - offsets[0];
                offsets.windows(2).all(|pair| pair[1] - pair[0] == step).then_some(step)
            })
            .flatten();
        let prefetch_panels = match (prefetch, step) {
            (true, Some(step)) => {
                let element = self.params.packer.dt.size_of() as isize;
                if step > element && step % element == 0 {
                    let span = (step * r as isize) as usize;
                    64usize.div_ceil(span).max(1)
                } else {
                    0
                }
            }
            _ => 0,
        };
        for g in 0..self.group {
            let group_offset_bytes = g as isize * self.group_stride_bytes;
            values.push(Box::new(LazyIm2colInput {
                tensor: tensor.clone(),
                im2col: self.params.clone(),
                k_max,
                prefetch_offsets: prefetch_offsets.clone(),
                prefetch_panels,
                group_offset_bytes,
            }));
        }
        let output = PackedMatrixStorage::new_batched(&[1, self.group], values).into_tensor(dt);
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for LazyIm2Col {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let exotic_fact = DynPackedExoticFact {
            k: self.params.k_byte_offsets.len().to_dim(),
            mn: self.params.n_byte_offsets.len().to_dim(),
            packers: vec![Box::new(self.params.packer.clone()) as Box<dyn MMMInputFormat>],
        };
        Ok(tvec!(inputs[0].datum_type.fact([1, self.group]).with_exotic_fact(exotic_fact)))
    }

    as_op!();
}

/// Lazy im2col for a single-batch float convolution with symbolic spatial dimensions.
///
/// Matrix packing candidates are fixed at preparation, and the actual spatial extent
/// selects one. Each state retains only its last resolved geometry.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub(super) struct DynamicLazyIm2Col {
    variants: Vec<(Im2Col, PackedFormat)>,
    mode_picker: ModePicker,
    geometry: PoolGeometry,
    alias_min_channels: usize,
}

#[derive(Debug, Clone)]
struct ResolvedLazyIm2Col {
    pad: Option<Pad>,
    op: LazyIm2Col,
}

#[derive(Debug, Clone, Default)]
struct DynamicLazyIm2ColState {
    last: Option<(Vec<usize>, usize, Option<ResolvedLazyIm2Col>)>,
}

impl DynamicLazyIm2Col {
    pub(super) fn new(
        variants: Vec<(Im2Col, PackedFormat)>,
        mode_picker: ModePicker,
        geometry: PoolGeometry,
        alias_min_channels: usize,
    ) -> Self {
        Self { variants, mode_picker, geometry, alias_min_channels }
    }

    fn mode(&self, shape: &[usize]) -> TractResult<usize> {
        let output = self.variants[0].0.pool_spec.output_shape(shape)?;
        self.mode_picker.pick(output.hw_dims().iter().product())
    }

    fn resolve(&self, shape: &[usize], mode: usize) -> TractResult<Option<ResolvedLazyIm2Col>> {
        let (eager, packer) = &self.variants[mode];
        let pool = &eager.pool_spec;
        let output = pool.output_shape(shape)?;
        ensure!(output.n().unwrap_or(&1) == &1);
        if shape.contains(&0) || output.shape.contains(&0) {
            return Ok(None);
        }
        let dt = packer.dt;
        let mut geo = self.geometry.to_concrete(shape)?.into_owned();
        let taps = geo.patch.standard_layout_data_field.len();
        let r = packer.r;
        ensure!((1..=64).contains(&taps) && (1..=64).contains(&r));
        let aliasing =
            !cfg!(any(target_arch = "x86", target_arch = "x86_64", target_vendor = "apple"))
                && geo.patch.spec.strides.iter().all(|&s| s == 1)
                && unpadded_planes_alias_with_min(
                    &tract_linalg::cache::cache_info(),
                    geo.input_shape.c_stride() * dt.size_of(),
                    pool.input_channels,
                    self.alias_min_channels,
                );
        let masks = if geo.patch.padded && !aliasing {
            let masks = axis_tap_masks(&geo.patch);
            Some(masks).filter(|masks| mostly_interior(masks, taps, r))
        } else {
            None
        };
        let mut pad = None;
        if geo.patch.padded && masks.is_none() {
            let padding = pool.computed_padding(geo.input_shape.hw_dims());
            let mut pads = vec![(0, 0); shape.len()];
            for (ix, ax) in padding.iter().enumerate() {
                pads[geo.input_shape.h_axis() + ix] = (ax.pad_before, ax.pad_after);
            }
            let padded_shape: TVec<usize> =
                shape.iter().zip(&pads).map(|(&d, &(a, b))| d + a + b).collect();
            pad = Some(Pad {
                mode: PadMode::Constant(Tensor::zero_scalar_dt(dt)?.into_arc_tensor()),
                pads,
            });
            let valid = PoolSpec { padding: PaddingSpec::Valid, ..pool.clone() };
            let padded_dims: TVec<TDim> = padded_shape.iter().map(|d| d.to_dim()).collect();
            geo = valid.compute_geo(&padded_dims)?.to_concrete(&padded_shape)?.into_owned();
        }
        ensure!(geo.output_shape.shape == output.shape);

        let size_of_b = dt.size_of() as isize;
        let c_stride = geo.input_shape.c_stride();
        let n_byte_offsets: Vec<isize> =
            geo.patch.centers_offsets().into_iter().map(|x| x * size_of_b).collect();
        let k_byte_offsets: Vec<isize> = (0..pool.input_channels)
            .flat_map(|ici| {
                geo.patch
                    .standard_layout_data_field
                    .iter()
                    .map(move |x| (x + (ici * c_stride) as isize) * size_of_b)
            })
            .collect();
        ensure!(n_byte_offsets.len() == output.hw_dims().iter().product::<usize>());
        ensure!(k_byte_offsets.len() == pool.input_channels * taps);
        let axis_tap_masks = masks.unwrap_or_default();
        let all = u64::MAX >> (64 - taps);
        let axis_interior = axis_tap_masks
            .iter()
            .map(|axis| {
                let start = axis.iter().position(|m| *m == all).unwrap_or(axis.len());
                let end = axis.iter().rposition(|m| *m == all).map_or(start, |e| e + 1);
                start..end.max(start)
            })
            .collect();
        let params = LazyIm2colParams {
            packer: packer.clone(),
            n_byte_offsets,
            k_byte_offsets,
            taps,
            axis_tap_masks,
            axis_interior,
        };
        Ok(Some(ResolvedLazyIm2Col {
            pad,
            op: LazyIm2Col { params: Arc::new(params), group: 1, group_stride_bytes: 0 },
        }))
    }

    fn eval_resolved(
        &self,
        ctx: &EvalContext,
        mut inputs: TVec<TValue>,
        mode: usize,
        resolved: Option<&ResolvedLazyIm2Col>,
    ) -> TractResult<TVec<TValue>> {
        if let Some(resolved) = resolved {
            if let Some(pad) = &resolved.pad {
                inputs = pad.eval(ctx, inputs)?;
            }
            resolved.op.eval(ctx, inputs)
        } else {
            self.variants[mode].0.eval(ctx, inputs)
        }
    }

    fn check_input(&self, inputs: &[TValue]) -> TractResult<()> {
        ensure!(inputs.len() == 1);
        ensure!(inputs[0].datum_type() == self.variants[0].1.dt && inputs[0].is_plain_ram());
        Ok(())
    }
}

impl Op for DynamicLazyIm2Col {
    fn name(&self) -> StaticName {
        "DynamicLazyIm2col".into()
    }

    op_as_typed_op!();
}

impl EvalOp for DynamicLazyIm2Col {
    op_out_of_plan!();

    fn state(&self, _ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(DynamicLazyIm2ColState::default())))
    }

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.check_input(&inputs)?;
        let mode = self.mode(inputs[0].shape())?;
        let resolved = self.resolve(inputs[0].shape(), mode)?;
        self.eval_resolved(ctx, inputs, mode, resolved.as_ref())
    }
}

impl OpState for DynamicLazyIm2ColState {
    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let op = op.downcast_ref::<DynamicLazyIm2Col>().context("DynamicLazyIm2col state")?;
        op.check_input(&inputs)?;
        let shape = inputs[0].shape();
        if !self.last.as_ref().is_some_and(|(key, _, _)| key.as_slice() == shape) {
            let mode = op.mode(shape)?;
            self.last = Some((shape.to_vec(), mode, op.resolve(shape, mode)?));
        }
        let (_, mode, resolved) = self.last.as_ref().unwrap();
        op.eval_resolved(ctx, inputs, *mode, resolved.as_ref())
    }

    fn reset_lanes(&mut self, _lanes: &[LaneId]) -> TractResult<()> {
        Ok(())
    }
}

impl TypedOp for DynamicLazyIm2Col {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1 && inputs[0].datum_type == self.variants[0].1.dt);
        let pool = &self.variants[0].0.pool_spec;
        let output = pool.output_shape(&inputs[0].shape)?;
        ensure!(output.n().is_none_or(|n| n.is_one()));
        let k = pool.input_channels * pool.kernel_shape.iter().product::<usize>();
        let mn = output.hw_dims().iter().cloned().product::<TDim>();
        let exotic_fact = DynPackedExoticFact {
            k: k.to_dim(),
            mn,
            packers: self
                .variants
                .iter()
                .map(|(_, packer)| Box::new(packer.clone()) as Box<dyn MMMInputFormat>)
                .collect(),
        };
        Ok(tvec!(inputs[0].datum_type.fact([1, 1]).with_exotic_fact(exotic_fact)))
    }

    as_op!();
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LazyIm2colInput {
    tensor: TValue,
    im2col: Arc<LazyIm2colParams>,
    /// The largest of `im2col.k_byte_offsets`.
    k_max: isize,
    /// A subset of `im2col.k_byte_offsets`, one offset per cache line of the input rows read
    /// by a panel, in row order.
    prefetch_offsets: Vec<isize>,
    /// Number of panels ahead to prefetch the input rows read by a strided panel gather, zero
    /// when panelling consecutive points or prefetch is off.
    prefetch_panels: usize,
    /// Per-group base byte offset added to every gather. For group g this is
    /// `g * ci_per_group * c_stride * size_of(input)`. Zero for ungrouped convs.
    group_offset_bytes: isize,
}

impl Display for LazyIm2colInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl Hash for LazyIm2colInput {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        (self.tensor.as_bytes(), &self.im2col, self.group_offset_bytes).hash(state);
    }
}

unsafe impl Send for LazyIm2colInput {}
unsafe impl Sync for LazyIm2colInput {}

impl LazyIm2colInput {
    /// Whether the points of `n_range` are read from consecutive elements of the input.
    fn is_run<T>(&self, n_range: &Range<isize>) -> bool {
        self.run_step(n_range) == Some(size_of::<T>() as isize)
    }

    /// The byte step between the points of `n_range`, when it is the same all along.
    fn run_step(&self, n_range: &Range<isize>) -> Option<isize> {
        let offsets = &self.im2col.n_byte_offsets[n_range.start as usize..n_range.end as usize];
        let step = offsets.get(1)? - offsets[0];
        offsets.windows(2).all(|pair| pair[1] - pair[0] == step).then_some(step)
    }

    /// Whether `len` bytes read from point `n` at the farthest row stay inside the input.
    fn fits(&self, n: isize, len: usize) -> bool {
        let start = self.group_offset_bytes + self.im2col.n_byte_offsets[n as usize] + self.k_max;
        start >= 0 && start as usize + len <= self.tensor.len() * self.tensor.datum_type().size_of()
    }

    /// The gather of `R` consecutive elements, one vector load per row. Every byte offset is a
    /// multiple of `size_of::<T>()`, so each row is `T`-aligned and read as a slice of the input:
    /// an unaligned read would be assembled from single bytes on targets without fast
    /// misaligned access (riscv64gc).
    fn input_run<T: Datum + Copy, const R: usize>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let ptr = ptr.wrapping_offset(self.im2col.n_byte_offsets[n as usize]);
            let k_range = k_range.start as usize..k_range.end as usize;
            for k_offset in &self.im2col.k_byte_offsets[k_range] {
                let row = ptr.wrapping_offset(*k_offset) as *const T;
                writer.write_slice(std::slice::from_raw_parts(row, R));
            }
        }
    }

    /// The gather of 8 points of 16-bit values two elements apart: each row is the even half
    /// of 16 consecutive elements. The caller checks the last, odd element of the farthest row
    /// stays inside the input.
    fn input_run_2_x16<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let ptr = ptr.wrapping_offset(self.im2col.n_byte_offsets[n as usize]);
            let k_range = k_range.start as usize..k_range.end as usize;
            let offsets = &self.im2col.k_byte_offsets[k_range];
            let (chunks, rest) = offsets.as_chunks::<4>();
            for chunk in chunks {
                let rows = [
                    tract_linalg::pack::even_8_of_16_x16(
                        ptr.wrapping_offset(chunk[0]) as *const u16
                    ),
                    tract_linalg::pack::even_8_of_16_x16(
                        ptr.wrapping_offset(chunk[1]) as *const u16
                    ),
                    tract_linalg::pack::even_8_of_16_x16(
                        ptr.wrapping_offset(chunk[2]) as *const u16
                    ),
                    tract_linalg::pack::even_8_of_16_x16(
                        ptr.wrapping_offset(chunk[3]) as *const u16
                    ),
                ];
                for row in &rows {
                    writer.write_slice(&*(row.as_ptr() as *const [T; 8]));
                }
            }
            for k_offset in rest {
                let row = tract_linalg::pack::even_8_of_16_x16(
                    ptr.wrapping_offset(*k_offset) as *const u16
                );
                writer.write_slice(&*(row.as_ptr() as *const [T; 8]));
            }
        }
    }

    /// Prefetch the input rows read by the panel starting at point `mn_start`, when it is a
    /// full interior panel whose every row address is inside the input.
    fn prefetch_panel(&self, mn_start: usize) {
        let r = self.im2col.packer.r;
        let Some(mn_end) = mn_start.checked_add(r) else { return };
        if mn_end > self.im2col.n_byte_offsets.len() {
            return;
        }
        if !self.im2col.axis_tap_masks.is_empty() && !self.im2col.interior(mn_start..mn_end) {
            return;
        }
        if !self.fits(mn_start as isize, 2) {
            return;
        }
        let base_offset = self.group_offset_bytes + self.im2col.n_byte_offsets[mn_start];
        unsafe {
            let base = self.tensor.as_ptr_unchecked::<u8>().wrapping_offset(base_offset);
            for &offset in &self.prefetch_offsets {
                tract_linalg::pack::prefetch_l1(base.wrapping_offset(offset));
            }
        }
    }

    fn input_8n<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        let k_byte_offsets = self.im2col.k_byte_offsets.as_ptr();
        let n_byte_offsets = self.im2col.n_byte_offsets.as_ptr();
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let o1 = *n_byte_offsets.offset(n);
            let o2 = *n_byte_offsets.offset(n + 1);
            let o3 = *n_byte_offsets.offset(n + 2);
            let o4 = *n_byte_offsets.offset(n + 3);
            let o5 = *n_byte_offsets.offset(n + 4);
            let o6 = *n_byte_offsets.offset(n + 5);
            let o7 = *n_byte_offsets.offset(n + 6);
            let o8 = *n_byte_offsets.offset(n + 7);
            for k in k_range.start..k_range.end {
                let ptr = ptr.wrapping_offset(*k_byte_offsets.offset(k));
                let v1 = *(ptr.wrapping_offset(o1) as *const T);
                let v2 = *(ptr.wrapping_offset(o2) as *const T);
                let v3 = *(ptr.wrapping_offset(o3) as *const T);
                let v4 = *(ptr.wrapping_offset(o4) as *const T);
                let v5 = *(ptr.wrapping_offset(o5) as *const T);
                let v6 = *(ptr.wrapping_offset(o6) as *const T);
                let v7 = *(ptr.wrapping_offset(o7) as *const T);
                let v8 = *(ptr.wrapping_offset(o8) as *const T);
                writer.write(v1);
                writer.write(v2);
                writer.write(v3);
                writer.write(v4);
                writer.write(v5);
                writer.write(v6);
                writer.write(v7);
                writer.write(v8);
            }
        }
    }

    fn input_6n<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let k_byte_offsets = self.im2col.k_byte_offsets.as_ptr();
            let n_byte_offsets = self.im2col.n_byte_offsets.as_ptr();
            let o1 = *n_byte_offsets.offset(n);
            let o2 = *n_byte_offsets.offset(n + 1);
            let o3 = *n_byte_offsets.offset(n + 2);
            let o4 = *n_byte_offsets.offset(n + 3);
            let o5 = *n_byte_offsets.offset(n + 4);
            let o6 = *n_byte_offsets.offset(n + 5);
            for k in k_range.start..k_range.end {
                let ptr = ptr.wrapping_offset(*k_byte_offsets.offset(k));
                let v1 = *(ptr.wrapping_offset(o1) as *const T);
                let v2 = *(ptr.wrapping_offset(o2) as *const T);
                let v3 = *(ptr.wrapping_offset(o3) as *const T);
                let v4 = *(ptr.wrapping_offset(o4) as *const T);
                let v5 = *(ptr.wrapping_offset(o5) as *const T);
                let v6 = *(ptr.wrapping_offset(o6) as *const T);
                writer.write(v1);
                writer.write(v2);
                writer.write(v3);
                writer.write(v4);
                writer.write(v5);
                writer.write(v6);
            }
        }
    }

    fn input_4n<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let k_byte_offsets = self.im2col.k_byte_offsets.as_ptr();
            let n_byte_offsets = self.im2col.n_byte_offsets.as_ptr();
            let o1 = *n_byte_offsets.offset(n);
            let o2 = *n_byte_offsets.offset(n + 1);
            let o3 = *n_byte_offsets.offset(n + 2);
            let o4 = *n_byte_offsets.offset(n + 3);
            for k in k_range.start..k_range.end {
                let ptr = ptr.wrapping_offset(*k_byte_offsets.offset(k));
                let v1 = *(ptr.wrapping_offset(o1) as *const T);
                let v2 = *(ptr.wrapping_offset(o2) as *const T);
                let v3 = *(ptr.wrapping_offset(o3) as *const T);
                let v4 = *(ptr.wrapping_offset(o4) as *const T);
                writer.write(v1);
                writer.write(v2);
                writer.write(v3);
                writer.write(v4);
            }
        }
    }

    fn input_2n<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n: isize,
    ) {
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let k_byte_offsets = self.im2col.k_byte_offsets.as_ptr();
            let n_byte_offsets = self.im2col.n_byte_offsets.as_ptr();
            let o1 = *n_byte_offsets.offset(n);
            let o2 = *n_byte_offsets.offset(n + 1);
            for k in k_range.start..k_range.end {
                let ptr = ptr.wrapping_offset(*k_byte_offsets.offset(k));
                let v1 = *(ptr.wrapping_offset(o1) as *const T);
                let v2 = *(ptr.wrapping_offset(o2) as *const T);
                writer.write(v1);
                writer.write(v2);
            }
        }
    }

    fn write<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: std::ops::Range<isize>,
        mn_range: std::ops::Range<isize>,
    ) {
        let mn_end = mn_range.end.min(self.im2col.n_byte_offsets.len() as isize);
        let n_range = mn_range.start..mn_end;
        if !self.im2col.axis_tap_masks.is_empty()
            && !self.im2col.interior(n_range.start as usize..n_range.end as usize)
        {
            let mut masks = [0u64; 64];
            let masks = &mut masks[..n_range.len()];
            let points = n_range.start as usize..n_range.end as usize;
            if point_tap_masks(&self.im2col.axis_tap_masks, self.im2col.taps, points, masks) {
                return self.input_checked(writer, k_range, n_range, masks);
            }
        }
        if size_of::<T>() == 2
            && n_range.len() == 8
            && self.run_step(&n_range) == Some(4)
            && self.fits(n_range.start, 32)
        {
            return self.input_run_2_x16(writer, k_range, n_range.start);
        }
        if self.is_run::<T>(&n_range) {
            match n_range.len() {
                4 => return self.input_run::<T, 4>(writer, k_range, n_range.start),
                6 => return self.input_run::<T, 6>(writer, k_range, n_range.start),
                8 => return self.input_run::<T, 8>(writer, k_range, n_range.start),
                16 => return self.input_run::<T, 16>(writer, k_range, n_range.start),
                _ => (),
            }
        }
        match n_range.len() {
            8 => return self.input_8n(writer, k_range, n_range.start),
            6 => return self.input_6n(writer, k_range, n_range.start),
            4 => return self.input_4n(writer, k_range, n_range.start),
            2 => return self.input_2n(writer, k_range, n_range.start),
            _ => (),
        }
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            let k_byte_offsets = self.im2col.k_byte_offsets.as_ptr();
            let n_byte_offsets = self.im2col.n_byte_offsets.as_ptr();
            for k in k_range.start..k_range.end {
                let ptr = ptr.wrapping_offset(*k_byte_offsets.offset(k));
                let mut n = n_range.start;
                while n + 8 <= n_range.end {
                    let o1 = *n_byte_offsets.offset(n);
                    let o2 = *n_byte_offsets.offset(n + 1);
                    let o3 = *n_byte_offsets.offset(n + 2);
                    let o4 = *n_byte_offsets.offset(n + 3);
                    let o5 = *n_byte_offsets.offset(n + 4);
                    let o6 = *n_byte_offsets.offset(n + 5);
                    let o7 = *n_byte_offsets.offset(n + 6);
                    let o8 = *n_byte_offsets.offset(n + 7);
                    let v1 = *(ptr.wrapping_offset(o1) as *const T);
                    let v2 = *(ptr.wrapping_offset(o2) as *const T);
                    let v3 = *(ptr.wrapping_offset(o3) as *const T);
                    let v4 = *(ptr.wrapping_offset(o4) as *const T);
                    let v5 = *(ptr.wrapping_offset(o5) as *const T);
                    let v6 = *(ptr.wrapping_offset(o6) as *const T);
                    let v7 = *(ptr.wrapping_offset(o7) as *const T);
                    let v8 = *(ptr.wrapping_offset(o8) as *const T);
                    writer.write(v1);
                    writer.write(v2);
                    writer.write(v3);
                    writer.write(v4);
                    writer.write(v5);
                    writer.write(v6);
                    writer.write(v7);
                    writer.write(v8);
                    n += 8;
                }
                while n + 6 <= n_range.end {
                    let o1 = *n_byte_offsets.offset(n);
                    let o2 = *n_byte_offsets.offset(n + 1);
                    let o3 = *n_byte_offsets.offset(n + 2);
                    let o4 = *n_byte_offsets.offset(n + 3);
                    let o5 = *n_byte_offsets.offset(n + 4);
                    let o6 = *n_byte_offsets.offset(n + 5);
                    let v1 = *(ptr.wrapping_offset(o1) as *const T);
                    let v2 = *(ptr.wrapping_offset(o2) as *const T);
                    let v3 = *(ptr.wrapping_offset(o3) as *const T);
                    let v4 = *(ptr.wrapping_offset(o4) as *const T);
                    let v5 = *(ptr.wrapping_offset(o5) as *const T);
                    let v6 = *(ptr.wrapping_offset(o6) as *const T);
                    writer.write(v1);
                    writer.write(v2);
                    writer.write(v3);
                    writer.write(v4);
                    writer.write(v5);
                    writer.write(v6);
                    n += 6;
                }
                while n + 4 <= n_range.end {
                    let o1 = *n_byte_offsets.offset(n);
                    let o2 = *n_byte_offsets.offset(n + 1);
                    let o3 = *n_byte_offsets.offset(n + 2);
                    let o4 = *n_byte_offsets.offset(n + 3);
                    let v1 = *(ptr.wrapping_offset(o1) as *const T);
                    let v2 = *(ptr.wrapping_offset(o2) as *const T);
                    let v3 = *(ptr.wrapping_offset(o3) as *const T);
                    let v4 = *(ptr.wrapping_offset(o4) as *const T);
                    writer.write(v1);
                    writer.write(v2);
                    writer.write(v3);
                    writer.write(v4);
                    n += 4;
                }
                while n < n_range.end {
                    let o1 = *n_byte_offsets.offset(n);
                    let v1 = *(ptr.wrapping_offset(o1) as *const T);
                    writer.write(v1);
                    n += 1;
                }
            }
        }
    }
}

impl LazyIm2colInput {
    /// The gather of a border panel: a tap outside the input writes zero. Most taps of a border
    /// panel are inside the input for all of its points, so each tap's points are summed up
    /// once and a fully inside tap row gathers without a per-element check.
    fn input_checked<T: Datum + Copy>(
        &self,
        writer: &mut impl PackingWriter<T>,
        k_range: Range<isize>,
        n_range: Range<isize>,
        masks: &[u64],
    ) {
        let taps = self.im2col.taps;
        let n_offsets = &self.im2col.n_byte_offsets[n_range.start as usize..n_range.end as usize];
        let mut tap_inside = [true; 64];
        for (t, inside) in tap_inside.iter_mut().enumerate().take(taps) {
            *inside = masks.iter().all(|m| m & (1 << t) != 0);
        }
        unsafe {
            let ptr = self.tensor.as_ptr_unchecked::<u8>().offset(self.group_offset_bytes);
            for k in k_range {
                let t = k as usize % taps;
                let ptr =
                    ptr.wrapping_offset(*self.im2col.k_byte_offsets.get_unchecked(k as usize));
                if tap_inside[t] {
                    let (chunks, rest) = n_offsets.as_chunks::<8>();
                    for chunk in chunks {
                        let v: [T; 8] =
                            std::array::from_fn(|i| *(ptr.wrapping_offset(chunk[i]) as *const T));
                        for v in v {
                            writer.write(v);
                        }
                    }
                    for offset in rest {
                        writer.write(*(ptr.wrapping_offset(*offset) as *const T));
                    }
                } else {
                    // An outside lane reads the zero below instead of its own address, so the
                    // row keeps the branchless gather.
                    let bit = 1u64 << t;
                    let zero = T::default();
                    let zero = &zero as *const T;
                    let at = |i: usize| {
                        if masks[i] & bit != 0 {
                            ptr.wrapping_offset(n_offsets[i]) as *const T
                        } else {
                            zero
                        }
                    };
                    let mut i = 0;
                    while i + 8 <= n_offsets.len() {
                        let v: [T; 8] = std::array::from_fn(|j| *at(i + j));
                        for v in v {
                            writer.write(v);
                        }
                        i += 8;
                    }
                    while i < n_offsets.len() {
                        writer.write(*at(i));
                        i += 1;
                    }
                }
            }
        }
    }
}

impl MMMInputValue for LazyIm2colInput {
    fn scratch_panel_buffer_layout(&self) -> Option<std::alloc::Layout> {
        let k = self.im2col.k_byte_offsets.len();
        Some(self.im2col.packer.single_panel_layout(k, self.tensor.datum_type().size_of()))
    }

    fn panel_bytes(&self, i: usize, buffer: Option<*mut u8>) -> TractResult<*const u8> {
        Ok(dispatch_copy!(Self::do_panel(self.tensor.datum_type())(self, i, buffer)))
    }

    fn k(&self) -> usize {
        self.im2col.k_byte_offsets.len()
    }

    fn mn(&self) -> usize {
        self.im2col.n_byte_offsets.len()
    }

    fn format(&self) -> &dyn MMMInputFormat {
        &*self.im2col
    }

    fn exotic_fact(&self) -> &dyn ExoticFact {
        &*self.im2col
    }
    fn extract_at_mn_f16(&self, _mn: usize, _slice: &mut [f16]) -> TractResult<()> {
        unimplemented!()
    }
    fn extract_at_mn_f32(&self, _mn: usize, _slice: &mut [f32]) -> TractResult<()> {
        unimplemented!()
    }
}

impl LazyIm2colInput {
    fn do_panel<T: Datum + Copy>(&self, i: usize, buffer: Option<*mut u8>) -> *const u8 {
        let r = self.im2col.packer.r;
        let mn_start = i * r;
        let mn_end = (mn_start + self.im2col.packer.r).min(self.im2col.n_byte_offsets.len());
        let k = self.im2col.k_byte_offsets.len();
        let mn_range = mn_start as isize..mn_end as isize;
        let k_range = 0..k as isize;
        let packed = buffer.unwrap();
        if self.prefetch_panels > 0 {
            let target = mn_start + self.prefetch_panels * r;
            if target + r <= self.im2col.n_byte_offsets.len() {
                self.prefetch_panel(target);
            }
        }
        // SAFETY: `packed` is the scratch panel sized by `scratch_panel_buffer_layout`, one
        // panel of the packer for this `k`.
        if mn_range.len() == r && mn_start.is_multiple_of(r) {
            let mut writer =
                unsafe { self.im2col.packer.write_single_panel_with_k_outer(packed as *mut T) };
            self.write(&mut writer, k_range, mn_range);
        } else {
            let mut writer = unsafe {
                self.im2col.packer.write_with_k_outer(
                    packed as *mut T,
                    k_range.len(),
                    mn_range.len(),
                )
            };
            self.write(&mut writer, k_range, mn_range);
        }
        packed
    }
}
