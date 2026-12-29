use crate::internal::*;
use crate::ops::cnn::Patch;
use crate::ops::cnn::patches::ZoneScanner;
use crate::ops::cnn::pools::PoolGeometry;
use crate::ops::nn::DataShape;
use crate::ops::nn::SymDataShape;
use num_traits::Zero;

/// Largest zone `process_zone_any` hands to the vectorised kernel; 9x9 is 81 taps and 11x11
/// is 121. The taps live in stack arrays of this size, two per call.
const MAX_VECTORISED_TAPS: usize = 128;

crate::declare_knob!(
    global TRACT_DISABLE_DEPTHWISE_PLANE,
    bool,
    false,
    "Disable the x86 whole-plane f32 depthwise kernel, falling back to the zone walk."
);

/// Depthwise convolution: one kernel per channel, as many output channels as input ones. The
/// geometry is resolved against the input shape at eval when it is symbolic.
#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct DepthWise {
    geometry: PoolGeometry,
}

struct Resolved<'a> {
    patch: &'a Patch,
    input_shape: &'a DataShape,
    output_shape: &'a DataShape,
}

impl Op for DepthWise {
    fn name(&self) -> StaticName {
        "DepthWiseConv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let info = vec![format!("{:?}", self.geometry)];
        #[cfg(target_arch = "aarch64")]
        if depthwise9_enabled()
            && tract_linalg::multithread::current_executor_threads() == 1
            && let crate::ops::cnn::pools::PoolGeometry::Concrete(geo) = &self.geometry
            && !geo.input_shape.fmt.c_is_last()
            && geo.input_shape.n().copied().unwrap_or(1) == 1
            && matches!(geo.input_shape.hw_dims(), [h, w]
                if h == w && super::ocr_depthwise9::supports(*geo.input_shape.c(), *h))
            && geo.input_shape.shape == geo.output_shape.shape
            && geo.patch.spec.kernel_shape.as_slice() == [9, 9]
            && geo.patch.spec.strides.as_slice() == [1, 1]
            && geo.patch.spec.dilations.as_slice() == [1, 1]
            && geo.patch.pad_before.as_slice() == [4, 4]
            && geo.patch.pad_after.as_slice() == [4, 4]
        {
            return Ok(
                [info, vec!["NEON FP32 planar 9x9 candidate (single thread)".into()]].concat()
            );
        }
        #[cfg(target_arch = "aarch64")]
        if depthwise7_enabled()
            && tract_linalg::multithread::current_executor_threads() == 1
            && let crate::ops::cnn::pools::PoolGeometry::Concrete(geo) = &self.geometry
            && !geo.input_shape.fmt.c_is_last()
            && geo.input_shape.n().copied().unwrap_or(1) == 1
            && matches!(geo.input_shape.hw_dims(), [h, w]
                if h == w && crate::optim::cnn_layout::supports_planar7(*geo.input_shape.c(), *h))
            && geo.input_shape.shape == geo.output_shape.shape
            && geo.patch.spec.kernel_shape.as_slice() == [7, 7]
            && geo.patch.spec.strides.as_slice() == [1, 1]
            && geo.patch.spec.dilations.as_slice() == [1, 1]
            && geo.patch.pad_before.as_slice() == [3, 3]
            && geo.patch.pad_after.as_slice() == [3, 3]
        {
            return Ok(
                [info, vec!["NEON FP32 planar 7x7 candidate (single thread)".into()]].concat()
            );
        }
        Ok(info)
    }

    fn validation(&self) -> Validation {
        Validation::Rounding
    }

    op_as_typed_op!();
}

#[cfg(any(test, target_arch = "aarch64"))]
fn planar_neon_enabled(setting: Option<bool>, has_neon: bool) -> bool {
    has_neon && setting != Some(false)
}

#[cfg(target_arch = "aarch64")]
crate::declare_knob!(
    global TRACT_ENABLE_OCR_DEPTHWISE9_NEON,
    Option<bool>,
    None,
    "Use the guarded single-thread FP32 9x9 planar depthwise kernel on AArch64 NEON."
);

#[cfg(target_arch = "aarch64")]
pub(crate) fn depthwise9_enabled() -> bool {
    planar_neon_enabled(
        TRACT_ENABLE_OCR_DEPTHWISE9_NEON.get(),
        std::arch::is_aarch64_feature_detected!("neon"),
    )
}

#[cfg(target_arch = "aarch64")]
crate::declare_knob!(
    global TRACT_ENABLE_OCR_DEPTHWISE7_NEON,
    Option<bool>,
    None,
    "Use the guarded single-thread FP32 7x7 planar depthwise kernel on AArch64 NEON."
);

#[cfg(target_arch = "aarch64")]
pub(crate) fn depthwise7_enabled() -> bool {
    planar_neon_enabled(
        TRACT_ENABLE_OCR_DEPTHWISE7_NEON.get(),
        std::arch::is_aarch64_feature_detected!("neon"),
    )
}

impl EvalOp for DepthWise {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let geometry = self.geometry.to_concrete(inputs[0].shape())?;
        let dw = Resolved {
            patch: &geometry.patch,
            input_shape: &geometry.input_shape,
            output_shape: &geometry.output_shape,
        };
        let dt = inputs[0].datum_type();
        #[cfg(target_arch = "aarch64")]
        if dt == f32::datum_type()
            && let Some(output) = self.eval_ocr_depthwise9_neon(&dw, &inputs)?
        {
            return Ok(tvec!(output.into_tvalue()));
        }

        #[cfg(target_arch = "aarch64")]
        if dt == f32::datum_type()
            && let Some(output) = self.eval_ocr_depthwise7_neon(&dw, &inputs)?
        {
            return Ok(tvec!(output.into_tvalue()));
        }

        #[cfg(target_arch = "aarch64")]
        if dt == f16::datum_type() && tract_linalg::arm64::has_fp16() {
            return unsafe {
                eval_t_aarch64fp16::<f16>(
                    &dw,
                    inputs,
                    |a, b| tract_linalg::arm64::add_f16(a, b),
                    |a, b| tract_linalg::arm64::mul_f16(a, b),
                )
            };
        }
        dispatch_floatlike!(Resolved::eval_gen(dt)(&dw, inputs))
    }
}

impl Resolved<'_> {
    fn eval_gen<T: Datum + Copy + num_traits::Zero + ndarray::LinalgScalar>(
        &self,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        #[cfg(target_arch = "x86_64")]
        if T::datum_type() == f32::datum_type()
            && let Some(plane) = self.x86_plane_geometry()
        {
            return self.eval_planes_f32(inputs, plane);
        }
        unsafe { eval_t_generic::<T>(self, inputs, |a, b| a + b, |a, b| a * b) }
    }

    /// The plane geometry when every (n, c) plane of input and output is contiguous and the
    /// x86 plane kernel takes the convolution: 2D, NCHW-like, unit dilation, strides of 1 or 2.
    #[cfg(target_arch = "x86_64")]
    fn x86_plane_geometry(&self) -> Option<tract_linalg::x86_64::depthwise::DepthwisePlane> {
        use tract_linalg::x86_64::depthwise::DepthwisePlane;
        let (i, o, spec) = (self.input_shape, self.output_shape, &self.patch.spec);
        if TRACT_DISABLE_DEPTHWISE_PLANE.get()
            || i.fmt.c_is_last()
            || i.hw_rank() != 2
            || spec.dilations.iter().any(|&d| d != 1)
            || !std::is_x86_feature_detected!("avx")
        {
            return None;
        }
        let (h, w, oh, ow) = (i.hw_dims()[0], i.hw_dims()[1], o.hw_dims()[0], o.hw_dims()[1]);
        if *i.w_stride() != 1
            || *i.h_stride() != w
            || *i.c_stride() != h * w
            || *o.w_stride() != 1
            || *o.h_stride() != ow
            || *o.c_stride() != oh * ow
        {
            return None;
        }
        let plane = DepthwisePlane {
            h,
            w,
            kh: spec.kernel_shape[0],
            kw: spec.kernel_shape[1],
            stride_h: spec.strides[0],
            stride_w: spec.strides[1],
            pad_top: self.patch.pad_before[0],
            pad_left: self.patch.pad_before[1],
            oh,
            ow,
        };
        plane.supported().then_some(plane)
    }

    #[cfg(target_arch = "x86_64")]
    fn eval_planes_f32(
        &self,
        inputs: TVec<TValue>,
        plane: tract_linalg::x86_64::depthwise::DepthwisePlane,
    ) -> TractResult<TVec<TValue>> {
        let (img, kernel, bias) = args_3!(inputs);
        let c = *self.input_shape.c();
        let taps = plane.kh * plane.kw;
        let k_stride = kernel.strides()[1] as usize;
        let img = img.try_as_plain_ram()?.as_slice::<f32>()?;
        let kernel = kernel.try_as_plain_ram()?.as_slice::<f32>()?;
        let bias = bias.try_as_plain_ram()?.as_slice::<f32>()?;
        ensure!(bias.len() >= c && kernel.len() >= (c - 1) * k_stride + taps);
        let in_plane = plane.h * plane.w;
        let out_plane = plane.oh * plane.ow;
        let mut output = unsafe { Tensor::uninitialized::<f32>(&self.output_shape.shape)? };
        let planes = output.len() / out_plane;
        ensure!(img.len() == planes * in_plane && planes.is_multiple_of(c));
        tract_linalg::multithread::par_chunks_mut(
            unsafe { output.as_slice_mut_unchecked::<f32>() },
            out_plane,
            self.threading_work(planes * out_plane),
            |first, chunk| {
                for (ix, out) in chunk.chunks_mut(out_plane).enumerate() {
                    let p = first + ix;
                    let ci = p % c;
                    let input = &img[p * in_plane..][..in_plane];
                    let ker = &kernel[ci * k_stride..][..taps];
                    // SAFETY: the slices cover the plane geometry, which `supported` accepts,
                    // and AVX was detected when the geometry was built.
                    unsafe {
                        tract_linalg::x86_64::depthwise::depthwise_plane_f32(
                            input.as_ptr(),
                            out.as_mut_ptr(),
                            ker,
                            bias[ci],
                            &plane,
                        )
                    };
                }
                Ok(())
            },
        )?;
        Ok(tvec!(output.into_tvalue()))
    }

    /// The work `par_chunks_mut` is told about for `outputs` output points. The launch
    /// decision stays on the output size: weighting small planes by their taps launched
    /// threads on depthwise ops too short to repay it. Once a plane is large enough to
    /// launch anyway, each output point counts its whole kernel of multiply-adds, so the
    /// split is sized by the work rather than the output.
    fn threading_work(&self, outputs: usize) -> usize {
        let threshold = tract_linalg::multithread::current_threading_element_threshold();
        if threshold == 0 || outputs / threshold < 2 {
            return outputs;
        }
        outputs * self.patch.spec.kernel_shape.iter().product::<usize>()
    }

    fn zone_scanners(&self) -> Vec<ZoneScanner<'_>> {
        self.patch.zones.iter().map(|zone| ZoneScanner::new(zone, self.patch)).collect()
    }
}

/// Plane-at-a-time driver for zero-padded 2-D depthwise on row-major planes. Each input plane is
/// copied into a zero-padded buffer, so every output point is a full-kernel one and each output
/// row is one call of the width-inner kernel: no border zone is left to the scalar fallback.
struct PaddedPlanes<T> {
    kernel: tract_linalg::routines::DepthwiseW<T>,
    rows_kernel: Option<tract_linalg::routines::DepthwiseRows<T>>,
    kernel_hw: [usize; 2],
    offsets: TVec<isize>,
    taps: Vec<T>,
    padded: Vec<T>,
    input_hw: [usize; 2],
    output_hw: [usize; 2],
    pad_before: [usize; 2],
    padded_width: usize,
    strides: [usize; 2],
    s2_kernel: Option<tract_linalg::routines::DepthwiseS2F16>,
}

impl<T: Datum + Copy + Zero> PaddedPlanes<T> {
    /// `None` unless the geometry is a padded 2-D one with contiguous row-major input and output
    /// planes, a kernel of 2 to [`MAX_VECTORISED_TAPS`] taps, and this host has a kernel for `T`.
    fn new(dw: &Resolved) -> Option<Self> {
        let kernel = tract_linalg::routines::depthwise_w::<T>()?;
        let spec = &dw.patch.spec;
        let taps = spec.kernel_shape.iter().product::<usize>();
        let (input, output) = (dw.input_shape, dw.output_shape);
        let contiguous = |shape: &DataShape| {
            shape.hw_rank() == 2 && shape.hw_strides() == [shape.hw_dims()[1], 1]
        };
        if !dw.patch.padded
            || spec.kernel_shape.len() != 2
            || !(2..=MAX_VECTORISED_TAPS).contains(&taps)
            || !contiguous(input)
            || !contiguous(output)
        {
            return None;
        }
        let input_hw = [input.hw_dims()[0], input.hw_dims()[1]];
        let output_hw = [output.hw_dims()[0], output.hw_dims()[1]];
        let pad_before = [dw.patch.pad_before[0], dw.patch.pad_before[1]];
        let strides = [spec.strides[0], spec.strides[1]];
        let extent = |axis: usize| {
            let reach = output_hw[axis].saturating_sub(1) * strides[axis]
                + (spec.kernel_shape[axis] - 1) * spec.dilations[axis]
                + 1;
            reach.max(input_hw[axis] + pad_before[axis])
        };
        let (padded_height, padded_width) = (extent(0), extent(1));
        let offsets = (0..spec.kernel_shape[0])
            .flat_map(|y| (0..spec.kernel_shape[1]).map(move |x| (y, x)))
            .map(|(y, x)| (y * spec.dilations[0] * padded_width + x * spec.dilations[1]) as isize)
            .collect();
        let unit_steps = strides == [1, 1] && spec.dilations[..] == [1, 1];
        let rows_kernel = tract_linalg::routines::depthwise_rows::<T>().filter(|_| unit_steps);
        let s2_kernel = if strides == [2, 2]
            && spec.dilations[..] == [1, 1]
            && spec.kernel_shape[..] == [3, 3]
            && T::datum_type() == f16::datum_type()
        {
            tract_linalg::routines::DEPTHWISE_S2_F16.best_here()
        } else {
            None
        };
        Some(PaddedPlanes {
            kernel,
            rows_kernel,
            kernel_hw: [spec.kernel_shape[0], spec.kernel_shape[1]],
            offsets,
            taps: vec![T::zero(); taps],
            padded: vec![T::zero(); padded_height * padded_width],
            input_hw,
            output_hw,
            pad_before,
            padded_width,
            strides,
            s2_kernel,
        })
    }

    /// One plane: `kernel` holds the plane's taps in row-major order.
    ///
    /// # Safety
    /// `input` and `output` address whole planes, and `kernel` and its `taps` values are readable.
    unsafe fn run(&mut self, input: *const T, kernel: *const T, bias: T, output: *mut T) {
        let [height, width] = self.input_hw;
        for y in 0..height {
            let row = unsafe { std::slice::from_raw_parts(input.add(y * width), width) };
            let at = (y + self.pad_before[0]) * self.padded_width + self.pad_before[1];
            self.padded[at..at + width].copy_from_slice(row);
        }
        let taps = unsafe { std::slice::from_raw_parts(kernel, self.taps.len()) };
        self.taps.copy_from_slice(taps);
        let [output_height, output_width] = self.output_hw;
        if let Some(s2_kernel) = self.s2_kernel {
            let f16_taps = unsafe {
                std::slice::from_raw_parts(self.taps.as_ptr() as *const f16, self.taps.len())
            };
            let bias_f16 = unsafe { *(&bias as *const T as *const f16) };
            let done = unsafe {
                s2_kernel(
                    self.padded.as_ptr() as *const f16,
                    output as *mut f16,
                    f16_taps,
                    bias_f16,
                    output_width,
                    output_height,
                    self.padded_width as isize,
                )
            };
            if done {
                return;
            }
        }
        if let Some(rows_kernel) = self.rows_kernel {
            let done = unsafe {
                rows_kernel(
                    self.padded.as_ptr(),
                    output,
                    &self.taps,
                    self.kernel_hw[0],
                    self.kernel_hw[1],
                    bias,
                    output_width,
                    output_height,
                    self.padded_width as isize,
                    output_width as isize,
                )
            };
            if done {
                return;
            }
        }
        for y in 0..output_height {
            unsafe {
                (self.kernel)(
                    self.padded.as_ptr().add(y * self.strides[0] * self.padded_width),
                    output.add(y * output_width),
                    &self.taps,
                    &self.offsets,
                    bias,
                    output_width,
                    self.strides[1] as isize,
                );
            }
        }
    }
}

impl DepthWise {
    #[cfg(target_arch = "aarch64")]
    fn eval_ocr_depthwise9_neon(
        &self,
        dw: &Resolved<'_>,
        inputs: &[TValue],
    ) -> TractResult<Option<Tensor>> {
        if !depthwise9_enabled()
            || tract_linalg::multithread::current_executor_threads() != 1
            || dw.input_shape.fmt.c_is_last()
            || dw.input_shape.n().copied().unwrap_or(1) != 1
            || dw.output_shape.shape != dw.input_shape.shape
            || dw.patch.spec.kernel_shape.as_slice() != [9, 9]
            || dw.patch.spec.strides.as_slice() != [1, 1]
            || dw.patch.spec.dilations.as_slice() != [1, 1]
            || dw.patch.pad_before.as_slice() != [4, 4]
            || dw.patch.pad_after.as_slice() != [4, 4]
        {
            return Ok(None);
        }
        let &[h, w] = dw.input_shape.hw_dims() else { return Ok(None) };
        let channels = *dw.input_shape.c();
        if h != w || !super::ocr_depthwise9::supports(channels, h) {
            return Ok(None);
        }
        let [x, w, b] = inputs else { return Ok(None) };
        if w.datum_type() != f32::datum_type()
            || b.datum_type() != f32::datum_type()
            || x.shape() != dw.input_shape.shape.as_slice()
            || w.shape() != [channels, 1, 81]
            || b.len() != channels
        {
            return Ok(None);
        }
        let (Some(x), Some(w), Some(b)) = (x.as_plain_ram(), w.as_plain_ram(), b.as_plain_ram())
        else {
            return Ok(None);
        };
        let mut y = Tensor::zero::<f32>(&dw.output_shape.shape)?;
        let written = super::ocr_depthwise9::run(
            x.as_slice::<f32>()?,
            w.as_slice::<f32>()?,
            b.as_slice::<f32>()?,
            y.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
            h,
        );
        Ok(written.then_some(y))
    }

    #[cfg(target_arch = "aarch64")]
    fn eval_ocr_depthwise7_neon(
        &self,
        dw: &Resolved<'_>,
        inputs: &[TValue],
    ) -> TractResult<Option<Tensor>> {
        if !depthwise7_enabled()
            || tract_linalg::multithread::current_executor_threads() != 1
            || dw.input_shape.fmt.c_is_last()
            || dw.input_shape.n().copied().unwrap_or(1) != 1
            || dw.output_shape.shape != dw.input_shape.shape
            || dw.patch.spec.kernel_shape.as_slice() != [7, 7]
            || dw.patch.spec.strides.as_slice() != [1, 1]
            || dw.patch.spec.dilations.as_slice() != [1, 1]
            || dw.patch.pad_before.as_slice() != [3, 3]
            || dw.patch.pad_after.as_slice() != [3, 3]
        {
            return Ok(None);
        }
        let &[h, w] = dw.input_shape.hw_dims() else { return Ok(None) };
        let channels = *dw.input_shape.c();
        if h != w || !crate::optim::cnn_layout::supports_planar7(channels, h) {
            return Ok(None);
        }
        let [x, w, b] = inputs else { return Ok(None) };
        if w.datum_type() != f32::datum_type()
            || b.datum_type() != f32::datum_type()
            || x.shape() != dw.input_shape.shape.as_slice()
            || w.shape() != [channels, 1, 49]
            || b.len() != channels
        {
            return Ok(None);
        }
        let (Some(x), Some(w), Some(b)) = (x.as_plain_ram(), w.as_plain_ram(), b.as_plain_ram())
        else {
            return Ok(None);
        };
        let mut y = Tensor::zero::<f32>(&dw.output_shape.shape)?;
        let written = super::ocr_depthwise9::run7(
            x.as_slice::<f32>()?,
            w.as_slice::<f32>()?,
            b.as_slice::<f32>()?,
            y.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
            h,
        );
        Ok(written.then_some(y))
    }

    fn shapes(&self) -> TractResult<(SymDataShape, SymDataShape)> {
        let to_dim = |shape: &DataShape| {
            shape.fmt.shape(shape.shape.iter().map(|d| d.to_dim()).collect::<TVec<TDim>>())
        };
        match &self.geometry {
            GeometryBound::Symbolic(s) => Ok((s.input_shape.clone(), s.output_shape.clone())),
            GeometryBound::Concrete(c) => Ok((to_dim(&c.input_shape)?, to_dim(&c.output_shape)?)),
        }
    }
}

impl TypedOp for DepthWise {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        anyhow::ensure!(inputs.len() == 3);
        let (input_shape, output_shape) = self.shapes()?;
        anyhow::ensure!(
            input_shape.c() == output_shape.c(),
            "DepthWiseConv must have same input and output channels"
        );
        anyhow::ensure!(
            *input_shape.c() == inputs[2].shape.volume(),
            "DepthWiseConv data has {} channels, bias has {}",
            input_shape.c(),
            inputs[2].shape.len()
        );
        Ok(tvec!(inputs[0].datum_type.fact(&output_shape.shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let [_input, kernel, _bias] = inputs else {
            bail!("Depthwise expects three inputs");
        };
        let (input_shape, output_shape) = self.shapes()?;
        let n_output_points: TDim = output_shape.hw_dims().iter().product();
        Ok(tvec!((
            Cost::FMA(inputs[0].datum_type),
            kernel.shape.volume() * input_shape.n().cloned().unwrap_or(1.into()) * n_output_points
        )))
    }

    as_op!();
}

macro_rules! impl_eval {
    ($(#[$meta: meta])* $suffix: ident ) => {
        pastey::paste! {
            $(#[$meta])*
            unsafe fn [<eval_t_ $suffix>]<T: Datum + Copy + num_traits::Zero + ndarray::LinalgScalar>(
                dw: &Resolved,
                inputs: TVec<TValue>,
                add: impl Fn(T, T) -> T + Copy + Send + Sync + 'static,
                mul: impl Fn(T, T) -> T + Copy + Send + Sync + 'static,
            ) -> TractResult<TVec<TValue>> {
                let (img, kernel, bias) = args_3!(inputs);
                let mut output = unsafe { Tensor::uninitialized::<T>(&dw.output_shape.shape)? };
                let iptr = img.as_ptr::<T>()?;
                let optr = output.as_ptr_mut::<T>()?;
                let k_stride_i = kernel.strides()[1];
                let n = *dw.input_shape.n().unwrap_or(&1);
                let n_stride_i = *dw.input_shape.n_stride().unwrap_or(&0) as isize;
                let n_stride_o = *dw.output_shape.n_stride().unwrap_or(&0) as isize;
                let c_stride_i = *dw.input_shape.c_stride() as isize;
                let c_stride_o = *dw.output_shape.c_stride() as isize;
                let bias = bias.as_ptr::<T>()?;
                let kptr = kernel.as_ptr::<T>()?;
                let c = *dw.input_shape.c() as isize;
                if dw.input_shape.fmt.c_is_last() {
                    // Every output position holds all channels contiguously, so channel blocks
                    // are disjoint across the whole image: each chunk of blocks runs the full zone
                    // walk on its own channel range. A block spans at least one cache line.
                    let channels = *dw.input_shape.c();
                    let block = (64 / T::datum_type().size_of()).max(16);
                    let (i_base, k_base, b_base, o_base) =
                        (iptr as usize, kptr as usize, bias as usize, optr as usize);
                    let work = dw.threading_work(output.len());
                    tract_linalg::multithread::par_chunks_mut(
                        &mut vec![(); channels.div_ceil(block)],
                        1,
                        work,
                        |first, blocks| {
                            let c0 = first * block;
                            let c1 = channels.min((first + blocks.len()) * block);
                            unsafe {
                                [<eval_c_inner_ $suffix>](
                                    dw,
                                    n,
                                    n_stride_i,
                                    n_stride_o,
                                    k_stride_i,
                                    i_base as *const T,
                                    k_base as *const T,
                                    b_base as *const T,
                                    o_base as *mut T,
                                    add,
                                    mul,
                                    c0,
                                    c1,
                                )
                            };
                            Ok(())
                        },
                    )?;
                    return Ok(tvec!(output.into_tvalue()));
                }
                // The (n, c) planes are disjoint and each is contiguous, so when the output is
                // laid out that way the channels split across the executor with no other
                // change: every output element keeps the arithmetic it has serially, and the
                // value it has serially. Small planes stay on the inline path -- the
                // element threshold in `par_chunks_mut` is what decides, not this call site.
                let total = output.len();
                let planes = n * c as usize;
                let plane = if planes > 0 { total / planes } else { 0 };
                if plane == 0
                    || total % plane != 0
                    || *dw.output_shape.w_stride() != 1
                    || c_stride_o != plane as isize
                {
                    unsafe {
                        let mut scanners = dw.zone_scanners();
                        for n in 0..n as isize {
                            let iptr = iptr.offset(n_stride_i * n);
                            let optr = optr.offset(n_stride_o * n);
                            for scanner in &mut scanners {
                                [<process_zone_ $suffix>](
                                    scanner, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias,
                                    optr, add, mul, 0, c,
                                )
                            }
                        }
                    }
                    return Ok(tvec!(output.into_tvalue()));
                }
                let i_base = iptr as usize;
                let k_base = kptr as usize;
                let b_base = bias as usize;
                let c_us = c as usize;
                let work = dw.threading_work(total);
                tract_linalg::multithread::par_chunks_mut(
                    unsafe { output.as_slice_mut_unchecked::<T>() },
                    plane,
                    work,
                    |first, chunk| {
                        // `par_chunks_mut` calls the body inline, with the whole slice, when the
                        // executor is single-threaded (a one-thread pool included) or the work is
                        // under its element threshold. Keep the per-zone shape there: the channels
                        // loop inside it, so one `ZoneScanner` covers a whole zone rather than one
                        // channel of it -- the difference was a 63% tax on small planes, which is
                        // a third of the frame on the streaming models.
                        if first == 0 && chunk.len() == total {
                            if let Some(mut planes) = PaddedPlanes::<T>::new(dw) {
                                for ni in 0..n as isize {
                                    for ci in 0..c {
                                        unsafe {
                                            planes.run(
                                                (i_base as *const T)
                                                    .offset(n_stride_i * ni + c_stride_i * ci),
                                                (k_base as *const T).offset(k_stride_i * ci),
                                                *(b_base as *const T).offset(ci),
                                                chunk
                                                    .as_mut_ptr()
                                                    .offset(n_stride_o * ni + c_stride_o * ci),
                                            )
                                        }
                                    }
                                }
                                return Ok(());
                            }
                            let mut scanners = dw.zone_scanners();
                            unsafe {
                                for ni in 0..n as isize {
                                    let iptr = (i_base as *const T).offset(n_stride_i * ni);
                                    let optr = chunk.as_mut_ptr().offset(n_stride_o * ni);
                                    for scanner in &mut scanners {
                                        [<process_zone_ $suffix>](
                                            scanner,
                                            c_stride_i,
                                            c_stride_o,
                                            k_stride_i,
                                            iptr,
                                            k_base as *const T,
                                            b_base as *const T,
                                            optr,
                                            add,
                                            mul,
                                            0,
                                            c,
                                        )
                                    }
                                }
                            }
                            return Ok(());
                        }
                        if let Some(mut planes) = PaddedPlanes::<T>::new(dw) {
                            for (ix, out) in chunk.chunks_mut(plane).enumerate() {
                                let row = first + ix;
                                let (ni, ci) = (row / c_us, row % c_us);
                                unsafe {
                                    planes.run(
                                        (i_base as *const T).offset(
                                            n_stride_i * ni as isize + c_stride_i * ci as isize,
                                        ),
                                        (k_base as *const T).offset(k_stride_i * ci as isize),
                                        *(b_base as *const T).add(ci),
                                        out.as_mut_ptr(),
                                    )
                                }
                            }
                            return Ok(());
                        }
                        let mut scanners = dw.zone_scanners();
                        for (ix, out) in chunk.chunks_mut(plane).enumerate() {
                            let row = first + ix;
                            let (ni, ci) = (row / c_us, row % c_us);
                            unsafe {
                                let iptr = (i_base as *const T)
                                    .offset(n_stride_i * ni as isize + c_stride_i * ci as isize);
                                let optr = out.as_mut_ptr();
                                for scanner in &mut scanners {
                                    [<process_zone_ $suffix>](
                                        scanner,
                                        0,
                                        0,
                                        k_stride_i,
                                        iptr,
                                        k_base as *const T,
                                        b_base as *const T,
                                        optr,
                                        add,
                                        mul,
                                        ci as isize,
                                        ci as isize + 1,
                                    )
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
                Ok(tvec!(output.into_tvalue()))
            }

            /// Channel-last eval of channels `c0..c1`: the channel is the contiguous dim on both
            /// input and output, so one output position is a run of channel values and the tap
            /// offsets of `zone.values_offsets` already step over whole channel vectors. `kptr`
            /// is a `[1, HW, C]` kernel, `k_stride_i` (`C`) its per-tap stride.
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<eval_c_inner_ $suffix>]<T: Datum + Copy + Zero>(
                dw: &Resolved,
                n: usize,
                n_stride_i: isize,
                n_stride_o: isize,
                k_stride_i: isize,
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                add: impl Fn(T, T) -> T + Copy + 'static,
                mul: impl Fn(T, T) -> T + Copy + 'static,
                c0: usize,
                c1: usize,
                ) { unsafe {
                let ker = tract_linalg::routines::depthwise_c::<T>();
                let (iptr, kptr, bias, optr) =
                    (iptr.add(c0), kptr.add(c0), bias.add(c0), optr.add(c0));
                let width = c1 - c0;
                for ni in 0..n as isize {
                    let iptr = iptr.offset(n_stride_i * ni);
                    let optr = optr.offset(n_stride_o * ni);
                    for zone in &dw.patch.zones {
                        let tap_indices: TVec<usize> =
                            zone.values_offsets.iter().map(|pair| pair.0).collect();
                        let offsets: TVec<isize> =
                            zone.values_offsets.iter().map(|pair| pair.1).collect();
                        let mut visitor = ZoneScanner::new(zone, &dw.patch);
                        while !visitor.done {
                            let iptr = iptr.offset(visitor.input_center_offset);
                            let optr = optr.offset(visitor.output_offset);
                            if let Some(ker) = ker {
                                ker(
                                    iptr,
                                    optr,
                                    kptr,
                                    &tap_indices,
                                    &offsets,
                                    bias,
                                    width,
                                    k_stride_i as usize,
                                    visitor.inner_loop_len,
                                    visitor.inner_loop_input_full_stride,
                                    visitor.inner_loop_output_stride,
                                );
                            } else {
                                // Taps outer, channels inner: every inner loop is contiguous.
                                for i in 0..visitor.inner_loop_len as isize {
                                    let iptr =
                                        iptr.offset(visitor.inner_loop_input_full_stride * i);
                                    let out = std::slice::from_raw_parts_mut(
                                        optr.offset(visitor.inner_loop_output_stride * i),
                                        width,
                                    );
                                    out.copy_from_slice(std::slice::from_raw_parts(bias, width));
                                    for (&kix, &off) in tap_indices.iter().zip(&offsets) {
                                        let k = std::slice::from_raw_parts(
                                            kptr.offset(k_stride_i * kix as isize),
                                            width,
                                        );
                                        let x = std::slice::from_raw_parts(iptr.offset(off), width);
                                        for c in 0..width {
                                            out[c] = add(out[c], mul(k[c], x[c]));
                                        }
                                    }
                                }
                            }
                            visitor.next_non_inner_axis()
                        }
                    }
                }
            }}

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<process_zone_ $suffix>]<T: Datum + Copy + Zero>(
                visitor: &mut ZoneScanner,
                c_stride_i: isize,
                c_stride_o: isize,
                k_stride_i: isize,
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                add: impl Fn(T, T) -> T + Copy + 'static,
                mul: impl Fn(T, T) -> T + Copy + 'static,
                c_start: isize,
                c_end: isize,
                ) { unsafe {
                /*
                   if zone.values_offsets.len() == 2 {
                   self.process_zone_n::<T, 2, 4>(
                   zone, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr,
                   )
                   } else if zone.values_offsets.len() == 3 {
                   dw.process_zone_n::<T, 3, 4>(
                   zone, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr,
                   )
                   } else */
                match visitor.zone.values_offsets.len() {
                    1 => [<process_zone_n_ $suffix>]::<T, 1, 4>(
                        visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr, add,
                        mul, c_start, c_end,
                    ),
                    2 => [<process_zone_n_ $suffix>]::<T, 2, 4>(
                        visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr, add,
                        mul, c_start, c_end,
                    ),
                    3 => [<process_zone_n_ $suffix>]::<T, 3, 4>(
                        visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr, add,
                        mul, c_start, c_end,
                    ),
                    4 => [<process_zone_n_ $suffix>]::<T, 4, 4>(
                        visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr, add,
                        mul, c_start, c_end,
                    ),
                    // Without a vectorised kernel the zone keeps the plain inline walk:
                    // routed through `process_zone_any` it runs measurably slower on wasm.
                    _ if tract_linalg::routines::depthwise_w::<T>().is_some() && c_stride_o != 1 =>
                    {
                        [<process_zone_any_ $suffix>](
                            visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr,
                            add, mul, c_start, c_end,
                        )
                    }
                    // A call covering many channels amortises a fresh scanner. A single-channel
                    // call (the parallel path, one per plane) reuses the caller's allocation, but
                    // walks it as a local: through `&mut` the inner loop runs measurably slower.
                    _ if c_end - c_start > 1 => visitor.zone.visit_output(visitor.patch, |visitor| {
                        for c in c_start..c_end {
                            let iptr = iptr.offset(c_stride_i * c);
                            let optr = optr.offset(c_stride_o * c);
                            let kptr = kptr.offset(k_stride_i * c);
                            [<inner_loop_ $suffix>]::<T>(iptr, kptr, bias, optr, c, visitor, add, mul)
                        }
                    }),
                    _ => [<process_zone_one_channel_ $suffix>](
                        visitor, c_stride_i, c_stride_o, k_stride_i, iptr, kptr, bias, optr, add,
                        mul, c_start,
                    ),
                }
            }}

            /// One channel of a generic (more than four taps) zone, the parallel path's per-plane
            /// call. The caller's scanner is walked as a local, its buffer moved out and back:
            /// through `&mut` the inner loop runs measurably slower.
            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<process_zone_one_channel_ $suffix>]<T: Datum + Copy + Zero>(
                visitor: &mut ZoneScanner,
                c_stride_i: isize,
                c_stride_o: isize,
                k_stride_i: isize,
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                add: impl Fn(T, T) -> T + Copy + 'static,
                mul: impl Fn(T, T) -> T + Copy + 'static,
                c: isize,
                ) { unsafe {
                let mut local = ZoneScanner {
                    output_coords: std::mem::take(&mut visitor.output_coords),
                    inner_loop_output_range: visitor.inner_loop_output_range.clone(),
                    ..*visitor
                };
                local.reset();
                while !local.done() {
                    let iptr = iptr.offset(c_stride_i * c);
                    let optr = optr.offset(c_stride_o * c);
                    let kptr = kptr.offset(k_stride_i * c);
                    [<inner_loop_ $suffix>]::<T>(iptr, kptr, bias, optr, c, &local, add, mul);
                    local.next();
                }
                visitor.output_coords = local.output_coords;
            }}

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<process_zone_n_ $suffix>]<T: Datum + Copy + Zero, const N: usize, const UNROLL: usize>(
                visitor: &mut ZoneScanner,
                c_stride_i: isize,
                c_stride_o: isize,
                k_stride_i: isize,
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                add: impl Fn(T, T) -> T,
                mul: impl Fn(T, T) -> T,
                c_start: isize,
                c_end: isize,
                ) { unsafe {
                let zone = visitor.zone;
                let mut ioffset = [0isize; N];
                for i in 0..N {
                    ioffset[i] = zone.values_offsets[i].1;
                }
                let mut k = [T::zero(); N];
                let ker = tract_linalg::routines::depthwise_w::<T>();
                for c in c_start..c_end {
                    visitor.reset();
                    let iptr = iptr.offset(c_stride_i * c);
                    let optr = optr.offset(c_stride_o * c);
                    for n in 0..N {
                        k[n] = *kptr.offset(k_stride_i * c).add(zone.values_offsets[n].0);
                    }
                    let bias = *bias.offset(c);
                    while !visitor.done {
                        let iptr = iptr.offset(visitor.input_center_offset);
                        let optr = optr.offset(visitor.output_offset);
                        if let Some(ker) = ker
                            && visitor.inner_loop_output_stride == 1
                            && visitor.inner_loop_input_full_stride >= 1
                        {
                            ker(
                                iptr,
                                optr,
                                &k,
                                &ioffset,
                                bias,
                                visitor.inner_loop_len,
                                visitor.inner_loop_input_full_stride,
                            );
                            visitor.next_non_inner_axis();
                            continue;
                        }
                        let mut i = 0isize;
                        while i + (UNROLL as isize) < visitor.inner_loop_len as isize {
                            let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
                            let optr = optr.offset(visitor.inner_loop_output_stride * i);
                            let mut iptrs = [std::ptr::null(); UNROLL];
                            for u in 0..UNROLL {
                                iptrs[u] = iptr.offset(visitor.inner_loop_input_full_stride * u as isize);
                            }
                            let mut optrs = [std::ptr::null_mut(); UNROLL];
                            for u in 0..UNROLL {
                                optrs[u] = optr.offset(visitor.inner_loop_output_stride * u as isize);
                            }
                            let mut is = [[T::zero(); N]; UNROLL];
                            for u in 0..UNROLL {
                                for n in 0..N {
                                    is[u][n] = *iptrs[u].offset(ioffset[n]);
                                }
                            }
                            let mut ps = [[T::zero(); N]; UNROLL];
                            for u in 0..UNROLL {
                                for n in 0..N {
                                    ps[u][n] = mul(is[u][n], k[n]);
                                }
                            }
                            for u in 0..UNROLL {
                                let mut sum = bias;
                                for n in 0..N {
                                    sum = add(sum, ps[u][n]);
                                }
                                *optrs[u] = sum;
                            }
                            i += UNROLL as isize;
                        }
                        while i < visitor.inner_loop_len as isize {
                            let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
                            let optr = optr.offset(visitor.inner_loop_output_stride * i);
                            let mut is = [T::zero(); N];
                            for n in 0..N {
                                is[n] = *iptr.offset(ioffset[n]);
                            }
                            let mut p = [T::zero(); N];
                            for n in 0..N {
                                p[n] = mul(is[n], k[n]);
                            }
                            let mut sum = bias;
                            for n in 0..N {
                                sum = add(sum, p[n]);
                            }
                            *optr = sum;
                            i += 1;
                        }
                        visitor.next_non_inner_axis()
                    }
                }
            }}

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<process_zone_any_ $suffix>]<T: Datum + Copy + Zero>(
                scanner: &mut ZoneScanner,
                c_stride_i: isize,
                c_stride_o: isize,
                k_stride_i: isize,
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                add: impl Fn(T, T) -> T + Copy,
                mul: impl Fn(T, T) -> T + Copy,
                c_start: isize,
                c_end: isize,
                ) { unsafe {
                // A zone whose tap count the const-generic paths cannot name -- which is every
                // 3x3 and 5x5 convolution, at nine and twenty-five taps -- still walks the same
                // inner loop, so hand it the whole tap list. The kernel takes the count at
                // runtime; it was the compile-time count that kept this on the scalar path.
                let ker = tract_linalg::routines::depthwise_w::<T>();
                let zone = scanner.zone;
                let taps = zone.values_offsets.len();
                let Some(ker) = ker.filter(|_| taps <= MAX_VECTORISED_TAPS) else {
                    zone.visit_output(scanner.patch, |visitor| {
                        for c in c_start..c_end {
                            let iptr = iptr.offset(c_stride_i * c);
                            let optr = optr.offset(c_stride_o * c);
                            let kptr = kptr.offset(k_stride_i * c);
                            [<inner_loop_ $suffix>]::<T>(iptr, kptr, bias, optr, c, visitor, add, mul)
                        }
                    });
                    return;
                };
                let mut k = [T::zero(); MAX_VECTORISED_TAPS];
                let mut ioffset = [0isize; MAX_VECTORISED_TAPS];
                for (ix, (_, offset)) in zone.values_offsets.iter().enumerate() {
                    ioffset[ix] = *offset;
                }
                let ioffset = &ioffset[..taps];
                // Walked as a local, as in `process_zone`'s single-channel arm.
                let mut visitor = ZoneScanner {
                    output_coords: std::mem::take(&mut scanner.output_coords),
                    inner_loop_output_range: scanner.inner_loop_output_range.clone(),
                    ..*scanner
                };
                for c in c_start..c_end {
                    let iptr = iptr.offset(c_stride_i * c);
                    let optr = optr.offset(c_stride_o * c);
                    let kptr = kptr.offset(k_stride_i * c);
                    for (ix, (ker_ix, _)) in zone.values_offsets.iter().enumerate() {
                        k[ix] = *kptr.add(*ker_ix);
                    }
                    let bias_t = *bias.offset(c);
                    visitor.reset();
                    while !visitor.done {
                        let iptr = iptr.offset(visitor.input_center_offset);
                        let optr = optr.offset(visitor.output_offset);
                        if visitor.inner_loop_output_stride == 1
                            && visitor.inner_loop_input_full_stride >= 1
                        {
                            ker(
                                iptr,
                                optr,
                                &k[..taps],
                                ioffset,
                                bias_t,
                                visitor.inner_loop_len,
                                visitor.inner_loop_input_full_stride,
                            );
                            visitor.next_non_inner_axis();
                            continue;
                        }
                        let mut i = 0isize;
                        while i < visitor.inner_loop_len as isize {
                            let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
                            let optr = optr.offset(visitor.inner_loop_output_stride * i);
                            let mut sum = bias_t;
                            for n in 0..taps {
                                sum = add(sum, mul(k[n], *iptr.offset(ioffset[n])));
                            }
                            *optr = sum;
                            i += 1;
                        }
                        visitor.next_non_inner_axis()
                    }
                }
                scanner.output_coords = visitor.output_coords;
            }}

            #[inline(never)]
            #[allow(clippy::too_many_arguments)]
            $(#[$meta])*
            unsafe fn [<inner_loop_ $suffix>]<T: Datum + Copy>(
                iptr: *const T,
                kptr: *const T,
                bias: *const T,
                optr: *mut T,
                c: isize,
                visitor: &ZoneScanner,
                add: impl Fn(T, T) -> T,
                mul: impl Fn(T, T) -> T,
                ) { unsafe {
                let mut sum = *bias.offset(c);
                let mut iter = visitor.valid_offsets_ker_in();
                if iter.size_hint() == (3, Some(3)) {
                    let (ix, v) = iter.next().unwrap();
                    let k0 = *kptr.add(ix);
                    let i0 = *iptr.offset(v);
                    let (ix, v) = iter.next().unwrap();
                    let k1 = *kptr.add(ix);
                    let i1 = *iptr.offset(v);
                    let (ix, v) = iter.next().unwrap();
                    let k2 = *kptr.add(ix);
                    let i2 = *iptr.offset(v);
                    sum = add(add(add(sum, mul(k0, i0)), mul(k1, i1)), mul(k2, i2));
                } else {
                    for (ix, v) in iter {
                        let k = *kptr.add(ix);
                        let i = *iptr.offset(v);
                        sum = add(sum, mul(k, i));
                    }
                }
                let optr = optr.offset(visitor.output_offset);
                *optr = sum;
            }}
        }
    }
}

impl_eval!(generic);
impl_eval! {
#[target_feature(enable = "fp16")]
#[cfg(target_arch = "aarch64")]
aarch64fp16
}

//#[target_feature(enable = "fp16")] impl_eval!(aarch64fp16);

/* partial alternative impl that may be relevant when simd gets better */

/*
#[inline(never)]
unsafe fn process_zone_4_f32(
&self,
zone: &Zone,
c_stride_i: isize,
c_stride_o: isize,
k_stride_i: isize,
iptr: *const f32,
kptr: *const f32,
bias: *const f32,
optr: *mut f32,
) {
use std::simd::*;
let mut visitor = ZoneScanner::new(zone, &self.patch);
let ioffset0 = zone.values_offsets[0].1;
let ioffset1 = zone.values_offsets[1].1;
let ioffset2 = zone.values_offsets[2].1;
let ioffset3 = zone.values_offsets[3].1;
for c in 0..*self.input_shape.c() as isize {
visitor.reset();
let kptr = kptr.offset(k_stride_i * c);
let iptr = iptr.offset(c_stride_i * c);
let optr = optr.offset(c_stride_o * c);
let k0 = *kptr.offset(zone.values_offsets[0].0 as isize);
let k1 = *kptr.offset(zone.values_offsets[1].0 as isize);
let k2 = *kptr.offset(zone.values_offsets[2].0 as isize);
let k3 = *kptr.offset(zone.values_offsets[3].0 as isize);
let k0 = f32x4::splat(k0);
let k1 = f32x4::splat(k1);
let k2 = f32x4::splat(k2);
let k3 = f32x4::splat(k3);
let bias = f32x4::splat(*bias.offset(c));
while !visitor.done {
let iptr = iptr.offset(visitor.input_center_offset);
let optr = optr.offset(visitor.output_offset);
let mut i  = 0;
while i + 4 <
for i in 0..visitor.inner_loop_len as isize {
let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
let optr = optr.offset(visitor.inner_loop_output_stride * i);
let i0 = *iptr.offset(ioffset0);
let i1 = *iptr.offset(ioffset1);
let i2 = *iptr.offset(ioffset2);
let i3 = *iptr.offset(ioffset3);
let i = f32x4::from_array([i0, i1, i2, i3]);
let p = (i * k).reduce_sum();
let sum = bias + p;
     *optr = sum
     }
     visitor.next_non_inner_axis()
     }
     }
     }
     */

/*
#[inline(never)]
unsafe fn process_zone_4_f32(
&self,
zone: &Zone,
c_stride_i: isize,
c_stride_o: isize,
k_stride_i: isize,
iptr: *const f32,
kptr: *const f32,
bias: *const f32,
optr: *mut f32,
) {
use std::simd::*;
let mut visitor = ZoneScanner::new(zone, &self.patch);
let ioffset0 = zone.values_offsets[0].1;
let ioffset1 = zone.values_offsets[1].1;
let ioffset2 = zone.values_offsets[2].1;
let ioffset3 = zone.values_offsets[3].1;
for c in 0..*self.input_shape.c() as isize {
visitor.reset();
let kptr = kptr.offset(k_stride_i * c);
let iptr = iptr.offset(c_stride_i * c);
let optr = optr.offset(c_stride_o * c);
let k0 = *kptr.offset(zone.values_offsets[0].0 as isize);
let k1 = *kptr.offset(zone.values_offsets[1].0 as isize);
let k2 = *kptr.offset(zone.values_offsets[2].0 as isize);
let k3 = *kptr.offset(zone.values_offsets[3].0 as isize);
let k = f32x4::from_array([k0, k1, k2, k3]);
let bias = *bias.offset(c);
while !visitor.done {
let iptr = iptr.offset(visitor.input_center_offset);
let optr = optr.offset(visitor.output_offset);
for i in 0..visitor.inner_loop_len as isize {
let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
let optr = optr.offset(visitor.inner_loop_output_stride * i);
let i0 = *iptr.offset(ioffset0);
let i1 = *iptr.offset(ioffset1);
let i2 = *iptr.offset(ioffset2);
let i3 = *iptr.offset(ioffset3);
let i = f32x4::from_array([i0, i1, i2, i3]);
let p = (i * k).reduce_sum();
let sum = bias + p;
     *optr = sum
     }
     visitor.next_non_inner_axis()
     }
     }
     }
     */

/*
#[inline(never)]
unsafe fn process_zone_4<T: Datum + Copy + ndarray::LinalgScalar>(
&self,
zone: &Zone,
c_stride_i: isize,
c_stride_o: isize,
k_stride_i: isize,
iptr: *const T,
kptr: *const T,
bias: *const T,
optr: *mut T,
) {
let mut visitor = ZoneScanner::new(zone, &self.patch);
let ioffset0 = zone.values_offsets[0].1;
let ioffset1 = zone.values_offsets[1].1;
let ioffset2 = zone.values_offsets[2].1;
let ioffset3 = zone.values_offsets[3].1;
for c in 0..*self.input_shape.c() as isize {
visitor.reset();
let kptr = kptr.offset(k_stride_i * c);
let iptr = iptr.offset(c_stride_i * c);
let optr = optr.offset(c_stride_o * c);
let k0 = *kptr.offset(zone.values_offsets[0].0 as isize);
let k1 = *kptr.offset(zone.values_offsets[1].0 as isize);
let k2 = *kptr.offset(zone.values_offsets[2].0 as isize);
let k3 = *kptr.offset(zone.values_offsets[3].0 as isize);
let bias = *bias.offset(c);
while !visitor.done {
let iptr = iptr.offset(visitor.input_center_offset);
let optr = optr.offset(visitor.output_offset);
for i in 0..visitor.inner_loop_len as isize {
let iptr = iptr.offset(visitor.inner_loop_input_full_stride * i);
let optr = optr.offset(visitor.inner_loop_output_stride * i);
let i0 = *iptr.offset(ioffset0);
let i1 = *iptr.offset(ioffset1);
let i2 = *iptr.offset(ioffset2);
let i3 = *iptr.offset(ioffset3);
let p0 = i0 * k0;
let p1 = i1 * k1;
let p2 = i2 * k2;
let p3 = i3 * k3;
let sum = bias + p0 + p1 + p2 + p3;
     *optr = sum
     }
     visitor.next_non_inner_axis()
     }
     }
     }
     */

#[cfg(test)]
mod planar_neon_policy_tests {
    use super::planar_neon_enabled;

    #[test]
    fn native_neon_is_required_and_explicit_disable_wins() {
        for setting in [None, Some(true), Some(false)] {
            assert!(!planar_neon_enabled(setting, false));
        }
        assert!(planar_neon_enabled(None, true));
        assert!(planar_neon_enabled(Some(true), true));
        assert!(!planar_neon_enabled(Some(false), true));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::conv::{BlockedConv, Conv, KernelFormat};
    use crate::ops::cnn::{PaddingSpec, PoolSpec};
    use crate::ops::nn::DataFormat;

    fn depthwise_model(
        fmt: DataFormat,
        input: ShapeFact,
        spatial: usize,
        pad: PaddingSpec,
    ) -> TypedModel {
        let c = 6;
        let kernel_shape: TVec<usize> = tvec![3; spatial];
        let taps = kernel_shape.iter().product::<usize>();
        let kernel: Vec<f32> = (0..c * taps).map(|i| ((i as f32 * 0.091).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..c).map(|i| (i as f32 * 0.05) - 0.1).collect();
        let mut kernel_dims = tvec![c, 1];
        kernel_dims.extend(kernel_shape.iter().copied());
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(input)).unwrap();
        let k = model.add_const("k", Tensor::from_shape(&kernel_dims, &kernel).unwrap()).unwrap();
        let b = model.add_const("b", Tensor::from_shape(&[c], &bias).unwrap()).unwrap();
        let pool_spec = PoolSpec {
            data_format: fmt,
            kernel_shape,
            padding: pad,
            dilations: None,
            strides: None,
            input_channels: c,
            output_channels: c,
        };
        let conv = Conv::with_default_compute(pool_spec, KernelFormat::OIHW, c, f32::datum_type());
        let out = model.wire_node("dw", conv, &[x, k, b]).unwrap();
        model.select_output_outlets(&out).unwrap();
        model.into_decluttered().unwrap().into_optimized().unwrap()
    }

    /// A depthwise conv over symbolic spatial axes is lowered to DepthWise and matches the same
    /// conv prepared for each concrete size.
    #[test]
    fn depthwise_symbolic_matches_concrete() {
        let symbols = SymbolScope::default();
        for fmt in [DataFormat::NCHW, DataFormat::NHWC] {
            for pad in [PaddingSpec::SameUpper, PaddingSpec::Valid] {
                for spatial in [1, 2] {
                    let dims: TVec<TDim> =
                        (0..spatial).map(|ax| symbols.sym(&format!("s{ax}")).to_dim()).collect();
                    let shape = |hw: &[TDim]| fmt.from_n_c_hw(1.to_dim(), 6.to_dim(), hw).unwrap();
                    let symbolic =
                        depthwise_model(fmt, shape(&dims).shape.into(), spatial, pad.clone());
                    assert!(
                        symbolic.nodes.iter().any(|node| node.op_as::<DepthWise>().is_some()),
                        "expected DepthWiseConv, got {}",
                        symbolic
                            .nodes
                            .iter()
                            .map(|node| node.op().name())
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                    let symbolic = symbolic.into_runnable().unwrap();
                    for len in [4usize, 9] {
                        let hw: TVec<TDim> = tvec![len.to_dim(); spatial];
                        let concrete_shape = shape(&hw);
                        let concrete = depthwise_model(
                            fmt,
                            concrete_shape.shape.clone().into(),
                            spatial,
                            pad.clone(),
                        )
                        .into_runnable()
                        .unwrap();
                        let dims: TVec<usize> =
                            concrete_shape.shape.iter().map(|d| d.to_usize().unwrap()).collect();
                        let volume = dims.iter().product::<usize>();
                        let data: Vec<f32> =
                            (0..volume).map(|i| ((i as f32 * 0.137).sin()) * 0.7).collect();
                        let input = Tensor::from_shape(&dims, &data).unwrap();
                        let want = concrete.run(tvec![input.clone().into_tvalue()]).unwrap();
                        let got = symbolic.run(tvec![input.into_tvalue()]).unwrap();
                        got[0].close_enough(&want[0], Approximation::Close).unwrap_or_else(|e| {
                            panic!("{fmt:?} {pad:?} {spatial}d len {len}: {e}")
                        });
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dw(
        fmt: DataFormat,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        pad: PaddingSpec,
        stride: (usize, usize),
    ) {
        run_dw_dt(f32::datum_type(), fmt, c, h, w, kh, kw, pad, stride)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dw_dt(
        dt: DatumType,
        fmt: DataFormat,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        pad: PaddingSpec,
        stride: (usize, usize),
    ) {
        run_dw_batch(1, dt, fmt, c, h, w, kh, kw, pad, stride)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dw_batch(
        n: usize,
        dt: DatumType,
        fmt: DataFormat,
        c: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        pad: PaddingSpec,
        stride: (usize, usize),
    ) {
        let x: Vec<f32> = (0..n * c * h * w).map(|i| ((i as f32 * 0.137).sin()) * 0.7).collect();
        let kernel: Vec<f32> = (0..c * kh * kw).map(|i| ((i as f32 * 0.091).cos()) * 0.3).collect();
        let bias: Vec<f32> = (0..c).map(|i| (i as f32 * 0.05) - 0.1).collect();

        let c_last = fmt.c_is_last();
        let x_shape = if c_last { [n, h, w, c] } else { [n, c, h, w] };
        let mut model = TypedModel::default();
        let xv = model.add_source("x", dt.fact(x_shape)).unwrap();
        let k = Tensor::from_shape(&[c, 1, kh, kw], &kernel).unwrap();
        let kv = model.add_const("k", k.cast_to_dt(dt).unwrap().into_owned()).unwrap();
        let b = Tensor::from_shape(&[c], &bias).unwrap();
        let bv = model.add_const("b", b.cast_to_dt(dt).unwrap().into_owned()).unwrap();
        let pool_spec = PoolSpec {
            data_format: fmt,
            kernel_shape: tvec!(kh, kw),
            padding: pad.clone(),
            dilations: None,
            strides: Some(tvec!(stride.0, stride.1)),
            input_channels: c,
            output_channels: c,
        };
        let computed = pool_spec.computed_padding(&[h, w]);
        let conv = Conv::with_default_compute(pool_spec, KernelFormat::OIHW, c, dt);
        let out = model.wire_node("dw", conv, &[xv, kv, bv]).unwrap();
        model.select_output_outlets(&out).unwrap();
        let model = model.into_decluttered().unwrap().into_optimized().unwrap();
        if kw == 1 && model.nodes.iter().any(|node| node.op_as::<BlockedConv>().is_some()) {
            // `BlockedConv` claims kw=1 NCHW f32 wherever it is enabled -- by default on
            // wasm, opt-in elsewhere -- so this shape does not reach DepthWise there.
            // `blocked_conv_matches_reference` covers it.
            return;
        }
        assert!(
            model.nodes.iter().any(|node| node.op_as::<DepthWise>().is_some()),
            "expected DepthWiseConv, got {}",
            model.nodes.iter().map(|node| node.op().name()).collect::<Vec<_>>().join(",")
        );
        let runnable = model.into_runnable().unwrap();
        let input = Tensor::from_shape(&x_shape, &x).unwrap();
        let input = input.cast_to_dt(dt).unwrap().into_owned();
        let got = runnable.run(tvec![input.into_tvalue()]).unwrap();
        let got = got[0].cast_to::<f32>().unwrap().into_owned();
        let got = got.to_plain_array_view::<f32>().unwrap();
        let oshape = got.shape();
        let (oh, ow) = if c_last { (oshape[1], oshape[2]) } else { (oshape[2], oshape[3]) };
        let (ph, pw) = (computed[0].pad_before as isize, computed[1].pad_before as isize);
        let mut max_abs = 0f32;
        for b in 0..n {
            for oc in 0..c {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = bias[oc];
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let iy = oy as isize * stride.0 as isize + ky as isize - ph;
                                let ix = ox as isize * stride.1 as isize + kx as isize - pw;
                                if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                    continue;
                                }
                                let (iy, ix) = (iy as usize, ix as usize);
                                let xv = if c_last {
                                    x[(((b * h + iy) * w) + ix) * c + oc]
                                } else {
                                    x[(((b * c + oc) * h + iy) * w) + ix]
                                };
                                let kv = kernel[((oc * kh + ky) * kw) + kx];
                                acc += xv * kv;
                            }
                        }
                        let g = if c_last { got[[b, oy, ox, oc]] } else { got[[b, oc, oy, ox]] };
                        max_abs = max_abs.max((g - acc).abs());
                    }
                }
            }
        }
        // f16 accumulates every tap in f16, so its error grows with the tap count.
        let tolerance = if dt == f16::datum_type() { 3e-3 * (kh * kw) as f32 } else { 1e-5 };
        assert!(
            max_abs < tolerance,
            "DepthWise {dt:?} {fmt:?} mismatch c={c} {h}x{w} k={kh}x{kw} stride={stride:?} pad={pad:?}: max_abs={max_abs}"
        );
    }

    #[test]
    fn depthwise_multithreaded_matches_reference() {
        let pool = tract_linalg::multithread::Executor::multithread(4);
        tract_linalg::multithread::multithread_tract_scope(pool, || {
            run_dw(DataFormat::NCHW, 32, 64, 80, 3, 3, PaddingSpec::Valid, (1, 1));
            run_dw(DataFormat::NCHW, 32, 200, 24, 3, 3, PaddingSpec::SameUpper, (1, 1));
            run_dw(DataFormat::NCHW, 32, 70, 70, 5, 5, PaddingSpec::SameUpper, (1, 1));
            run_dw(DataFormat::NCHW, 20, 91, 91, 3, 3, PaddingSpec::SameUpper, (2, 2));
            run_dw(DataFormat::NCHW, 7, 130, 129, 3, 3, PaddingSpec::Valid, (1, 1));
            run_dw_batch(
                3,
                f32::datum_type(),
                DataFormat::NCHW,
                11,
                64,
                70,
                3,
                3,
                PaddingSpec::SameUpper,
                (1, 1),
            );
            run_dw_batch(
                2,
                f32::datum_type(),
                DataFormat::NCHW,
                5,
                120,
                100,
                5,
                5,
                PaddingSpec::Valid,
                (1, 1),
            );
        });
    }

    #[test]
    fn depthwise_contig_w_matches_reference() {
        // 48 kHz-like: NCHW, H=1, long W, kw=3. Inner loop is W.
        run_dw(DataFormat::NCHW, 16, 1, 64, 1, 3, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 32, 1, 481, 1, 3, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 8, 1, 17, 1, 3, PaddingSpec::SameUpper, (1, 1));
        // kw=1: taps a row apart, output still contiguous along W.
        run_dw(DataFormat::NCHW, 8, 12, 20, 3, 1, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 4, 9, 9, 3, 3, PaddingSpec::Valid, (1, 1));
        // 5x5 / 5x1 / 3x5: tap counts past the compile-time paths, so the inner loop runs
        // through the whole-tap-count kernel rather than a fallback.
        run_dw(DataFormat::NCHW, 16, 40, 40, 5, 5, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NCHW, 64, 20, 20, 5, 5, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NCHW, 8, 24, 24, 5, 5, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 8, 12, 20, 5, 1, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 8, 12, 20, 3, 5, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NCHW, 5, 13, 17, 3, 3, PaddingSpec::SameUpper, (2, 1));
        // Multi-row kernel: heights off the 4-row groups, widths off the pass width.
        for (h, w) in [(1, 33), (2, 40), (5, 47), (7, 64), (11, 100), (16, 16), (9, 31)] {
            run_dw(DataFormat::NCHW, 3, h, w, 3, 3, PaddingSpec::SameUpper, (1, 1));
            run_dw(DataFormat::NCHW, 3, h, w, 5, 5, PaddingSpec::SameUpper, (1, 1));
        }
        run_dw(DataFormat::NCHW, 3, 14, 19, 5, 5, PaddingSpec::SameLower, (1, 2));
        // 49, 81 and 121 taps take the vectorised kernel; 169 is past the limit and stays scalar.
        run_dw(DataFormat::NCHW, 8, 30, 30, 7, 7, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NCHW, 8, 30, 30, 9, 9, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NCHW, 8, 30, 30, 11, 11, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NCHW, 8, 30, 30, 13, 13, PaddingSpec::SameUpper, (1, 1));
        // Encoder DW: stride 2 / 3 along W (vld2 / vld3 path).
        run_dw(DataFormat::NCHW, 64, 1, 481, 1, 3, PaddingSpec::SameUpper, (1, 3));
        run_dw(DataFormat::NCHW, 64, 1, 161, 1, 3, PaddingSpec::SameUpper, (1, 2));
        run_dw(DataFormat::NCHW, 16, 1, 64, 1, 3, PaddingSpec::Valid, (1, 2));
    }

    #[test]
    fn depthwise_nhwc_f16_matches_reference() {
        let f16 = f16::datum_type();
        run_dw_dt(f16, DataFormat::NHWC, 3, 9, 9, 3, 3, PaddingSpec::Valid, (1, 1));
        run_dw_dt(f16, DataFormat::NHWC, 33, 12, 14, 3, 3, PaddingSpec::SameUpper, (1, 1));
        run_dw_dt(f16, DataFormat::NHWC, 64, 11, 13, 5, 5, PaddingSpec::SameUpper, (2, 2));
    }

    #[test]
    fn depthwise_nchw_f16_matches_reference() {
        let f16 = f16::datum_type();
        run_dw_dt(f16, DataFormat::NCHW, 8, 20, 20, 3, 3, PaddingSpec::SameUpper, (1, 1));
        run_dw_dt(f16, DataFormat::NCHW, 5, 41, 37, 3, 3, PaddingSpec::Valid, (1, 1));
        run_dw_dt(f16, DataFormat::NCHW, 4, 33, 35, 5, 5, PaddingSpec::SameUpper, (1, 1));
        run_dw_dt(f16, DataFormat::NCHW, 6, 29, 29, 3, 3, PaddingSpec::SameUpper, (2, 2));
        run_dw_dt(f16, DataFormat::NCHW, 3, 1, 481, 1, 3, PaddingSpec::Valid, (1, 1));
        for (h, w) in [(1, 32), (2, 33), (5, 40), (7, 64), (11, 65), (6, 227)] {
            run_dw_dt(f16, DataFormat::NCHW, 3, h, w, 3, 3, PaddingSpec::SameUpper, (1, 1));
            run_dw_dt(f16, DataFormat::NCHW, 3, h, w, 5, 5, PaddingSpec::SameUpper, (1, 1));
        }
        // Below the 32-wide f16 pass: the planes row kernel covers this width.
        run_dw_dt(f16, DataFormat::NCHW, 3, 9, 31, 3, 3, PaddingSpec::SameUpper, (1, 1));
        for w in [63usize, 64, 65, 100, 127] {
            run_dw_dt(f16, DataFormat::NCHW, 3, 6, w, 3, 3, PaddingSpec::SameUpper, (2, 2));
        }
        let pool = tract_linalg::multithread::Executor::multithread(4);
        tract_linalg::multithread::multithread_tract_scope(pool, || {
            run_dw_dt(f16, DataFormat::NCHW, 128, 20, 20, 3, 3, PaddingSpec::SameUpper, (1, 1));
        });
    }

    #[test]
    fn depthwise_nhwc_multithreaded_matches_reference() {
        let pool = tract_linalg::multithread::Executor::multithread(4);
        tract_linalg::multithread::multithread_tract_scope(pool, || {
            for dt in [f32::datum_type(), f16::datum_type()] {
                run_dw_dt(dt, DataFormat::NHWC, 64, 30, 30, 3, 3, PaddingSpec::SameUpper, (1, 1));
                run_dw_dt(dt, DataFormat::NHWC, 33, 40, 40, 3, 3, PaddingSpec::Valid, (1, 1));
                run_dw_dt(dt, DataFormat::NHWC, 200, 20, 20, 5, 5, PaddingSpec::SameUpper, (2, 2));
                run_dw_dt(dt, DataFormat::NHWC, 80, 25, 27, 3, 3, PaddingSpec::SameUpper, (2, 1));
            }
        });
    }

    #[test]
    fn depthwise_nhwc_matches_reference() {
        // DFN3-like depthwise convs: 1x3 along a long axis, strided or not.
        run_dw(DataFormat::NHWC, 3, 9, 9, 3, 3, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NHWC, 64, 100, 32, 1, 3, PaddingSpec::SameUpper, (1, 2));
        run_dw(DataFormat::NHWC, 64, 100, 16, 1, 3, PaddingSpec::SameUpper, (1, 2));
        run_dw(DataFormat::NHWC, 64, 100, 8, 1, 3, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NHWC, 64, 100, 8, 1, 1, PaddingSpec::Valid, (1, 1));
        run_dw(DataFormat::NHWC, 64, 100, 96, 5, 1, PaddingSpec::SameUpper, (1, 1));
        // Odd channel counts and small shapes: vector tails, narrow zones.
        run_dw(DataFormat::NHWC, 17, 12, 20, 3, 3, PaddingSpec::SameUpper, (1, 1));
        run_dw(DataFormat::NHWC, 8, 1, 64, 1, 3, PaddingSpec::Valid, (1, 3));
        run_dw(DataFormat::NHWC, 4, 1, 17, 1, 3, PaddingSpec::SameUpper, (1, 1));
    }
}
