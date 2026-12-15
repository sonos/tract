//! Dynamic-quantised linear layer: `y = (Wq · quant(x)) * (w_scale * x_scale) + bias`.
//!
//! `Wq` is a per-row i8 matrix prepared once, read as `w = scale * q` or, with a per-row offset
//! (see [`DynQuantGemm::with_offset`]), as `w = scale * q + offset`; the offset term is the row
//! offset times the sum of each quantised activation column. `x` is a float matrix quantised on the fly,
//! symmetric per tensor (`x_scale = max|x| / 127`). The matmul runs on an i8 kernel selected from the
//! platform, a block of `x` columns at a time: each block is quantised and packed into a small
//! reusable buffer, multiplied into an i32 tile buffer that stays in cache, and dequantised with the
//! bias straight into the float output.

use std::sync::Arc;

use tract_data::internal::*;

use crate::WeightType;
use crate::mmm::{
    AsInputValue, EagerPackedInput, FusedSpec, MMMInputValue, MatMatMul, MmmDispatch,
    PackedExoticFact, Query, ScratchSpace,
};
use crate::pack::PackedI8K4;

/// A float type [`DynQuantGemm::run`] reads activations from and writes results to.
pub trait DynQuantElem: Copy {
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
    fn gather_buffer(scratch: &mut DynQuantScratch) -> &mut Vec<Self>;

    /// Largest absolute value of `xs`.
    fn max_abs_slice(xs: &[Self]) -> f32 {
        let mut lanes = [0f32; 16];
        let (chunks, remainder) = xs.as_chunks::<16>();
        for c in chunks {
            for (l, &v) in lanes.iter_mut().zip(c) {
                let v = v.to_f32().abs();
                *l = if v > *l { v } else { *l };
            }
        }
        let mut max = 0f32;
        for &v in &lanes {
            max = if v > max { v } else { max };
        }
        for &v in remainder {
            let v = v.to_f32().abs();
            max = if v > max { v } else { max };
        }
        max
    }

    /// `dst[i] = src[i]`, for slices of equal length.
    fn from_f32_slice(src: &[f32], dst: &mut [Self]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = Self::from_f32(v);
        }
    }

    /// `dst[i] = src[i] * scale + bias + offset * col[i]` (the last term when given).
    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        scale: f32,
        bias: f32,
        correction: Option<(f32, &[f32])>,
    ) {
        let mut row = [0f32; MAX_BLOCK];
        let row = &mut row[..dst.len()];
        dequantize_f32(row, src, scale, bias, correction);
        Self::from_f32_slice(row, dst);
    }

    /// `dst[i] = quantize(src[i])`, for slices of equal length.
    fn quantize_into(src: &[Self], inv_scale: f32, dst: &mut [i8]) {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d = quantize(v, inv_scale);
        }
    }

    /// Quantises four rows of eight and interleaves them: `dst[4 * lane + row]`.
    fn quantize_4x8(rows: [&[Self; 8]; 4], inv_scale: f32, dst: &mut [i8; 32]) {
        for (kr, row) in rows.iter().enumerate() {
            for (lane, &v) in row.iter().enumerate() {
                dst[lane * 4 + kr] = quantize(v, inv_scale);
            }
        }
    }
}

impl DynQuantElem for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        v
    }
    fn gather_buffer(scratch: &mut DynQuantScratch) -> &mut Vec<Self> {
        &mut scratch.gathered_f32
    }

    fn dequantize_row(
        src: &[i32],
        dst: &mut [Self],
        scale: f32,
        bias: f32,
        correction: Option<(f32, &[f32])>,
    ) {
        dequantize_f32(dst, src, scale, bias, correction)
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_into(src: &[Self], inv_scale: f32, dst: &mut [i8]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            *d = neon::quantize_8(s, inv_scale);
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = quantize(v, inv_scale);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_4x8(rows: [&[Self; 8]; 4], inv_scale: f32, dst: &mut [i8; 32]) {
        neon::quantize_4x8(rows, inv_scale, dst)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn quantize_8_vec(src: &[f32; 8], inv_scale: f32) -> int8x8_t {
        unsafe {
            let inv = vdupq_n_f32(inv_scale);
            let lo = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr()), inv));
            let hi = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src.as_ptr().add(4)), inv));
            vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
        }
    }

    #[inline(always)]
    pub fn quantize_8(src: &[f32; 8], inv_scale: f32) -> [i8; 8] {
        let mut out = [0i8; 8];
        unsafe { vst1_s8(out.as_mut_ptr(), quantize_8_vec(src, inv_scale)) };
        out
    }

    /// Per-column sums of an 8-column K4 panel: 32 bytes per k block, column `c` at `4 * c..4 * c + 4`.
    pub fn panel_sums_8(panel: &[u8]) -> [i32; 8] {
        let mut out = [0i32; 8];
        unsafe {
            let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
            for block in panel.as_chunks::<32>().0 {
                let p = block.as_ptr() as *const i8;
                lo = vpadalq_s16(lo, vpaddlq_s8(vld1q_s8(p)));
                hi = vpadalq_s16(hi, vpaddlq_s8(vld1q_s8(p.add(16))));
            }
            vst1q_s32(out.as_mut_ptr(), lo);
            vst1q_s32(out.as_mut_ptr().add(4), hi);
        }
        out
    }

    #[inline(always)]
    pub fn quantize_4x8(rows: [&[f32; 8]; 4], inv_scale: f32, dst: &mut [i8; 32]) {
        unsafe {
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv_scale),
                quantize_8_vec(rows[1], inv_scale),
                quantize_8_vec(rows[2], inv_scale),
                quantize_8_vec(rows[3], inv_scale),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
    }
}

impl DynQuantElem for f16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16::to_f32(self)
    }
    #[inline(always)]
    fn from_f32(v: f32) -> Self {
        f16::from_f32(v)
    }
    fn gather_buffer(scratch: &mut DynQuantScratch) -> &mut Vec<Self> {
        &mut scratch.gathered_f16
    }

    #[cfg(target_arch = "aarch64")]
    fn max_abs_slice(xs: &[Self]) -> f32 {
        neon_f16::max_abs(xs)
    }

    #[cfg(target_arch = "aarch64")]
    fn from_f32_slice(src: &[f32], dst: &mut [Self]) {
        neon_f16::from_f32_slice(src, dst)
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_into(src: &[Self], inv_scale: f32, dst: &mut [i8]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            *d = neon_f16::quantize_8(s, inv_scale);
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = quantize(v, inv_scale);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn quantize_4x8(rows: [&[Self; 8]; 4], inv_scale: f32, dst: &mut [i8; 32]) {
        neon_f16::quantize_4x8(rows, inv_scale, dst)
    }
}

/// f16 conversions go through `fcvtl`/`fcvtn`, which need no fp16 target feature.
#[cfg(target_arch = "aarch64")]
mod neon_f16 {
    use std::arch::aarch64::*;
    use std::arch::asm;

    use tract_data::internal::f16;

    #[inline(always)]
    unsafe fn load_8(src: &[f16; 8]) -> uint16x8_t {
        unsafe { vld1q_u16(src.as_ptr() as *const u16) }
    }

    #[inline(always)]
    unsafe fn widen(v: uint16x8_t) -> (float32x4_t, float32x4_t) {
        let (lo, hi): (float32x4_t, float32x4_t);
        unsafe {
            asm!(
                "fcvtl {lo:v}.4s, {v:v}.4h",
                "fcvtl2 {hi:v}.4s, {v:v}.8h",
                v = in(vreg) v,
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack),
            );
        }
        (lo, hi)
    }

    #[inline(always)]
    unsafe fn narrow(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
        let out: uint16x8_t;
        unsafe {
            asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) lo,
                hi = in(vreg) hi,
                out = out(vreg) out,
                options(pure, nomem, nostack),
            );
        }
        out
    }

    #[inline(always)]
    unsafe fn quantize_8_vec(src: &[f16; 8], inv_scale: f32) -> int8x8_t {
        unsafe {
            let (lo, hi) = widen(load_8(src));
            let inv = vdupq_n_f32(inv_scale);
            let lo = vcvtnq_s32_f32(vmulq_f32(lo, inv));
            let hi = vcvtnq_s32_f32(vmulq_f32(hi, inv));
            vqmovn_s16(vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)))
        }
    }

    pub fn quantize_8(src: &[f16; 8], inv_scale: f32) -> [i8; 8] {
        let mut out = [0i8; 8];
        unsafe { vst1_s8(out.as_mut_ptr(), quantize_8_vec(src, inv_scale)) };
        out
    }

    pub fn quantize_4x8(rows: [&[f16; 8]; 4], inv_scale: f32, dst: &mut [i8; 32]) {
        unsafe {
            let q = int8x8x4_t(
                quantize_8_vec(rows[0], inv_scale),
                quantize_8_vec(rows[1], inv_scale),
                quantize_8_vec(rows[2], inv_scale),
                quantize_8_vec(rows[3], inv_scale),
            );
            vst4_s8(dst.as_mut_ptr(), q);
        }
    }

    pub fn max_abs(xs: &[f16]) -> f32 {
        let (chunks, remainder) = xs.as_chunks::<8>();
        let mut max = unsafe { vdupq_n_u16(0) };
        for c in chunks {
            unsafe { max = vmaxq_u16(max, vandq_u16(load_8(c), vdupq_n_u16(0x7fff))) };
        }
        let mut bits = unsafe { vmaxvq_u16(max) };
        for v in remainder {
            bits = bits.max(v.to_bits() & 0x7fff);
        }
        f16::from_bits(bits).to_f32()
    }

    pub fn from_f32_slice(src: &[f32], dst: &mut [f16]) {
        let (src8, tail) = src.as_chunks::<8>();
        let (dst8, dst_tail) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8) {
            unsafe {
                let v = narrow(vld1q_f32(s.as_ptr()), vld1q_f32(s.as_ptr().add(4)));
                vst1q_u16(d.as_mut_ptr() as *mut u16, v);
            }
        }
        for (d, &v) in dst_tail.iter_mut().zip(tail) {
            *d = f16::from_f32(v);
        }
    }
}

const TMP_BYTES: usize = 256 << 10;
const MAX_BLOCK: usize = 256;

pub struct DynQuantGemm {
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    weights: Box<dyn MMMInputValue>,
    weights_as_b: Option<Box<dyn MMMInputValue>>,
    scale: Vec<f32>,
    offset: Option<Vec<f32>>,
    bias: Option<Vec<f32>>,
    m: usize,
    k: usize,
}

impl std::fmt::Debug for DynQuantGemm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DynQuantGemm({}x{}, {})", self.m, self.k, self.mmm.name())
    }
}

/// Reusable buffers of one [`DynQuantGemm::run`] call.
#[derive(Default)]
pub struct DynQuantScratch {
    tmp: Vec<i32>,
    row_scale: Vec<f32>,
    row_offset: Vec<f32>,
    col_sum: Vec<f32>,
    space: Option<Box<dyn ScratchSpace>>,
    packed: Option<EagerPackedInput>,
    quantized: Vec<i8>,
    gathered_f32: Vec<f32>,
    gathered_f16: Vec<f16>,
}

/// Where the elements of a float matrix with `k` rows and `n` columns live in a slice: element
/// `(row, col)` is at `row * row_stride + col * col_stride`.
#[derive(Clone, Copy, Debug)]
pub struct MatrixLayout {
    pub row_stride: usize,
    pub col_stride: usize,
}

impl MatrixLayout {
    fn last_index(&self, rows: usize, cols: usize) -> usize {
        if rows == 0 || cols == 0 {
            0
        } else {
            (rows - 1) * self.row_stride + (cols - 1) * self.col_stride
        }
    }

    fn is_dense(&self, rows: usize, cols: usize) -> bool {
        (self.col_stride == 1 && self.row_stride == cols)
            || (self.row_stride == 1 && self.col_stride == rows)
    }
}

impl DynQuantGemm {
    /// `weights` is `m x k` row-major, `scale` has one entry per row, `bias` one per row too.
    pub fn new(
        weights: &[i8],
        m: usize,
        k: usize,
        scale: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> TractResult<DynQuantGemm> {
        Self::with_kernel(weights, m, k, scale, bias, None)
    }

    /// Like [`Self::new`], on the kernel called `kernel` when given instead of the platform's pick.
    pub fn with_kernel(
        weights: &[i8],
        m: usize,
        k: usize,
        scale: Vec<f32>,
        bias: Option<Vec<f32>>,
        kernel: Option<&str>,
    ) -> TractResult<DynQuantGemm> {
        ensure!(weights.len() == m * k, "weights hold {} items, expected {m}x{k}", weights.len());
        ensure!(scale.len() == m, "{} scales for {m} rows", scale.len());
        ensure!(bias.as_ref().is_none_or(|b| b.len() == m), "bias length differs from {m}");
        let query = Query {
            weight: WeightType::Plain(DatumType::I8),
            activation: DatumType::I8,
            accumulators: tvec!(DatumType::I32),
            store: Some(DatumType::I32),
            allow_extractor: false,
            m: Some(m),
            k: Some(k),
            n: None,
        };
        let dispatch = MmmDispatch::native();
        let (mmm, packing, _) = match kernel {
            None => dispatch.pick(&query),
            Some(name) => dispatch.suitable(&query).into_iter().find(|s| s.0.name() == name),
        }
        .context("no i8 matmul kernel on this platform")?;
        let weights_tensor = Tensor::from_shape(&[m, k], weights)?;
        let weights = mmm.packings()[packing].0.prepare_one(&weights_tensor, 1, 0)?;
        let (fmt_a, fmt_b) = &mmm.packings()[packing];
        let symmetric =
            match (fmt_a.downcast_ref::<PackedI8K4>(), fmt_b.downcast_ref::<PackedI8K4>()) {
                (Some(a), Some(b)) => a == b && mmm.mr() == mmm.nr(),
                _ => false,
            };
        let weights_as_b =
            if symmetric { Some(fmt_b.prepare_one(&weights_tensor, 1, 0)?) } else { None };
        Ok(DynQuantGemm { mmm, packing, weights, weights_as_b, scale, offset: None, bias, m, k })
    }

    /// Makes row `i` of the weights `scale[i] * q + offset[i]`.
    pub fn with_offset(mut self, offset: Vec<f32>) -> TractResult<DynQuantGemm> {
        ensure!(offset.len() == self.m, "{} offsets for {} rows", offset.len(), self.m);
        self.offset = Some(offset);
        Ok(self)
    }

    /// Names of the kernels the platform can run an i8 product with.
    pub fn kernel_names() -> Vec<String> {
        let query = Query {
            weight: WeightType::Plain(DatumType::I8),
            activation: DatumType::I8,
            accumulators: tvec!(DatumType::I32),
            store: Some(DatumType::I32),
            allow_extractor: false,
            m: None,
            k: None,
            n: None,
        };
        MmmDispatch::native().suitable(&query).iter().map(|s| s.0.name().to_string()).collect()
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn kernel_name(&self) -> &str {
        self.mmm.name()
    }

    /// `x` is `k x n`, `y` is `m x n`, both float, laid out as described by their layouts.
    pub fn run<T: DynQuantElem>(
        &self,
        scratch: &mut DynQuantScratch,
        x: &[T],
        x_layout: MatrixLayout,
        n: usize,
        y: &mut [T],
        y_layout: MatrixLayout,
    ) -> TractResult<()> {
        ensure!(x_layout.last_index(self.k, n) < x.len(), "input too short for its layout");
        let amax = max_abs(x, x_layout, self.k, n);
        self.run_source(scratch, amax, n, Source::Matrix(x, x_layout), y, y_layout)
    }

    /// Like [`Self::run`] for a `k x n` matrix that is not stored: `amax` is the largest absolute
    /// value it holds, and `fill(n0, nc, block)` writes its columns `n0..n0 + nc` into `block`,
    /// row major with `nc` columns.
    pub fn run_gathered<T: DynQuantElem>(
        &self,
        scratch: &mut DynQuantScratch,
        amax: f32,
        n: usize,
        fill: &mut dyn FnMut(usize, usize, &mut [T]),
        y: &mut [T],
        y_layout: MatrixLayout,
    ) -> TractResult<()> {
        self.run_source(scratch, amax, n, Source::Gather(fill), y, y_layout)
    }

    /// Mean nanoseconds per call of each phase of [`Self::run`] on a `k x n` activation matrix
    /// laid out with `n` contiguous, outputting `m x n` with `n` contiguous, plus a full-width
    /// product of the same operands on the platform kernel for reference.
    pub fn time_phases(
        &self,
        x: &[f32],
        n: usize,
        iters: usize,
    ) -> TractResult<Vec<(String, f64)>> {
        use std::time::Instant;
        let (m, k) = (self.m, self.k);
        ensure!(x.len() == k * n, "x must hold k*n items");
        let layout = MatrixLayout { row_stride: n, col_stride: 1 };
        let mut y = vec![0f32; m * n];
        let mut scratch = DynQuantScratch::default();
        let mean = |f: &mut dyn FnMut() -> TractResult<()>| -> TractResult<f64> {
            f()?;
            let t = Instant::now();
            for _ in 0..iters {
                f()?;
            }
            Ok(t.elapsed().as_nanos() as f64 / iters as f64)
        };
        let mut out = vec![];
        let mut amax = 0f32;
        out.push((
            "max_abs".to_string(),
            mean(&mut || {
                amax = std::hint::black_box(max_abs(x, layout, k, n));
                Ok(())
            })?,
        ));
        let inv_scale = 127.0 / amax;
        let mut q = vec![0i8; k * n];
        out.push((
            "quantise only".to_string(),
            mean(&mut || {
                f32::quantize_into(x, inv_scale, &mut q);
                std::hint::black_box(&q);
                Ok(())
            })?,
        ));
        let packings = &self.mmm.packings()[self.packing];
        let fmt = packings.0.downcast_ref::<PackedI8K4>().context("kernel does not take K4")?;
        let nr = self.mmm.mr();
        let block = ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr);
        let weights_b = self.weights_as_b.as_deref().context("kernel is not symmetric")?;
        let mut blocks = vec![];
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            let mut packed = empty_packed(fmt, k, block);
            pack_k4(&mut packed, fmt, x, layout, n0, nc, k, inv_scale)?;
            blocks.push((n0, nc, packed));
        }
        out.push((
            "quantise+pack".to_string(),
            mean(&mut || {
                for (n0, nc, packed) in blocks.iter_mut() {
                    pack_k4(packed, fmt, x, layout, *n0, *nc, k, inv_scale)?;
                }
                Ok(())
            })?,
        ));
        let mut tmp = vec![0i32; block * m];
        let mut space = unsafe { self.mmm.allocate_scratch_space() };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, block as isize) };
        out.push((
            "kernel loop (blocked)".to_string(),
            mean(&mut || {
                for (_, nc, packed) in blocks.iter() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(tmp.as_mut_ptr() as *mut u8, block * m * 4)
                    };
                    let (shape, strides) = ([m, *nc], [block as isize, 1]);
                    let mut view =
                        TensorViewMut::from_pod_bytes(DatumType::I32, bytes, &shape, &strides)?;
                    let store = unsafe { store_spec.wrap(&mut view) };
                    let uops = [
                        FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(packed),
                            b: AsInputValue::Borrowed(weights_b),
                            packing: self.packing,
                        },
                        FusedSpec::Store(store),
                    ];
                    unsafe { self.mmm.run_with_scratch_space(*nc, m, &mut *space, &uops)? };
                }
                Ok(())
            })?,
        ));
        let row_scale: Vec<f32> = self.scale.iter().map(|s| s * amax / 127.0).collect();
        out.push((
            "dequantise (blocked)".to_string(),
            mean(&mut || {
                for (n0, nc, _) in blocks.iter() {
                    dequantize_rows(
                        &tmp,
                        block,
                        &row_scale,
                        None,
                        self.bias.as_deref(),
                        &mut y,
                        layout,
                        *n0,
                        *nc,
                        m,
                    );
                }
                Ok(())
            })?,
        ));
        out.push((
            "whole run".to_string(),
            mean(&mut || self.run(&mut scratch, x, layout, n, &mut y, layout))?,
        ));
        let b_tensor = Tensor::from_shape(&[k, n], &q)?;
        let b_full = packings.1.prepare_one(&b_tensor, 0, 1)?;
        let stock_store = unsafe { self.mmm.c_from_data_and_strides(4, n as isize, 1) };
        let mut c = vec![0i32; m * n];
        out.push((
            "stock-style kernel (weights left, full n, [m][n] i32)".to_string(),
            mean(&mut || {
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, m * n * 4) };
                let (shape, strides) = ([m, n], [n as isize, 1]);
                let mut view =
                    TensorViewMut::from_pod_bytes(DatumType::I32, bytes, &shape, &strides)?;
                let store = unsafe { stock_store.wrap(&mut view) };
                let uops = [
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*self.weights),
                        b: AsInputValue::Borrowed(&*b_full),
                        packing: self.packing,
                    },
                    FusedSpec::Store(store),
                ];
                unsafe { self.mmm.run_with_scratch_space(m, n, &mut *space, &uops)? };
                Ok(())
            })?,
        ));
        Ok(out)
    }

    fn run_source<T: DynQuantElem>(
        &self,
        scratch: &mut DynQuantScratch,
        amax: f32,
        n: usize,
        mut source: Source<T>,
        y: &mut [T],
        y_layout: MatrixLayout,
    ) -> TractResult<()> {
        let (m, k) = (self.m, self.k);
        if n == 0 {
            return Ok(());
        }
        ensure!(y_layout.last_index(m, n) < y.len(), "output too short for its layout");
        let mut gathered = std::mem::take(T::gather_buffer(scratch));
        let x_scale = amax / 127.0;
        let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        scratch.row_scale.clear();
        scratch.row_scale.extend(self.scale.iter().map(|s| s * x_scale));
        scratch.row_offset.clear();
        if let Some(offset) = &self.offset {
            scratch.row_offset.extend(offset.iter().map(|o| o * x_scale));
        }

        let swap = self.weights_as_b.is_some() && y_layout.col_stride == 1;
        let nr = if swap { self.mmm.mr() } else { self.mmm.nr() };
        let block = ((TMP_BYTES / (4 * m.max(1))).clamp(nr, MAX_BLOCK) / nr * nr).max(nr);
        scratch.tmp.resize(block * m, 0);
        let packings = &self.mmm.packings()[self.packing];
        let packing_format = if swap { &packings.0 } else { &packings.1 };
        let k4 = packing_format.downcast_ref::<PackedI8K4>().cloned();
        if !unsafe { scratch.space.as_deref().is_some_and(|s| self.mmm.can_use_scratch_space(s)) } {
            scratch.space = Some(unsafe { self.mmm.allocate_scratch_space() });
        }
        let tile_stride = if swap { block } else { m };
        let store_spec = unsafe { self.mmm.c_from_data_and_strides(4, 1, tile_stride as isize) };
        for n0 in (0..n).step_by(block) {
            let nc = block.min(n - n0);
            let (x, x_layout, n0_in_x) = match &mut source {
                Source::Matrix(x, layout) => (*x, *layout, n0),
                Source::Gather(fill) => {
                    gathered.resize(k * nc, T::from_f32(0.0));
                    fill(n0, nc, &mut gathered);
                    (&gathered[..], MatrixLayout { row_stride: nc, col_stride: 1 }, 0)
                }
            };
            let boxed;
            let b: &dyn MMMInputValue = if let Some(fmt) = &k4 {
                let fits = scratch.packed.as_ref().is_some_and(|p| {
                    p.fact.k == k
                        && p.fact.format.downcast_ref::<PackedI8K4>() == Some(fmt)
                        && p.packed.len() >= block.div_ceil(fmt.r) * p.panel_bytes
                });
                if !fits {
                    scratch.packed = Some(empty_packed(fmt, k, block));
                }
                let packed = scratch.packed.as_mut().unwrap();
                pack_k4(packed, fmt, x, x_layout, n0_in_x, nc, k, inv_scale)?;
                if self.offset.is_some() {
                    column_sums_k4(packed, fmt.r, nc, &mut scratch.col_sum);
                }
                packed
            } else {
                scratch.quantized.clear();
                scratch.quantized.resize(k * nc, 0);
                for kk in 0..k {
                    for j in 0..nc {
                        scratch.quantized[kk * nc + j] = quantize(
                            x[kk * x_layout.row_stride + (n0_in_x + j) * x_layout.col_stride],
                            inv_scale,
                        );
                    }
                }
                if self.offset.is_some() {
                    scratch.col_sum.clear();
                    scratch.col_sum.resize(nc, 0.0);
                    for row in scratch.quantized.chunks_exact(nc) {
                        for (s, &q) in scratch.col_sum.iter_mut().zip(row) {
                            *s += q as f32;
                        }
                    }
                }
                let t = Tensor::from_shape(&[k, nc], &scratch.quantized)?;
                boxed = packing_format.prepare_one(&t, 0, 1)?;
                &*boxed
            };
            let tmp_bytes = unsafe {
                std::slice::from_raw_parts_mut(scratch.tmp.as_mut_ptr() as *mut u8, block * m * 4)
            };
            let (shape, strides) =
                if swap { ([m, nc], [block as isize, 1]) } else { ([nc, m], [m as isize, 1]) };
            let mut view =
                TensorViewMut::from_pod_bytes(DatumType::I32, tmp_bytes, &shape, &strides)?;
            let store = unsafe { store_spec.wrap(&mut view) };
            let (a, b) = match &self.weights_as_b {
                Some(weights) if swap => (b, &**weights),
                _ => (&*self.weights, b),
            };
            let uops = [
                FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(a),
                    b: AsInputValue::Borrowed(b),
                    packing: self.packing,
                },
                FusedSpec::Store(store),
            ];
            let (rows, cols) = if swap { (nc, m) } else { (m, nc) };
            unsafe {
                self.mmm.run_with_scratch_space(
                    rows,
                    cols,
                    &mut **scratch.space.as_mut().unwrap(),
                    &uops,
                )?
            };
            let correction = self
                .offset
                .is_some()
                .then_some(Correction { row: &scratch.row_offset, col: &scratch.col_sum });
            if swap {
                dequantize_rows(
                    &scratch.tmp,
                    block,
                    &scratch.row_scale,
                    correction,
                    self.bias.as_deref(),
                    y,
                    y_layout,
                    n0,
                    nc,
                    m,
                );
                continue;
            }
            dequantize(
                &scratch.tmp[..nc * m],
                &scratch.row_scale,
                correction,
                self.bias.as_deref(),
                y,
                y_layout,
                n0,
                nc,
                m,
            );
        }
        *T::gather_buffer(scratch) = gathered;
        Ok(())
    }
}

/// Per-row offsets (already times the activation scale) and per-column sums of the quantised
/// activations; adds `row[i] * col[j]` to output `(i, j)`.
#[derive(Clone, Copy)]
struct Correction<'a> {
    row: &'a [f32],
    col: &'a [f32],
}

#[inline(always)]
fn dequantize_f32(
    dst: &mut [f32],
    src: &[i32],
    scale: f32,
    bias: f32,
    correction: Option<(f32, &[f32])>,
) {
    match correction {
        None => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s as f32 * scale + bias;
            }
        }
        Some((offset, col)) => {
            for ((d, &s), &c) in dst.iter_mut().zip(src).zip(col) {
                *d = s as f32 * scale + bias + offset * c;
            }
        }
    }
}

#[inline(always)]
fn correct(c: Option<Correction>, mi: usize, j: usize) -> f32 {
    c.map_or(0.0, |c| c.row[mi] * c.col[j])
}

fn column_sums_k4(packed: &EagerPackedInput, r: usize, nc: usize, sums: &mut Vec<f32>) {
    sums.clear();
    sums.resize(nc.div_ceil(r) * r, 0.0);
    for (panel, sums) in
        packed.packed.chunks_exact(packed.panel_bytes).zip(sums.chunks_exact_mut(r))
    {
        let mut acc = [0i32; 64];
        let acc = &mut acc[..r];
        #[cfg(target_arch = "aarch64")]
        if r == 8 {
            acc.copy_from_slice(&neon::panel_sums_8(panel));
        }
        #[cfg(target_arch = "aarch64")]
        let panel = if r == 8 { &panel[..0] } else { panel };
        for group in panel.chunks_exact(r * 4) {
            for (a, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
                *a += quad.iter().map(|&b| b as i8 as i32).sum::<i32>();
            }
        }
        for (s, a) in sums.iter_mut().zip(acc) {
            *s = *a as f32;
        }
    }
}

enum Source<'a, T> {
    Matrix(&'a [T], MatrixLayout),
    Gather(&'a mut dyn FnMut(usize, usize, &mut [T])),
}

#[inline(always)]
fn quantize<T: DynQuantElem>(v: T, inv_scale: f32) -> i8 {
    (v.to_f32() * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8
}

fn max_abs<T: DynQuantElem>(x: &[T], layout: MatrixLayout, rows: usize, cols: usize) -> f32 {
    if layout.is_dense(rows, cols) {
        return T::max_abs_slice(&x[..rows * cols]);
    }
    let mut max = 0f32;
    for r in 0..rows {
        for c in 0..cols {
            let v = x[r * layout.row_stride + c * layout.col_stride].to_f32().abs();
            max = if v > max { v } else { max };
        }
    }
    max
}

fn empty_packed(fmt: &PackedI8K4, k: usize, block: usize) -> EagerPackedInput {
    let panel_bytes = fmt.single_panel_len(k);
    let panels = block.div_ceil(fmt.r);
    let blob = unsafe { Blob::new_for_size_and_align(panels * panel_bytes, fmt.alignment()) };
    EagerPackedInput {
        fact: PackedExoticFact { format: Box::new(fmt.clone()), mn: block.to_dim(), k },
        packed: Arc::new(blob),
        panel_bytes,
        mn: block,
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_k4<T: DynQuantElem>(
    packed: &mut EagerPackedInput,
    fmt: &PackedI8K4,
    x: &[T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    k: usize,
    inv_scale: f32,
) -> TractResult<()> {
    let r = fmt.r;
    let panel_bytes = packed.panel_bytes;
    packed.mn = nc;
    packed.fact.mn = nc.to_dim();
    let blob = Arc::get_mut(&mut packed.packed).context("packed block still shared")?;
    let out = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr() as *mut i8, blob.len()) };
    let used = nc.div_ceil(r) * panel_bytes;
    out[..used].fill(0);
    let row_pass = r == 8 && layout.col_stride == 1 && layout.row_stride != 1;
    if row_pass {
        for kb in 0..k / 4 {
            for p in 0..nc / 8 {
                let first = n0 + p * 8;
                let row = |kr: usize| -> &[T; 8] {
                    x[(kb * 4 + kr) * layout.row_stride + first..][..8].try_into().unwrap()
                };
                let dst: &mut [i8; 32] =
                    (&mut out[p * panel_bytes + kb * 32..][..32]).try_into().unwrap();
                T::quantize_4x8([row(0), row(1), row(2), row(3)], inv_scale, dst);
            }
        }
    }
    for (p, panel) in out[..used].chunks_exact_mut(panel_bytes).enumerate() {
        let cols = r.min(nc - p * r);
        let first = (n0 + p * r) * layout.col_stride;
        let mut done = 0;
        if layout.row_stride == 1 {
            done = k / 4 * 4;
            let mut buf = [0i8; 64];
            for lm in 0..cols {
                let src = &x[first + lm * layout.col_stride..][..done];
                for (chunk, src) in src.chunks(64).enumerate() {
                    let q = &mut buf[..src.len()];
                    T::quantize_into(src, inv_scale, q);
                    for (g, q) in q.as_chunks::<4>().0.iter().enumerate() {
                        let kb = chunk * 16 + g;
                        panel[kb * r * 4 + lm * 4..][..4].copy_from_slice(q);
                    }
                }
            }
        } else if row_pass && cols == 8 {
            done = k / 4 * 4;
        }
        for kk in done..k {
            let dst = &mut panel[(kk / 4) * r * 4 + kk % 4..];
            let row = kk * layout.row_stride + first;
            for lm in 0..cols {
                dst[lm * 4] = quantize(x[row + lm * layout.col_stride], inv_scale);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dequantize_rows<T: DynQuantElem>(
    tmp: &[i32],
    tmp_stride: usize,
    row_scale: &[f32],
    correction: Option<Correction>,
    bias: Option<&[f32]>,
    y: &mut [T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    m: usize,
) {
    for mi in 0..m {
        let (sc, bi) = (row_scale[mi], bias.map_or(0.0, |b| b[mi]));
        T::dequantize_row(
            &tmp[mi * tmp_stride..][..nc],
            &mut y[mi * layout.row_stride + n0..][..nc],
            sc,
            bi,
            correction.map(|c| (c.row[mi], c.col)),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn dequantize<T: DynQuantElem>(
    tmp: &[i32],
    row_scale: &[f32],
    correction: Option<Correction>,
    bias: Option<&[f32]>,
    y: &mut [T],
    layout: MatrixLayout,
    n0: usize,
    nc: usize,
    m: usize,
) {
    let b = |mi: usize| bias.map_or(0.0, |b| b[mi]);
    if layout.row_stride == 1 {
        for j in 0..nc {
            let dst = &mut y[(n0 + j) * layout.col_stride..][..m];
            let src = &tmp[j * m..][..m];
            match (bias, correction) {
                (Some(bias), None) => {
                    for ((d, &s), (&sc, &bi)) in
                        dst.iter_mut().zip(src).zip(row_scale.iter().zip(bias))
                    {
                        *d = T::from_f32(s as f32 * sc + bi);
                    }
                }
                (None, None) => {
                    for ((d, &s), &sc) in dst.iter_mut().zip(src).zip(row_scale) {
                        *d = T::from_f32(s as f32 * sc);
                    }
                }
                (_, Some(c)) => {
                    for (mi, (d, &s)) in dst.iter_mut().zip(src).enumerate() {
                        *d = T::from_f32(s as f32 * row_scale[mi] + b(mi) + c.row[mi] * c.col[j]);
                    }
                }
            }
        }
    } else if layout.col_stride == 1 {
        let (m4, nc4) = (m / 4 * 4, nc / 4 * 4);
        for mi in (0..m4).step_by(4) {
            let sc: [f32; 4] = row_scale[mi..mi + 4].try_into().unwrap();
            let bi: [f32; 4] = bias.map_or([0.0; 4], |b| b[mi..mi + 4].try_into().unwrap());
            for j in (0..nc4).step_by(4) {
                let mut t = [[0f32; 4]; 4];
                for dj in 0..4 {
                    let s = &tmp[(j + dj) * m + mi..][..4];
                    for dm in 0..4 {
                        t[dm][dj] =
                            s[dm] as f32 * sc[dm] + bi[dm] + correct(correction, mi + dm, j + dj);
                    }
                }
                for (dm, row) in t.iter().enumerate() {
                    for (d, &v) in
                        y[(mi + dm) * layout.row_stride + n0 + j..][..4].iter_mut().zip(row)
                    {
                        *d = T::from_f32(v);
                    }
                }
            }
        }
        for mi in 0..m {
            let (sc, bi) = (row_scale[mi], b(mi));
            let from = if mi < m4 { nc4 } else { 0 };
            for j in from..nc {
                y[mi * layout.row_stride + n0 + j] =
                    T::from_f32(tmp[j * m + mi] as f32 * sc + bi + correct(correction, mi, j));
            }
        }
    } else {
        for mi in 0..m {
            for j in 0..nc {
                y[mi * layout.row_stride + (n0 + j) * layout.col_stride] = T::from_f32(
                    tmp[j * m + mi] as f32 * row_scale[mi] + b(mi) + correct(correction, mi, j),
                );
            }
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn reference(
        w: &[i8],
        scale: &[f32],
        offset: Option<&[f32]>,
        bias: &[f32],
        x: &[f32],
        xl: MatrixLayout,
        m: usize,
        k: usize,
        n: usize,
    ) -> Vec<f32> {
        let amax = (0..k)
            .flat_map(|r| (0..n).map(move |c| (r, c)))
            .map(|(r, c)| x[r * xl.row_stride + c * xl.col_stride].abs())
            .fold(0f32, f32::max);
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut y = vec![0f32; m * n];
        for mi in 0..m {
            for c in 0..n {
                let q = |r: usize| quantize(x[r * xl.row_stride + c * xl.col_stride], inv) as i32;
                let acc: i32 = (0..k).map(|r| w[mi * k + r] as i32 * q(r)).sum();
                let sum: i32 = (0..k).map(q).sum();
                let off = offset.map_or(0.0, |o| o[mi] * sum as f32);
                y[mi * n + c] = (acc as f32 * scale[mi] + off) * (amax / 127.0) + bias[mi];
            }
        }
        y
    }

    fn check(
        m: usize,
        k: usize,
        n: usize,
        x_transposed: bool,
        y_transposed: bool,
        with_offset: bool,
    ) {
        let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
        let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
        let x: Vec<f32> = (0..k * n).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
        let xl = if x_transposed {
            MatrixLayout { row_stride: 1, col_stride: k }
        } else {
            MatrixLayout { row_stride: n, col_stride: 1 }
        };
        let yl = if y_transposed {
            MatrixLayout { row_stride: 1, col_stride: m }
        } else {
            MatrixLayout { row_stride: n, col_stride: 1 }
        };
        let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
        let expected =
            reference(&w, &scale, with_offset.then_some(&offset[..]), &bias, &x, xl, m, k, n);
        for kernel in DynQuantGemm::kernel_names() {
            let mut gemm = DynQuantGemm::with_kernel(
                &w,
                m,
                k,
                scale.clone(),
                Some(bias.clone()),
                Some(&kernel),
            )
            .unwrap();
            if with_offset {
                gemm = gemm.with_offset(offset.clone()).unwrap();
            }
            let mut y = vec![0f32; m * n];
            gemm.run(&mut DynQuantScratch::default(), &x, xl, n, &mut y, yl).unwrap();
            compare(&y, &expected, yl, m, n, k, &kernel);
        }
    }

    fn compare(
        y: &[f32],
        expected: &[f32],
        yl: MatrixLayout,
        m: usize,
        n: usize,
        k: usize,
        kernel: &str,
    ) {
        for mi in 0..m {
            for c in 0..n {
                let got = y[mi * yl.row_stride + c * yl.col_stride];
                let want = expected[mi * n + c];
                assert!(
                    (got - want).abs() <= 1e-3 * want.abs().max(1.0),
                    "{} m={m} k={k} n={n} [{mi},{c}] {got} != {want}",
                    kernel
                );
            }
        }
    }

    #[test]
    fn f16_matches_f32() {
        for (m, k, n) in [(13, 7, 19), (96, 48, 300), (160, 320, 618)] {
            let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
            let scale: Vec<f32> = (0..m).map(|i| 0.01 + i as f32 * 0.001).collect();
            let offset: Vec<f32> = (0..m).map(|i| 0.3 - i as f32 * 0.02).collect();
            let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.1 - 1.0).collect();
            let x: Vec<f16> = (0..k * n)
                .map(|i| f16::from_f32(((i * 53 + 7) % 201) as f32 / 40.0 - 2.5))
                .collect();
            let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
            let layout = MatrixLayout { row_stride: n, col_stride: 1 };
            let gemm = DynQuantGemm::new(&w, m, k, scale, Some(bias))
                .unwrap()
                .with_offset(offset)
                .unwrap();
            let mut want = vec![0f32; m * n];
            gemm.run(&mut DynQuantScratch::default(), &xf, layout, n, &mut want, layout).unwrap();
            let mut got = vec![f16::ZERO; m * n];
            gemm.run(&mut DynQuantScratch::default(), &x, layout, n, &mut got, layout).unwrap();
            for (g, w) in got.iter().zip(&want) {
                assert!((g.to_f32() - w).abs() <= 2e-3 * w.abs().max(1.0), "{g} != {w}");
            }
        }
    }

    #[test]
    fn matches_reference() {
        for (m, k, n) in [(1, 1, 1), (8, 4, 8), (13, 7, 19), (96, 48, 300), (40, 160, 1)] {
            for xt in [false, true] {
                for yt in [false, true] {
                    check(m, k, n, xt, yt, false);
                    check(m, k, n, xt, yt, true);
                }
            }
        }
    }
}
