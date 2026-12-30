//! Cache-blocked Winograd F(2,3) convolution on f16 images.
//!
//! Rows of 2x2 output tiles are processed in blocks small enough for the transformed input and
//! the products of a block to stay in cache. For each block the input transform writes straight
//! into the packed right-hand panels of an f16 matrix kernel, one operand per transform point,
//! the kernel multiplies each against the matching pre-packed `U`, and the output transform
//! reads the products back and adds the bias. The transforms are f16 NEON kernels.

use std::cell::RefCell;

use tract_data::internal::*;

use crate::frame::mmm::{
    AsInputValue, FusedSpec, MMMInputFormat, MMMInputValue, MatMatMul, MmmDispatch, OutputStore,
    PackedExoticFact, Query, ScratchSpace,
};
use crate::pack::PackedFormat;

/// Transform points of F(2,3): the 4x4 transformed tile.
const POINTS: usize = 16;
/// Tiles per transform vector, and the width of the kernel's right-hand panels.
const LANES: usize = 8;
/// Largest finite f16 value; transform entries past it become infinities when cast.
const F16_MAX: f32 = 65504.0;
const PAD_ELEMENTS: usize = 32;

/// Shape of a 3x3, stride 1, dilation 1 convolution over one `[ci, in_h, in_w]` image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Geometry {
    pub in_h: usize,
    pub in_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
    pub out_h: usize,
    pub out_w: usize,
}

impl Geometry {
    fn tiles_h(&self) -> usize {
        self.out_h.div_ceil(2)
    }

    /// Tiles per row, rounded up to whole transform vectors.
    fn row_tiles(&self) -> usize {
        self.out_w.div_ceil(2).next_multiple_of(LANES)
    }

    /// Tiles the products cover, padding columns included.
    pub fn tiles(&self) -> usize {
        self.tiles_h() * self.row_tiles()
    }
}

/// `G g G^T` of every `[co, ci]` 3x3 kernel, as `POINTS` matrices of `[co, ci]`.
fn transform_kernel(kernel: &[f32], co: usize, ci: usize) -> Vec<f32> {
    let mut u = vec![0f32; POINTS * co * ci];
    for (pair, g) in kernel.as_chunks::<9>().0.iter().enumerate() {
        let rows: [[f32; 3]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|k| match r {
                0 => g[k],
                1 => 0.5 * (g[k] + g[3 + k] + g[6 + k]),
                2 => 0.5 * (g[k] - g[3 + k] + g[6 + k]),
                _ => g[6 + k],
            })
        });
        for (r, row) in rows.iter().enumerate() {
            let cols = [
                row[0],
                0.5 * (row[0] + row[1] + row[2]),
                0.5 * (row[0] - row[1] + row[2]),
                row[2],
            ];
            for (c, value) in cols.iter().enumerate() {
                u[(4 * r + c) * co * ci + pair] = *value;
            }
        }
    }
    u
}

/// A 3x3, stride 1, dilation 1 convolution with constant kernel and bias, on one f16 image.
#[derive(Debug)]
pub struct WinogradF16Conv {
    geo: Geometry,
    ci: usize,
    co: usize,
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    b_format: PackedFormat,
    u: Vec<Box<dyn MMMInputValue>>,
    /// Largest per-point, per-output-channel sum of `|U|` over input channels, over the
    /// stored f16 values.
    u_l1_max: f32,
    kernel: Vec<f32>,
    bias: Vec<f32>,
    bias_max: f32,
    block_rows: usize,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
struct Panels {
    addr: usize,
    panel_bytes: usize,
    mn: usize,
    fact: PackedExoticFact,
}

impl std::fmt::Display for Panels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Winograd panels {}", self.fact)
    }
}

impl MMMInputValue for Panels {
    fn format(&self) -> &dyn MMMInputFormat {
        &*self.fact.format
    }
    fn scratch_panel_buffer_layout(&self) -> Option<std::alloc::Layout> {
        None
    }
    fn panel_bytes(&self, i: usize, _buffer: Option<*mut u8>) -> TractResult<*const u8> {
        Ok((self.addr + i * self.panel_bytes) as *const u8)
    }
    fn mn(&self) -> usize {
        self.mn
    }
    fn k(&self) -> usize {
        self.fact.k
    }
    fn exotic_fact(&self) -> &dyn ExoticFact {
        &self.fact
    }
    fn extract_at_mn_f16(&self, _mn: usize, _slice: &mut [f16]) -> TractResult<()> {
        bail!("Winograd panels are not extractable")
    }
    fn extract_at_mn_f32(&self, _mn: usize, _slice: &mut [f32]) -> TractResult<()> {
        bail!("Winograd panels are not extractable")
    }
}

#[derive(Default)]
struct Work {
    v: Vec<f16>,
    m: Vec<f16>,
    scratch: Option<Box<dyn ScratchSpace>>,
}

thread_local! {
    static WORK: RefCell<Work> = RefCell::new(Work::default());
}

fn aligned(buffer: &mut Vec<f16>, len: usize, alignment_bytes: usize) -> &mut [f16] {
    let slack = alignment_bytes.max(64) / 2;
    if buffer.len() < len + slack {
        *buffer = vec![f16::ZERO; len + slack];
    }
    let skip = buffer.as_ptr().align_offset(slack * 2);
    &mut buffer[skip..][..len]
}

impl WinogradF16Conv {
    /// The kernel the products would run on for these channel counts, when it takes the plain
    /// f16 panels the transforms write.
    fn kernel_for(
        (ci, co): (usize, usize),
        tiles: usize,
    ) -> TractResult<(Box<dyn MatMatMul>, usize, PackedFormat, PackedFormat)> {
        ensure!(has_f16_transforms(), "No f16 vector arithmetic");
        let query = Query {
            allow_extractor: false,
            ..Query::plain(f16::datum_type(), Some(co), Some(ci), Some(tiles))
        };
        let dispatch = MmmDispatch::native();
        let attempt = |(mmm, packing, _): crate::frame::mmm::Suitable| {
            let (a_format, b_format) = &mmm.packings()[packing];
            let plain = |f: &dyn MMMInputFormat| {
                f.downcast_ref::<PackedFormat>().filter(|f| f.dt == f16::datum_type()).cloned()
            };
            let (Some(a_format), Some(b_format)) = (plain(&**a_format), plain(&**b_format)) else {
                return None;
            };
            if mmm.nr() != LANES
                || ci % b_format.k_alignment() != 0
                || ci % a_format.k_alignment() != 0
            {
                return None;
            }
            Some((mmm, packing, a_format, b_format))
        };
        if let Some(picked) = dispatch.pick(&query).and_then(attempt) {
            return Ok(picked);
        }
        let mut candidates: Vec<_> = dispatch
            .suitable(&query)
            .into_iter()
            .filter(|(mmm, _, extractor)| extractor.is_none() && mmm.nr() == LANES)
            .collect();
        crate::frame::mmm::retain_best(&mut candidates);
        candidates
            .into_iter()
            .find_map(attempt)
            .context("No 8-wide plain f16 matrix multiplication kernel")
    }

    /// Whether a convolution of these channel counts and geometry has a kernel to run on.
    pub fn supported(channels: (usize, usize), geo: &Geometry) -> bool {
        geo.out_h > 0 && geo.out_w > 0 && Self::kernel_for(channels, geo.tiles()).is_ok()
    }

    /// A convolution of `[ci, in_h, in_w]` by `kernel` (`[co, ci, 3, 3]`) plus `bias` (`[co]`),
    /// processing blocks of tile rows whose transformed input and products take about
    /// `block_bytes`.
    pub fn new(
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: Geometry,
        block_bytes: usize,
    ) -> TractResult<Self> {
        ensure!(kernel.len() == co * ci * 9 && bias.len() == co);
        ensure!(geo.out_h > 0 && geo.out_w > 0, "Winograd needs a non-empty output");
        ensure!(bias.iter().all(|b| b.is_finite() && b.abs() <= F16_MAX), "Bias overflows f16");
        let (mmm, packing, a_format, b_format) = Self::kernel_for((ci, co), geo.tiles())?;
        let u_full = transform_kernel(kernel, co, ci);
        ensure!(
            u_full.iter().all(|v| v.is_finite() && v.abs() <= F16_MAX),
            "Transformed kernel overflows f16"
        );
        let u_f16: Vec<Vec<f16>> = u_full
            .chunks_exact(co * ci)
            .map(|u| u.iter().map(|v| f16::from_f32(*v)).collect())
            .collect();
        let u_l1_max = u_f16
            .iter()
            .flat_map(|u| {
                (0..co)
                    .map(move |o| u[o * ci..][..ci].iter().map(|v| v.to_f32().abs()).sum::<f32>())
            })
            .fold(0f32, f32::max);
        let u = u_f16
            .iter()
            .map(|u| a_format.prepare_one(&Tensor::from_shape(&[co, ci], u)?, 1, 0))
            .collect::<TractResult<Vec<_>>>()?;
        let per_row = 2 * POINTS * (ci + co) * geo.row_tiles();
        let block_rows = (block_bytes / per_row).clamp(1, geo.tiles_h());
        Ok(WinogradF16Conv {
            geo,
            ci,
            co,
            mmm,
            packing,
            b_format,
            u,
            u_l1_max,
            kernel: kernel.to_vec(),
            bias_max: bias.iter().map(|b| b.abs()).fold(0f32, f32::max),
            bias: bias.to_vec(),
            block_rows,
        })
    }

    /// Name of the matrix kernel the products run on.
    pub fn kernel_name(&self) -> &str {
        self.mmm.name()
    }

    /// Tile rows per block.
    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    /// Fused multiply-adds of the products.
    pub fn fmas(&self) -> usize {
        POINTS * self.co * self.ci * self.geo.tiles()
    }

    /// Convolves `input` (`[ci, in_h, in_w]`) into `output` (`[co, out_h, out_w]`).
    pub fn run(&self, input: &[f16], output: &mut [f16]) -> TractResult<()> {
        let geo = &self.geo;
        ensure!(input.len() == self.ci * geo.in_h * geo.in_w);
        ensure!(output.len() == self.co * geo.out_h * geo.out_w);
        // Every transform entry is a combination of at most four input values, every
        // product sums `ci` of those against `U`, and every output sums nine products plus
        // the bias, all in f16; past F16_MAX those stages overflow to infinities whose
        // later cancellations yield NaNs.
        let mut a_max = 0f32;
        let mut finite = true;
        for v in input {
            let x = v.to_f32();
            finite &= x.is_finite();
            a_max = a_max.max(x.abs());
        }
        if !finite
            || 4.0 * a_max > F16_MAX
            || 36.0 * self.u_l1_max * a_max + self.bias_max > F16_MAX
        {
            self.run_direct(input, output);
            return Ok(());
        }
        WORK.with(|work| self.run_with(&mut work.borrow_mut(), input, output))
    }

    fn run_direct(&self, input: &[f16], output: &mut [f16]) {
        let geo = &self.geo;
        for o in 0..self.co {
            for r in 0..geo.out_h {
                for c in 0..geo.out_w {
                    let mut sum = self.bias[o];
                    for i in 0..self.ci {
                        for a in 0..3 {
                            for b in 0..3 {
                                let yy = (r + a) as isize - geo.pad_h as isize;
                                let xx = (c + b) as isize - geo.pad_w as isize;
                                if yy < 0
                                    || xx < 0
                                    || yy >= geo.in_h as isize
                                    || xx >= geo.in_w as isize
                                {
                                    continue;
                                }
                                sum += self.kernel[((o * self.ci + i) * 3 + a) * 3 + b]
                                    * input[(i * geo.in_h + yy as usize) * geo.in_w + xx as usize]
                                        .to_f32();
                            }
                        }
                    }
                    output[(o * geo.out_h + r) * geo.out_w + c] = f16::from_f32(sum);
                }
            }
        }
    }

    fn run_with(&self, work: &mut Work, input: &[f16], output: &mut [f16]) -> TractResult<()> {
        let geo = &self.geo;
        let (nr, mr) = (self.mmm.nr(), self.mmm.mr());
        let row_tiles = geo.row_tiles();
        let block_tiles = self.block_rows * row_tiles;
        let panel = self.b_format.single_panel_len(self.ci);
        let point = (block_tiles / nr) * panel + PAD_ELEMENTS;
        let m_point = block_tiles + PAD_ELEMENTS;
        let v = aligned(&mut work.v, POINTS * point, self.b_format.alignment());
        let v_addr = v.as_ptr() as usize;
        let m = aligned(&mut work.m, self.co * POINTS * m_point, 64);
        let m_ptr = m.as_mut_ptr();
        // SAFETY: the scratch space is only handed to the kernel that allocated or accepted it.
        unsafe {
            if !work.scratch.as_deref().is_some_and(|s| self.mmm.can_use_scratch_space(s)) {
                work.scratch = Some(self.mmm.allocate_scratch_space());
            }
        }
        let scratch = work.scratch.as_deref_mut().context("No scratch space")?;
        let fact = PackedExoticFact {
            format: Box::new(self.b_format.clone()),
            mn: block_tiles.to_dim(),
            k: self.ci,
        };
        let panels: Vec<Panels> = (0..POINTS)
            .map(|p| Panels {
                addr: v_addr + 2 * p * point,
                panel_bytes: 2 * panel,
                mn: block_tiles,
                fact: fact.clone(),
            })
            .collect();
        let row_byte_stride = (2 * POINTS * m_point) as isize;
        let store = |p: usize| OutputStore {
            // SAFETY: point `p` of the products is inside the `m` allocation.
            ptr: unsafe { m_ptr.add(p * m_point) } as *mut u8,
            row_byte_stride,
            col_byte_stride: 2,
            panel_row_byte_stride: row_byte_stride * mr as isize,
            panel_col_byte_stride: 2 * nr as isize,
            item_size: 2,
            item_count: self.co * POINTS * m_point,
            datum_type: f16::datum_type(),
            ker_item_size: crate::frame::mmm::ker_item_size(f16::datum_type()),
        };
        let mut stage = Stage::new(row_tiles);
        for ty0 in (0..geo.tiles_h()).step_by(self.block_rows) {
            let rows = self.block_rows.min(geo.tiles_h() - ty0);
            self.input_block(input, v, &mut stage, (ty0, rows), (point, panel));
            for (p, panel) in panels.iter().enumerate() {
                let specs = [
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*self.u[p]),
                        b: AsInputValue::Borrowed(panel),
                        packing: self.packing,
                    },
                    FusedSpec::Store(store(p)),
                ];
                // SAFETY: `a` is `co x ci`, `b` holds `block_tiles >= n` columns of `ci` rows,
                // and the store covers `co x n` values of the point's slice of `m`.
                unsafe {
                    self.mmm.run_with_scratch_space(
                        self.co,
                        rows * row_tiles,
                        &mut *scratch,
                        &specs,
                    )?
                };
            }
            // SAFETY: the kernels are done with `m`, which only this thread holds.
            let m = unsafe { std::slice::from_raw_parts(m_ptr, self.co * POINTS * m_point) };
            self.output_block(m, m_point, &mut stage, (ty0, rows), output);
        }
        Ok(())
    }

    fn input_block(
        &self,
        input: &[f16],
        v: &mut [f16],
        stage: &mut Stage,
        (ty0, rows): (usize, usize),
        (point, panel): (usize, usize),
    ) {
        let geo = &self.geo;
        let row_tiles = geo.row_tiles();
        let width = stage.width;
        let used = geo.in_w.min(width.saturating_sub(geo.pad_w));
        for c in 0..self.ci {
            let plane = &input[c * geo.in_h * geo.in_w..][..geo.in_h * geo.in_w];
            for ly in 0..rows {
                for r in 0..4 {
                    let y = (2 * (ty0 + ly) + r) as isize - geo.pad_h as isize;
                    let line = &mut stage.window[r * width + geo.pad_w..][..used];
                    if y >= 0 && (y as usize) < geo.in_h {
                        line.copy_from_slice(&plane[y as usize * geo.in_w..][..used]);
                    } else {
                        line.fill(f16::ZERO);
                    }
                }
                for g in 0..row_tiles / LANES {
                    let tile_panel = ly * row_tiles / LANES + g;
                    let at = tile_panel * panel + c * LANES;
                    assert!(at + (POINTS - 1) * point + LANES <= v.len());
                    // SAFETY: the window holds `width >= 16 * (row_tiles / LANES) + 2` columns of
                    // four rows, and the assert keeps the 16 stores inside `v`.
                    unsafe {
                        input_transform_8(
                            stage.window.as_ptr().add(16 * g),
                            2 * width,
                            v.as_mut_ptr().add(at),
                            2 * point,
                        )
                    }
                }
            }
        }
    }

    fn output_block(
        &self,
        m: &[f16],
        m_point: usize,
        stage: &mut Stage,
        (ty0, rows): (usize, usize),
        output: &mut [f16],
    ) {
        let geo = &self.geo;
        let row_tiles = geo.row_tiles();
        for (c, bias) in self.bias.iter().enumerate() {
            let bias = f16::from_f32(*bias);
            let plane = &mut output[c * geo.out_h * geo.out_w..][..geo.out_h * geo.out_w];
            for ly in 0..rows {
                let y = 2 * (ty0 + ly);
                for g in 0..row_tiles / LANES {
                    let x = 16 * g;
                    let at = (c * POINTS) * m_point + ly * row_tiles + g * LANES;
                    assert!(at + (POINTS - 1) * m_point + LANES <= m.len());
                    let inside = x + 16 <= geo.out_w;
                    let live = [y < geo.out_h, y + 1 < geo.out_h];
                    let [row0, row1] = [0, 1].map(|i| {
                        if inside && live[i] {
                            plane[(y + i) * geo.out_w + x..].as_mut_ptr()
                        } else {
                            stage.tail[i * 16..].as_mut_ptr()
                        }
                    });
                    // SAFETY: each destination is 16 contiguous values of the plane or of the tail
                    // buffer, and the assert keeps the source reads inside `m`.
                    unsafe { output_transform_8(m.as_ptr().add(at), 2 * m_point, bias, row0, row1) }
                    if !inside && x < geo.out_w {
                        let n = (geo.out_w - x).min(16);
                        for (i, live) in live.iter().enumerate() {
                            if *live {
                                plane[(y + i) * geo.out_w + x..][..n]
                                    .copy_from_slice(&stage.tail[i * 16..][..n]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Per-run working buffers of the transforms.
struct Stage {
    width: usize,
    window: Vec<f16>,
    tail: [f16; 32],
}

impl Stage {
    fn new(row_tiles: usize) -> Stage {
        let width = 2 * row_tiles + 2;
        Stage { width, window: vec![f16::ZERO; 4 * width], tail: [f16::ZERO; 32] }
    }
}

#[cfg(target_arch = "aarch64")]
fn has_f16_transforms() -> bool {
    std::arch::is_aarch64_feature_detected!("fp16")
}

#[cfg(not(target_arch = "aarch64"))]
fn has_f16_transforms() -> bool {
    false
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn input_transform_8(_: *const f16, _: usize, _: *mut f16, _: usize) {
    unreachable!("no f16 transforms on this architecture")
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn output_transform_8(_: *const f16, _: usize, _: f16, _: *mut f16, _: *mut f16) {
    unreachable!("no f16 transforms on this architecture")
}

/// Transforms eight tiles of four rows at once in f16: reads columns `0..18` of each window row
/// (rows `row_stride_bytes` apart) and writes point `p` of `B^T d B` (4 x 4, row-major) as one
/// 8-lane vector at `dst + p * point_stride_bytes`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn input_transform_8(
    window: *const f16,
    row_stride_bytes: usize,
    dst: *mut f16,
    point_stride_bytes: usize,
) {
    unsafe {
        std::arch::asm!(
            "ld2 {{v0.8h, v1.8h}}, [{w}]",
            "add {t}, {w}, #4",
            "ld2 {{v2.8h, v3.8h}}, [{t}]",
            "add {w}, {w}, {rs}",
            "ld2 {{v4.8h, v5.8h}}, [{w}]",
            "add {t}, {w}, #4",
            "ld2 {{v6.8h, v7.8h}}, [{t}]",
            "add {w}, {w}, {rs}",
            "ld2 {{v8.8h, v9.8h}}, [{w}]",
            "add {t}, {w}, #4",
            "ld2 {{v10.8h, v11.8h}}, [{t}]",
            "add {w}, {w}, {rs}",
            "ld2 {{v12.8h, v13.8h}}, [{w}]",
            "add {t}, {w}, #4",
            "ld2 {{v14.8h, v15.8h}}, [{t}]",
            "fsub v16.8h, v0.8h, v2.8h",
            "fadd v17.8h, v1.8h, v2.8h",
            "fsub v18.8h, v2.8h, v1.8h",
            "fsub v19.8h, v1.8h, v3.8h",
            "fsub v20.8h, v4.8h, v6.8h",
            "fadd v21.8h, v5.8h, v6.8h",
            "fsub v22.8h, v6.8h, v5.8h",
            "fsub v23.8h, v5.8h, v7.8h",
            "fsub v24.8h, v8.8h, v10.8h",
            "fadd v25.8h, v9.8h, v10.8h",
            "fsub v26.8h, v10.8h, v9.8h",
            "fsub v27.8h, v9.8h, v11.8h",
            "fsub v28.8h, v12.8h, v14.8h",
            "fadd v29.8h, v13.8h, v14.8h",
            "fsub v30.8h, v14.8h, v13.8h",
            "fsub v31.8h, v13.8h, v15.8h",
            "fsub v0.8h, v16.8h, v24.8h",
            "fadd v4.8h, v20.8h, v24.8h",
            "fsub v8.8h, v24.8h, v20.8h",
            "fsub v12.8h, v20.8h, v28.8h",
            "fsub v1.8h, v17.8h, v25.8h",
            "fadd v5.8h, v21.8h, v25.8h",
            "fsub v9.8h, v25.8h, v21.8h",
            "fsub v13.8h, v21.8h, v29.8h",
            "fsub v2.8h, v18.8h, v26.8h",
            "fadd v6.8h, v22.8h, v26.8h",
            "fsub v10.8h, v26.8h, v22.8h",
            "fsub v14.8h, v22.8h, v30.8h",
            "fsub v3.8h, v19.8h, v27.8h",
            "fadd v7.8h, v23.8h, v27.8h",
            "fsub v11.8h, v27.8h, v23.8h",
            "fsub v15.8h, v23.8h, v31.8h",
            "st1 {{v0.8h}}, [{d}], {ps}",
            "st1 {{v1.8h}}, [{d}], {ps}",
            "st1 {{v2.8h}}, [{d}], {ps}",
            "st1 {{v3.8h}}, [{d}], {ps}",
            "st1 {{v4.8h}}, [{d}], {ps}",
            "st1 {{v5.8h}}, [{d}], {ps}",
            "st1 {{v6.8h}}, [{d}], {ps}",
            "st1 {{v7.8h}}, [{d}], {ps}",
            "st1 {{v8.8h}}, [{d}], {ps}",
            "st1 {{v9.8h}}, [{d}], {ps}",
            "st1 {{v10.8h}}, [{d}], {ps}",
            "st1 {{v11.8h}}, [{d}], {ps}",
            "st1 {{v12.8h}}, [{d}], {ps}",
            "st1 {{v13.8h}}, [{d}], {ps}",
            "st1 {{v14.8h}}, [{d}], {ps}",
            "st1 {{v15.8h}}, [{d}]",
            w = inout(reg) window => _,
            t = out(reg) _,
            d = inout(reg) dst => _,
            rs = in(reg) row_stride_bytes,
            ps = in(reg) point_stride_bytes,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _,
            out("v30") _, out("v31") _,
            options(nostack),
        )
    }
}

/// Transforms the products of eight tiles in f16: reads point `p` (4 x 4, row-major) as one 8-lane
/// vector at `src + p * point_stride_bytes`, and writes `A^T m A + bias` as two rows of 16 pixels.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
unsafe fn output_transform_8(
    src: *const f16,
    point_stride_bytes: usize,
    bias: f16,
    row0: *mut f16,
    row1: *mut f16,
) {
    unsafe {
        std::arch::asm!(
            "ld1 {{v0.8h}}, [{s}], {ps}",
            "ld1 {{v1.8h}}, [{s}], {ps}",
            "ld1 {{v2.8h}}, [{s}], {ps}",
            "ld1 {{v3.8h}}, [{s}], {ps}",
            "ld1 {{v4.8h}}, [{s}], {ps}",
            "ld1 {{v5.8h}}, [{s}], {ps}",
            "ld1 {{v6.8h}}, [{s}], {ps}",
            "ld1 {{v7.8h}}, [{s}], {ps}",
            "ld1 {{v8.8h}}, [{s}], {ps}",
            "ld1 {{v9.8h}}, [{s}], {ps}",
            "ld1 {{v10.8h}}, [{s}], {ps}",
            "ld1 {{v11.8h}}, [{s}], {ps}",
            "ld1 {{v12.8h}}, [{s}], {ps}",
            "ld1 {{v13.8h}}, [{s}], {ps}",
            "ld1 {{v14.8h}}, [{s}], {ps}",
            "ld1 {{v15.8h}}, [{s}]",
            "dup v31.8h, {b:w}",
            "fadd v16.8h, v0.8h, v4.8h",
            "fadd v17.8h, v1.8h, v5.8h",
            "fadd v18.8h, v2.8h, v6.8h",
            "fadd v19.8h, v3.8h, v7.8h",
            "fadd v16.8h, v16.8h, v8.8h",
            "fadd v17.8h, v17.8h, v9.8h",
            "fadd v18.8h, v18.8h, v10.8h",
            "fadd v19.8h, v19.8h, v11.8h",
            "fsub v20.8h, v4.8h, v8.8h",
            "fsub v21.8h, v5.8h, v9.8h",
            "fsub v22.8h, v6.8h, v10.8h",
            "fsub v23.8h, v7.8h, v11.8h",
            "fsub v20.8h, v20.8h, v12.8h",
            "fsub v21.8h, v21.8h, v13.8h",
            "fsub v22.8h, v22.8h, v14.8h",
            "fsub v23.8h, v23.8h, v15.8h",
            "fadd v24.8h, v16.8h, v17.8h",
            "fsub v25.8h, v17.8h, v18.8h",
            "fadd v26.8h, v20.8h, v21.8h",
            "fsub v27.8h, v21.8h, v22.8h",
            "fadd v24.8h, v24.8h, v18.8h",
            "fsub v25.8h, v25.8h, v19.8h",
            "fadd v26.8h, v26.8h, v22.8h",
            "fsub v27.8h, v27.8h, v23.8h",
            "fadd v24.8h, v24.8h, v31.8h",
            "fadd v25.8h, v25.8h, v31.8h",
            "fadd v26.8h, v26.8h, v31.8h",
            "fadd v27.8h, v27.8h, v31.8h",
            "zip1 v0.8h, v24.8h, v25.8h",
            "zip2 v1.8h, v24.8h, v25.8h",
            "zip1 v2.8h, v26.8h, v27.8h",
            "zip2 v3.8h, v26.8h, v27.8h",
            "st1 {{v0.8h, v1.8h}}, [{r0}]",
            "st1 {{v2.8h, v3.8h}}, [{r1}]",
            s = inout(reg) src => _,
            ps = in(reg) point_stride_bytes,
            b = in(reg) bias.to_bits() as u32,
            r0 = in(reg) row0,
            r1 = in(reg) row1,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _,
            out("v6") _, out("v7") _, out("v8") _, out("v9") _, out("v10") _, out("v11") _,
            out("v12") _, out("v13") _, out("v14") _, out("v15") _, out("v16") _, out("v17") _,
            out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
            out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v31") _,
            options(nostack),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern(len: usize, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| f16::from_f32((((i + seed) * 7919 % 211) as f32 - 105.) / 50.).to_f32())
            .collect()
    }

    fn direct(
        input: &[f32],
        kernel: &[f32],
        bias: &[f32],
        (ci, co): (usize, usize),
        geo: &Geometry,
    ) -> Vec<f32> {
        let mut y = vec![0f32; co * geo.out_h * geo.out_w];
        for o in 0..co {
            for r in 0..geo.out_h {
                for c in 0..geo.out_w {
                    let mut sum = bias[o];
                    for i in 0..ci {
                        for a in 0..3 {
                            for b in 0..3 {
                                let yy = (r + a) as isize - geo.pad_h as isize;
                                let xx = (c + b) as isize - geo.pad_w as isize;
                                if yy < 0 || xx < 0 || yy >= geo.in_h as isize {
                                    continue;
                                }
                                if xx >= geo.in_w as isize {
                                    continue;
                                }
                                sum += kernel[((o * ci + i) * 3 + a) * 3 + b]
                                    * input[(i * geo.in_h + yy as usize) * geo.in_w + xx as usize];
                            }
                        }
                    }
                    y[(o * geo.out_h + r) * geo.out_w + c] = sum;
                }
            }
        }
        y
    }

    fn check(in_h: usize, in_w: usize, pad: usize, (ci, co): (usize, usize), block_bytes: usize) {
        let geo = Geometry {
            in_h,
            in_w,
            pad_h: pad,
            pad_w: pad,
            out_h: in_h + 2 * pad - 2,
            out_w: in_w + 2 * pad - 2,
        };
        if !WinogradF16Conv::supported((ci, co), &geo) {
            return;
        }
        let input = pattern(ci * in_h * in_w, 1);
        let kernel = pattern(co * ci * 9, 2);
        let bias = pattern(co, 3);
        let want = direct(&input, &kernel, &bias, (ci, co), &geo);
        let conv = WinogradF16Conv::new(&kernel, &bias, (ci, co), geo, block_bytes).unwrap();
        let input: Vec<f16> = input.iter().map(|v| f16::from_f32(*v)).collect();
        let mut got = vec![f16::NAN; want.len()];
        conv.run(&input, &mut got).unwrap();
        let err: f32 = got.iter().zip(&want).map(|(g, w)| (g.to_f32() - w).powi(2)).sum();
        let norm: f32 = want.iter().map(|w| w.powi(2)).sum();
        assert!(
            (err / norm).sqrt() < 4e-3,
            "{in_h}x{in_w} pad {pad} {}: rel_l2 {}",
            conv.kernel_name(),
            (err / norm).sqrt()
        );
    }

    #[test]
    fn matches_direct() {
        for (h, w) in [(3, 3), (4, 4), (5, 7), (6, 6), (9, 17), (13, 5), (16, 33), (24, 24)] {
            for pad in 0..=2 {
                check(h, w, pad, (16, 16), 1 << 20);
            }
        }
        check(36, 36, 1, (32, 24), 1 << 20);
    }

    #[test]
    fn matches_direct_in_many_blocks() {
        check(40, 52, 1, (32, 24), 1);
        check(40, 52, 1, (48, 20), 64 << 10);
        check(20, 20, 1, (64, 16), 1);
    }

    #[test]
    fn empty_output_is_not_supported_and_does_not_panic() {
        let geo = Geometry { in_h: 2, in_w: 2048, pad_h: 0, pad_w: 0, out_h: 0, out_w: 2046 };
        assert!(!WinogradF16Conv::supported((32, 32), &geo));
        let kernel = vec![0f32; 32 * 32 * 9];
        assert!(WinogradF16Conv::new(&kernel, &[0f32; 32], (32, 32), geo, 1 << 20).is_err());
        let geo = Geometry { in_h: 2048, in_w: 2, out_h: 2046, out_w: 0, ..geo };
        assert!(!WinogradF16Conv::supported((32, 32), &geo));
        assert!(WinogradF16Conv::new(&kernel, &[0f32; 32], (32, 32), geo, 1 << 20).is_err());
    }

    #[test]
    fn kernel_whose_transform_overflows_f16_is_rejected() {
        let geo = Geometry { in_h: 8, in_w: 8, pad_h: 1, pad_w: 1, out_h: 8, out_w: 8 };
        if !WinogradF16Conv::supported((16, 16), &geo) {
            return;
        }
        let kernel = vec![40000f32; 16 * 16 * 9];
        assert!(WinogradF16Conv::new(&kernel, &[0f32; 16], (16, 16), geo, 1 << 20).is_err());
    }

    #[test]
    fn large_finite_input_matches_direct() {
        let (ci, co) = (16usize, 16usize);
        let geo = Geometry { in_h: 10, in_w: 10, pad_h: 1, pad_w: 1, out_h: 10, out_w: 10 };
        if !WinogradF16Conv::supported((ci, co), &geo) {
            return;
        }
        let mut kernel = vec![0f32; co * ci * 9];
        for o in 0..co {
            kernel[(o * ci + o) * 9 + 4] = 1.0;
        }
        let bias = vec![0f32; co];
        let conv = WinogradF16Conv::new(&kernel, &bias, (ci, co), geo, 1 << 20).unwrap();
        for value in [32768f32, 20000.0] {
            let input: Vec<f16> = (0..ci * geo.in_h * geo.in_w)
                .map(|i| f16::from_f32(if i % 2 == 0 { value } else { -value }))
                .collect();
            let mut got = vec![f16::NAN; co * geo.out_h * geo.out_w];
            conv.run(&input, &mut got).unwrap();
            let want = direct(
                &input.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                &kernel,
                &bias,
                (ci, co),
                &geo,
            );
            for (g, w) in got.iter().zip(&want) {
                assert!((g.to_f32() - w).abs() <= w.abs() * 1e-3 + 1.0, "{g:?} vs {w}");
            }
            assert!(got.iter().all(|v| v.is_finite()));
        }
        let input = vec![f16::from_f32(32768.0); ci * geo.in_h * geo.in_w];
        let mut got = vec![f16::NAN; co * geo.out_h * geo.out_w];
        conv.run(&input, &mut got).unwrap();
        assert!(got.iter().all(|v| v.to_f32() == 32768.0));
    }
}
