//! Winograd F(4,3) as a pure graph rewrite: a dense stride-1 3x3 `Conv`
//! becomes a tile-extracting grouped `Conv` whose weights bake in the B^T
//! transform, one batched `PrefixMatMul` accumulating the elementwise products
//! over input channels (the G-transformed weights uploaded once as a constant),
//! a second `PrefixMatMul` for the A^T output transform, then axis bookkeeping
//! and a crop. Every op used already has a wgpu kernel, and the axis ops fold
//! into their matmul/slice consumers through the axis-op fusion passes: with a
//! bias the decode permute folds into the bias add's strided read, so the tail
//! costs no copy at all.

use tract_core::internal::*;
use tract_core::ops::array::Slice;
use tract_core::ops::cnn::{Conv, KernelFormat, PaddingSpec, PoolSpec};
use tract_core::ops::einsum::prefix_matmul::PrefixMatMul;
use tract_core::ops::math::add;
use tract_core::ops::nn::DataFormat;
use tract_core::tract_data::half::slice::HalfFloatSliceExt;

/// Input transform `B^T` of the F(4x4, 3x3) algorithm, applied as `B^T d B` to
/// each 6x6 input tile. Points {0, +-1, +-2, infinity} after Lavin & Gray.
#[rustfmt::skip]
const BT: [[f64; 6]; 6] = [
    [4.,  0., -5.,  0.,  1., 0.],
    [0., -4., -4.,  1.,  1., 0.],
    [0.,  4., -4., -1.,  1., 0.],
    [0., -2., -1.,  2.,  1., 0.],
    [0.,  2., -1., -2.,  1., 0.],
    [0.,  4.,  0., -5.,  0., 1.],
];

/// Filter transform `G` of F(4,3), applied as `G g G^T` to each 3x3 kernel; `apply_g` writes
/// it out.
#[cfg(test)]
#[rustfmt::skip]
const G: [[f64; 3]; 6] = [
    [1. / 4.,    0.,       0.     ],
    [-1. / 6.,  -1. / 6., -1. / 6.],
    [-1. / 6.,   1. / 6., -1. / 6.],
    [1. / 24.,   1. / 12., 1. / 6.],
    [1. / 24.,  -1. / 12., 1. / 6.],
    [0.,         0.,       1.     ],
];

/// Output transform `A^T` of F(4,3), applied as `A^T m A` to each 6x6 product
/// tile, yielding the 4x4 outputs.
#[rustfmt::skip]
const AT: [[f64; 6]; 4] = [
    [1., 1.,  1., 1.,  1., 0.],
    [0., 1., -1., 2., -2., 0.],
    [0., 1.,  1., 4.,  4., 0.],
    [0., 1., -1., 8., -8., 1.],
];

/// Smallest `ci * co` the rewrite takes. Winograd F(4,3) does 2.25x fewer
/// multiply-accumulates in its accumulation GEMM, but adds the extraction
/// convolution, the output-transform GEMM and the decode, whose cost grows with
/// `ci + co` and the tile count rather than `ci * co`. Below this product those
/// passes cost more than the GEMM saves, at any map size.
const WINOGRAD_MIN_CHANNEL_PRODUCT: usize = 16384;

/// Fewest 4x4 output tiles the rewrite takes.
const WINOGRAD_MIN_TILES: usize = 16;

/// `B^T ⊗ B^T` baked as the weights of a grouped 6x6 stride-4 convolution:
/// output channel `c*36 + (i*6+j)` of input-channel group `c` computes
/// `sum_ab BT[i][a] * BT[j][b] * x[c, 4th+a, 4tw+b]`, which is exactly tile
/// `d`'s transform `(B^T d B)[i,j]` for every tile at once.
fn input_transform_weights(ci: usize) -> TractResult<Tensor> {
    let mut w = vec![0f32; ci * 36 * 36];
    for c in 0..ci {
        for i in 0..6 {
            for j in 0..6 {
                for a in 0..6 {
                    for b in 0..6 {
                        w[((c * 36 + i * 6 + j) * 6 + a) * 6 + b] = (BT[i][a] * BT[j][b]) as f32;
                    }
                }
            }
        }
    }
    Tensor::from_shape(&[ci * 36, 1, 6, 6], &w)
}

/// `G g G^T` of every `(co, ci)` kernel pair, in `dt`, packed as `[36, 1, co, ci]` for the
/// accumulation GEMM, which broadcasts the unit axis over the batch: `u[i*6+j][0][o][c]`.
fn transformed_weights(
    kernel: &Tensor,
    dt: DatumType,
    co: usize,
    ci: usize,
) -> TractResult<Tensor> {
    let kernel = kernel.cast_to::<f32>()?;
    let kernel = kernel.try_as_plain_ram()?.as_slice::<f32>()?;
    let mut u = Tensor::zero_dt(dt, &[36, 1, co, ci])?;
    match dt {
        DatumType::F16 => {
            transform_kernels(kernel, &mut u, |u: &mut [f16], v| u.convert_from_f32_slice(v))?
        }
        _ => transform_kernels(kernel, &mut u, |u: &mut [f32], v| u.copy_from_slice(v))?,
    }
    Ok(u)
}

/// The kernel's bytes as a plain tensor of its own. A named weight streams them, so its own
/// cache stays empty and the bytes go when the caller drops them.
fn read_kernel(kernel: &Tensor) -> TractResult<Tensor> {
    let Some(named) = kernel.storage_as::<NamedStorage>() else {
        return Ok(kernel.clone());
    };
    struct Fill<'a>(&'a mut [u8], usize);
    impl WeightSink for Fill<'_> {
        fn buffer(&mut self, _remaining: usize) -> TractResult<&mut [u8]> {
            Ok(&mut self.0[self.1..])
        }
        fn filled(&mut self, len: usize) -> TractResult<()> {
            self.1 += len;
            Ok(())
        }
    }
    let mut plain = Tensor::zero_dt(kernel.datum_type(), kernel.shape())?;
    let mut fill = Fill(plain.as_bytes_mut()?, 0);
    named.stream_bytes(&mut fill)?;
    ensure!(fill.1 == fill.0.len(), "Weight {:?} streamed short", named.name());
    Ok(plain)
}

/// The Winograd-transformed weights of a 3x3 kernel, `[36, 1, co, ci]` in `dt`, computed only
/// when needed: a GPU upload computes, uploads and drops them, one convolution at a time, and
/// a host read computes them once and keeps them. Lazy, so nothing folds them and a kernel
/// that is itself a lazy weight is only read then.
#[derive(Debug)]
pub struct WinogradWeights {
    kernel: Arc<Tensor>,
    dt: DatumType,
    co: usize,
    ci: usize,
    host: std::sync::OnceLock<Arc<Tensor>>,
}

impl WinogradWeights {
    fn new(kernel: Arc<Tensor>, dt: DatumType, co: usize, ci: usize) -> WinogradWeights {
        WinogradWeights { kernel, dt, co, ci, host: Default::default() }
    }

    fn into_tensor(self) -> Tensor {
        let (dt, co, ci) = (self.dt, self.co, self.ci);
        // SAFETY: the plain bytes exposed are `transformed_weights`, a `[36, 1, co, ci]` tensor of
        // `dt`.
        unsafe { Tensor::from_storage(dt, &[36, 1, co, ci], self) }
    }

    /// The transformed weights, computed afresh and not kept.
    pub fn compute(&self) -> TractResult<Tensor> {
        if let Some(host) = self.host.get() {
            return Ok((**host).clone());
        }
        transformed_weights(&read_kernel(&self.kernel)?, self.dt, self.co, self.ci)
    }

    fn materialize(&self) -> TractResult<&Arc<Tensor>> {
        if let Some(host) = self.host.get() {
            return Ok(host);
        }
        let u = self.compute()?.into_arc_tensor();
        Ok(self.host.get_or_init(|| u))
    }
}

impl PartialEq for WinogradWeights {
    fn eq(&self, other: &Self) -> bool {
        self.kernel == other.kernel && self.dt == other.dt
    }
}

impl Eq for WinogradWeights {}

impl std::fmt::Display for WinogradWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Winograd({:?} {}x{})", self.dt, self.co, self.ci)
    }
}

impl TensorStorage for WinogradWeights {
    fn byte_len(&self) -> usize {
        36 * self.co * self.ci * self.dt.size_of()
    }

    fn is_empty(&self) -> bool {
        self.byte_len() == 0
    }

    fn deep_clone(&self) -> Box<dyn TensorStorage> {
        let copy = WinogradWeights::new(self.kernel.clone(), self.dt, self.co, self.ci);
        if let Some(h) = self.host.get() {
            let _ = copy.host.set(Arc::clone(h));
        }
        Box::new(copy)
    }

    fn as_plain_ram(&self) -> Option<&PlainStorage> {
        self.host.get().and_then(|h| h.as_plain_ram_storage())
    }

    unsafe fn as_plain_ram_mut(&mut self) -> Option<&mut PlainStorage> {
        self.materialize().ok()?;
        // SAFETY: forwards this method's own contract to the host tensor it stands for.
        unsafe { Arc::make_mut(self.host.get_mut()?).as_plain_ram_storage_mut() }
    }

    fn into_plain_ram(self: Box<Self>) -> Option<PlainStorage> {
        let me = *self;
        me.materialize().ok()?;
        let host = me.host.into_inner()?;
        let host = Arc::try_unwrap(host).unwrap_or_else(|shared| (*shared).clone());
        host.into_blob().ok().map(PlainStorage::from)
    }

    fn dyn_hash(&self, mut state: &mut dyn std::hash::Hasher) {
        self.kernel.hash(&mut state);
        self.dt.hash(&mut state);
    }

    fn exotic_fact(&self, _shape: &[usize]) -> TractResult<Option<Box<dyn ExoticFact>>> {
        Ok(None)
    }

    fn is_exotic(&self) -> bool {
        false
    }

    fn in_ram(&self) -> bool {
        self.host.get().is_some()
    }

    fn stays_lazy(&self) -> bool {
        true
    }

    fn materialize_plain_ram(&self) -> TractResult<&PlainStorage> {
        self.materialize()?.as_plain_ram_storage().context("Winograd weights are not plain")
    }
}

/// `G v`, written out to share the sums `G`'s rows have in common: it runs nine times per
/// kernel, over hundreds of millions of weights when a model loads, as scalar wasm in the
/// browser.
#[inline(always)]
fn apply_g([a, b, c]: [f32; 3]) -> [f32; 6] {
    let ac = a + c;
    let q = a * (1. / 24.) + c * (1. / 6.);
    let b12 = b * (1. / 12.);
    [a * (1. / 4.), (ac + b) * (-1. / 6.), (ac - b) * (-1. / 6.), q + b12, q - b12, c]
}

/// Fills `u`, laid out `[36, pairs]`, with `G g G^T` of each 3x3 kernel of `kernels`, as two
/// passes of `G` over three-vectors: down the columns of `g`, then along the rows of `G g`. A
/// block of pairs is transformed in f32 then stored a row at a time, so that `store` converts
/// contiguous runs.
fn transform_kernels<T: Datum + Copy>(
    kernels: &[f32],
    u: &mut Tensor,
    store: impl Fn(&mut [T], &[f32]),
) -> TractResult<()> {
    const BLOCK: usize = 1024;
    // Rows a power of two apart would all fall in one L1 set.
    const STRIDE: usize = BLOCK + 16;
    let pairs = kernels.len() / 9;
    let mut u = u.try_as_plain_ram_mut()?;
    let u = u.as_slice_mut::<T>()?;
    let mut block = vec![0f32; 36 * STRIDE];
    for (b, chunk) in kernels.chunks(9 * BLOCK).enumerate() {
        let n = chunk.len() / 9;
        for (p, k) in chunk.as_chunks::<9>().0.iter().enumerate() {
            let gg = [0, 1, 2].map(|c| apply_g([k[c], k[3 + c], k[6 + c]]));
            for i in 0..6 {
                let row = apply_g([gg[0][i], gg[1][i], gg[2][i]]);
                for (j, v) in row.into_iter().enumerate() {
                    block[(i * 6 + j) * STRIDE + p] = v;
                }
            }
        }
        for ij in 0..36 {
            let at = ij * pairs + b * BLOCK;
            store(&mut u[at..][..n], &block[ij * STRIDE..][..n]);
        }
    }
    Ok(())
}

/// `A^T ⊗ A^T` packed as `[16, 36]`: `at[i'*4+j'][i*6+j] = AT[i'][i]*AT[j'][j]`,
/// turning `Y = A^T M A` into one flat GEMM producing `[16, tiles]`.
fn output_transform() -> TractResult<Tensor> {
    let mut t = vec![0f32; 16 * 36];
    for ip in 0..4 {
        for jp in 0..4 {
            for i in 0..6 {
                for j in 0..6 {
                    t[(ip * 4 + jp) * 36 + i * 6 + j] = (AT[ip][i] * AT[jp][j]) as f32;
                }
            }
        }
    }
    Tensor::from_shape(&[16, 36], &t)
}

/// The geometry of a convolution Winograd F(4,3) takes, whatever its data format.
struct Geometry {
    n: usize,
    ih: usize,
    iw: usize,
    ph: usize,
    pw: usize,
    oh: usize,
    ow: usize,
}

fn geometry(model: &TypedModel, node: &TypedNode, op: &Conv) -> TractResult<Option<Geometry>> {
    let spec = &op.pool_spec;
    rule_if!(
        op.group == 1
            && !op.quantized
            && op.kernel_fmt == KernelFormat::OIHW
            && spec.data_format.has_n()
            && spec.kernel_shape == tvec![3, 3]
            && spec.stride(0) == 1
            && spec.stride(1) == 1
            && spec.dilation(0) == 1
            && spec.dilation(1) == 1
    );
    let facts = model.node_input_facts(node.id)?;
    rule_if!(facts.len() == 3);
    let dt = facts[0].datum_type;
    rule_if!(matches!(dt, DatumType::F32 | DatumType::F16));
    rule_if!(facts[1].konst.as_ref().is_some_and(|k| {
        k.datum_type() == dt && k.shape() == [op.output_channels(), op.input_channels(), 3, 3]
    }));
    let in_shape = spec.data_format.shape(&facts[0].shape)?;
    rule_if_some!(n = in_shape.n().and_then(|d| d.as_usize()));
    rule_if_some!(ih = in_shape.hw_dims()[0].as_usize());
    rule_if_some!(iw = in_shape.hw_dims()[1].as_usize());
    let padding = spec.computed_padding(in_shape.hw_dims());
    rule_if_some!(ph = padding[0].pad_before.as_usize());
    rule_if_some!(pw = padding[1].pad_before.as_usize());
    rule_if_some!(oh = padding[0].convoluted.as_usize());
    rule_if_some!(ow = padding[1].convoluted.as_usize());
    let nt = oh.div_ceil(4) * ow.div_ceil(4);
    rule_if!(
        op.input_channels() * op.output_channels() >= WINOGRAD_MIN_CHANNEL_PRODUCT
            && nt >= WINOGRAD_MIN_TILES
    );
    Ok(Some(Geometry { n, ih, iw, ph, pw, oh, ow }))
}

/// Whether [`conv_to_winograd_f43`] takes a convolution once it runs NCHW. The wgpu transform pins these
/// convolutions to NCHW in the layout planner's costs, since the rewrite only takes NCHW.
pub fn winograd_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    let Some(op) = node.op_as::<Conv>() else { return Ok(false) };
    Ok(geometry(model, node, op)?.is_some())
}

/// Rewrites a `Conv(stride 1, dilation 1, 3x3, group 1, f32 or f16, NCHW)` as
/// Winograd F(4,3). Emits only core ops the wgpu backend already runs: the
/// padding folds into the extraction convolution's own padding, the
/// `[36, ci, tiles]` operand is restrided into the accumulation GEMM by the
/// axis-op fusions, and the tail crop fuses into `GpuSlice`.
pub fn conv_to_winograd_f43(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    op: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(op.pool_spec.data_format == DataFormat::NCHW);
    rule_if_some!(Geometry { n, ih, iw, ph, pw, oh, ow } = geometry(model, node, op)?);
    let facts = model.node_input_facts(node.id)?;
    let dt = facts[0].datum_type;
    rule_if_some!(kernel = facts[1].konst.as_ref());
    let (ci, co) = (op.input_channels(), op.output_channels());
    let nth = oh.div_ceil(4);
    let ntw = ow.div_ceil(4);
    let nt = nth * ntw;
    // The extraction conv's padding must cover the conv's own plus enough extra
    // to feed whole 6x6 windows: (ih + pad_h + extra_h - 6) / 4 + 1 == nth.
    let extra_h = 4 * nth + 2 - ih - ph;
    let extra_w = 4 * ntw + 2 - iw - pw;
    let x = n * co * nt;

    let mut patch = TypedModelPatch::default();
    let data = patch.tap_model(model, node.inputs[0])?;
    let w_in = patch.add_const(
        format!("{name}.wino.bt"),
        input_transform_weights(ci)?.cast_to_dt(dt)?.into_owned(),
    )?;
    let zero = patch.add_const(format!("{name}.wino.zero"), Tensor::zero_dt(dt, &[ci * 36])?)?;
    let w_u = patch.add_const(
        format!("{name}.wino.g"),
        WinogradWeights::new(kernel.clone(), dt, co, ci).into_tensor(),
    )?;
    let w_at = patch
        .add_const(format!("{name}.wino.at"), output_transform()?.cast_to_dt(dt)?.into_owned())?;

    let extract = Conv {
        pool_spec: PoolSpec {
            data_format: DataFormat::NCHW,
            kernel_shape: tvec![6, 6],
            padding: PaddingSpec::Explicit(tvec![ph, pw], tvec![extra_h, extra_w]),
            dilations: None,
            strides: Some(tvec![4, 4]),
            input_channels: ci,
            output_channels: ci * 36,
        },
        kernel_fmt: KernelFormat::OIHW,
        group: ci,
        compute_dt: None,
        out_dt: dt,
        quantized: false,
    };
    let mut wire = patch.wire_node(format!("{name}.wino.d"), extract, &[data, w_in, zero])?[0];
    wire = patch.wire_node(
        format!("{name}.wino.v"),
        AxisOp::Reshape(1, tvec![(ci * 36).to_dim()], tvec![ci.to_dim(), 36.to_dim()]),
        &[wire],
    )?[0];
    wire = patch.wire_node(
        format!("{name}.wino.vt"),
        AxisOp::Reshape(3, tvec![nth.to_dim(), ntw.to_dim()], tvec![nt.to_dim()]),
        &[wire],
    )?[0];
    wire = patch.wire_node(format!("{name}.wino.vb"), AxisOp::Move(2, 0), &[wire])?[0];
    let no_transpose = PrefixMatMul {
        transpose_a: false,
        transpose_b: false,
        transpose_c: false,
        compute_dt: None,
    };
    wire = patch.wire_node(format!("{name}.wino.m"), no_transpose, &[w_u, wire])?[0];
    wire = patch.wire_node(
        format!("{name}.wino.mf"),
        AxisOp::Reshape(1, tvec![n.to_dim(), co.to_dim(), nt.to_dim()], tvec![x.to_dim()]),
        &[wire],
    )?[0];
    // `matmul_blocked` only runs the all-transposed form, so the GEMM writes
    // [16, tiles]. Decoding it into image order interleaves (th, 4) and (tw, 4)
    // as rows and columns: a permute no view can express. The bias add runs on
    // the permuted 6-D view instead: the elementwise kernel reads its operand
    // through strides and writes contiguous, folding the decode into a dispatch
    // that already ran. Without a bias the two Moves stand alone.
    let all_transposed =
        PrefixMatMul { transpose_a: true, transpose_b: true, transpose_c: true, compute_dt: None };
    wire = patch.wire_node(format!("{name}.wino.y"), all_transposed, &[wire, w_at])?[0];
    wire = patch.wire_node(
        format!("{name}.wino.tiles"),
        AxisOp::Reshape(
            0,
            tvec![16.to_dim(), x.to_dim()],
            tvec![4.to_dim(), 4.to_dim(), n.to_dim(), co.to_dim(), nth.to_dim(), ntw.to_dim()],
        ),
        &[wire],
    )?[0];
    wire = patch.wire_node(format!("{name}.wino.mj"), AxisOp::Move(1, 5), &[wire])?[0];
    wire = patch.wire_node(format!("{name}.wino.mi"), AxisOp::Move(0, 3), &[wire])?[0];
    let bias_fact = &facts[2];
    if !bias_fact.konst.as_ref().is_some_and(|k| k.is_all_zero().unwrap_or(false)) {
        rule_if!(bias_fact.shape.volume() == co.to_dim());
        let bias = patch.tap_model(model, node.inputs[2])?;
        let bias = patch.wire_node(
            format!("{name}.wino.bias"),
            AxisOp::Reshape(
                0,
                bias_fact.shape.to_tvec(),
                tvec![1.to_dim(), co.to_dim(), 1.to_dim(), 1.to_dim(), 1.to_dim(), 1.to_dim()],
            ),
            &[bias],
        )?[0];
        wire = patch.wire_node(format!("{name}.wino.add_bias"), add(), &[wire, bias])?[0];
    }
    wire = patch.wire_node(
        format!("{name}.wino.img"),
        AxisOp::Reshape(
            2,
            tvec![nth.to_dim(), 4.to_dim(), ntw.to_dim(), 4.to_dim()],
            tvec![(4 * nth).to_dim(), (4 * ntw).to_dim()],
        ),
        &[wire],
    )?[0];
    if oh < 4 * nth {
        wire = patch.wire_node(format!("{name}.wino.ch"), Slice::new(2, 0, oh), &[wire])?[0];
    }
    if ow < 4 * ntw {
        wire = patch.wire_node(format!("{name}.wino.cw"), Slice::new(3, 0, ow), &[wire])?[0];
    }
    patch.shunt_outside(model, node.id.into(), wire)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_g_is_g() {
        for v in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0.3, -1.7, 2.9]] {
            let want = G.map(|row| (row[0] * v[0] + row[1] * v[1] + row[2] * v[2]) as f32);
            let got = apply_g(v.map(|x| x as f32));
            for (w, g) in want.iter().zip(got) {
                assert!((w - g).abs() <= 1e-6 * w.abs().max(1.), "{want:?} vs {got:?}");
            }
        }
    }
}
