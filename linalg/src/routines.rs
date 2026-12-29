//! Cross-arch registry of the single-winner kernels: one function, one datum type, one best
//! implementation per machine.
//!
//! Every element-wise activation, scalar-parameter kernel and reduction declares itself here as
//! data, so the whole function x target matrix is enumerable on any host -- with the
//! `foreign-inventory` feature, including the trees this build cannot run. [`best_for`] answers
//! which one a machine would use, and it takes the machine as an argument rather than reading
//! the host, so the same query serves dispatch and introspection.
//!
//! This is deliberately not the model [`crate::mmm_routines`] uses. A matmul has many co-valid
//! kernels per machine and the winner depends on the shape, so mmm keeps a pool and a tier
//! ladder. These have no shape to weigh: one kernel wins outright, by what it is written
//! against.
//!
//! A tree's kernels are declared whether or not this build compiled their bodies, so a
//! descriptor being here means "such a kernel exists", not "it runs here". Only [`best_for`]'s
//! answer for the *native* machine may be executed; anything else is metadata and would bail.
//! What a build could not assemble at all is not declared, so an absent descriptor means "no
//! such kernel", never "this toolchain skipped it".
use crate::element_wise::{ElementWise, ElementWiseKer};
use crate::isa::{Arch, Isa, IsaReq, IsaSet, LEVEL_BOOST};
use crate::lut::Lut;
use crate::reduce::{MapReduce, MapReduceKer, Reduce, ReduceKer};
use tract_data::internal::*;

/// A function a routine computes. One variant per function, whatever the datum types or the
/// number of implementations behind it.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Func {
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
    Erf,
    Ln,
    Exp,
    Hardswish,
    LeakyRelu,
    MulByScalar,
    ReduceMax,
    ReduceMin,
    ReduceSum,
    /// A nearest upsample of a plane, by 2 along its rows and by any factor across them: each
    /// element written twice in a row, each doubled row written as many times as the factor.
    NearestUpsampleW2,
    /// The column sums of a packed integer matmul panel, into i32 totals.
    PanelSum,
    Softmax2,
    RmsNorm,
    Lut,
    /// A binary operation with the scalar broadcast over the whole slice.
    BinByScalar(crate::BinOp),
    /// A binary operation between two slices of the same length.
    BinUnicast(crate::BinOp),
    /// Depthwise convolution over an axis the output is contiguous on.
    DepthwiseW,
    /// Depthwise convolution with the channel as the contiguous dim: `len` output positions of
    /// a whole channel vector each.
    DepthwiseC,
    /// Depthwise convolution of a whole zero-padded plane, several output rows at a time.
    DepthwiseRows,
    /// Stride-2 3x3 depthwise convolution of a zero-padded plane.
    DepthwiseS2,
    /// Four output channels of a convolution over an axis the output is contiguous on, reading
    /// each input point once for all four.
    ConvW4,
    /// Softmax over every row of a row-major buffer, in one call.
    SoftmaxRows,
    /// A 2x2 stride-1 max pool over a block of one plane where every window is in bounds.
    MaxPool2x2Valid,
    /// A 2x2 stride-1 unpadded max pool of whole contiguous planes.
    MaxPool2x2Planes,
    /// Direct convolution of a whole NCHW tensor by a kernel one point wide, register-blocked
    /// over the output channels of a group: see [`BlockedConvGeometry`].
    BlockedConv,
}

impl Func {
    /// Every binary operation, in both layouts: what [`Self::ALL`] ends with.
    const BIN: [Func; 16] = {
        use crate::BinOp::*;
        [
            Func::BinByScalar(Min),
            Func::BinByScalar(Max),
            Func::BinByScalar(Add),
            Func::BinByScalar(Mul),
            Func::BinByScalar(Sub),
            Func::BinByScalar(SubF),
            Func::BinByScalar(Div),
            Func::BinByScalar(DivF),
            Func::BinUnicast(Min),
            Func::BinUnicast(Max),
            Func::BinUnicast(Add),
            Func::BinUnicast(Mul),
            Func::BinUnicast(Sub),
            Func::BinUnicast(SubF),
            Func::BinUnicast(Div),
            Func::BinUnicast(DivF),
        ]
    };

    pub const ALL: [Func; 43] = [
        Func::Sigmoid,
        Func::Tanh,
        Func::Silu,
        Func::Gelu,
        Func::Erf,
        Func::Ln,
        Func::Exp,
        Func::Hardswish,
        Func::ReduceMax,
        Func::ReduceMin,
        Func::ReduceSum,
        Func::Softmax2,
        Func::RmsNorm,
        Func::Lut,
        Func::LeakyRelu,
        Func::MulByScalar,
        Func::BIN[0],
        Func::BIN[1],
        Func::BIN[2],
        Func::BIN[3],
        Func::BIN[4],
        Func::BIN[5],
        Func::BIN[6],
        Func::BIN[7],
        Func::BIN[8],
        Func::BIN[9],
        Func::BIN[10],
        Func::BIN[11],
        Func::BIN[12],
        Func::BIN[13],
        Func::BIN[14],
        Func::BIN[15],
        Func::DepthwiseW,
        Func::DepthwiseC,
        Func::ConvW4,
        Func::SoftmaxRows,
        Func::DepthwiseRows,
        Func::DepthwiseS2,
        Func::NearestUpsampleW2,
        Func::MaxPool2x2Valid,
        Func::MaxPool2x2Planes,
        Func::BlockedConv,
        Func::PanelSum,
    ];

    /// Where this function sits in [`Self::ALL`], which is what indexes the dispatch table.
    fn slot(self) -> usize {
        match self {
            Func::Sigmoid => 0,
            Func::Tanh => 1,
            Func::Silu => 2,
            Func::Gelu => 3,
            Func::Erf => 4,
            Func::Ln => 5,
            Func::Exp => 6,
            Func::Hardswish => 7,
            Func::ReduceMax => 8,
            Func::ReduceMin => 9,
            Func::ReduceSum => 10,
            Func::Softmax2 => 11,
            Func::RmsNorm => 12,
            Func::Lut => 13,
            Func::LeakyRelu => 14,
            Func::MulByScalar => 15,
            Func::BinByScalar(op) => 16 + op as usize,
            Func::BinUnicast(op) => 24 + op as usize,
            Func::DepthwiseW => 32,
            Func::DepthwiseC => 33,
            Func::ConvW4 => 34,
            Func::SoftmaxRows => 35,
            Func::DepthwiseRows => 36,
            Func::DepthwiseS2 => 37,
            Func::NearestUpsampleW2 => 38,
            Func::MaxPool2x2Valid => 39,
            Func::MaxPool2x2Planes => 40,
            Func::BlockedConv => 41,
            Func::PanelSum => 42,
        }
    }

    /// The name the matrix and the logs use.
    pub fn name(&self) -> &'static str {
        match self {
            Func::Sigmoid => "sigmoid",
            Func::Tanh => "tanh",
            Func::Silu => "silu",
            Func::Gelu => "gelu",
            Func::Erf => "erf",
            Func::Ln => "ln",
            Func::Exp => "exp",
            Func::Hardswish => "hardswish",
            Func::LeakyRelu => "leaky_relu",
            Func::MulByScalar => "mul_by_scalar",
            Func::ReduceMax => "reduce_max",
            Func::ReduceMin => "reduce_min",
            Func::ReduceSum => "reduce_sum",
            Func::NearestUpsampleW2 => "nearest_upsample_w2",
            Func::PanelSum => "panel_sum",
            Func::Softmax2 => "softmax2",
            Func::RmsNorm => "rms_norm",
            Func::Lut => "lut",
            Func::BinByScalar(op) => match op {
                crate::BinOp::Min => "by_scalar_min",
                crate::BinOp::Max => "by_scalar_max",
                crate::BinOp::Add => "by_scalar_add",
                crate::BinOp::Mul => "by_scalar_mul",
                crate::BinOp::Sub => "by_scalar_sub",
                crate::BinOp::SubF => "by_scalar_subf",
                crate::BinOp::Div => "by_scalar_div",
                crate::BinOp::DivF => "by_scalar_divf",
            },
            Func::BinUnicast(op) => match op {
                crate::BinOp::Min => "unicast_min",
                crate::BinOp::Max => "unicast_max",
                crate::BinOp::Add => "unicast_add",
                crate::BinOp::Mul => "unicast_mul",
                crate::BinOp::Sub => "unicast_sub",
                crate::BinOp::SubF => "unicast_subf",
                crate::BinOp::Div => "unicast_div",
                crate::BinOp::DivF => "unicast_divf",
            },
            Func::DepthwiseW => "depthwise_w",
            Func::DepthwiseC => "depthwise_c",
            Func::ConvW4 => "conv_w4",
            Func::SoftmaxRows => "softmax_rows",
            Func::DepthwiseRows => "depthwise_rows",
            Func::DepthwiseS2 => "depthwise_s2",
            Func::MaxPool2x2Valid => "max_pool_2x2_valid",
            Func::MaxPool2x2Planes => "max_pool_2x2_planes",
            Func::BlockedConv => "blocked_conv",
        }
    }

    /// The kernel this host runs for a function and datum type. An unfilled pair is an error rather
    /// than a substitution: what a machine has no kernel for is what the matrix is there to show, and
    /// a caller that quietly computed something else would hide it.
    fn best_here(self, dt: DatumType) -> TractResult<&'static Routine> {
        native_best(self, dt).with_context(|| {
            format!("No {} kernel for {dt:?} on {:?}", self.name(), crate::isa::native())
        })
    }

    /// The f32 kernel this host runs for `func`.
    pub fn ew_f32(self) -> TractResult<Box<dyn ElementWise<f32>>> {
        match self.best_here(DatumType::F32)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F32(f) => Ok(unsafe { f() }),
            // `Routine::dt` reads the arm, so `best_for` already filtered the datum type. The
            // shape it cannot filter: asking a scalar-parameter routine for a plain one is a
            // caller's mistake, not a missing kernel.
            _ => bail!("{} is not a plain element-wise kernel", self.name()),
        }
    }

    /// The f16 kernel this host runs for `func`.
    pub fn ew_f16(self) -> TractResult<Box<dyn ElementWise<f16>>> {
        match self.best_here(DatumType::F16)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F16(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a plain element-wise kernel", self.name()),
        }
    }

    /// The f32 kernel this host runs for `func`, which takes a scalar parameter.
    pub fn ew_f32_param(self) -> TractResult<Box<dyn ElementWise<f32, f32>>> {
        match self.best_here(DatumType::F32)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F32Param(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a scalar-parameter kernel", self.name()),
        }
    }

    /// The f16 kernel this host runs for `func`, which takes a scalar parameter.
    pub fn ew_f16_param(self) -> TractResult<Box<dyn ElementWise<f16, f16>>> {
        match self.best_here(DatumType::F16)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F16Param(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a scalar-parameter kernel", self.name()),
        }
    }

    /// The f32 reduction this host runs for `func`.
    pub fn reduce_f32(self) -> TractResult<Box<dyn Reduce<f32>>> {
        match self.best_here(DatumType::F32)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F32Reduce(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a reduction", self.name()),
        }
    }

    /// The f16 reduction this host runs for `func`.
    pub fn reduce_f16(self) -> TractResult<Box<dyn Reduce<f16>>> {
        match self.best_here(DatumType::F16)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F16Reduce(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a reduction", self.name()),
        }
    }

    /// The f32 map-reduction this host runs for `func`.
    pub fn map_reduce_f32(self) -> TractResult<Box<dyn MapReduce<f32, f32>>> {
        match self.best_here(DatumType::F32)?.factory {
            // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
            RoutineFactory::F32MapReduce(f) => Ok(unsafe { f() }),
            _ => bail!("{} is not a map-reduction", self.name()),
        }
    }

    /// The binary kernel this host runs for `func` and datum type, `None` when it has none. Unlike
    /// the other accessors this one is optional rather than fallible: its callers rewrite a model
    /// only when a kernel exists, and having none is an ordinary answer rather than a failure.
    pub fn bin(self, dt: DatumType) -> Option<Box<crate::BinFn>> {
        match native_best(self, dt)?.factory {
            RoutineFactory::BinF32 { make, .. }
            | RoutineFactory::BinF16 { make, .. }
            // SAFETY: `native_best` only picks kernels whose instruction set this host offers.
            | RoutineFactory::BinBF16 { make, .. } => Some(unsafe { make() }),
            _ => None,
        }
    }
}

/// One depthwise output run: `len` contiguous output points, each the bias plus every
/// `taps[t] * input[offsets[t] + i * in_stride]`. `taps` and `offsets` are one kernel tap each
/// and are the same length; `in_stride` is the input step one output point costs, in elements.
///
/// # Safety
/// `input.offset(offsets[t] + i * in_stride)` must be readable for every tap and every `i` below
/// `len`, and `len` output points writable from `output`.
pub type DepthwiseWF32 = unsafe fn(*const f32, *mut f32, &[f32], &[isize], f32, usize, isize);

/// One channel-inner depthwise run: `len` output positions of `channels` contiguous channels
/// each. Point `i`, channel `c`, is `bias[c]` plus every
/// `kernel[tap_indices[t] * k_stride + c] * input[i * in_stride + offsets[t] + c]`, `k_stride`
/// (at least `channels`) being the kernel's per-tap stride, so a block of channels runs on its own.
/// `tap_indices` and `offsets` are one kernel tap each and are the same length; `in_stride` and
/// `out_stride` are the input and output steps one output position costs, in elements.
///
/// # Safety
/// `input.offset(i * in_stride + offsets[t] + c)` and `kernel.add(tap_indices[t] * k_stride + c)`
/// must be readable for every tap, every `i` below `len` and every `c` below `channels`;
/// `channels` values must be readable from `bias`, and `channels` values writable from
/// `output.offset(i * out_stride)` for every `i` below `len`.
pub type DepthwiseCF32 = unsafe fn(
    *const f32,
    *mut f32,
    *const f32,
    &[usize],
    &[isize],
    *const f32,
    usize,
    usize,
    usize,
    isize,
    isize,
);

/// [`DepthwiseWF32`] on f16 data, accumulating in f16.
///
/// # Safety
/// As [`DepthwiseWF32`].
pub type DepthwiseWF16 = unsafe fn(*const f16, *mut f16, &[f16], &[isize], f16, usize, isize);

/// [`DepthwiseCF32`] on f16 data, accumulating in f16.
///
/// # Safety
/// As [`DepthwiseCF32`].
pub type DepthwiseCF16 = unsafe fn(
    *const f16,
    *mut f16,
    *const f16,
    &[usize],
    &[isize],
    *const f16,
    usize,
    usize,
    usize,
    isize,
    isize,
);

/// [`DepthwiseRows`] on f32 data: a 3x3 or 5x5 stride-1 depthwise convolution of a
/// zero-padded plane, `rows` output rows of `width` points, returning `false` having
/// written nothing for any other kernel size or a narrower width.
///
/// # Safety
/// As [`DepthwiseRows`].
pub type DepthwiseRowsF32 =
    unsafe fn(*const f32, *mut f32, &[f32], usize, usize, f32, usize, usize, isize, isize) -> bool;

/// [`DepthwiseRowsF32`] on f16 data, accumulating in f16.
///
/// # Safety
/// As [`DepthwiseRowsF32`].
pub type DepthwiseRowsF16 =
    unsafe fn(*const f16, *mut f16, &[f16], usize, usize, f16, usize, usize, isize, isize) -> bool;

/// A 3x3 stride-2 depthwise convolution of a zero-padded f16 plane, `rows` output rows
/// of `width` points at stride 2 in an input `in_stride` apart, returning `false` having
/// written nothing for a width under 32 or any other tap count than nine.
///
/// # Safety
/// The input must hold `2 * rows + 1` rows at the input stride, each readable for
/// `2 * width + 1` points, the taps nine values, and the output `rows * width` points
/// not overlapping the input.
pub type DepthwiseS2F16 = unsafe fn(*const f16, *mut f16, &[f16], f16, usize, usize, isize) -> bool;

/// Softmax in place over each `row_len` row of a row-major buffer, `row_len` a non-zero
/// multiple of 4: per row, the row max, `exp(x - max)` summed, then a multiply by `1 / sum`,
/// with the same arithmetic and summation order as the per-row [`Func::ReduceMax`],
/// [`Func::Softmax2`] and [`Func::MulByScalar`] kernels of the same host.
pub type SoftmaxRowsF32 = unsafe fn(&mut [f32], usize);

/// A 2x2 stride-1 max pool over `rows` output rows of `width` points where every window is in
/// bounds: output point `(y, x)` is the max of input points `(y, x)`, `(y, x + 1)`, `(y + 1, x)`
/// and `(y + 1, x + 1)`. Input and output rows are `in_stride` and `out_stride` apart. Arguments:
/// input, output, rows, width, input row stride, output row stride.
///
/// # Safety
/// The input must hold `rows + 1` rows readable for `width + 1` points at the input stride, and
/// the output `rows` rows writable for `width` points at the output stride, not overlapping it.
pub type MaxPool2x2ValidF32 = unsafe fn(*const f32, *mut f32, usize, usize, isize, isize);

/// A 2x2 stride-1 unpadded max pool of `planes` contiguous f16 planes of `h` rows of `w` points
/// into planes of `h - 1` rows of `w - 1` points. NaN taps are never picked unless all four are,
/// and then the point is `f16::MIN`, as the max pool's own f16 fold does.
///
/// # Safety
/// `h` must be at least 2 and `w` at least 9, the input must hold `planes * h * w` points and the
/// output `planes * (h - 1) * (w - 1)`, not overlapping the input.
pub type MaxPool2x2PlanesF16 = unsafe fn(*const f16, *mut f16, usize, usize, usize);

/// Four convolution output runs of `len` contiguous points, channel `o` written from
/// `output.offset(o * oc_stride)`. Point `i` of channel `o` is `bias[o]` plus every
/// `taps[o * offsets.len() + t] * input[offsets[t] + i * in_stride]`, so `taps` holds the four
/// channels' taps one after another, each in the order of `offsets`.
///
/// # Safety
/// `input.offset(offsets[t] + i * in_stride)` must be readable for every tap and every `i` below
/// `len`, `taps` must be four times as long as `offsets`, and `len` points writable from
/// `output.offset(o * oc_stride)` for every `o` below four.
pub type ConvW4F32 =
    unsafe fn(*const f32, *mut f32, &[f32], &[isize], &[f32; 4], usize, isize, isize);

/// Builds the kernel behind a descriptor. The arm is what says which datum type the descriptor
/// is for, so nothing repeats it as a field.
#[allow(clippy::type_complexity)]
pub enum RoutineFactory {
    F32(unsafe fn() -> Box<dyn ElementWise<f32>>),
    F16(unsafe fn() -> Box<dyn ElementWise<f16>>),
    /// A kernel taking one scalar of its own datum type, applied to every element.
    F32Param(unsafe fn() -> Box<dyn ElementWise<f32, f32>>),
    F16Param(unsafe fn() -> Box<dyn ElementWise<f16, f16>>),
    /// A kernel folding a slice to one value.
    F32Reduce(unsafe fn() -> Box<dyn Reduce<f32>>),
    F16Reduce(unsafe fn() -> Box<dyn Reduce<f16>>),
    /// A kernel rewriting a slice and folding it in the same pass.
    F32MapReduce(unsafe fn() -> Box<dyn MapReduce<f32, f32>>),
    /// A kernel that is a plain function rather than a boxed object, so its name is a field:
    /// there is no object to ask for one.
    RmsNormF32 {
        name: &'static str,
        run: unsafe fn(&mut [f32], f32),
    },
    /// A plane upsampler, see [`Func::NearestUpsampleW2`].
    NearestUpsampleW2F32 {
        name: &'static str,
        run: NearestUpsampleW2F32,
    },
    NearestUpsampleW2F16 {
        name: &'static str,
        run: NearestUpsampleW2F16,
    },
    /// The column sums of a packed i8 panel.
    I8PanelSum {
        name: &'static str,
        run: PanelSum<i8>,
    },
    /// The column sums of a packed u8 panel.
    U8PanelSum {
        name: &'static str,
        run: PanelSum<u8>,
    },
    /// A kernel built around a table, which the caller owns and hands over per op.
    LutU8 {
        name: fn() -> &'static str,
        make: fn(&[u8; 256]) -> Box<dyn Lut>,
    },
    /// A binary kernel, over two tensor views. Type-erased like the views themselves, so the
    /// datum type is the arm and the name a field.
    BinF32 {
        name: fn() -> &'static str,
        make: unsafe fn() -> Box<crate::BinFn>,
    },
    BinF16 {
        name: fn() -> &'static str,
        make: unsafe fn() -> Box<crate::BinFn>,
    },
    BinBF16 {
        name: fn() -> &'static str,
        make: unsafe fn() -> Box<crate::BinFn>,
    },
    /// A depthwise inner-loop kernel, a plain function rather than a boxed object, so its name
    /// is a field.
    DepthwiseWF32 {
        name: &'static str,
        run: DepthwiseWF32,
    },
    /// A channel-inner depthwise kernel, a plain function like the W-inner one.
    DepthwiseCF32 {
        name: &'static str,
        run: DepthwiseCF32,
    },
    /// A four-channel convolution inner-loop kernel, a plain function like the depthwise one.
    DepthwiseWF16 {
        name: &'static str,
        run: DepthwiseWF16,
    },
    DepthwiseCF16 {
        name: &'static str,
        run: DepthwiseCF16,
    },
    /// A multi-row depthwise kernel over a zero-padded plane, a plain function like the W one.
    DepthwiseRowsF32 {
        name: &'static str,
        run: DepthwiseRowsF32,
    },
    DepthwiseRowsF16 {
        name: &'static str,
        run: DepthwiseRowsF16,
    },
    /// A stride-2 3x3 depthwise kernel over a zero-padded plane, a plain function like the
    /// W one.
    DepthwiseS2F16 {
        name: &'static str,
        run: DepthwiseS2F16,
    },
    ConvW4F32 {
        name: &'static str,
        run: ConvW4F32,
    },
    /// A whole blocked convolution, a plain function like the four-channel one.
    BlockedConvF32 {
        name: &'static str,
        run: BlockedConvF32,
    },
    /// A whole-buffer row softmax, a plain function like the depthwise one.
    SoftmaxRowsF32 {
        name: &'static str,
        run: SoftmaxRowsF32,
    },
    /// A max pool block or plane kernel, a plain function like the depthwise one.
    MaxPool2x2ValidF32 {
        name: &'static str,
        run: MaxPool2x2ValidF32,
    },
    MaxPool2x2PlanesF16 {
        name: &'static str,
        run: MaxPool2x2PlanesF16,
    },
}

/// One kernel, enumerable uniformly on every host.
pub struct Routine {
    pub func: Func,
    /// Architecture the kernel is written for, `None` for generic Rust every target builds.
    pub arch: Option<Arch>,
    /// What the instruction set must offer for this kernel to run at all. Runnability only:
    /// a preference spelled here would also move the kernel in the matrix.
    pub isa: IsaReq,
    /// Where this kernel sits against its siblings, when the instruction set it needs does not
    /// say it. Zero for the kernels whose ladder step already ranks them correctly; a measured
    /// exception spells the steps it disagrees with, via [`crate::isa::peer_of`] or
    /// [`crate::isa::NEVER_PREFERRED`].
    pub boost: isize,
    /// Whether it reaches an f16 answer by converting a chunk to f32, running an f32 kernel over
    /// it and converting it back. Set by the declaration that writes the round trip, never by
    /// hand.
    pub round_trip: bool,
    pub factory: RoutineFactory,
}

inventory::collect!(Routine);

impl Routine {
    pub fn dt(&self) -> DatumType {
        match self.factory {
            RoutineFactory::F32(_)
            | RoutineFactory::F32Param(_)
            | RoutineFactory::F32Reduce(_)
            | RoutineFactory::F32MapReduce(_)
            | RoutineFactory::RmsNormF32 { .. }
            | RoutineFactory::NearestUpsampleW2F32 { .. }
            | RoutineFactory::DepthwiseWF32 { .. }
            | RoutineFactory::DepthwiseCF32 { .. }
            | RoutineFactory::DepthwiseRowsF32 { .. }
            | RoutineFactory::ConvW4F32 { .. }
            | RoutineFactory::BlockedConvF32 { .. }
            | RoutineFactory::SoftmaxRowsF32 { .. }
            | RoutineFactory::MaxPool2x2ValidF32 { .. } => DatumType::F32,
            RoutineFactory::F16(_)
            | RoutineFactory::F16Param(_)
            | RoutineFactory::F16Reduce(_)
            | RoutineFactory::NearestUpsampleW2F16 { .. }
            | RoutineFactory::DepthwiseWF16 { .. }
            | RoutineFactory::DepthwiseCF16 { .. }
            | RoutineFactory::DepthwiseRowsF16 { .. }
            | RoutineFactory::DepthwiseS2F16 { .. }
            | RoutineFactory::MaxPool2x2PlanesF16 { .. } => DatumType::F16,
            RoutineFactory::LutU8 { .. } | RoutineFactory::U8PanelSum { .. } => DatumType::U8,
            RoutineFactory::I8PanelSum { .. } => DatumType::I8,
            RoutineFactory::BinF32 { .. } => DatumType::F32,
            RoutineFactory::BinF16 { .. } => DatumType::F16,
            RoutineFactory::BinBF16 { .. } => DatumType::BF16,
        }
    }

    /// The kernel's own name. Read from the built object rather than declared, so it cannot
    /// disagree with the kernel it names. Building is metadata-only work and safe anywhere;
    /// running what it builds is not.
    pub fn name(&self) -> &'static str {
        // SAFETY: the runners built here are dropped once named, never run.
        match self.factory {
            RoutineFactory::F32(f) => unsafe { f() }.name(),
            RoutineFactory::F16(f) => unsafe { f() }.name(),
            RoutineFactory::F32Param(f) => unsafe { f() }.name(),
            RoutineFactory::F16Param(f) => unsafe { f() }.name(),
            RoutineFactory::F32Reduce(f) => unsafe { f() }.name(),
            RoutineFactory::F16Reduce(f) => unsafe { f() }.name(),
            RoutineFactory::F32MapReduce(f) => unsafe { f() }.name(),
            RoutineFactory::RmsNormF32 { name, .. } => name,
            RoutineFactory::NearestUpsampleW2F32 { name, .. } => name,
            RoutineFactory::NearestUpsampleW2F16 { name, .. } => name,
            RoutineFactory::I8PanelSum { name, .. } => name,
            RoutineFactory::U8PanelSum { name, .. } => name,
            RoutineFactory::DepthwiseWF32 { name, .. } => name,
            RoutineFactory::DepthwiseCF32 { name, .. } => name,
            RoutineFactory::DepthwiseWF16 { name, .. } => name,
            RoutineFactory::DepthwiseCF16 { name, .. } => name,
            RoutineFactory::DepthwiseRowsF32 { name, .. } => name,
            RoutineFactory::DepthwiseRowsF16 { name, .. } => name,
            RoutineFactory::DepthwiseS2F16 { name, .. } => name,
            RoutineFactory::ConvW4F32 { name, .. } => name,
            RoutineFactory::BlockedConvF32 { name, .. } => name,
            RoutineFactory::SoftmaxRowsF32 { name, .. } => name,
            RoutineFactory::MaxPool2x2ValidF32 { name, .. } => name,
            RoutineFactory::MaxPool2x2PlanesF16 { name, .. } => name,
            RoutineFactory::LutU8 { name, .. } => name(),
            RoutineFactory::BinF32 { name, .. }
            | RoutineFactory::BinF16 { name, .. }
            | RoutineFactory::BinBF16 { name, .. } => name(),
        }
    }

    /// Whether `isa` describes a machine this kernel runs on: its architecture, and every
    /// feature it needs.
    pub fn runnable_on(&self, isa: &IsaSet) -> bool {
        self.arch.is_none_or(|a| Some(a) == isa.arch()) && self.isa.satisfied_by(*isa)
    }

    /// What this kernel is worth on a machine that can run it: its ladder step, plus whatever
    /// a measurement said the step gets wrong. An arch kernel always outranks a generic one,
    /// which is a different question and is compared before this.
    fn preference(&self) -> isize {
        self.isa.level() as isize * LEVEL_BOOST + self.boost
    }
}

/// Every routine this build compiled, whichever architecture it speaks for.
pub fn declared() -> impl Iterator<Item = &'static Routine> {
    inventory::iter::<Routine>()
}

/// The kernel `isa` would run for this function and datum type: an architecture kernel over a
/// generic one, then the most capable instruction set, then the name, which only settles ties
/// `inventory`'s link order would otherwise settle differently between builds. `None` when
/// nothing is declared for the pair at all.
pub fn best_for(func: Func, dt: DatumType, isa: &IsaSet) -> Option<&'static Routine> {
    declared()
        .filter(|r| r.func == func && r.dt() == dt && r.runnable_on(isa))
        .max_by_key(|r| (r.arch.is_some(), r.preference(), r.name()))
}

/// A cell of the matrix closed on purpose: on machines offering `isa`, this pair runs the kernel
/// named here, and a kernel written for that instruction set would not be an improvement.
///
/// Declared beside the kernels of the tree it speaks for, so a build carries it exactly when it
/// carries them, and it pins its winner by name: a machine that resolves the pair to something
/// else is a different verdict, and needs its own settlement or none.
pub struct Settled {
    /// The rung this speaks for, which is also the column the matrix draws it under.
    pub isa: Isa,
    pub func: Func,
    pub dt: DatumType,
    /// The winner this keeps, by the name the kernel answers with.
    pub kernel: &'static str,
    /// One line, in the terms someone would need to disagree with it.
    pub why: &'static str,
}

inventory::collect!(Settled);

impl Settled {
    /// Whether this speaks for `isa`: a machine of its architecture, offering what it names, and
    /// resolving its pair to the kernel it pins.
    pub fn covers(&self, isa: &IsaSet) -> bool {
        Some(self.isa.arch()) == isa.arch()
            && isa.has(self.isa)
            && best_for(self.func, self.dt, isa).is_some_and(|r| r.name() == self.kernel)
    }
}

/// Every settlement this build compiled, whichever architecture it speaks for.
pub fn settlements() -> impl Iterator<Item = &'static Settled> {
    inventory::iter::<Settled>()
}

/// Why what `isa` runs for this pair is the answer we mean, when a settlement says so. `None`
/// when nothing settles it, which is what leaves such a cell a gap.
pub fn settled_for(func: Func, dt: DatumType, isa: &IsaSet) -> Option<&'static Settled> {
    settlements().find(|s| s.func == func && s.dt == dt && s.covers(isa))
}

/// What a machine's answer for one pair amounts to, which is what the matrix colours and what
/// says whether a kernel is left to write.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Standing {
    /// Nothing this build declares serves the pair here.
    Missing,
    /// A kernel written for this machine's own rung of the ladder.
    Dedicated,
    /// Correct code that was not written for this machine: portable Rust, or an architecture
    /// kernel from a rung below it.
    Unspecialized,
    /// Portable f16 code, whose every operation converts to f32 and back: the right answer at a
    /// per-element cost no machine has to pay.
    Emulated,
    /// Whatever it runs, declared as the answer we mean. [`settled_for`] says why.
    Settled,
}

/// What `isa` amounts to for this pair before any settlement speaks for it, which is the question
/// a settlement answers.
fn unsettled(func: Func, dt: DatumType, isa: &IsaSet) -> Standing {
    let Some(routine) = best_for(func, dt, isa) else { return Standing::Missing };
    // Portable f16 arithmetic goes through `f16`'s operators, which convert to f32 and back
    // around every single one, whatever the machine underneath. A conversion-free portable f16
    // kernel -- a table, or bit work -- would need saying so here.
    if routine.arch.is_none() && dt == DatumType::F16 {
        Standing::Emulated
    } else if routine.round_trip && !isa.fp16_arithmetic() {
        Standing::Settled
    } else if routine.arch.is_some() && routine.isa.level() == isa.level() {
        Standing::Dedicated
    } else {
        Standing::Unspecialized
    }
}

/// What this machine's answer for the pair amounts to.
pub fn standing(func: Func, dt: DatumType, isa: &IsaSet) -> Standing {
    let answer = unsettled(func, dt, isa);
    let settleable = matches!(answer, Standing::Unspecialized | Standing::Emulated);
    if settleable && settled_for(func, dt, isa).is_some() { Standing::Settled } else { answer }
}

/// What every chunked round trip answers for on a machine with no f16 arithmetic: converting a
/// chunk, computing it in f32 and converting it back is the technique, not a compromise.
const NO_FP16_ARITHMETIC: &str = "no f16 arithmetic here: a chunk through an f32 kernel is it";

/// Why this cell is closed, when it is: what a settlement declared, or the standing answer every
/// f32 round trip carries on a machine that cannot compute in f16.
pub fn settled_why(func: Func, dt: DatumType, isa: &IsaSet) -> Option<&'static str> {
    if standing(func, dt, isa) != Standing::Settled {
        return None;
    }
    Some(settled_for(func, dt, isa).map_or(NO_FP16_ARITHMETIC, |settled| settled.why))
}

/// Whether a kernel of `arch` needing `req` runs on a machine offering `isa`.
fn runs_on(arch: Option<Arch>, req: IsaReq, isa: &IsaSet) -> bool {
    arch.is_none_or(|a| Some(a) == isa.arch()) && req.satisfied_by(*isa)
}

/// What a kernel is worth on a machine that can run it: its ladder step, plus whatever a
/// measurement said the step gets wrong.
fn preference(req: IsaReq, boost: isize) -> isize {
    req.level() as isize * LEVEL_BOOST + boost
}

/// What a machine's answer amounts to, settlements aside, given the kernel it runs.
fn judge(
    arch: Option<Arch>,
    req: IsaReq,
    round_trip: bool,
    dt: DatumType,
    isa: &IsaSet,
) -> Standing {
    // Portable f16 arithmetic goes through `f16`'s operators, which convert to f32 and back
    // around every single one, whatever the machine underneath. A conversion-free portable f16
    // kernel -- a table, or bit work -- would need saying so here.
    if arch.is_none() && dt == DatumType::F16 {
        Standing::Emulated
    } else if round_trip && !isa.fp16_arithmetic() {
        Standing::Settled
    } else if arch.is_some() && req.level() == isa.level() {
        Standing::Dedicated
    } else {
        Standing::Unspecialized
    }
}

/// Where one implementation of a [`Kind`] runs and how it ranks against its siblings there.
#[derive(Copy, Clone, Debug)]
pub struct Candidate {
    /// The kernel's own name.
    pub name: &'static str,
    /// Architecture the kernel is written for, `None` for generic Rust every target builds.
    pub arch: Option<Arch>,
    /// What the instruction set must offer for this kernel to run at all.
    pub isa: IsaReq,
    /// As [`Routine::boost`].
    pub boost: isize,
}

impl Candidate {
    /// Whether `isa` describes a machine this kernel runs on.
    pub fn runnable_on(&self, isa: &IsaSet) -> bool {
        runs_on(self.arch, self.isa, isa)
    }

    /// [`best_for`]'s ordering: an architecture kernel over a generic one, then the most capable
    /// instruction set, then the name.
    fn rank(&self) -> (bool, isize, &'static str) {
        (self.arch.is_some(), preference(self.isa, self.boost), self.name)
    }
}

/// The signature every implementation of one kind has. Implemented by the marker type
/// [`declare_routine!`] generates for each kind, which also keys the kind's own inventory.
pub trait RoutineKind: 'static {
    type Fn: Copy + Send + Sync + 'static;
}

/// One kernel of kind `K`, as [`submit_routine!`] files it. `run` is `None` for a kernel of an
/// architecture this build did not compile, which the `foreign-inventory` feature still declares
/// so the matrix can show it.
pub struct Implementation<K: RoutineKind> {
    pub candidate: Candidate,
    pub run: Option<K::Fn>,
}

/// The portable implementation a kind declares itself, which every machine can run.
pub struct Generic<K: RoutineKind> {
    pub candidate: Candidate,
    pub run: K::Fn,
}

impl<K: RoutineKind> Generic<K> {
    pub const fn new(name: &'static str, run: K::Fn) -> Self {
        Generic { candidate: Candidate { name, arch: None, isa: IsaReq::ANY, boost: 0 }, run }
    }
}

/// The marker of a kind declared without a generic implementation: no machine is promised a
/// kernel, and the accessor says so with an `Option`.
pub struct Optional;

/// A kind of routine: one contract, one signature, one datum type, and every kernel filed for
/// it. Declared with [`declare_routine!`], either with a generic implementation, which makes
/// [`Kind::best_here`] infallible, or optional.
pub struct Kind<K: RoutineKind, G: 'static> {
    name: &'static str,
    dt: DatumType,
    family: &'static str,
    generic: G,
    native: std::sync::OnceLock<Option<&'static Implementation<K>>>,
}

/// A kind every machine can run, through its generic implementation at worst.
pub type GenericKind<K> = Kind<K, Generic<K>>;

/// A kind only some machines have a kernel for.
pub type OptionalKind<K> = Kind<K, Optional>;

impl<K: RoutineKind, G> Kind<K, G>
where
    Implementation<K>: inventory::Collect,
{
    /// The name the matrix and the logs use.
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn dt(&self) -> DatumType {
        self.dt
    }

    /// What a kernel of this kind is, for grouping in the matrix.
    pub fn family(&self) -> &'static str {
        self.family
    }

    /// Files a kernel this build compiled, for [`submit_routine!`]; `self` only says which kind
    /// it fills.
    pub const fn built(&self, candidate: Candidate, run: K::Fn) -> Implementation<K> {
        Implementation { candidate, run: Some(run) }
    }

    /// Files a kernel of an architecture this build did not compile, for [`submit_routine!`].
    pub const fn foreign(&self, candidate: Candidate) -> Implementation<K> {
        Implementation { candidate, run: None }
    }

    fn submitted() -> impl Iterator<Item = &'static Implementation<K>> {
        inventory::iter::<Implementation<K>>()
    }

    /// The best submitted kernel for `isa`, the generic one aside.
    fn best_submitted(isa: &IsaSet) -> Option<&'static Implementation<K>> {
        Self::submitted()
            .filter(|i| i.candidate.runnable_on(isa))
            .max_by_key(|i| i.candidate.rank())
    }

    /// The best kernel this build compiled for its own machine.
    fn best_built() -> Option<&'static Implementation<K>> {
        let isa = crate::isa::native();
        Self::submitted()
            .filter(|i| i.run.is_some() && i.candidate.runnable_on(&isa))
            .max_by_key(|i| i.candidate.rank())
    }
}

impl<K: RoutineKind> GenericKind<K>
where
    Implementation<K>: inventory::Collect,
{
    pub const fn with_generic(
        name: &'static str,
        dt: DatumType,
        family: &'static str,
        generic: Generic<K>,
    ) -> Self {
        Kind { name, dt, family, generic, native: std::sync::OnceLock::new() }
    }

    fn outranks_generic(&self, i: &Implementation<K>) -> bool {
        i.candidate.rank() > self.generic.candidate.rank()
    }

    /// The kernel `isa` would run: the best submitted one that outranks the generic, else it.
    pub fn best_for(&'static self, isa: &IsaSet) -> Candidate {
        Self::best_submitted(isa)
            .filter(|i| self.outranks_generic(i))
            .map_or(self.generic.candidate, |i| i.candidate)
    }

    /// The submitted kernel this host runs, resolved once; `None` when the generic wins.
    fn native(&'static self) -> Option<&'static Implementation<K>> {
        *self.native.get_or_init(|| Self::best_built().filter(|i| self.outranks_generic(i)))
    }

    /// The kernel this host runs.
    pub fn best_here(&'static self) -> K::Fn {
        self.native().and_then(|i| i.run).unwrap_or(self.generic.run)
    }
}

impl<K: RoutineKind> OptionalKind<K>
where
    Implementation<K>: inventory::Collect,
{
    pub const fn optional(name: &'static str, dt: DatumType, family: &'static str) -> Self {
        Kind { name, dt, family, generic: Optional, native: std::sync::OnceLock::new() }
    }

    /// The kernel `isa` would run, `None` when nothing is written for it.
    pub fn best_for(&'static self, isa: &IsaSet) -> Option<&'static Implementation<K>> {
        Self::best_submitted(isa)
    }

    fn native(&'static self) -> Option<&'static Implementation<K>> {
        *self.native.get_or_init(Self::best_built)
    }

    /// The kernel this host runs, resolved once, `None` when none is written for it.
    pub fn best_here(&'static self) -> Option<K::Fn> {
        self.native().and_then(|i| i.run)
    }
}

/// What every kind answers whatever its signature: what the matrix and the tests read.
pub trait AnyKind: Sync {
    fn name(&'static self) -> &'static str;
    fn dt(&'static self) -> DatumType;
    fn family(&'static self) -> &'static str;
    /// Every kernel declared for this kind, the generic one included.
    fn candidates(&'static self) -> Vec<Candidate>;
    /// The kernel `isa` would run.
    fn best_for(&'static self, isa: &IsaSet) -> Option<Candidate>;
    /// The kernel this host dispatches to, through the same cache as the typed accessor.
    fn best_here(&'static self) -> Option<&'static str>;

    /// What `isa`'s answer amounts to. No settlement speaks for a kind.
    fn standing(&'static self, isa: &IsaSet) -> Standing {
        self.best_for(isa)
            .map_or(Standing::Missing, |c| judge(c.arch, c.isa, false, self.dt(), isa))
    }
}

impl<K: RoutineKind> AnyKind for GenericKind<K>
where
    Implementation<K>: inventory::Collect,
{
    fn name(&'static self) -> &'static str {
        self.name
    }
    fn dt(&'static self) -> DatumType {
        self.dt
    }
    fn family(&'static self) -> &'static str {
        self.family
    }
    fn candidates(&'static self) -> Vec<Candidate> {
        std::iter::once(self.generic.candidate)
            .chain(Self::submitted().map(|i| i.candidate))
            .collect()
    }
    fn best_for(&'static self, isa: &IsaSet) -> Option<Candidate> {
        Some(GenericKind::best_for(self, isa))
    }
    fn best_here(&'static self) -> Option<&'static str> {
        Some(self.native().map_or(self.generic.candidate.name, |i| i.candidate.name))
    }
}

impl<K: RoutineKind> AnyKind for OptionalKind<K>
where
    Implementation<K>: inventory::Collect,
{
    fn name(&'static self) -> &'static str {
        self.name
    }
    fn dt(&'static self) -> DatumType {
        self.dt
    }
    fn family(&'static self) -> &'static str {
        self.family
    }
    fn candidates(&'static self) -> Vec<Candidate> {
        Self::submitted().map(|i| i.candidate).collect()
    }
    fn best_for(&'static self, isa: &IsaSet) -> Option<Candidate> {
        OptionalKind::best_for(self, isa).map(|i| i.candidate)
    }
    fn best_here(&'static self) -> Option<&'static str> {
        self.native().map(|i| i.candidate.name)
    }
}

/// One declared kind, as [`declare_routine!`] files it for enumeration.
pub struct DeclaredKind(pub &'static dyn AnyKind);

inventory::collect!(DeclaredKind);

/// Every kind this build declares, with or without a kernel for any machine.
pub fn kinds() -> impl Iterator<Item = &'static dyn AnyKind> {
    inventory::iter::<DeclaredKind>().map(|k| k.0)
}

/// Declare a routine kind: a static of that name, its contract as the doc, its datum type, the
/// name the matrix uses, its family, the signature of its kernels, and either its generic
/// implementation (`generic("name", path)`, which makes `best_here` infallible) or `optional`.
/// Kernels then file themselves against it with [`submit_routine!`].
macro_rules! declare_routine {
    ($(#[$doc:meta])* $vis:vis $NAME:ident: $dt:ident, $name:literal, family $family:literal,
     $fn_ty:ty, generic($gname:literal, $gen:path) $(,)?) => {
        declare_routine!(@marker $NAME, $fn_ty);
        pastey::paste! {
            $(#[$doc])*
            $vis static $NAME: $crate::routines::GenericKind<[<$NAME:camel Kind>]> =
                $crate::routines::GenericKind::with_generic(
                    $name,
                    tract_data::prelude::DatumType::$dt,
                    $family,
                    $crate::routines::Generic::<[<$NAME:camel Kind>]>::new($gname, $gen),
                );
        }
        inventory::submit! { $crate::routines::DeclaredKind(&$NAME) }
    };
    ($(#[$doc:meta])* $vis:vis $NAME:ident: $dt:ident, $name:literal, family $family:literal,
     $fn_ty:ty, optional $(,)?) => {
        declare_routine!(@marker $NAME, $fn_ty);
        pastey::paste! {
            $(#[$doc])*
            $vis static $NAME: $crate::routines::OptionalKind<[<$NAME:camel Kind>]> =
                $crate::routines::OptionalKind::optional(
                    $name,
                    tract_data::prelude::DatumType::$dt,
                    $family,
                );
        }
        inventory::submit! { $crate::routines::DeclaredKind(&$NAME) }
    };
    (@marker $NAME:ident, $fn_ty:ty) => {
        pastey::paste! {
            #[doc(hidden)]
            pub enum [<$NAME:camel Kind>] {}
            impl $crate::routines::RoutineKind for [<$NAME:camel Kind>] {
                type Fn = $fn_ty;
            }
            inventory::collect!($crate::routines::Implementation<[<$NAME:camel Kind>]>);
        }
    };
}

/// The kernel this host runs for a function and datum type, resolved once. Dispatch happens per
/// eval, so the scan over every declared routine runs at first use and the answers are kept in a
/// flat table nothing has to hash.
fn native_best(func: Func, dt: DatumType) -> Option<&'static Routine> {
    const DTS: [DatumType; 5] =
        [DatumType::F32, DatumType::F16, DatumType::U8, DatumType::I8, DatumType::BF16];
    const SLOTS: usize = Func::ALL.len() * DTS.len();
    static NATIVE: std::sync::OnceLock<[Option<&'static Routine>; SLOTS]> =
        std::sync::OnceLock::new();
    let dt_slot = DTS.iter().position(|d| *d == dt)?;
    NATIVE.get_or_init(|| {
        let isa = crate::isa::native();
        let mut table = [None; SLOTS];
        for func in Func::ALL {
            for (dt_slot, dt) in DTS.iter().enumerate() {
                table[func.slot() * DTS.len() + dt_slot] = best_for(func, *dt, &isa);
            }
        }
        table
    })[func.slot() * DTS.len() + dt_slot]
}

/// The fused row-wise RmsNorm this host runs: the row and the epsilon, in place.
pub fn rms_norm_f32() -> TractResult<impl Fn(&mut [f32], f32) + Copy + Send + Sync> {
    match Func::RmsNorm.best_here(DatumType::F32)?.factory {
        // SAFETY: `best_here` only picks kernels whose instruction set this host offers.
        RoutineFactory::RmsNormF32 { run, .. } => {
            Ok(move |row: &mut [f32], eps| unsafe { run(row, eps) })
        }
        _ => bail!("rms_norm is not a plain function"),
    }
}

/// The shape of a blocked convolution: input `[n, c_in, h_in, w]` and output
/// `[n, oc, h_out, w]`, both NCHW f32, with `group` groups and a kernel `kh` points high and one
/// wide. The kernel is `[oc, icg * kh]`, row `oc` holding its group's weights input-channel-major,
/// height-minor; the bias holds one value per output channel. The W axis has unit stride and
/// dilation and no padding; on H, input row `oh * stride_h + kh_i * dil_h - pad_before_h` feeds
/// output row `oh`, and rows outside the input count as zeros.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct BlockedConvGeometry {
    pub n: usize,
    pub c_in: usize,
    pub h_in: usize,
    pub w: usize,
    pub oc: usize,
    pub group: usize,
    pub kh: usize,
    pub stride_h: usize,
    pub dil_h: usize,
    pub pad_before_h: usize,
    pub h_out: usize,
}

impl BlockedConvGeometry {
    /// Input channels per group.
    pub fn icg(&self) -> usize {
        self.c_in / self.group
    }

    /// Output channels per group.
    pub fn ocg(&self) -> usize {
        self.oc / self.group
    }
}

/// A blocked convolution: fills `out` from `x`, `kernel` and `bias` laid out as `geometry` says.
///
/// # Safety
/// `group` must divide `c_in` and `oc`; `x` must hold `n * c_in * h_in * w` values, `kernel`
/// `oc * icg * kh`, `bias` `oc`, and `out` `n * oc * h_out * w`.
pub type BlockedConvF32 = unsafe fn(&BlockedConvGeometry, &[f32], &[f32], &[f32], &mut [f32]);

/// The blocked convolution this host runs.
pub fn blocked_conv_f32() -> TractResult<BlockedConvF32> {
    match Func::BlockedConv.best_here(DatumType::F32)?.factory {
        RoutineFactory::BlockedConvF32 { run, .. } => Ok(run),
        _ => bail!("blocked_conv for F32 is not a plain function"),
    }
}

/// An f16 sum into an f32 total, returned unrounded.
pub type SumF16F32 = fn(&[f16]) -> f32;

declare_routine! {
    /// A sum returning its total in a type wider than its input: f16 summed into an f32 total,
    /// left unrounded for the caller.
    pub SUM_WIDE_F16: F16, "sum_wide", family "reduction", SumF16F32,
        generic("generic_sum_f16_f32", crate::generic::reduce::sum::sum_f16_f32)
}

/// `(src, w, sh, dst)`: for each row `r` of `src`, its `r`-th run of `w` elements, writes the
/// row with each element twice in a row to each of the `sh` rows of `2 * w` elements at
/// `dst[r * sh * 2 * w..]`. A `dst` too short for them all is written as far as it holds whole
/// rows; a `w` or `sh` of zero writes nothing.
pub type NearestUpsampleW2F32 = fn(&[f32], usize, usize, &mut [f32]);

/// The f16 [`NearestUpsampleW2F32`].
pub type NearestUpsampleW2F16 = fn(&[f16], usize, usize, &mut [f16]);

/// The f32 [`Func::NearestUpsampleW2`] this host runs.
pub fn nearest_upsample_w2_f32() -> TractResult<NearestUpsampleW2F32> {
    match Func::NearestUpsampleW2.best_here(DatumType::F32)?.factory {
        RoutineFactory::NearestUpsampleW2F32 { run, .. } => Ok(run),
        _ => bail!("nearest_upsample_w2 for F32 is not a plain function"),
    }
}

/// The f16 [`Func::NearestUpsampleW2`] this host runs.
pub fn nearest_upsample_w2_f16() -> TractResult<NearestUpsampleW2F16> {
    match Func::NearestUpsampleW2.best_here(DatumType::F16)?.factory {
        RoutineFactory::NearestUpsampleW2F16 { run, .. } => Ok(run),
        _ => bail!("nearest_upsample_w2 for F16 is not a plain function"),
    }
}

/// Sums each of the `r` columns of a packed integer panel over `k` into `acc[..r]`,
/// overwriting it. The panel is K-major (element `(ik, ir)` at `ik * r + ir`), or K=4-inner when
/// `k4` is set (at `(ik / 4) * r * 4 + ir * 4 + ik % 4`, `k` padded up to a multiple of 4).
///
/// Panics if `panel` is shorter than that layout or `acc` shorter than `r`: the caller sizes
/// both from the packing it owns.
pub type PanelSum<T> = fn(&[T], usize, usize, bool, &mut [i32]);

/// The i8 panel sum this host runs.
pub fn panel_sum_i8() -> TractResult<PanelSum<i8>> {
    match Func::PanelSum.best_here(DatumType::I8)?.factory {
        RoutineFactory::I8PanelSum { run, .. } => Ok(run),
        _ => bail!("panel_sum for I8 is not a plain function"),
    }
}

/// The u8 panel sum this host runs.
pub fn panel_sum_u8() -> TractResult<PanelSum<u8>> {
    match Func::PanelSum.best_here(DatumType::U8)?.factory {
        RoutineFactory::U8PanelSum { run, .. } => Ok(run),
        _ => bail!("panel_sum for U8 is not a plain function"),
    }
}

/// The depthwise inner-loop kernel this host runs, `None` where none is written. Optional rather
/// than fallible, like [`Func::bin`]: its caller keeps the scalar loop it needs anyway for the
/// zones no kernel covers, so a machine without one is an ordinary answer.
pub fn depthwise_w_f32() -> Option<DepthwiseWF32> {
    match native_best(Func::DepthwiseW, DatumType::F32)?.factory {
        RoutineFactory::DepthwiseWF32 { run, .. } => Some(run),
        _ => None,
    }
}

/// The channel-inner depthwise kernel this host runs, `None` where none is written. Optional
/// like [`depthwise_w_f32`]: its caller keeps a generic loop for the machines without one.
pub fn depthwise_c_f32() -> Option<DepthwiseCF32> {
    match native_best(Func::DepthwiseC, DatumType::F32)?.factory {
        RoutineFactory::DepthwiseCF32 { run, .. } => Some(run),
        _ => None,
    }
}

/// The f16 [`depthwise_w_f32`], `None` where none is written.
pub fn depthwise_w_f16() -> Option<DepthwiseWF16> {
    match native_best(Func::DepthwiseW, DatumType::F16)?.factory {
        RoutineFactory::DepthwiseWF16 { run, .. } => Some(run),
        _ => None,
    }
}

/// The f16 [`depthwise_c_f32`], `None` where none is written.
pub fn depthwise_c_f16() -> Option<DepthwiseCF16> {
    match native_best(Func::DepthwiseC, DatumType::F16)?.factory {
        RoutineFactory::DepthwiseCF16 { run, .. } => Some(run),
        _ => None,
    }
}

/// [`DepthwiseWF32`] over any element type: the depthwise kernel for `T`, `None` where none is
/// written for it.
pub type DepthwiseW<T> = unsafe fn(*const T, *mut T, &[T], &[isize], T, usize, isize);

/// [`DepthwiseCF32`] over any element type.
pub type DepthwiseC<T> = unsafe fn(
    *const T,
    *mut T,
    *const T,
    &[usize],
    &[isize],
    *const T,
    usize,
    usize,
    usize,
    isize,
    isize,
);

/// The width-inner depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_w<T: Datum>() -> Option<DepthwiseW<T>> {
    let dt = T::datum_type();
    // SAFETY: the kernel for `dt` has the signature of `DepthwiseW<T>` with `T` its own element
    // type, so the cast only renames a type the pointer already has.
    unsafe {
        if dt == DatumType::F32 {
            depthwise_w_f32().map(|k| std::mem::transmute::<DepthwiseWF32, DepthwiseW<T>>(k))
        } else if dt == DatumType::F16 {
            depthwise_w_f16().map(|k| std::mem::transmute::<DepthwiseWF16, DepthwiseW<T>>(k))
        } else {
            None
        }
    }
}

/// A 3x3 or 5x5 stride-1 depthwise kernel over a zero-padded plane, several output rows at a
/// time: input, output, taps in row-major order, kernel height and width, bias, output width,
/// output rows, input row stride, output row stride. Returns `false`, having written nothing, for
/// a kernel size or width it does not cover.
///
/// # Safety
/// The input must hold `rows + kh - 1` rows of `width + kw - 1` points at the input stride, and
/// the output `rows` rows of `width` points at the output stride.
pub type DepthwiseRows<T> =
    unsafe fn(*const T, *mut T, &[T], usize, usize, T, usize, usize, isize, isize) -> bool;

/// The f32 [`depthwise_rows`], `None` where none is written.
pub fn depthwise_rows_f32() -> Option<DepthwiseRowsF32> {
    match native_best(Func::DepthwiseRows, DatumType::F32)?.factory {
        RoutineFactory::DepthwiseRowsF32 { run, .. } => Some(run),
        _ => None,
    }
}

/// The f16 [`depthwise_rows`], `None` where none is written.
pub fn depthwise_rows_f16() -> Option<DepthwiseRowsF16> {
    match native_best(Func::DepthwiseRows, DatumType::F16)?.factory {
        RoutineFactory::DepthwiseRowsF16 { run, .. } => Some(run),
        _ => None,
    }
}

/// The multi-row depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_rows<T: Datum>() -> Option<DepthwiseRows<T>> {
    let dt = T::datum_type();
    // SAFETY: the kernel for `dt` has the signature of `DepthwiseRows<T>` with `T` its own
    // element type, so the cast only renames a type the pointer already has.
    unsafe {
        if dt == DatumType::F32 {
            depthwise_rows_f32()
                .map(|k| std::mem::transmute::<DepthwiseRowsF32, DepthwiseRows<T>>(k))
        } else if dt == DatumType::F16 {
            depthwise_rows_f16()
                .map(|k| std::mem::transmute::<DepthwiseRowsF16, DepthwiseRows<T>>(k))
        } else {
            None
        }
    }
}

/// The stride-2 depthwise kernel this host runs on f16 data, `None` where none is written.
pub fn depthwise_s2_f16() -> Option<DepthwiseS2F16> {
    match native_best(Func::DepthwiseS2, DatumType::F16)?.factory {
        RoutineFactory::DepthwiseS2F16 { run, .. } => Some(run),
        _ => None,
    }
}

/// The channel-inner depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_c<T: Datum>() -> Option<DepthwiseC<T>> {
    let dt = T::datum_type();
    // SAFETY: as in `depthwise_w`.
    unsafe {
        if dt == DatumType::F32 {
            depthwise_c_f32().map(|k| std::mem::transmute::<DepthwiseCF32, DepthwiseC<T>>(k))
        } else if dt == DatumType::F16 {
            depthwise_c_f16().map(|k| std::mem::transmute::<DepthwiseCF16, DepthwiseC<T>>(k))
        } else {
            None
        }
    }
}

/// The four-channel convolution kernel this host runs, `None` where none is written. Optional
/// like [`depthwise_w_f32`]: a machine without one lowers the convolution another way.
pub fn conv_w4_f32() -> Option<ConvW4F32> {
    match native_best(Func::ConvW4, DatumType::F32)?.factory {
        RoutineFactory::ConvW4F32 { run, .. } => Some(run),
        _ => None,
    }
}

/// The whole-buffer row softmax this host runs, `None` where none is written. Optional like
/// [`depthwise_w_f32`]: the softmax op keeps its per-row kernels for the machines without one.
///
/// Panics unless `row_len` is a non-zero multiple of 4.
pub fn softmax_rows_f32() -> Option<impl Fn(&mut [f32], usize) + Copy + Send + Sync> {
    match native_best(Func::SoftmaxRows, DatumType::F32)?.factory {
        RoutineFactory::SoftmaxRowsF32 { run, .. } => {
            Some(move |buf: &mut [f32], row_len: usize| {
                assert!(row_len > 0 && row_len.is_multiple_of(4), "softmax rows of {row_len}");
                // SAFETY: `native_best` only picks kernels whose instruction set this host offers,
                // and the row length is checked above.
                unsafe { run(buf, row_len) }
            })
        }
        _ => None,
    }
}

/// The 2x2 stride-1 max pool this host runs on f32 blocks of in-bounds windows.
pub fn max_pool_2x2_valid_f32() -> TractResult<MaxPool2x2ValidF32> {
    match Func::MaxPool2x2Valid.best_here(DatumType::F32)?.factory {
        RoutineFactory::MaxPool2x2ValidF32 { run, .. } => Ok(run),
        _ => bail!("max_pool_2x2_valid for F32 is not a plain function"),
    }
}

/// The 2x2 stride-1 max pool plane kernel this host runs on f16 data, `None` where none is
/// written. Optional like [`depthwise_w_f32`]: the max pool keeps its generic f16 path.
pub fn max_pool_2x2_planes_f16() -> Option<MaxPool2x2PlanesF16> {
    match native_best(Func::MaxPool2x2Planes, DatumType::F16)?.factory {
        RoutineFactory::MaxPool2x2PlanesF16 { run, .. } => Some(run),
        _ => None,
    }
}

/// The look-up table kernel this host runs, over the table the caller owns.
pub fn lut_u8(table: &[u8; 256]) -> TractResult<Box<dyn Lut>> {
    match Func::Lut.best_here(DatumType::U8)?.factory {
        RoutineFactory::LutU8 { make, .. } => Ok(make(table)),
        _ => bail!("lut is not a table kernel"),
    }
}

/// File the descriptor of a kernel declared elsewhere, under the leading architecture ident the
/// `routine_*` declaration macros take, or with no ident at all for generic Rust every target
/// builds. Those macros end here; write it directly for a kernel no shape macro emits, and it
/// carries no test module of its own. The first argument names the factory arm, which is what
/// says the kernel's shape and datum type; `isa` is omitted for a kernel whose architecture
/// needs nothing extra to run it, `boost` for one its ladder step already ranks right.
macro_rules! submit_routine {
    // A kernel of a declared kind: the kind static, the kernel's name, the function. A build that
    // does not compile the architecture files the name and requirements alone, so the function
    // needs no stand-in there.
    (arm; $kind:ident, $name:literal, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Arm), target_arch = "arm"; $kind, $name, $($rest)*);
    };
    (aarch64; $kind:ident, $name:literal, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Aarch64), target_arch = "aarch64"; $kind, $name, $($rest)*);
    };
    (x86_64; $kind:ident, $name:literal, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::X86_64), target_arch = "x86_64"; $kind, $name, $($rest)*);
    };
    (riscv64; $kind:ident, $name:literal, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::RiscV64), target_arch = "riscv64"; $kind, $name, $($rest)*);
    };
    (wasm32; $kind:ident, $name:literal, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Wasm32Simd128),
            all(target_arch = "wasm32", target_feature = "simd128"); $kind, $name, $($rest)*);
    };
    (@kind $arch:expr, $built:meta; $kind:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))? $(,)?) => {
        #[cfg($built)]
        inventory::submit! {
            $crate::routines::$kind.built(
                submit_routine!(@candidate $arch, $name $(, isa($($isa),+))? $(, boost($boost))?),
                $run,
            )
        }
        #[cfg(not($built))]
        inventory::submit! {
            $crate::routines::$kind.foreign(
                submit_routine!(@candidate $arch, $name $(, isa($($isa),+))? $(, boost($boost))?),
            )
        }
    };
    (@candidate $arch:expr, $name:literal $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        $crate::routines::Candidate {
            name: $name,
            arch: $arch,
            isa: $crate::isa::IsaReq::ANY $(.needing(&[$($crate::isa::Isa::$isa),+]))?,
            boost: {
                #[allow(unused_mut, unused_assignments)]
                let mut boost = 0;
                $(boost = $boost;)?
                boost
            },
        }
    };

    (arm; $($rest:tt)*) => { submit_routine!(@ Some($crate::isa::Arch::Arm); $($rest)*); };
    (aarch64; $($rest:tt)*) => { submit_routine!(@ Some($crate::isa::Arch::Aarch64); $($rest)*); };
    (x86_64; $($rest:tt)*) => { submit_routine!(@ Some($crate::isa::Arch::X86_64); $($rest)*); };
    (riscv64; $($rest:tt)*) => { submit_routine!(@ Some($crate::isa::Arch::RiscV64); $($rest)*); };
    (wasm32; $($rest:tt)*) => { submit_routine!(@ Some($crate::isa::Arch::Wasm32Simd128); $($rest)*); };
    (generic; $($rest:tt)*) => { submit_routine!(@ None; $($rest)*); };

    ($factory:ident, $($rest:tt)*) => { submit_routine!(@ None; $factory, $($rest)*); };

    // One arm per kernel shape: the trait a kernel implements decides how it is built, and
    // nothing else here varies. The clauses are spelled out rather than forwarded as tokens
    // because a `path` fragment may only be followed by a comma.
    (@ $arch:expr; RmsNormF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::RmsNormF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BlockedConvF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::BlockedConvF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; I8PanelSum, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::I8PanelSum { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; U8PanelSum, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::U8PanelSum { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; NearestUpsampleW2F32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::NearestUpsampleW2F32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; NearestUpsampleW2F16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::NearestUpsampleW2F16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseWF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseWF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseCF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseCF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseWF16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseWF16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseCF16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseCF16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseRowsF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseRowsF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseRowsF16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseRowsF16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; DepthwiseS2F16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::DepthwiseS2F16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; ConvW4F32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::ConvW4F32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; MaxPool2x2ValidF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::MaxPool2x2ValidF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; MaxPool2x2PlanesF16, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::MaxPool2x2PlanesF16 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; SoftmaxRowsF32, $func:ident, $name:literal, $run:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::SoftmaxRowsF32 { name: $name, run: $run }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinF32, BinByScalar($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinByScalar($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinF32 {
                name: <$ker as $crate::element_wise::ElementWiseKer<f32, f32>>::name,
                make: <$ker as $crate::by_scalar::ByScalarKer<f32>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinF16, BinByScalar($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinByScalar($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinF16 {
                name: <$ker as $crate::element_wise::ElementWiseKer<$crate::f16, $crate::f16>>::name,
                make: <$ker as $crate::by_scalar::ByScalarKer<$crate::f16>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinBF16, BinByScalar($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinByScalar($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinBF16 {
                name: <$ker as $crate::element_wise::ElementWiseKer<$crate::bf16, $crate::bf16>>::name,
                make: <$ker as $crate::by_scalar::ByScalarKer<$crate::bf16>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinF32, BinUnicast($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinUnicast($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinF32 {
                name: <$ker as $crate::unicast::UnicastKer<f32>>::name,
                make: <$ker as $crate::unicast::UnicastKer<f32>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinF16, BinUnicast($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinUnicast($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinF16 {
                name: <$ker as $crate::unicast::UnicastKer<$crate::f16>>::name,
                make: <$ker as $crate::unicast::UnicastKer<$crate::f16>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; BinBF16, BinUnicast($op:ident), $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, BinUnicast($crate::BinOp::$op),
            $crate::routines::RoutineFactory::BinBF16 {
                name: <$ker as $crate::unicast::UnicastKer<$crate::bf16>>::name,
                make: <$ker as $crate::unicast::UnicastKer<$crate::bf16>>::bin,
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; LutU8, $func:ident, $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::LutU8 {
                name: <$ker as $crate::lut::LutKer>::name,
                make: |table| $crate::routines::lut_of::<$ker>(table),
            }
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; F32Reduce, $func:ident, $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::F32Reduce($crate::routines::reduce_of::<$ker, _>)
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; F16Reduce, $func:ident, $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::F16Reduce($crate::routines::reduce_of::<$ker, _>)
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; F32MapReduce, $func:ident, $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::F32MapReduce($crate::routines::map_reduce_of::<$ker, _>)
            $(, isa($($isa),+))? $(, boost($boost))?);
    };
    (@ $arch:expr; $factory:ident, $func:ident, $ker:path
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))? $(, round_trip($round_trip:expr))?) => {
        submit_routine!(@@ $arch, $func,
            $crate::routines::RoutineFactory::$factory($crate::routines::factory_of::<$ker, _, _>)
            $(, isa($($isa),+))? $(, boost($boost))? $(, round_trip($round_trip))?);
    };

    (@@ $arch:expr, $func:ident $(($($payload:tt)*))?, $factory:expr
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))? $(, round_trip($round_trip:expr))?) => {
        inventory::submit! {
            $crate::routines::Routine {
                func: $crate::routines::Func::$func $(($($payload)*))?,
                arch: $arch,
                isa: $crate::isa::IsaReq::ANY $(.needing(&[$($crate::isa::Isa::$isa),+]))?,
                boost: {
                    #[allow(unused_mut, unused_assignments)]
                    let mut boost = 0;
                    $(boost = $boost;)?
                    boost
                },
                round_trip: {
                    #[allow(unused_mut, unused_assignments)]
                    let mut round_trip = false;
                    $(round_trip = $round_trip;)?
                    round_trip
                },
                factory: $factory,
            }
        }
    };
}

/// Close one cell of the matrix on purpose: the machines offering `$isa` run `$kernel` for this
/// pair, and that is the answer we mean. Write it beside the kernels of the tree it speaks for,
/// and say in `$why` what a kernel written for the instruction set would have to beat.
macro_rules! settled {
    ($isa:ident, $func:ident $(($op:ident))?, $dt:ident, $kernel:ident, $why:literal) => {
        inventory::submit! {
            $crate::routines::Settled {
                isa: $crate::isa::Isa::$isa,
                func: $crate::routines::Func::$func $(($crate::BinOp::$op))?,
                dt: tract_data::prelude::DatumType::$dt,
                kernel: stringify!($kernel),
                why: $why,
            }
        }
    };
}

/// A look-up table kernel over `table`, as its factory arm wants it.
pub fn lut_of<K: crate::lut::LutKer + 'static>(table: &[u8; 256]) -> Box<dyn Lut> {
    Box::new(crate::lut::LutImpl::<K>::new(table))
}

/// The `red()` of a reduction kernel, as its factory arm wants it.
/// # Safety
/// The host CPU must support the instruction set `K` is registered for.
pub unsafe fn reduce_of<K, T>() -> Box<dyn Reduce<T>>
where
    T: crate::LADatum,
    K: ReduceKer<T> + Clone,
{
    unsafe { K::red() }
}

/// The `red()` of a map-reduction kernel, as its factory arm wants it.
/// # Safety
/// The host CPU must support the instruction set `K` is registered for.
pub unsafe fn map_reduce_of<K, T>() -> Box<dyn MapReduce<T, T>>
where
    T: crate::LADatum,
    K: MapReduceKer<T, T> + Clone,
{
    unsafe { K::red() }
}

/// # Safety
/// The host CPU must support the instruction set `K` is registered for.
pub unsafe fn factory_of<K, T, P>() -> Box<dyn ElementWise<T, P>>
where
    T: crate::LADatum,
    P: Copy + Send + Sync + std::fmt::Debug + 'static + Default,
    K: ElementWiseKer<T, P> + Clone,
{
    unsafe { K::ew() }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every build declares kernels, generic ones at least. An empty registry is a build that
    /// lost them, and every test reading the matrix would pass on a machine that can compute
    /// nothing.
    #[test]
    fn the_registry_is_never_empty() {
        assert!(declared().next().is_some());
    }

    /// The dispatch table is indexed by [`Func::slot`], so every function must own one slot
    /// inside it, and the cache must answer what a fresh scan would.
    #[test]
    fn every_func_owns_a_slot() {
        let mut slots = std::collections::HashSet::new();
        for func in Func::ALL {
            assert!(func.slot() < Func::ALL.len(), "{} is out of the table", func.name());
            assert!(slots.insert(func.slot()), "{} shares a slot", func.name());
        }
        assert_eq!(slots.len(), Func::ALL.len());
        let isa = crate::isa::native();
        for func in Func::ALL {
            for dt in [DatumType::F32, DatumType::F16, DatumType::U8, DatumType::I8] {
                assert_eq!(
                    native_best(func, dt).map(|r| r.name()),
                    best_for(func, dt, &isa).map(|r| r.name()),
                    "{} {dt:?}",
                    func.name()
                );
            }
        }
    }

    /// A declared kernel no machine would ever choose is either a mistake -- the wrong instruction
    /// set, or a sibling that dominates it -- or one kept for its tests, which says so by
    /// declining. Nothing else is reachable, and nothing would notice.
    #[test]
    fn a_kernel_nothing_can_choose_says_so() {
        let mut chosen = std::collections::HashSet::new();
        for isa in IsaSet::every_ladder() {
            for func in Func::ALL {
                for dt in
                    [DatumType::F32, DatumType::F16, DatumType::U8, DatumType::I8, DatumType::BF16]
                {
                    if let Some(r) = best_for(func, dt, &isa) {
                        chosen.insert((func, dt, r.name()));
                    }
                }
            }
        }
        for r in declared() {
            assert!(
                chosen.contains(&(r.func, r.dt(), r.name())) || r.boost < 0,
                "{} {:?} {} can never be chosen, and does not decline",
                r.func.name(),
                r.dt(),
                r.name()
            );
        }
        for kind in kinds() {
            let chosen: std::collections::HashSet<&str> = IsaSet::every_ladder()
                .filter_map(|isa| kind.best_for(&isa))
                .map(|c| c.name)
                .collect();
            for c in kind.candidates() {
                assert!(
                    chosen.contains(c.name) || c.boost < 0,
                    "{} {:?} {} can never be chosen, and does not decline",
                    kind.name(),
                    kind.dt(),
                    c.name
                );
            }
        }
    }

    /// A kind's accessor and its `best_for` are two ways to ask one question, and the matrix shows
    /// the second.
    #[test]
    fn a_kind_dispatches_what_it_would_choose() {
        let isa = crate::isa::native();
        for kind in kinds() {
            assert_eq!(
                kind.best_here(),
                kind.best_for(&isa).map(|c| c.name),
                "{} {:?}",
                kind.name(),
                kind.dt()
            );
        }
    }

    /// The matrix has one row per name and datum type, whichever registry it comes from.
    #[test]
    fn a_kind_is_its_own_row() {
        let mut rows = std::collections::HashSet::new();
        for kind in kinds() {
            assert!(rows.insert((kind.name(), kind.dt())), "{} {:?} twice", kind.name(), kind.dt());
        }
        for r in declared() {
            assert!(
                !rows.contains(&(r.func.name(), r.dt())),
                "{} {:?} is both a kind and a function",
                r.func.name(),
                r.dt()
            );
        }
    }

    /// A pair with no kernel fails rather than falling back on something that computes a
    /// different thing. f16 erf is the standing example: no tree has one, and core builds a
    /// look-up table from the f32 kernel instead of asking for it.
    #[test]
    fn an_unfilled_pair_fails() {
        let err = Func::Erf.ew_f16().unwrap_err().to_string();
        assert!(err.starts_with("No erf kernel for F16 on "), "{err}");
        // No tree has an f16 minimum either, and no consumer asks for one.
        let err = Func::ReduceMin.reduce_f16().unwrap_err().to_string();
        assert!(err.starts_with("No reduce_min kernel for F16 on "), "{err}");
        // Asking for the wrong shape is a caller's mistake, and says so.
        let err = Func::ReduceMax.ew_f32().unwrap_err().to_string();
        assert_eq!(err, "reduce_max is not a plain element-wise kernel");
    }
    /// Whatever this machine declares, it can build and run: the registry is dispatch now, so a
    /// pair whose accessor fails is a cell nothing would notice was dead. Also holds `best_for`
    /// and the accessors to the same answer, they being two ways to ask one question.
    #[test]
    fn what_this_machine_declares_it_can_build() {
        let isa = crate::isa::native();
        for func in Func::ALL {
            for dt in
                [DatumType::F32, DatumType::F16, DatumType::U8, DatumType::I8, DatumType::BF16]
            {
                let Some(routine) = best_for(func, dt, &isa) else { continue };
                let built = match routine.factory {
                    RoutineFactory::F32(_) => func.ew_f32().map(|k| k.name()),
                    RoutineFactory::F16(_) => func.ew_f16().map(|k| k.name()),
                    RoutineFactory::F32Param(_) => func.ew_f32_param().map(|k| k.name()),
                    RoutineFactory::F16Param(_) => func.ew_f16_param().map(|k| k.name()),
                    RoutineFactory::F32Reduce(_) => func.reduce_f32().map(|k| k.name()),
                    RoutineFactory::F16Reduce(_) => func.reduce_f16().map(|k| k.name()),
                    RoutineFactory::F32MapReduce(_) => func.map_reduce_f32().map(|k| k.name()),
                    RoutineFactory::NearestUpsampleW2F32 { .. } => {
                        nearest_upsample_w2_f32().map(|_| routine.name())
                    }
                    RoutineFactory::NearestUpsampleW2F16 { .. } => {
                        nearest_upsample_w2_f16().map(|_| routine.name())
                    }
                    RoutineFactory::BlockedConvF32 { .. } => {
                        blocked_conv_f32().map(|_| routine.name())
                    }
                    RoutineFactory::I8PanelSum { .. } => panel_sum_i8().map(|_| routine.name()),
                    RoutineFactory::U8PanelSum { .. } => panel_sum_u8().map(|_| routine.name()),
                    RoutineFactory::RmsNormF32 { name, .. }
                    | RoutineFactory::DepthwiseWF32 { name, .. }
                    | RoutineFactory::DepthwiseCF32 { name, .. }
                    | RoutineFactory::DepthwiseWF16 { name, .. }
                    | RoutineFactory::DepthwiseCF16 { name, .. }
                    | RoutineFactory::DepthwiseRowsF32 { name, .. }
                    | RoutineFactory::DepthwiseRowsF16 { name, .. }
                    | RoutineFactory::DepthwiseS2F16 { name, .. }
                    | RoutineFactory::ConvW4F32 { name, .. }
                    | RoutineFactory::SoftmaxRowsF32 { name, .. }
                    | RoutineFactory::MaxPool2x2ValidF32 { name, .. }
                    | RoutineFactory::MaxPool2x2PlanesF16 { name, .. } => Ok(name),
                    RoutineFactory::LutU8 { name, .. } => lut_u8(&[0u8; 256]).map(|_| name()),
                    RoutineFactory::BinF32 { name, .. }
                    | RoutineFactory::BinF16 { name, .. }
                    | RoutineFactory::BinBF16 { name, .. } => {
                        func.bin(dt).map(|_| name()).ok_or_else(|| format_err!("no bin kernel"))
                    }
                };
                assert_eq!(
                    built.map_err(|e| e.to_string()),
                    Ok(routine.name()),
                    "{} {dt:?}",
                    func.name()
                );
            }
        }
    }

    /// A settlement answers for a cell the matrix would otherwise read as an invitation, so one
    /// closing no such cell is either wrong about its machine or has outlived the kernel it
    /// pinned -- someone wrote the kernel it says nobody should.
    #[test]
    fn every_settlement_closes_a_cell() {
        for s in settlements() {
            assert!(
                IsaSet::every_ladder().any(|m| s.covers(&m)
                    && matches!(
                        unsettled(s.func, s.dt, &m),
                        Standing::Unspecialized | Standing::Emulated
                    )),
                "{} {:?} on {} settles nothing, {} being what it keeps",
                s.func.name(),
                s.dt,
                s.isa,
                s.kernel
            );
        }
    }

    /// Two settlements over one cell would each answer for it, and the matrix would print
    /// whichever `inventory` happened to link first.
    #[test]
    fn a_cell_is_settled_once() {
        for isa in IsaSet::every_ladder() {
            for func in Func::ALL {
                for dt in [DatumType::F32, DatumType::F16, DatumType::U8, DatumType::I8] {
                    let count = settlements()
                        .filter(|s| s.func == func && s.dt == dt && s.covers(&isa))
                        .count();
                    assert!(
                        count <= 1,
                        "{} {dt:?} on {isa:?} is settled {count} times",
                        func.name()
                    );
                }
            }
        }
    }
}
