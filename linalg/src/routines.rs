//! Cross-arch registry of the single-winner kernels: one kind of routine, one datum type, one
//! best implementation per machine.
//!
//! A kind is a static declared with [`declare_routine!`]: its contract, its datum type, the
//! signature every implementation shares, and its generic implementation or none. Kernels file
//! themselves against it with [`submit_routine!`], so the whole kind x target matrix is
//! enumerable on any host -- with the `foreign-inventory` feature, including the trees this build
//! cannot run. A kind's `best_for` answers which kernel a machine would use, and it takes the
//! machine as an argument rather than reading the host, so the same query serves dispatch and
//! introspection; `best_here` is its answer for this host, resolved once.
//!
//! This is deliberately not the model [`crate::mmm_routines`] uses. A matmul has many co-valid
//! kernels per machine and the winner depends on the shape, so mmm keeps a pool and a tier
//! ladder. These have no shape to weigh: one kernel wins outright, by what it is written
//! against.
//!
//! A tree's kernels are declared whether or not this build compiled their bodies, so a candidate
//! being here means "such a kernel exists", not "it runs here": one this build did not compile
//! carries no function at all. What a build could not assemble at all is not declared, so an
//! absent candidate means "no such kernel", never "this toolchain skipped it".
use crate::element_wise::{ElementWise, ElementWiseKer};
use crate::isa::{Arch, Isa, IsaReq, IsaSet, LEVEL_BOOST};
use crate::lut::Lut;
use crate::reduce::{MapReduce, MapReduceKer, Reduce, ReduceKer};
use tract_data::internal::*;

/// A cell of the matrix closed on purpose: on machines offering `isa`, this kind runs the kernel
/// named here, and a kernel written for that instruction set would not be an improvement.
///
/// Declared beside the kernels of the tree it speaks for, so a build carries it exactly when it
/// carries them, and it pins its winner by name: a machine that resolves the kind to something
/// else is a different verdict, and needs its own settlement or none.
pub struct Settled {
    /// The rung this speaks for, which is also the column the matrix draws it under.
    pub isa: Isa,
    pub kind: &'static dyn AnyKind,
    /// The winner this keeps, by the name the kernel answers with.
    pub kernel: &'static str,
    /// One line, in the terms someone would need to disagree with it.
    pub why: &'static str,
}

inventory::collect!(Settled);

impl Settled {
    /// Whether this speaks for `isa`: a machine of its architecture, offering what it names, and
    /// resolving its kind to the kernel it pins.
    pub fn covers(&self, isa: &IsaSet) -> bool {
        Some(self.isa.arch()) == isa.arch()
            && isa.has(self.isa)
            && self.kind.best_for(isa).is_some_and(|c| c.name == self.kernel)
    }
}

/// Every settlement this build compiled, whichever architecture it speaks for.
pub fn settlements() -> impl Iterator<Item = &'static Settled> {
    inventory::iter::<Settled>()
}

/// Why what `isa` runs for this kind is the answer we mean, when a settlement says so. `None`
/// when nothing settles it, which is what leaves such a cell a gap.
pub fn settled_for(kind: &'static dyn AnyKind, isa: &IsaSet) -> Option<&'static Settled> {
    settlements().find(|s| std::ptr::addr_eq(s.kind, kind) && s.covers(isa))
}

/// What a machine's answer for one kind amounts to, which is what the matrix colours and what
/// says whether a kernel is left to write.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Standing {
    /// Nothing this build declares serves the kind here.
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

/// What `isa` amounts to for this kind before any settlement speaks for it, which is the question
/// a settlement answers.
fn unsettled(kind: &'static dyn AnyKind, isa: &IsaSet) -> Standing {
    kind.best_for(isa)
        .map_or(Standing::Missing, |c| judge(c.arch, c.isa, c.round_trip, kind.dt(), isa))
}

/// What this machine's answer for the kind amounts to.
pub fn standing(kind: &'static dyn AnyKind, isa: &IsaSet) -> Standing {
    let answer = unsettled(kind, isa);
    let settleable = matches!(answer, Standing::Unspecialized | Standing::Emulated);
    if settleable && settled_for(kind, isa).is_some() { Standing::Settled } else { answer }
}

/// What every chunked round trip answers for on a machine with no f16 arithmetic: converting a
/// chunk, computing it in f32 and converting it back is the technique, not a compromise.
const NO_FP16_ARITHMETIC: &str = "no f16 arithmetic here: a chunk through an f32 kernel is it";

/// Why this cell is closed, when it is: what a settlement declared, or the standing answer every
/// f32 round trip carries on a machine that cannot compute in f16.
pub fn settled_why(kind: &'static dyn AnyKind, isa: &IsaSet) -> Option<&'static str> {
    if standing(kind, isa) != Standing::Settled {
        return None;
    }
    Some(settled_for(kind, isa).map_or(NO_FP16_ARITHMETIC, |settled| settled.why))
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
    /// Where this kernel sits against its siblings, when the instruction set it needs does not
    /// say it. Zero for the kernels whose ladder step already ranks them correctly; a measured
    /// exception spells the steps it disagrees with, via [`crate::isa::peer_of`] or
    /// [`crate::isa::NEVER_PREFERRED`].
    pub boost: isize,
    /// Whether it reaches an f16 answer by converting a chunk to f32, running an f32 kernel over
    /// it and converting it back.
    pub round_trip: bool,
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
        Generic {
            candidate: Candidate {
                name,
                arch: None,
                isa: IsaReq::ANY,
                boost: 0,
                round_trip: false,
            },
            run,
        }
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

    /// The generic implementation this kind declares, whatever the host runs.
    #[cfg(test)]
    pub(crate) fn declared_generic(&self) -> K::Fn {
        self.generic.run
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
    ($(#[$doc:meta])* $vis:vis $NAME:ident: $dt:ident, $name:expr, family $family:literal,
     $fn_ty:ty, generic($gname:expr, $gen:expr) $(,)?) => {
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
    ($(#[$doc:meta])* $vis:vis $NAME:ident: $dt:ident, $name:expr, family $family:literal,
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

/// Builds an element-wise kernel over `T` taking a scalar parameter of type `P`, `()` for none.
/// Calling it is only sound on a machine offering the instruction set its kernel is filed under.
pub type ElementWiseFactory<T, P = ()> = unsafe fn() -> Box<dyn ElementWise<T, P>>;

/// Builds a kernel folding a slice of `T` to one value. Sound to call as [`ElementWiseFactory`].
pub type ReduceFactory<T> = unsafe fn() -> Box<dyn Reduce<T>>;

/// Builds a kernel rewriting a slice of `T` given one scalar, and folding it in the same pass.
/// Sound to call as [`ElementWiseFactory`].
pub type MapReduceFactory<T> = unsafe fn() -> Box<dyn MapReduce<T, T>>;

/// Builds a look-up table kernel over the table the caller owns.
pub type LutFactory = fn(&[u8; 256]) -> Box<dyn Lut>;

/// Builds a binary kernel over two tensor views, type-erased like the views themselves. Sound to
/// call as [`ElementWiseFactory`].
pub type BinFactory = unsafe fn() -> Box<crate::BinFn>;

impl<K, T, P> GenericKind<K>
where
    K: RoutineKind<Fn = ElementWiseFactory<T, P>>,
    Implementation<K>: inventory::Collect,
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static,
    P: Copy + Send + Sync + std::fmt::Debug + 'static + Default,
{
    /// The element-wise kernel this host runs.
    pub fn ew(&'static self) -> Box<dyn ElementWise<T, P>> {
        // SAFETY: the registry only hands out kernels whose instruction set this host offers.
        unsafe { self.best_here()() }
    }
}

impl<K, T> GenericKind<K>
where
    K: RoutineKind<Fn = ReduceFactory<T>>,
    Implementation<K>: inventory::Collect,
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static,
{
    /// The reduction this host runs.
    pub fn reduce(&'static self) -> Box<dyn Reduce<T>> {
        // SAFETY: the registry only hands out kernels whose instruction set this host offers.
        unsafe { self.best_here()() }
    }
}

impl<K, T> GenericKind<K>
where
    K: RoutineKind<Fn = MapReduceFactory<T>>,
    Implementation<K>: inventory::Collect,
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static,
{
    /// The map-reduction this host runs.
    pub fn map_reduce(&'static self) -> Box<dyn MapReduce<T, T>> {
        // SAFETY: the registry only hands out kernels whose instruction set this host offers.
        unsafe { self.best_here()() }
    }
}

impl<K> GenericKind<K>
where
    K: RoutineKind<Fn = LutFactory>,
    Implementation<K>: inventory::Collect,
{
    /// The look-up table kernel this host runs, over the table the caller owns.
    pub fn lut(&'static self, table: &[u8; 256]) -> Box<dyn Lut> {
        self.best_here()(table)
    }
}

declare_routine! {
    /// The logistic function, `1 / (1 + e^-x)`, in place.
    pub SIGMOID_F32: F32, "sigmoid", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_sigmoid_f32_4n",
            factory_of::<crate::generic::sigmoid::generic_sigmoid_f32_4n, f32, ()>)
}

declare_routine! {
    /// As [`SIGMOID_F32`].
    pub SIGMOID_F16: F16, "sigmoid", family "element-wise", ElementWiseFactory<f16>,
        generic("generic_sigmoid_f16_8n",
            factory_of::<crate::generic::sigmoid::generic_sigmoid_f16_8n, f16, ()>)
}

declare_routine! {
    /// The hyperbolic tangent, in place.
    pub TANH_F32: F32, "tanh", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_tanh_f32_4n",
            factory_of::<crate::generic::tanh::generic_tanh_f32_4n, f32, ()>)
}

declare_routine! {
    /// As [`TANH_F32`].
    pub TANH_F16: F16, "tanh", family "element-wise", ElementWiseFactory<f16>,
        generic("generic_tanh_f16_8n",
            factory_of::<crate::generic::tanh::generic_tanh_f16_8n, f16, ()>)
}

declare_routine! {
    /// `x * sigmoid(x)`, in place.
    pub SILU_F32: F32, "silu", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_silu_f32_4n",
            factory_of::<crate::generic::silu::generic_silu_f32_4n, f32, ()>)
}

declare_routine! {
    /// As [`SILU_F32`].
    pub SILU_F16: F16, "silu", family "element-wise", ElementWiseFactory<f16>,
        generic("generic_silu_f16_8n",
            factory_of::<crate::generic::silu::generic_silu_f16_8n, f16, ()>)
}

declare_routine! {
    /// GELU in its tanh approximation, in place.
    pub GELU_F32: F32, "gelu", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_gelu_f32_4n",
            factory_of::<crate::generic::gelu::generic_gelu_f32_4n, f32, ()>)
}

declare_routine! {
    /// As [`GELU_F32`].
    pub GELU_F16: F16, "gelu", family "element-wise", ElementWiseFactory<f16>,
        generic("generic_gelu_f16_8n",
            factory_of::<crate::generic::gelu::generic_gelu_f16_8n, f16, ()>)
}

declare_routine! {
    /// The error function, in place.
    pub ERF_F32: F32, "erf", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_erf_f32_4n",
            factory_of::<crate::generic::erf::generic_erf_f32_4n, f32, ()>)
}

declare_routine! {
    /// `x / 2 * (1 + erf(x / sqrt(2)))`, in place: the GELU that [`GELU_F32`] approximates.
    pub GELU_EXACT_F32: F32, "gelu_exact", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_gelu_exact_f32_32n",
            factory_of::<crate::generic::gelu_exact::generic_gelu_exact_f32_32n, f32, ()>)
}

declare_routine! {
    /// The natural logarithm, in place.
    pub LN_F32: F32, "ln", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_ln_f32_4n", factory_of::<crate::generic::ln::generic_ln_f32_4n, f32, ()>)
}

declare_routine! {
    /// `e^x`, in place.
    pub EXP_F32: F32, "exp", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_exp_f32_4n",
            factory_of::<crate::generic::exp::generic_exp_f32_4n, f32, ()>)
}

declare_routine! {
    /// `x * min(max(x + 3, 0), 6) / 6`, in place.
    pub HARDSWISH_F32: F32, "hardswish", family "element-wise", ElementWiseFactory<f32>,
        generic("generic_hardswish_f32_4n",
            factory_of::<crate::generic::hardswish::generic_hardswish_f32_4n, f32, ()>)
}

declare_routine! {
    /// As [`HARDSWISH_F32`].
    pub HARDSWISH_F16: F16, "hardswish", family "element-wise", ElementWiseFactory<f16>,
        generic("generic_hardswish_f16_8n",
            factory_of::<crate::generic::hardswish::generic_hardswish_f16_8n, f16, ()>)
}

declare_routine! {
    /// `x` where it is positive, `alpha * x` elsewhere, in place: the parameter is `alpha`.
    pub LEAKY_RELU_F32: F32, "leaky_relu", family "element-wise, scalar parameter",
        ElementWiseFactory<f32, f32>,
        generic("generic_leaky_relu_f32_4n",
            factory_of::<crate::generic::leaky_relu::generic_leaky_relu_f32_4n, f32, f32>)
}

declare_routine! {
    /// As [`LEAKY_RELU_F32`].
    pub LEAKY_RELU_F16: F16, "leaky_relu", family "element-wise, scalar parameter",
        ElementWiseFactory<f16, f16>,
        generic("generic_leaky_relu_f16_8n",
            factory_of::<crate::generic::leaky_relu::generic_leaky_relu_f16_8n, f16, f16>)
}

declare_routine! {
    /// Every element multiplied by the parameter, in place.
    pub MUL_BY_SCALAR_F32: F32, "mul_by_scalar", family "element-wise, scalar parameter",
        ElementWiseFactory<f32, f32>,
        generic("SMulByScalar4", factory_of::<crate::generic::by_scalar::SMulByScalar4, f32, f32>)
}

declare_routine! {
    /// As [`MUL_BY_SCALAR_F32`].
    pub MUL_BY_SCALAR_F16: F16, "mul_by_scalar", family "element-wise, scalar parameter",
        ElementWiseFactory<f16, f16>,
        generic("HMulByScalar8", factory_of::<crate::generic::by_scalar::HMulByScalar8, f16, f16>)
}

declare_routine! {
    /// The largest element of a slice.
    pub REDUCE_MAX_F32: F32, "reduce_max", family "reduction", ReduceFactory<f32>,
        generic("SMax4", reduce_of::<crate::generic::reduce::max::SMax4, f32>)
}

declare_routine! {
    /// As [`REDUCE_MAX_F32`].
    pub REDUCE_MAX_F16: F16, "reduce_max", family "reduction", ReduceFactory<f16>,
        generic("HMax8", reduce_of::<crate::generic::reduce::max::HMax8, f16>)
}

declare_routine! {
    /// The smallest element of a slice.
    pub REDUCE_MIN_F32: F32, "reduce_min", family "reduction", ReduceFactory<f32>,
        generic("SMin4", reduce_of::<crate::generic::reduce::min::SMin4, f32>)
}

declare_routine! {
    /// The sum of a slice, in its own datum type.
    pub REDUCE_SUM_F32: F32, "reduce_sum", family "reduction", ReduceFactory<f32>,
        generic("SSum4", reduce_of::<crate::generic::reduce::sum::SSum4, f32>)
}

declare_routine! {
    /// As [`REDUCE_SUM_F32`].
    pub REDUCE_SUM_F16: F16, "reduce_sum", family "reduction", ReduceFactory<f16>,
        generic("HSum8", reduce_of::<crate::generic::reduce::sum::HSum8, f16>)
}

declare_routine! {
    /// Softmax's middle pass over one row: given the row max, every element rewritten to
    /// `exp(x - max)` and the sum of those returned.
    pub SOFTMAX2_F32: F32, "softmax2", family "map-reduction", MapReduceFactory<f32>,
        generic("SSoftMaxL2Accurate",
            map_reduce_of::<crate::generic::reduce::softmax_l2::SSoftMaxL2Accurate, f32>)
}

declare_routine! {
    /// A byte look-up table applied in place, over the table the caller owns.
    pub LUT_U8: U8, "lut", family "look-up table", LutFactory,
        generic("generic", lut_of::<crate::generic::lut::GenericLut8>)
}

/// One binary kind, filed for [`by_scalar`] and [`unicast`]: core reads the operation off the
/// graph, so it asks by operation and datum type rather than by static.
pub struct BinRoutine {
    unicast: bool,
    op: crate::BinOp,
    kind: &'static dyn AnyKind,
    best_here: fn() -> Option<BinFactory>,
}

inventory::collect!(BinRoutine);

fn bin(unicast: bool, op: crate::BinOp, dt: DatumType) -> Option<Box<crate::BinFn>> {
    let routine = inventory::iter::<BinRoutine>()
        .find(|r| r.unicast == unicast && r.op == op && r.kind.dt() == dt)?;
    let make = (routine.best_here)()?;
    // SAFETY: the registry only hands out kernels whose instruction set this host offers.
    Some(unsafe { make() })
}

/// The binary kernel this host runs with the scalar right operand broadcast over the whole left
/// one, `None` when it has none: its callers rewrite a model only when a kernel exists.
pub fn by_scalar(op: crate::BinOp, dt: DatumType) -> Option<Box<crate::BinFn>> {
    bin(false, op, dt)
}

/// The binary kernel this host runs between two operands of the same length, `None` when it has
/// none, as [`by_scalar`].
pub fn unicast(op: crate::BinOp, dt: DatumType) -> Option<Box<crate::BinFn>> {
    bin(true, op, dt)
}

/// Declare the binary kinds of one layout at one datum type: one static per operation, named
/// `<LAYOUT>_<OP>_<DT>`, each with its generic kernel from `crate::generic::<module>` or, for
/// an `optional` group, none. The layout is the module its kernel trait lives in.
macro_rules! declare_bin_routines {
    (by_scalar $($rest:tt)*) => {
        declare_bin_routines!(@group by_scalar, false,
            "Every element combined in place with one scalar by"; $($rest)*);
    };
    (unicast $($rest:tt)*) => {
        declare_bin_routines!(@group unicast, true,
            "Every element combined in place with the element at the same index of a second slice \
             of the same length by"; $($rest)*);
    };
    (@group $layout:ident, $unicast:literal, $doc:literal; $dt:ident,
     generic($module:ident, $ker_trait:ident<$t:ty>): $($op:ident $ker:ident),+ $(,)?) => {
        $(pastey::paste! {
            declare_routine! {
                #[doc = concat!($doc, " [`crate::BinOp::", stringify!($op), "`].")]
                pub [<$layout:upper _ $op:upper _ $dt>]: $dt,
                    concat!(stringify!($layout), "_", stringify!([<$op:lower>])),
                    family "binary", BinFactory,
                    generic(stringify!($ker),
                        <$crate::generic::$module::$ker as $crate::$layout::$ker_trait<$t>>::bin)
            }
            declare_bin_routines!(@file $unicast, $op, [<$layout:upper _ $op:upper _ $dt>]);
        })+
    };
    (@group $layout:ident, $unicast:literal, $doc:literal; $dt:ident, optional:
     $($op:ident),+ $(,)?) => {
        $(pastey::paste! {
            declare_routine! {
                #[doc = concat!($doc, " [`crate::BinOp::", stringify!($op), "`].")]
                pub [<$layout:upper _ $op:upper _ $dt>]: $dt,
                    concat!(stringify!($layout), "_", stringify!([<$op:lower>])),
                    family "binary", BinFactory, optional
            }
            declare_bin_routines!(@file $unicast, $op, [<$layout:upper _ $op:upper _ $dt>]);
        })+
    };
    (@file $unicast:literal, $op:ident, $NAME:ident) => {
        inventory::submit! {
            $crate::routines::BinRoutine {
                unicast: $unicast,
                op: $crate::BinOp::$op,
                kind: &$NAME,
                best_here: || Option::from($NAME.best_here()),
            }
        }
    };
}

declare_bin_routines! {
    by_scalar F32, generic(by_scalar, ByScalarKer<f32>):
        Min SMinByScalar4, Max SMaxByScalar4, Add SAddByScalar4, Mul SMulByScalar4,
        Sub SSubByScalar4, SubF SSubFByScalar4, Div SDivByScalar4, DivF SDivFByScalar4
}

declare_bin_routines! {
    by_scalar BF16, generic(bf16_bin, ByScalarKer<bf16>):
        Min BMinByScalar16, Max BMaxByScalar16, Add BAddByScalar16, Mul BMulByScalar16,
        Sub BSubByScalar16, SubF BSubFByScalar16, Div BDivByScalar16, DivF BDivFByScalar16
}

declare_bin_routines! { by_scalar F16, optional: Min, Max, Add, Mul, Sub, SubF }

declare_bin_routines! {
    unicast F32, generic(unicast, UnicastKer<f32>):
        Min SUnicastMin4, Max SUnicastMax4, Add SUnicastAdd4, Mul SUnicastMul4,
        Sub SUnicastSub4, SubF SUnicastSubF4, Div SUnicastDiv4, DivF SUnicastDivF4
}

declare_bin_routines! {
    unicast BF16, generic(bf16_bin, UnicastKer<bf16>):
        Min BUnicastMin16, Max BUnicastMax16, Add BUnicastAdd16, Mul BUnicastMul16,
        Sub BUnicastSub16, SubF BUnicastSubF16, Div BUnicastDiv16, DivF BUnicastDivF16
}

declare_bin_routines! { unicast F16, optional: Min, Max, Add, Mul, Sub, SubF }

/// A row normalised in place by the root mean square of its elements, the epsilon added to the
/// mean square: the row and the epsilon.
pub type RmsNormF32 = unsafe fn(&mut [f32], f32);

declare_routine! {
    /// The fused row-wise RmsNorm.
    pub RMS_NORM_F32: F32, "rms_norm", family "fused row-wise", RmsNormF32,
        generic("generic", crate::generic::rms_norm::rms_norm_f32)
}

/// The fused row-wise RmsNorm this host runs: the row and the epsilon, in place.
pub fn rms_norm_f32() -> impl Fn(&mut [f32], f32) + Copy + Send + Sync {
    let run = RMS_NORM_F32.best_here();
    // SAFETY: the registry only hands out kernels whose instruction set this host offers.
    move |row: &mut [f32], eps| unsafe { run(row, eps) }
}

/// Softmax in place over each `row_len` row of a row-major buffer, `row_len` non-zero: per row, the row max, `exp(x - max)` summed, then a multiply by `1 / sum`,
/// with the same arithmetic and summation order as the per-row [`REDUCE_MAX_F32`],
/// [`SOFTMAX2_F32`] and [`MUL_BY_SCALAR_F32`] kernels of the same host.
pub type SoftmaxRowsF32 = unsafe fn(&mut [f32], usize);

declare_routine! {
    /// Softmax over every row of a row-major buffer, in one call.
    pub SOFTMAX_ROWS_F32: F32, "softmax_rows", family "fused row-wise", SoftmaxRowsF32,
        optional
}

/// The whole-buffer row softmax this host runs, `None` where none is written: the softmax op
/// keeps its per-row kernels for the machines without one.
///
/// Panics if `row_len` is zero.
pub fn softmax_rows_f32() -> Option<impl Fn(&mut [f32], usize) + Copy + Send + Sync> {
    let run = SOFTMAX_ROWS_F32.best_here()?;
    Some(move |buf: &mut [f32], row_len: usize| {
        assert!(row_len > 0, "softmax rows of {row_len}");
        // SAFETY: the registry only hands out kernels whose instruction set this host offers,
        // and the row length is checked above.
        unsafe { run(buf, row_len) }
    })
}

/// One step of one head of a selective state-space recurrence, as `(state, decay, x, b, c,
/// output)`: `state = decay * state + x (x) b`, then `output = state . c`, for a `[P, N]` state,
/// `x` and `output` of P items, `b` and `c` of N. No product is fused with a sum, so the results
/// do not depend on the machine.
pub type SelectiveStepF32 = unsafe fn(&mut [f32], f32, &[f32], &[f32], &[f32], &mut [f32]);

declare_routine! {
    /// One step of one head of a selective state-space recurrence.
    pub SELECTIVE_STEP_F32: F32, "selective_step", family "state space", SelectiveStepF32,
        generic("generic", crate::generic::state_space::selective_step)
}

/// The [`SelectiveStepF32`] this host runs.
///
/// Panics if the lengths of the slices do not agree.
#[allow(clippy::type_complexity)]
pub fn selective_step_f32()
-> impl Fn(&mut [f32], f32, &[f32], &[f32], &[f32], &mut [f32]) + Copy + Send + Sync {
    let run = SELECTIVE_STEP_F32.best_here();
    move |state: &mut [f32], decay, x: &[f32], b: &[f32], c: &[f32], output: &mut [f32]| {
        assert!(state.len() == x.len() * b.len() && b.len() == c.len() && x.len() == output.len());
        if b.is_empty() {
            output.fill(0.);
            return;
        }
        // SAFETY: the registry only hands out kernels whose instruction set this host offers,
        // and the lengths are checked above.
        unsafe { run(state, decay, x, b, c, output) }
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

/// Sums each of the `r` columns of a packed integer panel over `k` into `acc[..r]`,
/// overwriting it. The panel is K-major (element `(ik, ir)` at `ik * r + ir`), or K=4-inner when
/// `k4` is set (at `(ik / 4) * r * 4 + ir * 4 + ik % 4`, `k` padded up to a multiple of 4).
///
/// Panics if `panel` is shorter than that layout or `acc` shorter than `r`: the caller sizes
/// both from the packing it owns.
pub type PanelSum<T> = fn(&[T], usize, usize, bool, &mut [i32]);

declare_routine! {
    /// The column sums of a packed i8 matmul panel, into i32 totals.
    pub PANEL_SUM_I8: I8, "panel_sum", family "reduction", PanelSum<i8>,
        generic("generic_panel_sum_i8", crate::generic::panel_sum::panel_sum_i8)
}

declare_routine! {
    /// The column sums of a packed u8 matmul panel, into i32 totals.
    pub PANEL_SUM_U8: U8, "panel_sum", family "reduction", PanelSum<u8>,
        generic("generic_panel_sum_u8", crate::generic::panel_sum::panel_sum_u8)
}

/// `(src, w, sh, dst)`: for each row `r` of `src`, its `r`-th run of `w` elements, writes the
/// row with each element twice in a row to each of the `sh` rows of `2 * w` elements at
/// `dst[r * sh * 2 * w..]`. A `dst` too short for them all is written as far as it holds whole
/// rows; a `w` or `sh` of zero writes nothing.
pub type NearestUpsampleW2F32 = fn(&[f32], usize, usize, &mut [f32]);

/// The f16 [`NearestUpsampleW2F32`].
pub type NearestUpsampleW2F16 = fn(&[f16], usize, usize, &mut [f16]);

declare_routine! {
    /// A nearest upsample of a plane, by 2 along its rows and by any factor across them: each
    /// element written twice in a row, each doubled row written as many times as the factor.
    pub NEAREST_UPSAMPLE_W2_F32: F32, "nearest_upsample_w2", family "data movement", NearestUpsampleW2F32,
        generic("generic_nearest_upsample_w2_f32", crate::generic::nearest_upsample::nearest_upsample_w2_f32)
}

declare_routine! {
    /// The f16 [`NEAREST_UPSAMPLE_W2_F32`].
    pub NEAREST_UPSAMPLE_W2_F16: F16, "nearest_upsample_w2", family "data movement", NearestUpsampleW2F16,
        generic("generic_nearest_upsample_w2_f16", crate::generic::nearest_upsample::nearest_upsample_w2_f16)
}

/// A 2x2 stride-1 max pool over `rows` output rows of `width` points where every window is in
/// bounds: output point `(y, x)` is the max of input points `(y, x)`, `(y, x + 1)`, `(y + 1, x)`
/// and `(y + 1, x + 1)`. Input and output rows are `in_stride` and `out_stride` apart. Arguments:
/// input, output, rows, width, input row stride, output row stride.
///
/// # Safety
/// The input must hold `rows + 1` rows readable for `width + 1` points at the input stride, and
/// the output `rows` rows writable for `width` points at the output stride, not overlapping it.
pub type MaxPool2x2ValidF32 = unsafe fn(*const f32, *mut f32, usize, usize, isize, isize);

declare_routine! {
    /// A 2x2 stride-1 max pool over a block of one plane where every window is in bounds.
    pub MAX_POOL_2X2_VALID_F32: F32, "max_pool_2x2_valid", family "pooling", MaxPool2x2ValidF32,
        generic("generic_max_pool_2x2_valid_f32", crate::generic::max_pool::max_pool_2x2_valid_f32)
}

/// A 2x2 stride-1 unpadded max pool of `planes` contiguous f16 planes of `h` rows of `w` points
/// into planes of `h - 1` rows of `w - 1` points. NaN taps are never picked unless all four are,
/// and then the point is `f16::MIN`, as the max pool's own f16 fold does.
///
/// # Safety
/// `h` must be at least 2 and `w` at least 9, the input must hold `planes * h * w` points and the
/// output `planes * (h - 1) * (w - 1)`, not overlapping the input.
pub type MaxPool2x2PlanesF16 = unsafe fn(*const f16, *mut f16, usize, usize, usize);

declare_routine! {
    /// A 2x2 stride-1 unpadded max pool of whole contiguous planes. Optional: the max pool keeps
    /// its portable f16 path for the machines without one.
    pub MAX_POOL_2X2_PLANES_F16: F16, "max_pool_2x2_planes", family "pooling", MaxPool2x2PlanesF16,
        optional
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

declare_routine! {
    /// Direct convolution of a whole NCHW tensor by a kernel one point wide, register-blocked
    /// over the output channels of a group: see [`BlockedConvGeometry`].
    pub BLOCKED_CONV_F32: F32, "blocked_conv", family "convolution", BlockedConvF32,
        generic("generic_blocked_conv_f32", crate::generic::blocked_conv::blocked_conv_f32)
}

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

declare_routine! {
    /// Four output channels of a convolution over an axis the output is contiguous on, reading
    /// each input point once for all four. Optional: a machine without one lowers the convolution
    /// another way.
    pub CONV_W4_F32: F32, "conv_w4", family "convolution", ConvW4F32,
        optional
}

/// One depthwise output run: `len` contiguous output points, each the bias plus every
/// `taps[t] * input[offsets[t] + i * in_stride]`. `taps` and `offsets` are one kernel tap each
/// and are the same length; `in_stride` is the input step one output point costs, in elements.
///
/// # Safety
/// `input.offset(offsets[t] + i * in_stride)` must be readable for every tap and every `i` below
/// `len`, and `len` output points writable from `output`.
pub type DepthwiseWF32 = unsafe fn(*const f32, *mut f32, &[f32], &[isize], f32, usize, isize);

/// [`DepthwiseWF32`] on f16 data, accumulating in f16.
///
/// # Safety
/// As [`DepthwiseWF32`].
pub type DepthwiseWF16 = unsafe fn(*const f16, *mut f16, &[f16], &[isize], f16, usize, isize);

declare_routine! {
    /// Depthwise convolution over an axis the output is contiguous on. Optional: its caller keeps
    /// the scalar loop it needs anyway for the zones no kernel covers.
    pub DEPTHWISE_W_F32: F32, "depthwise_w", family "depthwise", DepthwiseWF32,
        optional
}

declare_routine! {
    /// The f16 [`DEPTHWISE_W_F32`].
    pub DEPTHWISE_W_F16: F16, "depthwise_w", family "depthwise", DepthwiseWF16,
        optional
}

/// [`DepthwiseWF32`] over any element type: the depthwise kernel for `T`, `None` where none is
/// written for it.
pub type DepthwiseW<T> = unsafe fn(*const T, *mut T, &[T], &[isize], T, usize, isize);

/// The width-inner depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_w<T: Datum>() -> Option<DepthwiseW<T>> {
    let dt = T::datum_type();
    // SAFETY: the kernel for `dt` has the signature of `DepthwiseW<T>` with `T` its own element type,
    // so the cast only renames a type the pointer already has.
    unsafe {
        if dt == DatumType::F32 {
            DEPTHWISE_W_F32
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseWF32, DepthwiseW<T>>(k))
        } else if dt == DatumType::F16 {
            DEPTHWISE_W_F16
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseWF16, DepthwiseW<T>>(k))
        } else {
            None
        }
    }
}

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

declare_routine! {
    /// Depthwise convolution with the channel as the contiguous dim: `len` output positions of a
    /// whole channel vector each. Optional: its caller keeps a generic loop.
    pub DEPTHWISE_C_F32: F32, "depthwise_c", family "depthwise", DepthwiseCF32,
        optional
}

declare_routine! {
    /// The f16 [`DEPTHWISE_C_F32`].
    pub DEPTHWISE_C_F16: F16, "depthwise_c", family "depthwise", DepthwiseCF16,
        optional
}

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

/// The channel-inner depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_c<T: Datum>() -> Option<DepthwiseC<T>> {
    let dt = T::datum_type();
    // SAFETY: the kernel for `dt` has the signature of `DepthwiseC<T>` with `T` its own element type,
    // so the cast only renames a type the pointer already has.
    unsafe {
        if dt == DatumType::F32 {
            DEPTHWISE_C_F32
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseCF32, DepthwiseC<T>>(k))
        } else if dt == DatumType::F16 {
            DEPTHWISE_C_F16
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseCF16, DepthwiseC<T>>(k))
        } else {
            None
        }
    }
}

/// Whether the CPU optimizer plans CNN layouts by minimum cut, flipping depthwise convolutions
/// and the ops around them to NHWC where the cut says so, rather than keeping the layout the
/// model declares. A [`DEPTHWISE_C_F32`] kernel is necessary but not sufficient: the answer is
/// yes only on the architectures where the channel-inner kernel pays for the transposes the cut
/// brings, aarch64.
pub fn plans_cnn_layout() -> bool {
    cfg!(target_arch = "aarch64") && DEPTHWISE_C_F32.best_here().is_some()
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

declare_routine! {
    /// Depthwise convolution of a whole zero-padded plane, several output rows at a time.
    pub DEPTHWISE_ROWS_F32: F32, "depthwise_rows", family "depthwise", DepthwiseRowsF32,
        optional
}

declare_routine! {
    /// The f16 [`DEPTHWISE_ROWS_F32`].
    pub DEPTHWISE_ROWS_F16: F16, "depthwise_rows", family "depthwise", DepthwiseRowsF16,
        optional
}

/// The multi-row depthwise kernel this host runs for `T`, `None` where none is written.
pub fn depthwise_rows<T: Datum>() -> Option<DepthwiseRows<T>> {
    let dt = T::datum_type();
    // SAFETY: the kernel for `dt` has the signature of `DepthwiseRows<T>` with `T` its own element type,
    // so the cast only renames a type the pointer already has.
    unsafe {
        if dt == DatumType::F32 {
            DEPTHWISE_ROWS_F32
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseRowsF32, DepthwiseRows<T>>(k))
        } else if dt == DatumType::F16 {
            DEPTHWISE_ROWS_F16
                .best_here()
                .map(|k| std::mem::transmute::<DepthwiseRowsF16, DepthwiseRows<T>>(k))
        } else {
            None
        }
    }
}

/// Geometry of one channel plane of a 2D depthwise convolution with unit dilation: an `h` x `w`
/// input, a `kh` x `kw` kernel, the strides and the top and left padding, and the `oh` x `ow`
/// output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthwisePlane {
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub oh: usize,
    pub ow: usize,
}

impl DepthwisePlane {
    /// The widest kernel [`DEPTHWISE_PLANE_F32`] takes.
    pub const MAX_KW: usize = 32;

    /// Whether the geometry lies in [`DEPTHWISE_PLANE_F32`]'s domain: strides of 1 or 2, a
    /// kernel at most [`Self::MAX_KW`] wide, and no empty plane. Every kernel of the kind takes
    /// every geometry this accepts.
    pub fn supported(&self) -> bool {
        (1..=2).contains(&self.stride_h)
            && (1..=2).contains(&self.stride_w)
            && self.kw >= 1
            && self.kw <= Self::MAX_KW
            && self.kh >= 1
            && self.h > 0
            && self.w > 0
            && self.oh > 0
            && self.ow > 0
    }
}

/// One channel plane of a 2D depthwise convolution: `output[oy, ox]` is the bias plus, for every
/// tap whose input point lies inside the plane, in row-major tap order,
/// `input[oy * stride_h + ky - pad_top, ox * stride_w + kx - pad_left] * taps[ky * kw + kx]`,
/// one multiply and one add per tap, no FMA. Taps falling in the padding are skipped rather than
/// multiplied by zero, so every output is bit-identical to the depthwise op's zone walk, which
/// applies the same rule.
///
/// # Safety
/// `input` must be readable for `h * w` points, `output` writable for `oh * ow`, `taps` must hold
/// `kh * kw` values and the geometry must be [`DepthwisePlane::supported`].
pub type DepthwisePlaneF32 = unsafe fn(*const f32, *mut f32, &[f32], f32, &DepthwisePlane);

declare_routine! {
    /// Depthwise convolution of a whole contiguous f32 plane, [`DepthwisePlane`] its problem.
    /// Optional: its caller keeps the zone walk for the layouts and geometries no plane kernel
    /// takes.
    pub DEPTHWISE_PLANE_F32: F32, "depthwise_plane", family "depthwise", DepthwisePlaneF32,
        optional
}

/// A 3x3 stride-2 depthwise convolution of a zero-padded f16 plane, `rows` output rows
/// of `width` points at stride 2 in an input `in_stride` apart, returning `false` having
/// written nothing for a width under 32 or any other tap count than nine.
///
/// # Safety
/// The input must hold `2 * rows + 1` rows at the input stride, each readable for
/// `2 * width + 1` points, the taps nine values, and the output `rows * width` points
/// not overlapping the input.
pub type DepthwiseS2F16 = unsafe fn(*const f16, *mut f16, &[f16], f16, usize, usize, isize) -> bool;

declare_routine! {
    /// Stride-2 3x3 depthwise convolution of a zero-padded f16 plane.
    pub DEPTHWISE_S2_F16: F16, "depthwise_s2", family "depthwise", DepthwiseS2F16,
        optional
}

/// `output[i] += input[i]` for every `i < len`, each sum rounded once to `T`.
///
/// # Safety
/// Both runs must be valid for `len` points and must not overlap.
pub type AddContiguous<T> = unsafe fn(*mut T, *const T, usize);

/// `output[2 * i] += input[i]` for every `i < len`, each sum rounded once to `T`.
///
/// # Safety
/// The output must be valid for `len` points at stride 2 and the input for `len` contiguous
/// points, not overlapping. A kernel may read the output points between the run's own and write
/// them back unchanged, so nothing else may write that span meanwhile.
pub type AddStride2<T> = unsafe fn(*mut T, *const T, usize);

/// `output[i * output_stride] += input[i * input_stride]` for every `i < len`, each sum rounded
/// once to `T`.
///
/// # Safety
/// Both runs must be valid for `len` points at their strides, and must not overlap.
pub type AddStrided<T> = unsafe fn(*mut T, isize, *const T, isize, usize);

declare_routine! {
    /// The strided add over contiguous runs.
    pub ADD_CONTIGUOUS_F32: F32, "add_contiguous", family "add", AddContiguous<f32>,
        generic("generic_add_contiguous", crate::generic::add_run::add_contiguous::<f32>)
}

declare_routine! {
    /// The strided add over contiguous runs.
    pub ADD_CONTIGUOUS_F16: F16, "add_contiguous", family "add", AddContiguous<f16>,
        generic("generic_add_contiguous", crate::generic::add_run::add_contiguous::<f16>)
}

declare_routine! {
    /// The strided add over contiguous runs.
    pub ADD_CONTIGUOUS_F64: F64, "add_contiguous", family "add", AddContiguous<f64>,
        generic("generic_add_contiguous", crate::generic::add_run::add_contiguous::<f64>)
}

declare_routine! {
    /// The strided add over an output at stride 2 over a contiguous input.
    pub ADD_STRIDE2_F32: F32, "add_stride2", family "add", AddStride2<f32>,
        generic("generic_add_stride2", crate::generic::add_run::add_stride2::<f32>)
}

declare_routine! {
    /// The strided add over an output at stride 2 over a contiguous input.
    pub ADD_STRIDE2_F16: F16, "add_stride2", family "add", AddStride2<f16>,
        generic("generic_add_stride2", crate::generic::add_run::add_stride2::<f16>)
}

declare_routine! {
    /// The strided add over an output at stride 2 over a contiguous input.
    pub ADD_STRIDE2_F64: F64, "add_stride2", family "add", AddStride2<f64>,
        generic("generic_add_stride2", crate::generic::add_run::add_stride2::<f64>)
}

declare_routine! {
    /// The strided add over any strides.
    pub ADD_STRIDED_F32: F32, "add_strided", family "add", AddStrided<f32>,
        generic("generic_add_strided", crate::generic::add_run::add_strided::<f32>)
}

declare_routine! {
    /// The strided add over any strides.
    pub ADD_STRIDED_F16: F16, "add_strided", family "add", AddStrided<f16>,
        generic("generic_add_strided", crate::generic::add_run::add_strided::<f16>)
}

declare_routine! {
    /// The strided add over any strides.
    pub ADD_STRIDED_F64: F64, "add_strided", family "add", AddStrided<f64>,
        generic("generic_add_strided", crate::generic::add_run::add_strided::<f64>)
}

/// The strided add a call site runs, its variant chosen once by [`add_run`] from the strides
/// the site uses.
pub enum AddRun<T: 'static> {
    Contiguous(AddContiguous<T>),
    Stride2(AddStride2<T>),
    Strided(AddStrided<T>, isize, isize),
}

impl<T> Clone for AddRun<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for AddRun<T> {}

impl<T> AddRun<T> {
    /// `output[i * output_stride] += input[i * input_stride]` for every `i < len`, at the
    /// strides the run was chosen for.
    ///
    /// # Safety
    /// As the variant's contract.
    #[inline]
    pub unsafe fn run(&self, output: *mut T, input: *const T, len: usize) {
        unsafe {
            match *self {
                AddRun::Contiguous(k) => k(output, input, len),
                AddRun::Stride2(k) => k(output, input, len),
                AddRun::Strided(k, os, is) => k(output, os, input, is, len),
            }
        }
    }
}

/// The strided add this host runs for `T` at the given strides, for every float type.
pub fn add_run<T: Datum>(output_stride: isize, input_stride: isize) -> Option<AddRun<T>> {
    macro_rules! pick {
        ($t:ty, $contiguous:ident, $stride2:ident, $strided:ident) => {
            // SAFETY: `T` is `$t`, so the casts only rename the types the pointers already have.
            unsafe {
                Some(match (output_stride, input_stride) {
                    (1, 1) => AddRun::Contiguous(std::mem::transmute::<
                        AddContiguous<$t>,
                        AddContiguous<T>,
                    >($contiguous.best_here())),
                    (2, 1) => AddRun::Stride2(
                        std::mem::transmute::<AddStride2<$t>, AddStride2<T>>($stride2.best_here()),
                    ),
                    (os, is) => AddRun::Strided(
                        std::mem::transmute::<AddStrided<$t>, AddStrided<T>>($strided.best_here()),
                        os,
                        is,
                    ),
                })
            }
        };
    }
    match T::datum_type() {
        DatumType::F32 => pick!(f32, ADD_CONTIGUOUS_F32, ADD_STRIDE2_F32, ADD_STRIDED_F32),
        DatumType::F16 => pick!(f16, ADD_CONTIGUOUS_F16, ADD_STRIDE2_F16, ADD_STRIDED_F16),
        DatumType::F64 => pick!(f64, ADD_CONTIGUOUS_F64, ADD_STRIDE2_F64, ADD_STRIDED_F64),
        _ => None,
    }
}

/// The least and the greatest of zero and the values, NaN aside. Zero is never negative.
pub type RangeWithZeroF32 = fn(&[f32]) -> (f32, f32);

declare_routine! {
    /// The range of the values of a slice and zero.
    pub RANGE_WITH_ZERO_F32: F32, "range_with_zero", family "quantization", RangeWithZeroF32,
        generic("generic_range_with_zero_f32", crate::generic::quantize::range_with_zero_f32)
}

/// `quantize(xs, ys, scale, zero_point)` writes `y = round(x / scale) + zero_point` for each value,
/// the sum clamped to u8 and the ties rounded to even. A NaN quotient counts as zero. The slices
/// have the same length.
pub type QuantizeU8F32 = fn(&[f32], &mut [u8], f32, u8);

declare_routine! {
    /// Linear quantization to u8.
    pub QUANTIZE_U8_F32: F32, "quantize_u8", family "quantization", QuantizeU8F32,
        generic("generic_quantize_u8_f32", crate::generic::quantize::quantize_u8_f32)
}

/// File a kernel of a declared kind: the kind static, the kernel's name, the function, under the
/// leading architecture ident every kernel-declaration macro takes. A build that does not compile
/// the architecture files the name and requirements alone, so the function need not exist there.
/// `isa` is omitted for a kernel whose architecture needs nothing extra to run it, `boost` for one
/// its ladder step already ranks right; `round_trip` is set by the declaration that writes an f16
/// kernel as a round trip through an f32 one, never by hand.
///
/// A `generic` kernel is its kind's declared generic, which [`declare_routine!`] already holds:
/// filing one only claims it, for a test to hold the declaration to the kernel's own name.
macro_rules! submit_routine {
    (arm; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Arm), target_arch = "arm"; $kind, $name, $($rest)*);
    };
    (aarch64; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Aarch64), target_arch = "aarch64"; $kind, $name, $($rest)*);
    };
    (x86_64; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::X86_64), target_arch = "x86_64"; $kind, $name, $($rest)*);
    };
    (riscv64; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::RiscV64), target_arch = "riscv64"; $kind, $name, $($rest)*);
    };
    // A wasm kernel whose body needs relaxed-simd, which wasm offers at compile time only.
    (wasm32 + relaxed_simd; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Wasm32Simd128),
            all(target_arch = "wasm32", target_feature = "simd128", target_feature = "relaxed-simd");
            $kind, $name, $($rest)*);
    };
    (wasm32; $kind:ident, $name:expr, $($rest:tt)*) => {
        submit_routine!(@kind Some($crate::isa::Arch::Wasm32Simd128),
            all(target_arch = "wasm32", target_feature = "simd128"); $kind, $name, $($rest)*);
    };
    (generic; $kind:ident, $name:expr, $run:expr $(, $($rest:tt)*)?) => {
        #[cfg(test)]
        inventory::submit! {
            $crate::routines::GenericClaim {
                kind: &$crate::routines::$kind,
                name: $name,
                built_name: || $crate::routines::BuiltName::built_name(
                    $crate::routines::$kind.declared_generic(),
                ),
            }
        }
    };
    (@kind $arch:expr, $built:meta; $kind:ident, $name:expr, $run:expr
     $(, isa($($isa:ident),+))? $(, boost($boost:expr))? $(, round_trip($round_trip:expr))?
     $(,)?) => {
        #[cfg($built)]
        inventory::submit! {
            $crate::routines::$kind.built(
                submit_routine!(@candidate $arch, $name $(, isa($($isa),+))? $(, boost($boost))?
                    $(, round_trip($round_trip))?),
                $run,
            )
        }
        #[cfg(not($built))]
        inventory::submit! {
            $crate::routines::$kind.foreign(
                submit_routine!(@candidate $arch, $name $(, isa($($isa),+))? $(, boost($boost))?
                    $(, round_trip($round_trip))?),
            )
        }
    };
    (@candidate $arch:expr, $name:expr $(, isa($($isa:ident),+))? $(, boost($boost:expr))?
     $(, round_trip($round_trip:expr))?) => {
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
            round_trip: {
                #[allow(unused_mut, unused_assignments)]
                let mut round_trip = false;
                $(round_trip = $round_trip;)?
                round_trip
            },
        }
    };
}

/// Close one cell of the matrix on purpose: the machines offering `$isa` run `$kernel` for this
/// kind, and that is the answer we mean. Write it beside the kernels of the tree it speaks for,
/// and say in `$why` what a kernel written for the instruction set would have to beat.
macro_rules! settled {
    ($isa:ident, $kind:ident, $kernel:ident, $why:literal) => {
        inventory::submit! {
            $crate::routines::Settled {
                isa: $crate::isa::Isa::$isa,
                kind: &$crate::routines::$kind,
                kernel: stringify!($kernel),
                why: $why,
            }
        }
    };
}

/// A generic kernel's claim to be its kind's declared generic, which a test holds it to: by the
/// name the declaration gives, and by the name the kernel the declaration builds answers with.
#[cfg(test)]
pub(crate) struct GenericClaim {
    pub kind: &'static dyn AnyKind,
    pub name: &'static str,
    pub built_name: fn() -> Option<&'static str>,
}

/// The name a built kernel answers with, for the shapes whose built object carries one. A binary
/// kind's declaration takes its name and its factory from one token, and the look-up table has a
/// single kernel, so those answer `None`.
#[cfg(test)]
pub(crate) trait BuiltName {
    fn built_name(self) -> Option<&'static str>;
}

#[cfg(test)]
impl<T, P> BuiltName for ElementWiseFactory<T, P>
where
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static,
    P: Copy + Send + Sync + std::fmt::Debug + 'static + Default,
{
    fn built_name(self) -> Option<&'static str> {
        // SAFETY: only a declared generic is built here, and a generic kernel needs no
        // instruction set.
        Some(unsafe { self() }.name())
    }
}

#[cfg(test)]
impl<T> BuiltName for ReduceFactory<T>
where
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + 'static,
{
    fn built_name(self) -> Option<&'static str> {
        // SAFETY: as for the element-wise factory.
        Some(unsafe { self() }.name())
    }
}

#[cfg(test)]
impl<T> BuiltName for MapReduceFactory<T>
where
    T: Copy + std::fmt::Debug + PartialEq + Send + Sync + Default + 'static,
{
    fn built_name(self) -> Option<&'static str> {
        // SAFETY: as for the element-wise factory.
        Some(unsafe { self() }.name())
    }
}

#[cfg(test)]
impl BuiltName for BinFactory {
    fn built_name(self) -> Option<&'static str> {
        None
    }
}

#[cfg(test)]
impl BuiltName for LutFactory {
    fn built_name(self) -> Option<&'static str> {
        None
    }
}

#[cfg(test)]
inventory::collect!(GenericClaim);

/// A look-up table kernel over `table`, as [`LutFactory`] builds it.
pub fn lut_of<K: crate::lut::LutKer + 'static>(table: &[u8; 256]) -> Box<dyn Lut> {
    Box::new(crate::lut::LutImpl::<K>::new(table))
}

/// The `red()` of a reduction kernel, as [`ReduceFactory`] builds it.
/// # Safety
/// The host CPU must support the instruction set `K` is registered for.
pub unsafe fn reduce_of<K, T>() -> Box<dyn Reduce<T>>
where
    T: crate::LADatum,
    K: ReduceKer<T> + Clone,
{
    unsafe { K::red() }
}

/// The `red()` of a map-reduction kernel, as [`MapReduceFactory`] builds it.
/// # Safety
/// The host CPU must support the instruction set `K` is registered for.
pub unsafe fn map_reduce_of<K, T>() -> Box<dyn MapReduce<T, T>>
where
    T: crate::LADatum,
    K: MapReduceKer<T, T> + Clone,
{
    unsafe { K::red() }
}

/// The `ew()` of an element-wise kernel, as [`ElementWiseFactory`] builds it.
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

    /// Every build declares kinds, with generic kernels at least. An empty registry is a build
    /// that lost them, and every test reading the matrix would pass on a machine that can compute
    /// nothing.
    #[test]
    fn the_registry_is_never_empty() {
        assert!(kinds().next().is_some());
    }

    /// A declared kernel no machine would ever choose is either a mistake -- the wrong instruction
    /// set, or a sibling that dominates it -- or one kept for its tests, which says so by
    /// declining. Nothing else is reachable, and nothing would notice.
    #[test]
    fn a_kernel_nothing_can_choose_says_so() {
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

    /// The matrix has one row per name and datum type.
    #[test]
    fn a_kind_is_its_own_row() {
        let mut rows = std::collections::HashSet::new();
        for kind in kinds() {
            assert!(rows.insert((kind.name(), kind.dt())), "{} {:?} twice", kind.name(), kind.dt());
        }
    }

    /// A generic kernel is its kind's declared generic, under the name the declaration gives it
    /// and as the kernel the declaration builds: one named otherwise would never run, and a
    /// declaration building another kernel would compute something else wherever the generic
    /// wins.
    #[test]
    fn every_generic_kernel_is_its_kinds() {
        for claim in inventory::iter::<GenericClaim>() {
            if let Some(built) = (claim.built_name)() {
                assert_eq!(
                    built,
                    claim.name,
                    "{} {:?} declares a generic building another kernel",
                    claim.kind.name(),
                    claim.kind.dt()
                );
            }
            assert!(
                claim.kind.candidates().iter().any(|c| c.arch.is_none() && c.name == claim.name),
                "{} {:?}: {} is not its declared generic",
                claim.kind.name(),
                claim.kind.dt(),
                claim.name
            );
        }
    }

    /// Core finds a binary kind by operation and datum type, so each pair is filed once, and the
    /// lookup answers what the kind dispatches.
    #[test]
    fn every_binary_kind_is_found_once() {
        let mut pairs = std::collections::HashSet::new();
        for r in inventory::iter::<BinRoutine>() {
            assert!(pairs.insert((r.unicast, r.op, r.kind.dt())), "{} twice", r.kind.name());
            assert_eq!(
                bin(r.unicast, r.op, r.kind.dt()).is_some(),
                r.kind.best_here().is_some(),
                "{} {:?}",
                r.kind.name(),
                r.kind.dt()
            );
        }
        assert!(by_scalar(crate::BinOp::Add, DatumType::F32).is_some());
        assert!(unicast(crate::BinOp::Add, DatumType::F32).is_some());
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
                        unsettled(s.kind, &m),
                        Standing::Unspecialized | Standing::Emulated
                    )),
                "{} {:?} on {} settles nothing, {} being what it keeps",
                s.kind.name(),
                s.kind.dt(),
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
            for kind in kinds() {
                let count = settlements()
                    .filter(|s| std::ptr::addr_eq(s.kind, kind) && s.covers(&isa))
                    .count();
                assert!(
                    count <= 1,
                    "{} {:?} on {isa:?} is settled {count} times",
                    kind.name(),
                    kind.dt()
                );
            }
        }
    }
}
