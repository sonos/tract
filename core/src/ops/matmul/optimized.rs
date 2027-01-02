use crate::internal::*;
use crate::ops::binary::TypedBinOp;
use crate::ops::cast::{Cast, cast};
use crate::ops::math::Mul;
use crate::ops::nn::LeakyRelu;
use crate::optim::change_axes::{hoist_axis_op, node_axis_op, sink_axis_op};
use ndarray::*;
use std::collections::HashSet;
use tract_itertools::Itertools;

use tract_linalg::mmm::{
    AsInputValue, EagerPackedInput, FusedSpec, MMMInputValue, MatMatMul, OutputStore,
    OutputStoreSpec, PackedMatrixStorage, PanelExtractInput, PanelExtractor,
};
use tract_linalg::multithread::Executor;
use tract_linalg::multithread::multithread_tract_scope;
use tract_linalg::pack::PackedFormat;
use tract_linalg::{BinOp, Scaler};
use tract_smallvec::ToSmallVec;

use super::ModePicker;

/// Track an output axis index across the removal of a unit axis. The removed
/// axis can be the m or n axis itself, which is only ever unit-sized here: the
/// store then reads a zero stride for that side, the extent the kernel is given
/// falls back to 1, and both are what a squeezed unit axis means.
fn squeeze_c_axis(current: Option<usize>, removed: usize) -> Option<usize> {
    match current {
        Some(ax) if ax == removed => None,
        Some(ax) => Some(ax - (ax > removed) as usize),
        None => None,
    }
}

/// If `new` is `old` with only size-1 axes dropped (non-unit axes untouched, in
/// order, nothing added or merged), return the removed axis indices; otherwise
/// `None`. Such a reshape is a pure metadata squeeze the matmul store can absorb.
fn pure_squeeze_removed(old: &[usize], new: &[usize]) -> Option<TVec<usize>> {
    let mut removed: TVec<usize> = tvec!();
    let mut j = 0;
    for (i, &d) in old.iter().enumerate() {
        if j < new.len() && d == new[j] {
            j += 1;
        } else if d == 1 {
            removed.push(i);
        } else {
            return None;
        }
    }
    (j == new.len() && !removed.is_empty()).then_some(removed)
}

/// A matmul operand: either an index into the runtime inputs, or a constant
/// packed value baked in at `fuse()` time (its source outlet was `konst`), so
/// it is never re-resolved per call. Only non-batched operands are baked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatMulOperand {
    Input(usize),
    /// Runtime input index for each prepacked kernel mode.
    ModeInputs(Vec<usize>),
    Const(Box<dyn MMMInputValue>),
}

impl MatMulOperand {
    /// Base packed value for the trivial (non-batched) path.
    #[inline]
    unsafe fn trivial_value<'t>(&'t self, inputs: &'t [TValue]) -> &'t dyn MMMInputValue {
        match self {
            MatMulOperand::Input(i) => unsafe {
                inputs
                    .get_unchecked(*i)
                    .storage_as::<PackedMatrixStorage>()
                    .unwrap_unchecked()
                    .value()
            },
            MatMulOperand::ModeInputs(_) => unreachable!("multimode matmul is not trivial"),
            MatMulOperand::Const(v) => &**v,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtoFusedSpec {
    AddMatMul {
        geo: AddMatMulGeometry,
        a: MatMulOperand,
        b: MatMulOperand,
        packings: Vec<(usize, Option<PanelExtractor>)>,
    },
    BinScalar(usize, BinOp),
    LeakyRelu(usize),
    BinPerRow(usize, BinOp, MapOutputAxisToInput),
    BinPerCol(usize, BinOp, MapOutputAxisToInput),
    AddRowColProducts(usize, usize),
    AddUnicast(OutputStoreSpec, usize, MapOutputAxisToInput),
    Scaler(Scaler),
    Store(Vec<OutputStoreSpec>),
}

impl ProtoFusedSpec {
    pub fn format(&self, mmm: &dyn MatMatMul, mode: usize) -> String {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, packings: packing, .. } => {
                let (a, b) = &mmm.packings()[packing[mode].0];
                match &packing[mode].1 {
                    Some(pe) => format!("matmul(k={}, {}({a:?})•{b:?})", geo.k, pe.name),
                    None => format!("matmul(k={}, {a:?}•{b:?})", geo.k),
                }
            }
            BinScalar(_, op) => format!("scalar{op:?}"),
            LeakyRelu(alpha) => format!("leaky_relu({alpha:?})"),
            BinPerRow(_, op, _) => format!("row{op:?}"),
            BinPerCol(_, op, _) => format!("col{op:?}"),
            AddRowColProducts(_, _) => "add_row_col_product".to_string(),
            AddUnicast(_, _, _) => "add_to_matrix".to_string(),
            Scaler(s) => format!("scale({})", 1f32 * *s),
            Store(_oss) => "store".to_string(),
        }
    }

    pub fn resolve<'t>(
        &'t self,
        inputs: &'t [TValue],
        output_coords: &[usize],
        output: &mut Tensor,
        mmm: &dyn MatMatMul,
        mode: usize,
    ) -> FusedSpec<'t> {
        #[allow(clippy::let_and_return)]
        let fs = match self {
            ProtoFusedSpec::AddMatMul { geo, a, b, packings } => {
                let resolve =
                    |operand: &'t MatMulOperand, mapping: &MapOutputAxisToInput| match operand {
                        MatMulOperand::Input(_) | MatMulOperand::ModeInputs(_) => {
                            let i = match operand {
                                MatMulOperand::Input(i) => *i,
                                MatMulOperand::ModeInputs(modes) => modes[mode],
                                _ => unreachable!(),
                            };
                            let storage =
                                inputs[i].try_storage_as::<PackedMatrixStorage>().unwrap();
                            let idx = mapping.flat_index(output_coords, storage.batch_strides());
                            storage.value_at_flat(idx)
                        }
                        MatMulOperand::Const(v) => &**v,
                    };
                let a = resolve(a, &geo.c_to_a_axis_mapping);
                let b = resolve(b, &geo.c_to_b_axis_mapping);

                let (_a_packing, b_packing) = &mmm.packings()[packings[mode].0];
                let pa = if let Some(extractor) = &packings[mode].1 {
                    let data = a.downcast_ref::<EagerPackedInput>().unwrap();
                    AsInputValue::Owned(Box::new(PanelExtractInput {
                        format: extractor.clone(),
                        data: data.clone(),
                    }))
                } else {
                    AsInputValue::Borrowed(a)
                };
                assert!(
                    b_packing.dyn_eq(b.format())
                        || (b_packing.is::<PackedFormat>() && b_packing.r() == b.format().r())
                );
                debug_assert!(pa.k().to_dim().compatible_with(&geo.k.to_dim()));
                debug_assert!(b.k().to_dim().compatible_with(&geo.k.to_dim()));
                FusedSpec::AddMatMul {
                    a: pa,
                    b: AsInputValue::Borrowed(b),
                    packing: packings[mode].0,
                }
            }
            ProtoFusedSpec::BinScalar(v, op) => FusedSpec::BinScalar(&inputs[*v], *op),
            ProtoFusedSpec::LeakyRelu(v) => FusedSpec::LeakyRelu(&inputs[*v]),
            ProtoFusedSpec::BinPerRow(v, op, map) => {
                let mut v = inputs[*v].view();
                unsafe { map.translate_view(output_coords, &mut v) };
                FusedSpec::BinPerRow(v, *op)
            }
            ProtoFusedSpec::BinPerCol(v, op, map) => {
                let mut v = inputs[*v].view();
                unsafe { map.translate_view(output_coords, &mut v) };
                FusedSpec::BinPerCol(v, *op)
            }
            ProtoFusedSpec::AddRowColProducts(row, col) => {
                FusedSpec::AddRowColProducts(&inputs[*row], &inputs[*col])
            }
            ProtoFusedSpec::AddUnicast(store, v, map) => unsafe {
                let mut view = inputs[*v].view();
                map.translate_view(output_coords, &mut view);
                FusedSpec::AddUnicast(store.wrap_read(&view))
            },
            ProtoFusedSpec::Scaler(scaler) => scaler.as_fused_spec(),
            ProtoFusedSpec::Store(oss) => unsafe {
                let mut view = output.view_offsetting_mut_unchecked(output_coords);
                FusedSpec::Store(oss[mode].wrap(&mut view))
            },
        };
        fs
    }

    pub fn is_trivial(&self) -> bool {
        match self {
            ProtoFusedSpec::AddMatMul { geo, .. } => geo.k.as_i64().is_some(),
            _ => true,
        }
    }

    pub fn resolve_trivial<'t>(
        &'t self,
        inputs: &'t [TValue],
        output: &mut Tensor,
        _mmm: &dyn MatMatMul,
        mode: usize,
    ) -> FusedSpec<'t> {
        #[allow(clippy::let_and_return)]
        let fs = match self {
            ProtoFusedSpec::AddMatMul { a, b, packings, .. } => unsafe {
                let a = a.trivial_value(inputs);
                let b = b.trivial_value(inputs);
                debug_assert!(packings.len() == 1);
                debug_assert!(packings[0].1.is_none()); // no panel extraction
                #[cfg(debug_assertions)]
                {
                    let (a_packing, b_packing) = &_mmm.packings()[packings[mode].0];
                    debug_assert!(
                        a_packing.dyn_eq(a.format())
                            || (a_packing.is::<PackedFormat>() && a_packing.r() == a.format().r())
                    );
                    debug_assert!(
                        b_packing.dyn_eq(b.format())
                            || (b_packing.is::<PackedFormat>() && b_packing.r() == b.format().r())
                    );
                }
                FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(a),
                    b: AsInputValue::Borrowed(b),
                    packing: packings[mode].0,
                }
            },
            ProtoFusedSpec::BinScalar(v, op) => FusedSpec::BinScalar(&inputs[*v], *op),
            ProtoFusedSpec::LeakyRelu(v) => FusedSpec::LeakyRelu(&inputs[*v]),
            ProtoFusedSpec::BinPerRow(v, op, _) => {
                let v = inputs[*v].view();
                FusedSpec::BinPerRow(v, *op)
            }
            ProtoFusedSpec::BinPerCol(v, op, _) => {
                let v = inputs[*v].view();
                FusedSpec::BinPerCol(v, *op)
            }
            ProtoFusedSpec::AddRowColProducts(row, col) => {
                FusedSpec::AddRowColProducts(&inputs[*row], &inputs[*col])
            }
            ProtoFusedSpec::AddUnicast(store, v, _) => unsafe {
                let view = inputs[*v].view();
                FusedSpec::AddUnicast(store.wrap_read(&view))
            },
            ProtoFusedSpec::Scaler(scaler) => scaler.as_fused_spec(),
            ProtoFusedSpec::Store(oss) => unsafe {
                FusedSpec::Store(oss[mode].wrap(&mut output.view_mut()))
            },
        };
        fs
    }

    /// Like [`resolve_trivial`], but a `Store` reuses a cached [`OutputStore`]
    /// whose strides/layout are fixed for the output shape, refreshing only its
    /// base pointer from `output`. Everything else defers to [`resolve_trivial`]
    /// (constant operands are already baked into the op, so no per-call work).
    fn resolve_trivial_cached<'t>(
        &'t self,
        inputs: &'t [TValue],
        output: &mut Tensor,
        mmm: &dyn MatMatMul,
        mode: usize,
        store: Option<OutputStore>,
    ) -> FusedSpec<'t> {
        match self {
            ProtoFusedSpec::Store(oss) => unsafe {
                FusedSpec::Store(match store {
                    Some(cached) => cached.with_tensor(&mut output.view_mut()),
                    None => oss[mode].wrap(&mut output.view_mut()),
                })
            },
            _ => self.resolve_trivial(inputs, output, mmm, mode),
        }
    }

    fn check_inputs(&self, inputs: &[&TypedFact]) -> TractResult<()> {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { a, b, packings, .. } => {
                for operand in [a, b] {
                    match operand {
                        MatMulOperand::Input(ix) => ensure!(inputs[*ix].is_exotic()),
                        MatMulOperand::ModeInputs(modes) => {
                            ensure!(modes.len() == packings.len());
                            ensure!(
                                modes
                                    .iter()
                                    .all(|&ix| inputs.get(ix).is_some_and(|f| f.is_exotic()))
                            );
                        }
                        MatMulOperand::Const(_) => (),
                    }
                }
            }
            BinScalar(v, _)
            | LeakyRelu(v)
            | BinPerCol(v, _, _)
            | BinPerRow(v, _, _)
            | AddUnicast(_, v, _) => {
                ensure!(inputs[*v].datum_type.is_number());
            }
            AddRowColProducts(row, col) => {
                ensure!(inputs[*row].datum_type.is_number());
                ensure!(inputs[*col].datum_type.is_number());
            }
            _ => (),
        };
        Ok(())
    }

    fn cost(&self, m: &TDim, n: &TDim, idt: DatumType) -> TVec<(Cost, TDim)> {
        match self {
            ProtoFusedSpec::AddMatMul { geo, .. } => {
                tvec!((Cost::FMA(idt), m.clone() * n * &geo.k))
            }
            _ => tvec!(), /* FIXME maybe */
        }
    }

    /// Collect the C axes this op reads through an output→input mapping — i.e.
    /// the matmul batch axes. `rm_c_axis` only shifts indices past a removed
    /// axis; it assumes none of these is the one being removed, so a fusion that
    /// folds a C axis away must first check it is absent here.
    fn push_mapped_c_axes(&self, out: &mut TVec<usize>) {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, .. } => {
                out.extend(geo.c_to_a_axis_mapping.0.iter().map(|(c, _)| *c));
                out.extend(geo.c_to_b_axis_mapping.0.iter().map(|(c, _)| *c));
            }
            BinPerRow(_, _, map) | BinPerCol(_, _, map) | AddUnicast(_, _, map) => {
                out.extend(map.0.iter().map(|(c, _)| *c));
            }
            BinScalar(..) | Scaler(..) | AddRowColProducts(_, _) | LeakyRelu(_) | Store(..) => {}
        }
    }

    fn rm_c_axis(&mut self, axis: usize) {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, .. } => {
                geo.c_to_a_axis_mapping.rm_c_axis(axis);
                geo.c_to_b_axis_mapping.rm_c_axis(axis);
            }
            BinScalar(..) | Scaler(..) | AddRowColProducts(_, _) | LeakyRelu(_) => {}
            BinPerRow(_, _, map) | BinPerCol(_, _, map) | AddUnicast(_, _, map) => {
                map.rm_c_axis(axis)
            }
            Store(oss, ..) => {
                for oss in oss {
                    rm_store_c_axis(oss, axis);
                }
            }
        }
    }
}

fn rm_store_c_axis(oss: &mut OutputStoreSpec, axis: usize) {
    match oss {
        OutputStoreSpec::View { m_axis, n_axis, .. } => {
            *m_axis = squeeze_c_axis(*m_axis, axis);
            *n_axis = squeeze_c_axis(*n_axis, axis);
        }
        OutputStoreSpec::Strides { .. } => {}
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapOutputAxisToInput(pub TVec<(usize, usize)>);

impl MapOutputAxisToInput {
    /// Moves `v`'s origin to the input item `output_coords` maps to.
    ///
    /// # Safety
    /// `output_coords` is inside the output, and the mapped coords inside `v`.
    #[inline]
    unsafe fn translate_view(&self, output_coords: &[usize], v: &mut TensorView) {
        for &(out_axis, in_axis) in &self.0 {
            unsafe { v.offset_axis_unchecked(in_axis, *output_coords.get_unchecked(out_axis)) };
        }
    }

    #[inline]
    fn rm_c_axis(&mut self, axis: usize) {
        self.0.retain(|(c, _)| *c != axis);
        for (c, _) in &mut self.0 {
            *c -= (*c > axis) as usize;
        }
    }

    /// Compute a flat index into a PackedMatrixStorage from output coordinates and batch strides.
    #[inline]
    pub fn flat_index(&self, output_coords: &[usize], batch_strides: &[isize]) -> usize {
        self.0
            .iter()
            .map(|&(out_axis, in_axis)| output_coords[out_axis] * batch_strides[in_axis] as usize)
            .sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddMatMulGeometry {
    pub k: TDim,
    pub c_to_a_axis_mapping: MapOutputAxisToInput,
    pub c_to_b_axis_mapping: MapOutputAxisToInput,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptMatMul {
    pub c_fact: TypedFact,
    pub micro_ops: Vec<ProtoFusedSpec>,
    pub mmm: Vec<Box<dyn MatMatMul>>,
    pub mode_picker: ModePicker,
    pub c_m_axis: Option<usize>,
    pub c_n_axis: Option<usize>,
    pub trivial_packing: bool,
    pub trivial_path: bool,
}

impl Op for OptMatMul {
    fn name(&self) -> StaticName {
        "OptMatMul".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let m = self.c_m_axis.map(|ix| &self.c_fact.shape[ix]).unwrap_or(&TDim::Val(1));
        let n = self.c_n_axis.map(|ix| &self.c_fact.shape[ix]).unwrap_or(&TDim::Val(1));
        let mut infos = vec![format!(
            "c_shape:{:?}, c_m_axis:{:?} c_n_axis:{:?} m:{} n:{}",
            self.c_fact, self.c_m_axis, self.c_n_axis, m, n,
        )];
        if let Some(k) = self.guess_k() {
            infos.push(format!("Mult: m:{} k:{} n:{} with {:?}", m, k, n, self.mmm));
        } else {
            infos.push(format!("Mult: {:?}", self.mmm));
        }
        for (mode, mmm) in self.mmm.iter().enumerate() {
            infos.push(format!(
                "Ops: {}",
                self.micro_ops.iter().map(|o| o.format(&**mmm, mode)).join(" >>> ")
            ));
        }
        Ok(infos)
    }

    op_as_typed_op!();
}

/// Per-execution state for [`OptMatMul`]: on the trivial path it caches each
/// micro-op's `Store` [`OutputStore`] layout (strides fixed for the output
/// shape), so only the base pointer is refreshed per call. Constant operands
/// are baked into the op at `fuse()`, so they need no per-call state here.
///
/// Scratch the op manages itself, per session: `space` is one reusable kernel
/// buffer -- only one op evaluates at a time, and it is reallocated whenever the
/// picked kernel cannot use the one already there -- and `stores` memoizes the
/// trivial path's output-store descriptors per node id, since those depend on that
/// node's micro-ops. Thread-local, so nothing here has to be `Send`; a session's
/// entry goes when the plan calls [`EvalOp::drop_session`] on this thread, and its
/// kernel buffer and its emptied `stores` vector are kept to start the thread's
/// next session, so a caller spawning a state per run does not reallocate them.
/// An entry of a session ended on another thread goes at this thread's next eval.
#[derive(Default)]
struct MmmScratch {
    space: Option<Box<dyn tract_linalg::mmm::ScratchSpace>>,
    stores: Vec<Option<Box<StoreMemo>>>,
}

/// The [`OutputStore`]s of one node, and the output shape and kernel they were
/// built for: their strides come from that shape, so a turn of another shape
/// -- a batch axis of another extent, say -- needs its own.
struct StoreMemo {
    c_shape: TVec<usize>,
    mode: usize,
    stores: TVec<Option<OutputStore>>,
}

thread_local! {
    static MMM_SCRATCH: std::cell::RefCell<Vec<(SessionId, MmmScratch)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static SPARE_SCRATCH: std::cell::RefCell<Option<MmmScratch>> =
        const { std::cell::RefCell::new(None) };
    static SCRATCH_REAPER: std::cell::RefCell<SessionReaper> =
        const { std::cell::RefCell::new(SessionReaper::new()) };
}

impl EvalOp for OptMatMul {
    not_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        MMM_SCRATCH.with_borrow_mut(|per_session| {
            SCRATCH_REAPER
                .with_borrow_mut(|reaper| reaper.reap(|live| per_session.retain(|s| live(s.0))));
            let ix = match per_session.iter().position(|s| s.0 == ctx.session) {
                Some(ix) => ix,
                None => {
                    per_session.push((ctx.session, SPARE_SCRATCH.take().unwrap_or_default()));
                    per_session.len() - 1
                }
            };
            self.eval_with_scratch(ctx, inputs, &mut per_session[ix].1)
        })
    }

    fn drop_session(&self, session: SessionId, _node_id: usize) {
        let scratch = MMM_SCRATCH.try_with(|per_session| {
            let mut per_session = per_session.borrow_mut();
            let ix = per_session.iter().position(|s| s.0 == session)?;
            Some(per_session.swap_remove(ix).1)
        });
        if let Ok(Some(mut scratch)) = scratch {
            scratch.stores.clear();
            let _ = SPARE_SCRATCH.try_with(|spare| spare.replace(Some(scratch)));
        }
    }
}

impl OptMatMul {
    /// How many groups to split the `n_items` matmuls of a batched evaluation
    /// into, each group running its items one after the other on one thread; or
    /// `None` to run them in turn, each threaded on its own. Splits when the
    /// executor has several threads, the batch as a whole clears the matmul
    /// threading gate, and either one item alone would not clear it or there are
    /// at least as many items as threads.
    fn batch_groups(
        &self,
        ctx: &EvalContext,
        mmm: &dyn MatMatMul,
        m: usize,
        n: usize,
        n_items: usize,
    ) -> Option<usize> {
        let threads = tract_linalg::multithread::current_executor_threads();
        if threads < 2 || n_items < 2 {
            return None;
        }
        let k = self.micro_ops.iter().find_map(|o| match o {
            ProtoFusedSpec::AddMatMul { geo, .. } => geo.k.eval_to_i64(ctx.symbols).ok(),
            _ => None,
        })? as usize;
        let panels = m.divceil(mmm.mr()) * n.divceil(mmm.nr());
        let macs = if n == 1 { m * k } else { m * n * k / 4 };
        let panel_gate = tract_linalg::multithread::current_threading_panel_threshold();
        let mac_gate = tract_linalg::multithread::current_threading_mac_threshold();
        let item_threads = panels >= panel_gate || macs >= mac_gate;
        let batch_threads = panels.saturating_mul(n_items) >= panel_gate
            || macs.saturating_mul(n_items) >= mac_gate;
        (batch_threads && (!item_threads || n_items >= threads)).then(|| threads.min(n_items))
    }

    fn eval_with_scratch(
        &self,
        ctx: &EvalContext,
        inputs: TVec<TValue>,
        scratch: &mut MmmScratch,
    ) -> TractResult<TVec<TValue>> {
        unsafe {
            let c_shape = self.c_fact.shape.eval_to_usize(ctx.symbols)?;
            let mut c = Tensor::uninitialized_dt(self.c_fact.datum_type, &c_shape)?;
            if c.len() == 0 {
                return Ok(tvec!(c.into_tvalue()));
            }
            let m = self.c_m_axis.map(|c_m| c.shape()[c_m]).unwrap_or(1);
            let n = self.c_n_axis.map(|c_n| c.shape()[c_n]).unwrap_or(1);
            let mode = self.mode_picker.pick(n)?;
            let mmm = &*self.mmm[mode];
            let MmmScratch { space, stores } = scratch;
            if !space.as_ref().is_some_and(|s| mmm.can_use_scratch_space(&**s)) {
                *space = Some(mmm.allocate_scratch_space());
            }
            let scratch = space.as_mut().unwrap();
            if self.trivial_path {
                let memo = || StoreMemo {
                    c_shape: c.shape().into(),
                    mode,
                    stores: self
                        .micro_ops
                        .iter()
                        .map(|o| match o {
                            ProtoFusedSpec::Store(oss) => Some(oss[mode].wrap_read(&c.view())),
                            _ => None,
                        })
                        .collect(),
                };
                if stores.len() <= ctx.node_id {
                    stores.resize_with(ctx.node_id + 1, || None);
                }
                let slot = &mut stores[ctx.node_id];
                if !slot
                    .as_ref()
                    .is_some_and(|s| s.c_shape.as_slice() == c.shape() && s.mode == mode)
                {
                    *slot = Some(Box::new(memo()));
                }
                let stores = slot.as_ref().unwrap();
                let uops: TVec<FusedSpec> = self
                    .micro_ops
                    .iter()
                    .zip(stores.stores.iter())
                    .map(|(o, store)| o.resolve_trivial_cached(&inputs, &mut c, mmm, mode, *store))
                    .collect();
                mmm.run_with_scratch_space(m, n, scratch.as_mut(), &uops)?;
                Ok(tvec!(c.into_tvalue()))
            } else {
                let mut uops = vec![FusedSpec::ShiftLeft(0); self.micro_ops.len()];
                let mut looping_shape: TVec<usize> = c_shape.to_smallvec();
                if let Some(ax) = self.c_m_axis {
                    looping_shape[ax] = 1;
                }
                if let Some(ax) = self.c_n_axis {
                    looping_shape[ax] = 1;
                }
                let n_items = looping_shape.iter().product::<usize>();
                if let Some(groups) = self.batch_groups(ctx, mmm, m, n, n_items) {
                    let items: Vec<TVec<FusedSpec>> = indices(&*looping_shape)
                        .into_iter()
                        .map(|c_coords| {
                            self.micro_ops
                                .iter()
                                .map(|o| o.resolve(&inputs, c_coords.slice(), &mut c, mmm, mode))
                                .collect()
                        })
                        .collect();
                    tract_linalg::multithread::par_ranges(items.len(), groups, |range| {
                        let mut scratch = mmm.allocate_scratch_space();
                        multithread_tract_scope(Executor::SingleThread, || {
                            for uops in &items[range] {
                                mmm.run_with_scratch_space(m, n, scratch.as_mut(), uops)
                                    .context("In mmm.run_with_scratch_space")?;
                            }
                            Ok(())
                        })
                    })?;
                    return Ok(tvec!(c.into_tvalue()));
                }
                for c_coords in indices(&*looping_shape) {
                    for ix in 0..self.micro_ops.len() {
                        *uops.get_unchecked_mut(ix) = self.micro_ops.get_unchecked(ix).resolve(
                            &inputs,
                            c_coords.slice(),
                            &mut c,
                            mmm,
                            mode,
                        );
                    }
                    mmm.run_with_scratch_space(m, n, scratch.as_mut(), &uops)
                        .context("In mmm.run_with_scratch_space")?;
                }
                Ok(tvec!(c.into_tvalue()))
            }
        }
    }
}

impl TypedOp for OptMatMul {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(self.c_m_axis.map(|ax| ax < self.c_fact.rank()).unwrap_or(true));
        ensure!(self.c_n_axis.map(|ax| ax < self.c_fact.rank()).unwrap_or(true));
        ensure!(self.trivial_path == self.can_use_trivial_path());
        ensure!(self.mmm.iter().map(|mmm| mmm.internal_type()).all_equal());
        for op in &self.micro_ops {
            op.check_inputs(inputs)?;
        }
        Ok(tvec!(self.c_fact.clone()))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let mut sums = HashMap::new();
        for op in &self.micro_ops {
            for (cost, count) in op.cost(self.m(), self.n(), self.mmm[0].internal_type()) {
                *sums.entry(cost).or_default() += count;
            }
        }
        let loops = self
            .c_fact
            .shape
            .iter()
            .enumerate()
            .map(|(ix, d)| {
                if Some(ix) == self.c_m_axis || Some(ix) == self.c_n_axis {
                    1.to_dim()
                } else {
                    d.clone()
                }
            })
            .product::<TDim>();
        for s in &mut sums.values_mut() {
            *s *= &loops;
        }
        Ok(sums.into_iter().collect())
    }

    fn fuse(&self, model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
        use crate::ops;
        if let Some(patch) = self.bake_const_operands(model, node)? {
            return Ok(Some(patch));
        }
        rule_if!(node.outputs.len() == 1);
        rule_if!(node.outputs[0].successors.len() == 1);
        rule_if!(!model.output_outlets()?.contains(&node.id.into()));
        let succ = model.node(node.outputs[0].successors[0].node);
        let mut patch = TypedModelPatch::new(format!("fusing {succ}"));

        if let Some(op) = succ.op_as::<ops::binary::TypedBinOp>() {
            rule_if_some!(mut binop = op.0.as_linalg_binop());
            let flipped = succ.inputs[0].node == node.id;
            if flipped {
                binop = binop.flip();
            }
            let other_outlet = succ.inputs[flipped as usize];
            if binop == BinOp::Add
                && let Some(patch) = self.fuse_row_col_product(model, node, other_outlet)?
            {
                return Ok(Some(patch));
            }
            return self.fuse_binary(model, node, patch, other_outlet, binop);
        }
        if let Some(op) = succ.op_as::<ops::binary::OptBinByScalar>() {
            rule_if_some!(mut binop = op.binop.as_linalg_binop());
            let flipped = succ.inputs[0].node == node.id;
            if flipped {
                binop = binop.flip();
            }
            let other_outlet = succ.inputs[flipped as usize];
            return self.fuse_binary(model, node, patch, other_outlet, binop);
        }

        if let Some(op) = succ.op_as::<ops::element_wise::ElementWiseOp>().map(|ew| ew.0.as_ref()) {
            if let Some(op) = op.downcast_ref::<ops::math::QScale>() {
                return self.fuse_op(
                    model,
                    node,
                    patch,
                    vec![ProtoFusedSpec::Scaler(op.scaler)],
                    &[],
                );
            }
            if let Some(op) = op.downcast_ref::<LeakyRelu>() {
                rule_if!(
                    self.mmm
                        .iter()
                        .all(|mmm| mmm.can_fuse(&FusedSpec::LeakyRelu(&tensor0(op.alpha))))
                );
                let alpha = patch.add_const(
                    node.name.to_string() + ".alpha",
                    tensor0(op.alpha).cast_to_dt(self.mmm[0].internal_type())?.into_owned(),
                )?;
                return self.fuse_op(
                    model,
                    node,
                    patch,
                    vec![ProtoFusedSpec::LeakyRelu(node.inputs.len())],
                    &[alpha],
                );
            }
        }
        if let Some(cast_to) = succ.op_as::<ops::cast::Cast>().map(|cast| cast.to)
            && (((cast_to.unquantized() == i8::datum_type()
                || cast_to.unquantized() == u8::datum_type())
                && self.c_fact.datum_type == i32::datum_type())
                || self.mmm.iter().all(|m| m.stores().contains(&cast_to)))
            && let Some(ProtoFusedSpec::Store(stores)) = self.micro_ops.last()
        {
            rule_if!(stores.iter().all(|s| !matches!(s, OutputStoreSpec::Strides { .. })));
            let c_fact = cast_to.fact(self.c_fact.shape.clone());
            let mut patch =
                TypedModelPatch::fuse_with_next(model, node, Self { c_fact, ..self.clone() })?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if let Some(AxisOp::Rm(axis)) = succ.op_as::<ops::AxisOp>() {
            rule_if!(Some(*axis) != self.c_m_axis);
            rule_if!(Some(*axis) != self.c_n_axis);
            let mut new_op = self.clone();
            new_op.c_fact.shape.remove_axis(*axis)?;
            if let Some(c_m_axis) = &mut new_op.c_m_axis {
                *c_m_axis -= (*c_m_axis > *axis) as usize;
            }
            if let Some(c_n_axis) = &mut new_op.c_n_axis {
                *c_n_axis -= (*c_n_axis > *axis) as usize;
            }
            for uop in &mut new_op.micro_ops {
                uop.rm_c_axis(*axis);
            }
            let mut patch = TypedModelPatch::fuse_with_next(model, node, new_op)?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if let Some(into) = succ.op_as::<IntoShape>()
            && let Some(new_op) = self.absorb_squeeze(into)
        {
            let mut patch = TypedModelPatch::fuse_with_next(model, node, new_op)?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if succ.outputs.len() == 1
            && let &[next] = &*succ.outputs[0].successors
        {
            let next_node = model.node(next.node);
            if let Some(into) = next_node.op_as::<IntoShape>()
                && let Some(new_op) = self.absorb_squeeze(into)
                && let Some(squeeze) = node_axis_op(model, next_node)?
                && let Some(mut patch) = hoist_axis_op(model, next_node, |patch, input, op| {
                    rule_if!(input == node.id.into() && op == squeeze);
                    let inputs = patch.taps(model, &node.inputs)?;
                    Ok(Some(patch.wire_node(&node.name, new_op, &inputs)?[0]))
                })?
            {
                patch.dont_apply_twice = Some(format!("Reach {next_node} into {node}"));
                return Ok(Some(patch));
            }
            if node_axis_op(model, succ)?.is_some()
                && (next_node.op_is::<Cast>()
                    || next_node.op_as::<ops::binary::TypedBinOp>().is_some_and(|op| {
                        op.0.as_linalg_binop().is_some_and(|b| b.fuses_into_mmm())
                    }))
            {
                return sink_axis_op(model, succ);
            }
        }
        if let Some(op) = succ.op_as::<ops::binary::OptBinUnicast>() {
            let in_1_fact = model.outlet_fact(succ.inputs[0])?;
            let in_2_fact = model.outlet_fact(succ.inputs[1])?;
            if op.binop.is::<ops::math::Add>()
                && self.mmm.len() == 1
                && in_1_fact.without_value() == in_2_fact.without_value()
            {
                let other_slot = 1 - node.outputs[0].successors[0].slot;
                let other_input = succ.inputs[other_slot];
                if let Some(patch) = self.fuse_row_col_product(model, node, other_input)? {
                    return Ok(Some(patch));
                }
                let other_input = patch.tap_model(model, other_input)?;
                let other_fact = patch.outlet_fact(other_input)?;

                if other_fact.shape == self.c_fact.shape {
                    let other_storage = unsafe { self.mmm[0].c_view(self.c_m_axis, self.c_n_axis) };
                    let mapping =
                        MapOutputAxisToInput((0..other_fact.rank()).map(|x| (x, x)).collect());
                    return self.fuse_op(
                        model,
                        node,
                        patch,
                        vec![ProtoFusedSpec::AddUnicast(other_storage, node.inputs.len(), mapping)],
                        &[other_input],
                    );
                }
            } else {
                rule_if_some!(mut binop = op.binop.as_linalg_binop());
                let flipped = succ.inputs[0].node == node.id;
                if flipped {
                    binop = binop.flip();
                }
                let other_outlet = succ.inputs[flipped as usize];
                return self.fuse_binary(model, node, patch, other_outlet, binop);
            }
        };
        Ok(None)
    }

    as_op!();
}

impl OptMatMul {
    pub fn new(
        mmm: Vec<Box<dyn MatMatMul>>,
        mode_picker: ModePicker,
        c_fact: TypedFact,
        c_m_axis: Option<usize>,
        c_n_axis: Option<usize>,
        micro_ops: Vec<ProtoFusedSpec>,
        trivial_packing: bool,
    ) -> TractResult<Self> {
        if let Some(m) = c_m_axis {
            ensure!(m < c_fact.rank());
        }
        if let Some(n) = c_n_axis {
            ensure!(n < c_fact.rank());
        }
        let mut it = OptMatMul {
            mmm,
            mode_picker,
            c_fact,
            c_m_axis,
            c_n_axis,
            micro_ops,
            trivial_path: false,
            trivial_packing,
        };
        it.update_trivial_path();
        Ok(it)
    }

    // for auditing only (may return None if no AddMatMul is found)
    pub fn guess_k(&self) -> Option<TDim> {
        self.micro_ops
            .iter()
            .find_map(
                |o| {
                    if let ProtoFusedSpec::AddMatMul { geo, .. } = o { Some(geo) } else { None }
                },
            )
            .map(|geo| geo.k.clone())
    }

    #[inline]
    pub fn m(&self) -> &TDim {
        self.c_m_axis.map(|ax| &self.c_fact.shape[ax]).unwrap_or(&TDim::Val(1))
    }

    #[inline]
    pub fn n(&self) -> &TDim {
        self.c_n_axis.map(|ax| &self.c_fact.shape[ax]).unwrap_or(&TDim::Val(1))
    }

    fn update_trivial_path(&mut self) {
        self.trivial_path = self.can_use_trivial_path();
    }

    /// If `into` is a pure unit-axis squeeze of this op's (concrete) output,
    /// return a clone whose store produces the squeezed shape directly. A
    /// squeezed m or n axis becomes `None` on the clone. `None` when the reshape
    /// can't be absorbed.
    fn absorb_squeeze(&self, into: &IntoShape) -> Option<Self> {
        if into.strides != Tensor::natural_strides(&into.dims) {
            return None;
        }
        let old = self.c_fact.shape.as_concrete()?;
        let removed = pure_squeeze_removed(old, &into.dims)?;
        // A non-unit matmul batch axis (e.g. grouped conv) makes the packed
        // inputs per-batch; folding any axis then desyncs that batch indexing.
        // Only fuse when every batch axis is trivial (size 1).
        let mut batch_axes: TVec<usize> = tvec!();
        self.micro_ops.iter().for_each(|uop| uop.push_mapped_c_axes(&mut batch_axes));
        if batch_axes.iter().any(|ax| old.get(*ax).copied().unwrap_or(1) > 1) {
            return None;
        }
        let mut new_op = self.clone();
        for axis in removed.iter().rev() {
            new_op.c_fact.shape.remove_axis(*axis).ok()?;
            new_op.c_m_axis = squeeze_c_axis(new_op.c_m_axis, *axis);
            new_op.c_n_axis = squeeze_c_axis(new_op.c_n_axis, *axis);
            for uop in &mut new_op.micro_ops {
                uop.rm_c_axis(*axis);
            }
        }
        Some(new_op)
    }

    fn can_use_trivial_path(&self) -> bool {
        self.c_fact.shape.is_concrete()
            && self.c_fact.shape.iter().enumerate().all(|(ax, dim)| {
                Some(ax) == self.c_m_axis || Some(ax) == self.c_n_axis || dim.is_one()
            })
            && self.trivial_packing
            && self.micro_ops.iter().all(|o| o.is_trivial())
    }

    /// Bake matmul operands that are fed by a constant, non-batched input into
    /// the op as [`MatMulOperand::Const`], dropping the corresponding graph
    /// input. Runs once the packing has const-folded so the operand's outlet
    /// carries a packed `konst`. Returns a patch that rewires the node with the
    /// remaining inputs, or `None` if nothing is bakeable.
    fn bake_const_operands(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let bakeable = |operand: &MatMulOperand, mapping: &MapOutputAxisToInput| -> bool {
            if let MatMulOperand::Input(i) = operand {
                mapping.0.is_empty()
                    && model.outlet_fact(node.inputs[*i]).is_ok_and(|f| {
                        f.konst
                            .as_ref()
                            .and_then(|k| k.try_storage_as::<PackedMatrixStorage>().ok())
                            .is_some()
                    })
            } else {
                false
            }
        };
        let mut baked: TVec<usize> = tvec!();
        for op in &self.micro_ops {
            if let ProtoFusedSpec::AddMatMul { geo, a, b, .. } = op {
                if bakeable(a, &geo.c_to_a_axis_mapping) {
                    let MatMulOperand::Input(i) = a else { unreachable!() };
                    baked.push(*i);
                }
                if bakeable(b, &geo.c_to_b_axis_mapping) {
                    let MatMulOperand::Input(i) = b else { unreachable!() };
                    baked.push(*i);
                }
            }
        }
        if baked.is_empty() {
            return Ok(None);
        }
        baked.sort();
        baked.dedup();
        let remap: Vec<Option<usize>> = {
            let mut ni = 0;
            (0..node.inputs.len())
                .map(|i| {
                    (!baked.contains(&i)).then(|| {
                        let cur = ni;
                        ni += 1;
                        cur
                    })
                })
                .collect()
        };
        let const_value = |i: usize| -> TractResult<Box<dyn MMMInputValue>> {
            let konst = model.outlet_fact(node.inputs[i])?.konst.clone().unwrap();
            Ok(dyn_clone::clone_box(konst.try_storage_as::<PackedMatrixStorage>()?.value()))
        };
        let map_operand = |operand: &MatMulOperand| -> TractResult<MatMulOperand> {
            Ok(match operand {
                MatMulOperand::Input(i) if baked.contains(i) => {
                    MatMulOperand::Const(const_value(*i)?)
                }
                MatMulOperand::Input(i) => MatMulOperand::Input(remap[*i].unwrap()),
                MatMulOperand::ModeInputs(modes) => {
                    MatMulOperand::ModeInputs(modes.iter().map(|&i| remap[i].unwrap()).collect())
                }
                MatMulOperand::Const(v) => MatMulOperand::Const(v.clone()),
            })
        };
        let micro_ops = self
            .micro_ops
            .iter()
            .map(|op| -> TractResult<ProtoFusedSpec> {
                use ProtoFusedSpec::*;
                Ok(match op {
                    AddMatMul { geo, a, b, packings } => AddMatMul {
                        geo: geo.clone(),
                        a: map_operand(a)?,
                        b: map_operand(b)?,
                        packings: packings.clone(),
                    },
                    BinScalar(v, op) => BinScalar(remap[*v].unwrap(), *op),
                    LeakyRelu(v) => LeakyRelu(remap[*v].unwrap()),
                    BinPerRow(v, op, m) => BinPerRow(remap[*v].unwrap(), *op, m.clone()),
                    BinPerCol(v, op, m) => BinPerCol(remap[*v].unwrap(), *op, m.clone()),
                    AddRowColProducts(r, c) => {
                        AddRowColProducts(remap[*r].unwrap(), remap[*c].unwrap())
                    }
                    AddUnicast(s, v, m) => AddUnicast(*s, remap[*v].unwrap(), m.clone()),
                    Scaler(s) => Scaler(*s),
                    Store(o) => Store(o.clone()),
                })
            })
            .collect::<TractResult<Vec<_>>>()?;
        let new_op = OptMatMul { micro_ops, ..self.clone() };
        let kept: TVec<OutletId> =
            (0..node.inputs.len()).filter(|i| !baked.contains(i)).map(|i| node.inputs[i]).collect();
        let mut patch = TypedModelPatch::new(format!("bake const operands into {}", node.name));
        let taps = patch.taps(model, &kept)?;
        let output = patch.wire_node(&node.name, new_op, &taps)?;
        patch.shunt_outside(model, node.id.into(), output[0])?;
        Ok(Some(patch))
    }

    fn fuse_op(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        mut patch: TypedModelPatch,
        fused_micro_op: Vec<ProtoFusedSpec>,
        additional_inputs: &[OutletId],
    ) -> TractResult<Option<TypedModelPatch>> {
        let succ = model.node(node.outputs[0].successors[0].node);
        let mut new_op = self.clone();
        let before_last = new_op.micro_ops.len() - 1..new_op.micro_ops.len() - 1;
        new_op.micro_ops.splice(before_last, fused_micro_op);
        new_op.c_fact = succ.outputs[0].fact.clone();
        new_op.update_trivial_path();
        let mut inputs = patch.taps(model, &node.inputs)?;
        inputs.extend(additional_inputs.iter().cloned());
        let output = patch.wire_node(&succ.name, new_op, &inputs)?;
        patch.shunt_outside(model, succ.id.into(), output[0])?;
        Ok(Some(patch))
    }

    /// How each matmul of the batch finds its row or column of an operand of that shape, or `None`
    /// if the operand is not one vector along `axis` for each of them, or one for them all. The
    /// kernels need the items of a vector side by side: if other axes of the operand come after
    /// `axis`, the mapping is for the operand with `axis` moved to the end.
    fn map_vector_operand(
        &self,
        operand: &ShapeFact,
        axis: usize,
        other_axis: Option<usize>,
    ) -> Option<MapOutputAxisToInput> {
        let c = &self.c_fact.shape;
        let is_vector = operand.rank() == c.rank()
            && operand[axis] == c[axis]
            && other_axis.is_none_or(|ax| operand[ax].is_one())
            && operand.iter().zip(c.iter()).all(|(o, c)| o.is_one() || o == c);
        is_vector.then(|| {
            let mapped = |ax: &usize| *ax == axis || !operand[*ax].is_one();
            let moved = operand.iter().skip(axis + 1).any(|d| !d.is_one());
            let position = |ax: usize| match ax {
                ax if !moved || ax < axis => ax,
                ax if ax == axis => c.rank() - 1,
                ax => ax - 1,
            };
            MapOutputAxisToInput(
                (0..c.rank()).filter(mapped).map(|ax| (ax, position(ax))).collect(),
            )
        })
    }

    fn fuse_binary(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        mut patch: TypedModelPatch,
        value: OutletId,
        binop: BinOp,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(binop.fuses_into_mmm());
        let fact = model.outlet_fact(value)?;
        let mut v = patch.tap_model(model, value)?;
        if fact.datum_type != self.mmm[0].internal_type() {
            v = patch.wire_node(
                format!("{}.cast-input-{}", node.name, node.inputs.len()),
                cast(self.mmm[0].internal_type()),
                &[v],
            )?[0];
        }
        let value = node.inputs.len();
        let additional_input = tvec!(v);
        if fact.shape.volume() == 1.to_dim() {
            return self.fuse_op(
                model,
                node,
                patch,
                vec![ProtoFusedSpec::BinScalar(value, binop)],
                &additional_input,
            );
        }
        for (axis, other_axis, fused) in [
            (self.c_m_axis, self.c_n_axis, ProtoFusedSpec::BinPerRow as fn(_, _, _) -> _),
            (self.c_n_axis, self.c_m_axis, ProtoFusedSpec::BinPerCol),
        ] {
            let Some(axis) = axis else { continue };
            if let Some(map) = self.map_vector_operand(&fact.shape, axis, other_axis) {
                let last = fact.rank() - 1;
                let mut v = additional_input[0];
                if fact.shape.iter().skip(axis + 1).any(|d| !d.is_one()) {
                    let name = format!("{}.vector-input-{value}", node.name);
                    v = patch.wire_node(name, AxisOp::Move(axis, last), &[v])?[0];
                }
                let fused = vec![fused(value, binop, map)];
                return self.fuse_op(model, node, patch, fused, &[v]);
            }
        }
        Ok(None)
    }

    /// Fuses the addition of the product of a row and a column, as the zero points of weights
    /// quantized by channel make. Other nodes may read that product too: adding it from its row and
    /// its column costs no more than reading it.
    fn fuse_row_col_product(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        value: OutletId,
    ) -> TractResult<Option<TypedModelPatch>> {
        let product = model.node(value.node);
        rule_if!(product.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<Mul>()));
        rule_if_some!(m_axis = self.c_m_axis);
        rule_if_some!(n_axis = self.c_n_axis);
        let is_vector = |outlet: OutletId, axis: usize| -> TractResult<bool> {
            let fact = model.outlet_fact(outlet)?;
            Ok(fact.datum_type == self.mmm[0].internal_type()
                && fact.rank() == self.c_fact.rank()
                && fact.shape.iter().enumerate().all(|(ax, d)| {
                    if ax == axis { d == &self.c_fact.shape[ax] } else { d.is_one() }
                }))
        };
        for (row, col) in [(0, 1), (1, 0)] {
            let (row, col) = (product.inputs[row], product.inputs[col]);
            if is_vector(row, m_axis)? && is_vector(col, n_axis)? {
                // If a vector turns out to be zero, the product goes away, and the other one with it.
                rule_if!(!awaits_folding(model, row)? && !awaits_folding(model, col)?);
                let mut patch = TypedModelPatch::new(format!("fusing {product}"));
                let vectors = patch.taps(model, &[row, col])?;
                let first = node.inputs.len();
                let fused = vec![ProtoFusedSpec::AddRowColProducts(first, first + 1)];
                return self.fuse_op(model, node, patch, fused, &vectors);
            }
        }
        Ok(None)
    }
}

/// Whether `value` is made from constants only, but not folded into one yet.
fn awaits_folding(model: &TypedModel, value: OutletId) -> TractResult<bool> {
    let mut seen = HashSet::new();
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        if model.outlet_fact(value)?.konst.is_some() || !seen.insert(value) {
            continue;
        }
        let inputs = &model.node(value.node).inputs;
        if inputs.is_empty() {
            return Ok(false);
        }
        pending.extend(inputs);
    }
    Ok(!seen.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::einsum::EinSum;
    use crate::ops::math::{add, sub};

    #[test]
    fn a_batch_of_products_without_rows_is_empty() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let a = model.add_source("a", f32::fact(dims!(2, s, 3)))?;
        let b = model.add_source("b", f32::fact([2, 3, 4]))?;
        let op = EinSum::new("bmk,bkn->bmn".parse()?, f32::datum_type());
        let c = model.wire_node("product", op, &[a, b])?;
        model.select_output_outlets(&c)?;
        let model = model.into_optimized()?.into_runnable()?;
        let a = Tensor::zero::<f32>(&[2, 0, 3])?.into_tvalue();
        let b = Tensor::zero::<f32>(&[2, 3, 4])?.into_tvalue();
        assert_eq!(model.run(tvec!(a, b))?[0].shape(), [2, 0, 4]);
        Ok(())
    }

    /// A batch of products followed by one row, one column and one scalar to combine, as the zero
    /// points of a quantized product are. Returns the number of operators left after the product.
    fn check_batched_corrections(expr: &str, m: usize, n: usize) -> TractResult<usize> {
        let (batch, k) = (3, 5);
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let (a_shape, b_shape) = if expr.starts_with("bmk") {
            ([batch, m, k], [batch, k, n])
        } else {
            ([batch, k, m], [batch, n, k])
        };
        let symbolic = |shape: [usize; 3], at: usize| {
            let mut shape: TVec<TDim> = shape.iter().map(|d| d.to_dim()).collect();
            shape[at] = s.to_dim();
            shape
        };
        let m_axis = 1 + expr.starts_with("bkm") as usize;
        let a = model.add_source("a", i8::fact(symbolic(a_shape, m_axis)))?;
        let b = model.add_source("b", i8::fact(b_shape))?;
        let per_col = model.add_source("per_col", i32::fact([batch, 1, n]))?;
        let per_row = model.add_source("per_row", i32::fact(symbolic([batch, m, 1], 1)))?;
        let scalar = model.add_source("scalar", i32::fact([1, 1, 1]))?;
        let op = EinSum::new(expr.parse()?, i32::datum_type());
        let c = model.wire_node("product", op, &[a, b])?;
        let c = model.wire_node("minus_col", sub(), &[c[0], per_col])?;
        let c = model.wire_node("minus_row", sub(), &[c[0], per_row])?;
        let c = model.wire_node("plus_scalar", add(), &[c[0], scalar])?;
        model.select_output_outlets(&c)?;

        let small = |shape: &[usize], seed: usize| -> TractResult<TValue> {
            let len = shape.iter().product::<usize>();
            let items: Vec<i8> = (0..len).map(|i| ((i * 37 + seed) % 255) as u8 as i8).collect();
            Ok(Tensor::from_shape(shape, &items)?.into_tvalue())
        };
        let large = |shape: &[usize], seed: i32| -> TractResult<TValue> {
            let len = shape.iter().product::<usize>() as i32;
            let items: Vec<i32> = (0..len).map(|i| (i + seed) * 100_003).collect();
            Ok(Tensor::from_shape(shape, &items)?.into_tvalue())
        };
        let inputs = tvec!(
            small(&a_shape, 11)?,
            small(&b_shape, 5)?,
            large(&[batch, 1, n], 1)?,
            large(&[batch, m, 1], 1000)?,
            large(&[1, 1, 1], 77)?,
        );
        let expected = model.clone().into_runnable()?.run(inputs.clone())?;
        let optimized = model.into_optimized()?;
        let left = optimized
            .nodes
            .iter()
            .filter(|n| {
                n.op_is::<crate::ops::binary::TypedBinOp>() || n.op.name().starts_with("Opt")
            })
            .filter(|n| !n.op_is::<OptMatMul>() && !n.op.name().contains("Pack"))
            .count();
        let found = optimized.into_runnable()?.run(inputs)?;
        expected[0].close_enough(&found[0], Approximation::Exact)?;
        Ok(left)
    }

    /// A column shared by the batch, which may be of one product, and columns whose items are not
    /// side by side since the axis of the batch comes last.
    #[test]
    fn batched_corrections_follow_the_axes_of_their_operand() -> TractResult<()> {
        let small = |shape: &[usize]| -> TractResult<TValue> {
            let items: Vec<i8> =
                (0..shape.iter().product()).map(|i: usize| (i * 37 % 255) as u8 as i8).collect();
            Ok(Tensor::from_shape(shape, &items)?.into_tvalue())
        };
        for (expr, by_batch) in [("bmk,bkn->bmn", false), ("bmk,bkn->mbn", true)] {
            let (m, k, n) = (11, 5, 9);
            let mut model = TypedModel::default();
            let b = model.symbols.sym("B");
            let lhs = model.add_source("a", i8::fact(dims!(b, m, k)))?;
            let rhs = model.add_source("b", i8::fact(dims!(b, k, n)))?;
            let column = if by_batch { dims!(m, b, 1) } else { dims!(1, m, 1) };
            let column = model.add_source("column", i32::fact(column))?;
            let op = EinSum::new(expr.parse()?, i32::datum_type());
            let c = model.wire_node("product", op, &[lhs, rhs])?;
            let c = model.wire_node("minus_column", sub(), &[c[0], column])?;
            model.select_output_outlets(&c)?;
            let optimized = model.clone().into_optimized()?;
            assert!(optimized.node(optimized.outputs[0].node).op_is::<OptMatMul>());
            let (model, optimized) = (model.into_runnable()?, optimized.into_runnable()?);
            for b in [1, 3] {
                let column = if by_batch { [m, b, 1] } else { [1, m, 1] };
                let items = (0..column.iter().product::<usize>() as i32).map(|i| i * 100_003);
                let column = Tensor::from_shape(&column, &items.collect::<Vec<_>>())?;
                let inputs = tvec!(small(&[b, m, k])?, small(&[b, k, n])?, column.into_tvalue());
                let expected = model.run(inputs.clone())?;
                expected[0].close_enough(&optimized.run(inputs)?[0], Approximation::Exact)?;
            }
        }
        Ok(())
    }

    /// Quantized products with a zero point for both operands, the one of B by tensor or by channel,
    /// against the product of the values less their zero points.
    fn check_zero_points(expr: &str, b0: &Tensor) -> TractResult<TypedModel> {
        let (batch, k, n) = (if expr.starts_with("bh") { 3 } else { 1 }, 1044, 33);
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let (a_shape, b_shape): (TVec<TDim>, TVec<usize>) = if expr.starts_with("bh") {
            (tvec![1.to_dim(), batch.to_dim(), s.to_dim(), k.to_dim()], tvec![1, batch, k, n])
        } else {
            (tvec![1.to_dim(), s.to_dim(), k.to_dim()], tvec![k, n])
        };
        let items = |len: usize, seed: usize| -> Vec<i8> {
            (0..len).map(|i| ((i * 7919 + seed * 104729 + i / 13) % 256) as u8 as i8).collect()
        };
        let a = model.add_source("a", i8::fact(&*a_shape))?;
        let b = Tensor::from_shape(&b_shape, &items(b_shape.iter().product(), 3))?;
        let b = model.add_const("b", b)?;
        let bias = model.add_const("bias", tensor0(0i32))?;
        let a0 = model.add_source("a0", i32::scalar_fact())?;
        let q = if b0.rank() == 1 { "n" } else { "" };
        let b0 = model.add_const("b0", b0.clone())?;
        let one = model.add_const("one", tensor0(1f32))?;
        let zero = model.add_const("zero", tensor0(0i32))?;
        let op = EinSum {
            axes: expr.replace("->", &format!(",,,,{q},,,->")).parse()?,
            compute_dt: Some(i32::datum_type()),
            out_dt: i32::datum_type(),
            quantized: true,
        };
        let inputs = [a, b, bias, a0, one, b0, one, zero, one];
        let c = model.wire_node("product", op, &inputs)?;
        model.select_output_outlets(&c)?;

        let optimized = model.clone().into_optimized()?;
        for s_value in [1usize, 8, 19] {
            let symbols = SymbolValues::default().with(&s, s_value as i64);
            let a_shape: TVec<usize> =
                a_shape.iter().map(|d| d.eval_to_i64(&symbols).unwrap() as usize).collect();
            let a = Tensor::from_shape(&a_shape, &items(a_shape.iter().product(), 1))?;
            let inputs = tvec!(a.into_tvalue(), tensor0(41i32).into_tvalue());
            let expected = model.clone().into_runnable()?.run(inputs.clone())?;
            let found = optimized.clone().into_runnable()?.run(inputs)?;
            expected[0].close_enough(&found[0], Approximation::Exact)?;
        }
        Ok(optimized)
    }

    #[test]
    fn zero_points_are_fused() -> TractResult<()> {
        let by_channel: Vec<i32> = (0..33).map(|i| (i * 37) % 255 - 127).collect();
        for (expr, b0) in [
            ("amk,kn->amn", tensor0(-77i32)),
            ("amk,kn->amn", tensor1(&by_channel)),
            ("bhmk,bhkn->bhmn", tensor0(-77i32)),
            ("bhmk,bhkn->bmhn", tensor0(-77i32)),
        ] {
            let model = check_zero_points(expr, &b0)?;
            let output = model.output_fact(0)?.shape.volume();
            let is_large = |n: &&TypedNode| n.outputs[0].fact.shape.volume() == output;
            let mut large = model.nodes.iter().filter(|n| n.op.name() != "Const").filter(is_large);
            assert!(large.all(|n| n.op_is::<OptMatMul>()), "{expr} {b0:?} {model}");
        }
        Ok(())
    }

    /// Without a zero point for B, nothing needs the sums of A.
    #[test]
    fn zero_points_of_zero_cost_nothing() -> TractResult<()> {
        for b0 in [tensor0(0i32), tensor1(&[0i32; 33])] {
            let model = check_zero_points("amk,kn->amn", &b0)?;
            assert!(
                !model.nodes.iter().any(|n| n.op_is::<crate::ops::nn::Reduce>()),
                "{b0:?} {model}"
            );
        }
        Ok(())
    }

    #[test]
    fn batched_corrections_are_fused() -> TractResult<()> {
        for expr in ["bmk,bkn->bmn", "bkm,bnk->bmn"] {
            for (m, n) in [(1, 1), (1, 16), (7, 9), (8, 8), (16, 1), (17, 33), (70, 65)] {
                let left = check_batched_corrections(expr, m, n)
                    .with_context(|| format!("{expr} m:{m} n:{n}"))?;
                assert_eq!(left, 0, "{expr} m:{m} n:{n}");
            }
        }
        Ok(())
    }
}
