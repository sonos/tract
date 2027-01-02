use crate::ops::change_axes::GpuAxisOp;
use crate::ops::fused_output::{FusedOutputLayout, make_fused_output_for_node};
use crate::tensor::{DeviceTensor, DeviceTensorExt};
use derive_new::new;
use tract_core::internal::*;
use tract_core::ops::array::GatherElements;

/// Axes a backend kernel walks.
pub const MAX_RANK: usize = 6;

/// Reads `data`, for every coordinate of `output`, at that coordinate with `axis` replaced by the
/// index found there in i64 `indices`. Negative indices wrap.
pub type DispatchGatherElementsFn = fn(
    axis: usize,
    data: &DeviceTensor,
    indices: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()>;

/// [`GatherElements`] on the device, over plain data and i64 indices.
#[derive(Clone, new)]
pub struct GpuGatherElements {
    pub axis: usize,
    /// The shape of the output, for a `dispatch` which broadcasts the indices to it. None: they have
    /// it already.
    #[new(default)]
    pub indices_shape: Option<ShapeFact>,
    /// The axis ops that lead from the output of the gather to the layout it is written in, for a
    /// `dispatch` which writes through the strides of its output.
    #[new(default)]
    pub out_axis_ops: TVec<GpuAxisOp>,
    pub backend_name: &'static str,
    pub dispatch: DispatchGatherElementsFn,
}

impl GpuGatherElements {
    /// Whether the kernels can read these inputs. The type of the data is up to the backend.
    pub fn is_supported(facts: &[&TypedFact]) -> bool {
        facts[0].is_plain()
            && facts[0].rank() <= MAX_RANK
            && facts[1].is_plain()
            && facts[1].datum_type == i64::datum_type()
    }
}

impl FusedOutputLayout for GpuGatherElements {
    fn out_axis_ops(&self) -> &[GpuAxisOp] {
        &self.out_axis_ops
    }

    fn with_out_axis_ops(&self, ops: TVec<GpuAxisOp>) -> Box<dyn TypedOp> {
        Box::new(Self { out_axis_ops: ops, ..self.clone() })
    }

    /// Every element is found on its own.
    fn writes_runs(&self) -> bool {
        false
    }
}

impl std::fmt::Debug for GpuGatherElements {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}GatherElements", self.backend_name)
    }
}

impl PartialEq for GpuGatherElements {
    fn eq(&self, other: &Self) -> bool {
        self.backend_name == other.backend_name
            && self.axis == other.axis
            && self.indices_shape == other.indices_shape
            && self.out_axis_ops == other.out_axis_ops
    }
}
impl Eq for GpuGatherElements {}

impl std::hash::Hash for GpuGatherElements {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.backend_name.hash(state);
        self.axis.hash(state);
        self.indices_shape.hash(state);
        self.out_axis_ops.hash(state);
    }
}

impl Op for GpuGatherElements {
    fn name(&self) -> StaticName {
        format!("{}GatherElements", self.backend_name).into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = vec![format!("axis={}", self.axis)];
        if let Some(shape) = &self.indices_shape {
            info.push(format!("indices broadcast to {shape:?}"));
        }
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

impl EvalOp for GpuGatherElements {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (data, indices) = args_2!(inputs);
        let data = data.to_device_tensor()?;
        let indices = indices.to_device_tensor()?;
        let shape = match &self.indices_shape {
            Some(shape) => shape.eval_to_usize(ctx.symbols)?.into_owned(),
            None => indices.shape().into(),
        };
        let (view, output) =
            make_fused_output_for_node(ctx, data.datum_type(), &shape, &self.out_axis_ops)?;
        if output.len() > 0 {
            (self.dispatch)(self.axis, data, indices, &view)?;
        }
        Ok(tvec!(output.into_tensor().into_tvalue()))
    }
}

impl TypedOp for GpuGatherElements {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        crate::utils::facts_to_device_facts(inputs, |facts| {
            let shape = self.indices_shape.as_ref().unwrap_or(&facts[1].shape);
            let indices = facts[1].datum_type.fact(shape.clone());
            let mut outputs = GatherElements::new(self.axis).output_facts(&[facts[0], &indices])?;
            for op in &self.out_axis_ops {
                op.inner.change_shape(&mut outputs[0].shape, false)?;
            }
            Ok(outputs)
        })
        .with_context(|| format!("Error while computing facts for {:?}", self.name()))
    }

    fn set_symbols(
        &self,
        _source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
        subs: &HashMap<Symbol, TDim>,
    ) -> TractResult<TVec<OutletId>> {
        let substitute = |dims: &[TDim]| -> TractResult<TVec<TDim>> {
            dims.iter().map(|d| d.substitute_all(subs)).collect()
        };
        let mut op = self.clone();
        if let Some(shape) = &mut op.indices_shape {
            *shape = substitute(shape)?.into();
        }
        for axis_op in &mut op.out_axis_ops {
            if let AxisOp::Reshape(_, from, to) = &mut axis_op.inner {
                *from = substitute(from)?;
                *to = substitute(to)?;
            }
        }
        let inputs = node.inputs.iter().map(|i| mapping[i]).collect::<TVec<_>>();
        target.wire_node(&node.name, op, &inputs)
    }

    as_op!();
}
