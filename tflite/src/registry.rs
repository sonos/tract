use std::any::TypeId;

use tract_core::internal::*;

use crate::ser::SubgraphBuilder;
use crate::tflite::{BuiltinOperator, Model, Operator, SubGraph};

pub type ToTract = Box<dyn Fn(&mut DeserOp) -> TractResult<TVec<OutletId>> + Send + Sync + 'static>;
pub type ToTflite<T> = fn(&mut SubgraphBuilder, &TypedModel, &TypedNode, &T) -> TractResult<()>;
pub type ToTfliteRaw = Box<
    dyn Fn(&mut SubgraphBuilder, &TypedModel, &TypedNode) -> TractResult<()>
        + Send
        + Sync
        + 'static,
>;

#[derive(Default)]
pub struct Registry {
    pub to_tract: HashMap<i32, ToTract>,
    pub to_tflite: HashMap<TypeId, ToTfliteRaw>,
}

pub struct DeserContext<'ctx> {
    pub model: &'ctx Model<'ctx>,
    pub subgraph: &'ctx SubGraph<'ctx>,
    pub target: &'ctx mut TypedModel,
}

pub struct DeserOp<'op> {
    pub ctx: DeserContext<'op>,
    pub prefix: &'op str,
    pub flat: &'op Operator<'op>,
    pub inputs: &'op [OutletId],
    pub output_facts: &'op [TypedFact],
}

impl DeserOp<'_> {
    /// Fails unless the operator has at least `count` inputs.
    pub fn ensure_inputs(&self, count: usize) -> TractResult<()> {
        ensure!(
            self.inputs.len() >= count,
            "Expected at least {count} inputs, got {}",
            self.inputs.len()
        );
        Ok(())
    }

    /// The `ix`-th output fact the TFLite file declares.
    pub fn output_fact(&self, ix: usize) -> TractResult<&TypedFact> {
        self.output_facts.get(ix).with_context(|| format!("Operator has no output {ix}"))
    }

    pub fn facts(&self) -> TractResult<TVec<TypedFact>> {
        self.inputs
            .iter()
            .map(|o| self.ctx.target.outlet_fact(*o).cloned())
            .collect::<TractResult<TVec<_>>>()
    }
}

impl Registry {
    pub fn reg_to_tflite<T: Op>(&mut self, tflite: ToTflite<T>) {
        self.to_tflite.insert(
            std::any::TypeId::of::<T>(),
            Box::new(move |b, m, n| tflite(b, m, n, n.op_as::<T>().unwrap())),
        );
    }

    pub fn reg_to_tract<T>(&mut self, op: BuiltinOperator, to: T)
    where
        T: Fn(&mut DeserOp) -> TractResult<TVec<OutletId>> + Send + Sync + 'static,
    {
        self.to_tract.insert(op.0, Box::new(to));
    }

    pub fn deser_op(
        &self,
        model: &Model,
        subgraph: &SubGraph,
        flat_op: &Operator,
        target: &mut TypedModel,
        mapping: &mut HashMap<i32, OutletId>,
    ) -> TractResult<()> {
        let flat_inputs = flat_op.inputs().context("TFLite operator has no inputs")?;
        // Omitted trailing inputs are the same as a shorter input list.
        let present = flat_inputs
            .iter()
            .rposition(|o| o != crate::tensors::OMITTED_TENSOR)
            .map_or(0, |ix| ix + 1);
        let inputs: TVec<OutletId> = flat_inputs
            .iter()
            .take(present)
            .map(|o| {
                ensure!(
                    o != crate::tensors::OMITTED_TENSOR,
                    "Omitted optional inputs are only supported at the end of the input list"
                );
                mapping.get(&o).copied().with_context(|| format!("No value for tensor {o}"))
            })
            .collect::<TractResult<_>>()?;
        let outputs = flat_op.outputs().context("TFLite operator has no outputs")?;
        ensure!(!outputs.is_empty(), "TFLite operator has no outputs");
        let prefix = crate::tensors::flat_tensor(subgraph, outputs.get(0))?
            .name()
            .context("TFLite operator output has no name")?;
        let opcode_index = flat_op.opcode_index() as usize;
        let operator_codes =
            model.operator_codes().context("TFLite model has no operator codes")?;
        ensure!(opcode_index < operator_codes.len(), "No operator code {opcode_index}");
        let operator_code = operator_codes.get(opcode_index);
        let opcode = if operator_code.deprecated_builtin_code() as i32
            == BuiltinOperator::PLACEHOLDER_FOR_GREATER_OP_CODES.0
        {
            operator_code.builtin_code().0
        } else {
            operator_code.deprecated_builtin_code() as i32
        };
        let ctx = DeserContext { model, subgraph, target };
        let results = if let Some(op) = self.to_tract.get(&opcode) {
            let output_facts = outputs
                .iter()
                .map(|t| Ok(crate::tensors::flat_tensor_to_tract_fact(model, subgraph, t)?.0))
                .collect::<TractResult<TVec<TypedFact>>>()?;
            (op)(&mut DeserOp {
                ctx,
                prefix,
                flat: flat_op,
                inputs: &inputs,
                output_facts: &output_facts,
            })
            .with_context(|| format!("Opcode is {operator_code:#?}"))?
        } else {
            let facts =
                inputs.iter().map(|o| target.outlet_fact(*o)).collect::<TractResult<TVec<_>>>()?;
            bail!("Unsupported: {operator_code:#?}, inputs: {facts:#?}")
        };
        for (flat, wire) in outputs.iter().zip(results.iter()) {
            mapping.insert(flat, *wire);
        }
        Ok(())
    }
}
