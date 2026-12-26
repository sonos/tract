use crate::infer::*;
use crate::internal::*;
use tract_itertools::Itertools;

#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct RmDims {
    pub axes: Vec<isize>,
}

impl RmDims {
    fn resolve_axes(&self, rank: usize) -> TractResult<Vec<usize>> {
        let axes = self
            .axes
            .iter()
            .map(|&a| resolve_axis(a as i64, rank))
            .collect::<TractResult<Vec<_>>>()?;
        ensure!(axes.iter().all_unique(), "RmDims axes {:?} repeat an axis", self.axes);
        Ok(axes)
    }

    fn compute_shape<D: DimLike>(&self, input: &[D]) -> TractResult<TVec<D>> {
        let axes = self.resolve_axes(input.len())?;
        Ok(input
            .iter()
            .enumerate()
            .filter(|(ix, _d)| !axes.contains(ix))
            .map(|(_ix, d)| d.clone())
            .collect())
    }
}

impl Expansion for RmDims {
    fn name(&self) -> StaticName {
        "RmDims".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_output_arity(outputs, 1)?;
        s.equals(&outputs[0].datum_type, &inputs[0].datum_type)?;
        s.equals(&outputs[0].rank, (&inputs[0].rank).bex() - self.axes.len() as i64)?;
        s.given(&inputs[0].rank, move |s, rank| {
            for axis in self.resolve_axes(rank as usize)? {
                s.equals(&inputs[0].shape[axis], 1.to_dim())?;
            }
            Ok(())
        })?;
        s.given(&inputs[0].shape, move |s, shape| {
            let output_shape = self.compute_shape(&shape)?;
            s.equals(&outputs[0].shape, output_shape)
        })
    }

    fn wire(
        &self,
        prefix: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let mut wire = inputs[0];
        let rank = target.outlet_fact(inputs[0])?.rank();
        let axes = self.resolve_axes(rank)?.into_iter().sorted().rev();
        for axis in axes {
            wire = target.wire_node(format!("{prefix}.axis-{axis}"), AxisOp::Rm(axis), &[wire])?[0];
        }
        Ok(tvec!(wire))
    }
}
