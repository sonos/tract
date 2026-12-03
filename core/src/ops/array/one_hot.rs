use tract_data::itertools::Itertools;

use crate::internal::*;

#[derive(Debug, PartialEq, Eq, Clone, Hash)]
pub struct OneHot {
    pub axis: usize,
    pub dim: usize,
    pub off: Arc<Tensor>,
    pub on: Arc<Tensor>,
}

impl Op for OneHot {
    fn name(&self) -> StaticName {
        "Onehot".into()
    }

    op_as_typed_op!();
}

impl TypedOp for OneHot {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(
            self.on.datum_type() == self.off.datum_type()
                && self.on.rank() == 0
                && self.off.rank() == 0,
            "OneHot expects on and off to be scalars of one datum type, got {:?} and {:?}",
            self.on,
            self.off
        );
        let mut shape = inputs[0].shape.to_tvec();
        shape.insert(self.axis, self.dim.to_dim());
        Ok(tvec!(self.off.datum_type().fact(&*shape)))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        let axes = (0..inputs[0].rank())
            .zip('a'..)
            .map(|(i, repr)| {
                Axis::new(repr, inputs.len(), outputs.len())
                    .input(0, i)
                    .output(0, i + (i >= self.axis) as usize)
            })
            .chain(std::iter::once(
                Axis::new('Z', inputs.len(), outputs.len()).output(0, self.axis),
            ))
            .collect_vec();
        AxesMapping::new(inputs.len(), outputs.len(), axes)
    }

    as_op!();
}

impl EvalOp for OneHot {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut shape: TVec<usize> = input.shape().into();
        shape.insert(self.axis, self.dim);
        unsafe {
            let mut output = self.off.broadcast_scalar_to_shape(&shape)?;
            dispatch_datum_by_size!(Self::eval_t(self.off.datum_type())(
                self,
                &input,
                &mut output
            ))?;
            Ok(tvec!(output.into_tvalue()))
        }
    }
}

impl OneHot {
    unsafe fn eval_t<T: Datum + Clone>(
        &self,
        input: &Tensor,
        output: &mut Tensor,
    ) -> TractResult<()> {
        let on_plain = self.on.try_as_plain_ram()?;
        let on = unsafe { on_plain.to_scalar_unchecked::<T>() };
        let mut shape: TVec<usize> = input.shape().into();
        shape.insert(self.axis, self.dim);
        let mut output_plain = output.try_as_plain_ram_mut()?;
        let mut array = unsafe { output_plain.to_array_view_mut_unchecked::<T>() };
        let input = input.cast_to::<i64>()?;
        let input = input.to_plain_array_view::<i64>()?;
        for icoord in tract_ndarray::indices_of(&input) {
            use tract_ndarray::Dimension;
            let mut ocoord: Vec<usize> = icoord.slice().into();
            let coord = input[&icoord];
            let coord = if coord < 0 { coord + self.dim as i64 } else { coord };
            if coord < 0 || coord as usize >= self.dim {
                continue;
            }
            ocoord.insert(self.axis, coord as usize);
            array[&*ocoord] = on.clone();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_range_indices_stay_off() -> TractResult<()> {
        let op = OneHot { axis: 1, dim: 3, off: rctensor0(0i32), on: rctensor0(1i32) };
        let input = tensor1(&[0i64, 2, -1, -3, 3, -4, 7, i64::MAX, i64::MIN]);
        let output = op.eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue()))?;
        let expected = tensor2(&[
            [1i32, 0, 0],
            [0, 0, 1],
            [0, 0, 1],
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ]);
        assert_eq!(&*output[0], &expected);
        Ok(())
    }
}
