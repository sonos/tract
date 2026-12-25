use crate::internal::*;
use crate::ops::cast::Cast;
use crate::ops::nn::{Reduce, Reducer};
use tract_linalg::multithread::par_chunks_mut;
use tract_num_traits::AsPrimitive;

/// Sums i8 or u8 values as i32 over the consecutive `axes`, which are kept with an extent of one.
///
/// Codegen form of a [`Cast`] to i32 followed by a [`Reduce`] sum, without the i32 copy of the
/// input.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct OptByteSum {
    pub axes: TVec<usize>,
}

impl OptByteSum {
    /// Replaces the sum `op` at `node` if it reads i8 or u8 values cast to i32.
    pub(super) fn fuse(
        op: &Reduce,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(op.reducer == Reducer::Sum);
        rule_if!(!op.axes.is_empty());
        rule_if!(op.axes.windows(2).all(|w| w[0] + 1 == w[1]));
        let cast = model.node(node.inputs[0].node);
        rule_if!(cast.op_as::<Cast>().is_some_and(|c| c.to == i32::datum_type()));
        let dt = model.outlet_fact(cast.inputs[0])?.datum_type;
        rule_if!(dt == i8::datum_type() || dt == u8::datum_type());
        TypedModelPatch::replace_single_op(
            model,
            node,
            &cast.inputs,
            OptByteSum { axes: op.axes.clone() },
        )
        .map(Some)
    }

    fn sum<T: Datum + Copy + AsPrimitive<i32> + AsPrimitive<i16>>(
        &self,
        input: &Tensor,
    ) -> TractResult<Tensor> {
        let (first, last) = (self.axes[0], self.axes[self.axes.len() - 1]);
        let mut shape: TVec<usize> = input.shape().into();
        let k: usize = shape[first..=last].iter().product();
        let inner: usize = shape[last + 1..].iter().product();
        shape[first..=last].fill(1);
        let mut output = Tensor::zero::<i32>(&shape)?;
        if input.len() == 0 {
            return Ok(output);
        }
        let input = input.try_as_plain_ram()?.as_slice::<T>()?;
        par_chunks_mut(
            output.try_as_plain_ram_mut()?.as_slice_mut::<i32>()?,
            inner,
            input.len(),
            |first, output| {
                let blocks = input[first * k * inner..].chunks_exact(k * inner);
                for (sums, block) in output.chunks_exact_mut(inner).zip(blocks) {
                    if let [sum] = sums {
                        *sum = block.iter().map(|v| AsPrimitive::<i32>::as_(*v)).sum();
                    } else {
                        add_columns(sums, block);
                    }
                }
                Ok(())
            },
        )?;
        Ok(output)
    }
}

/// Adds to `sums` the columns of `block`, whose rows have as many values.
fn add_columns<T: Copy + AsPrimitive<i16>>(sums: &mut [i32], block: &[T]) {
    const LANES: usize = 16;
    // An i16 holds the sum of 128 values of 8 bits.
    for rows in block.chunks(128 * sums.len()) {
        let columns = sums.len();
        for (strip, sums) in sums.chunks_mut(LANES).enumerate() {
            let mut lanes = [0i16; LANES];
            for row in (strip * LANES..rows.len()).step_by(columns) {
                // The lanes past the last column add up values of the next row, that no one reads.
                match rows[row..].first_chunk::<LANES>() {
                    Some(row) => lanes.iter_mut().zip(row).for_each(|(sum, v)| *sum += v.as_()),
                    None => lanes.iter_mut().zip(&rows[row..]).for_each(|(sum, v)| *sum += v.as_()),
                }
            }
            sums.iter_mut().zip(lanes).for_each(|(sum, lane)| *sum += lane as i32);
        }
    }
}

impl Op for OptByteSum {
    fn name(&self) -> StaticName {
        "OptByteSum".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axes: {:?}", self.axes)])
    }

    op_as_typed_op!();
}

impl EvalOp for OptByteSum {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let output = match input.datum_type() {
            DatumType::I8 => self.sum::<i8>(&input)?,
            DatumType::U8 => self.sum::<u8>(&input)?,
            dt => bail!("Expected i8 or u8 values, got {dt:?}"),
        };
        Ok(tvec!(output.into()))
    }
}

impl TypedOp for OptByteSum {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut shape = inputs[0].shape.to_tvec();
        self.axes.iter().for_each(|&axis| shape[axis] = 1.to_dim());
        Ok(tvec!(i32::fact(shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        Ok(tvec!((Cost::FMA(i32::datum_type()), inputs[0].shape.volume())))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cast::cast;

    fn check(input: &Tensor, axes: &[usize]) -> TractResult<()> {
        let mut model = TypedModel::default();
        let symbol = |axis| model.symbols.sym(&format!("D{axis}")).to_dim();
        let shape: TVec<TDim> = (0..input.rank()).map(symbol).collect();
        let source = model.add_source("x", input.datum_type().fact(shape))?;
        let wide = model.wire_node("cast", cast(i32::datum_type()), &[source])?;
        let sum = model.wire_node("sum", Reduce::new(axes.into(), Reducer::Sum), &wide)?;
        model.select_output_outlets(&sum)?;
        let expected = Reducer::Sum.reduce(axes, &*input.cast_to::<i32>()?)?;
        let model = model.into_optimized()?;
        ensure!(model.nodes.iter().any(|n| n.op_is::<OptByteSum>()), "Not fused over {axes:?}");
        let found = model.into_runnable()?.run(tvec!(input.clone().into()))?;
        ensure!(*found[0] == expected, "Over {axes:?} of {input:?}");
        Ok(())
    }

    #[test]
    fn sums_bytes_as_the_cast_and_the_reduce() -> TractResult<()> {
        let shape = [3, 5, 130, 7];
        let len = shape.iter().product::<usize>();
        let bytes: Vec<u8> = (0..len).map(|i| if i % 3 == 0 { 255 } else { i as u8 }).collect();
        let signed: Vec<i8> = bytes.iter().map(|b| *b as i8).collect();
        for input in [
            Tensor::from_shape(&shape, &bytes)?,
            Tensor::from_shape(&shape, &signed)?,
            Tensor::from_shape(&shape, &vec![u8::MAX; len])?,
            Tensor::from_shape(&shape, &vec![i8::MIN; len])?,
        ] {
            for axes in [&[3][..], &[2], &[0], &[1, 2], &[2, 3], &[0, 1, 2, 3]] {
                check(&input, axes)?;
            }
        }
        for shape in [[3, 0, 7], [0, 5, 7], [3, 5, 0]] {
            check(&Tensor::zero::<u8>(&shape)?, &[1])?;
        }
        Ok(())
    }
}
