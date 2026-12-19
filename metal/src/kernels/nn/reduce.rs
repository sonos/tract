use crate::LibraryName;
use crate::encoder::EncoderExt;
use crate::kernels::is_metal_bf16;
use crate::kernels::utils;
use crate::mtl::MTLSize;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

pub use tract_gpu::ops::reduce::Reducer;

/// Name of the `reduce_nd3` kernel for `reducer` over `dt`. `large` selects the variant indexing
/// with 64-bit arithmetic, required once a tensor holds more than `u32::MAX` elements.
fn metal_reduce_is_supported_dt(reducer: &Reducer, dt: DatumType) -> bool {
    reducer.is_supported_dt(dt)
        || (reducer.is_arg() && (dt.is::<f32>() || dt.is::<f16>()))
        || (!reducer.is_logic() && is_metal_bf16(dt))
}

pub fn kernel_name(reducer: &Reducer, dt: DatumType, large: bool) -> TractResult<String> {
    ensure!(
        metal_reduce_is_supported_dt(reducer, dt),
        "Unsupported dt {dt:?} for metal reduceop {reducer:?}",
    );
    let tname = DeviceTensor::tname(dt)?;
    let suffix = if large { "_large" } else { "" };
    Ok(format!("nn_ops::reduce_{}_nd3_{tname}{suffix}", reducer))
}

/// Threads per threadgroup for a reduction over `shape[1]` of a rank-3 `[outer, K, inner]` view.
///
/// One threadgroup handles one output element, so a shape with few output elements leaves most of
/// the GPU idle unless the threadgroup itself is widened. Only contiguous reductions benefit: with
/// `inner > 1` the added lanes land `inner` elements apart and lose locality.
fn threadgroup_width(shape_nd3: &[usize], max_threads: usize) -> usize {
    let reduce_dim = shape_nd3[1];
    if shape_nd3[2] != 1 || reduce_dim <= 512 {
        return usize::min(32, reduce_dim);
    }
    reduce_dim.div_ceil(4).next_multiple_of(32).min(1024).min(max_threads)
}

pub fn metal_reduce_launch(
    reducer: &Reducer,
    input: &DeviceTensor,
    axis: usize,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_metal_stream(|stream| {
        stream.retain_tensor(input);
        stream.retain_tensor(output);

        ensure!(output.datum_type() == reducer.output_dt(input.datum_type()));
        ensure!(output.shape()[axis] == 1);

        let input_shape_nd3 = utils::reshape_to_rank_3(input.shape(), axis);
        let input_strides_nd3 = Tensor::natural_strides(&input_shape_nd3);
        let output_shape_nd3 = utils::reshape_to_rank_3(output.shape(), axis);
        let output_strides_nd3 = Tensor::natural_strides(&output_shape_nd3);

        let large = input.shape().iter().product::<usize>() > u32::MAX as usize;
        let pipeline = stream
            .load_pipeline(LibraryName::NNOps, &kernel_name(reducer, input.datum_type(), large)?)?;

        let command_buffer = stream.command_buffer();
        command_buffer.encode(|encoder| {
            encoder.set_compute_pipeline_state(&pipeline);
            encoder.set_metal_tensor(0, input, crate::mtl::MTLResourceUsage::Read);
            encoder.set_metal_tensor(1, output, crate::mtl::MTLResourceUsage::Write);
            encoder.set_slice(2, &input_shape_nd3);
            encoder.set_slice(3, &input_strides_nd3);
            encoder.set_slice(4, &output_strides_nd3);

            let grid_size = utils::build_metal_size_for_shape(&output_shape_nd3);
            let width = threadgroup_width(
                &input_shape_nd3,
                pipeline.max_total_threads_per_threadgroup() as usize,
            );
            let group_size = MTLSize { width: width as _, height: 1, depth: 1 };
            encoder.dispatch_thread_groups(grid_size, group_size);
        });
        Ok(())
    })
}

crate::register_metal_op!(tract_core::ops::nn::Reduce, |source, node, op| {
    let dt = source.node_input_facts(node.id)?[0].datum_type;
    if let Ok(gpu_op) =
        tract_gpu::ops::reduce::GpuReduce::from_tract_core(op, "Metal", metal_reduce_launch)
    {
        rule_if!(metal_reduce_is_supported_dt(&gpu_op.reducer, dt));
        return Ok(Some(Box::new(gpu_op)));
    }
    Ok(None)
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::with_borrowed_metal_stream;
    use derive_new::new;
    use num_traits::AsPrimitive;
    use num_traits::Float;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use tract_core::internal::Tensor;
    use tract_core::ops::nn::Reducer as TractReducer;
    use tract_core::tract_data::itertools::Itertools;
    use tract_gpu::tensor::IntoDevice;

    fn test_case<F>(
        reducer: Reducer,
        tract_reducer: TractReducer,
        shape: &[usize],
        axis: usize,
        scale: f32,
    ) -> TractResult<()>
    where
        F: Float + Datum,
        usize: AsPrimitive<f32>,
        f32: AsPrimitive<F>,
    {
        with_borrowed_metal_stream(|stream| {
            let len = shape.iter().product::<usize>();

            let a = Tensor::from_shape(
                shape,
                &(0..len)
                    .map(|f| -> F {
                        let v: f32 = f.as_();
                        (v * scale).as_()
                    })
                    .collect::<Vec<_>>(),
            )?
            .into_device()?;

            let cpu_output = tract_reducer.reduce(&[axis], &a.to_host()?.into_tensor())?;
            let mut o_shape = a.shape().to_vec();
            o_shape[axis] = 1;
            let output = unsafe {
                DeviceTensor::uninitialized_dt(reducer.output_dt(a.datum_type()), &o_shape)?
            };
            metal_reduce_launch(&reducer, &a, axis, &output)?;
            stream.wait_until_completed()?;
            let metal_output = output;
            cpu_output
                .close_enough(&metal_output.to_host()?.into_tensor(), Approximation::Approximate)
                .with_context(|| {
                    format!(
                        "A: {:?}, scale: {:?} Cpu: {:?}, Metal: {:?}",
                        a.to_host().and_then(|it| it.dump(true)),
                        scale,
                        cpu_output.dump(true),
                        metal_output.to_host().and_then(|it| it.dump(true))
                    )
                })?;
            Ok(())
        })
    }

    #[test]
    fn test_reduce_mean() -> TractResult<()> {
        test_case::<f32>(Reducer::Mean, TractReducer::Mean, &[4, 4], 1, 1.0)?;
        test_case::<f16>(Reducer::Mean, TractReducer::Mean, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Mean, TractReducer::Mean, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Mean, TractReducer::Mean, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        // The f16 sum (~524k) is far past f16 range, the mean (~128) is not.
        test_case::<f16>(Reducer::Mean, TractReducer::Mean, &[1, 4096], 1, 1.0 / 16.0)?;
        Ok(())
    }

    #[test]
    fn test_reduce_mean_of_squares() -> TractResult<()> {
        test_case::<f32>(Reducer::MeanOfSquares, TractReducer::MeanOfSquares, &[4, 4], 1, 1.0)?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[4, 4],
            1,
            1.0 / 100.0,
        )?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[1, 10],
            0,
            1.0 / 100.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[1, 10],
            0,
            1.0 / 100.0,
        )?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 1],
            1,
            1.0 / 100.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 1],
            1,
            1.0 / 100.0,
        )?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 2, 82, 38],
            1,
            1.0 / 100.0,
        )?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 2, 82, 38],
            2,
            1.0 / 100.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 2, 82, 38],
            1,
            1.0 / 100.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 2, 82, 38],
            2,
            1.0 / 100.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[3, 4096],
            1,
            1.0 / 10000.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[3, 1029],
            1,
            1.0 / 10000.0,
        )?;
        test_case::<f16>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[3, 4096],
            1,
            1.0 / 100000.0,
        )?;
        test_case::<f32>(
            Reducer::MeanOfSquares,
            TractReducer::MeanOfSquares,
            &[2, 1024, 3],
            1,
            1.0 / 10000.0,
        )?;
        Ok(())
    }

    #[test]
    fn test_reduce_sum() -> TractResult<()> {
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[4, 4], 1, 1.0)?;
        test_case::<f16>(Reducer::Sum, TractReducer::Sum, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Sum, TractReducer::Sum, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Sum, TractReducer::Sum, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Sum, TractReducer::Sum, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Sum, TractReducer::Sum, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[3, 4096], 1, 1.0 / 10000.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[3, 1029], 1, 1.0 / 10000.0)?;
        test_case::<f32>(Reducer::Sum, TractReducer::Sum, &[2, 1024, 3], 1, 1.0 / 10000.0)?;
        Ok(())
    }

    #[test]
    fn test_reduce_prod() -> TractResult<()> {
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[4, 4], 1, 1.0)?;
        test_case::<f16>(Reducer::Prod, TractReducer::Prod, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Prod, TractReducer::Prod, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Prod, TractReducer::Prod, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Prod, TractReducer::Prod, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Prod, TractReducer::Prod, &[2, 2, 82, 38], 2, 1.0 / 100000.0)?;
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[2, 2, 82, 38], 2, 1.0 / 1000.0)?;
        test_case::<f32>(Reducer::Prod, TractReducer::Prod, &[3, 1029], 1, 1.0 / 1000000.0)?;
        Ok(())
    }

    #[test]
    fn test_reduce_max() -> TractResult<()> {
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[4, 4], 1, 1.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[1, 10], 0, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 1], 1, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 1, -1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 2, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[3, 4096], 1, 1.0 / 10000.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[3, 1029], 1, -1.0 / 10000.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[3, 4096], 1, 1.0 / 100000.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 1024, 3], 1, 1.0 / 10000.0)?;
        Ok(())
    }

    #[test]
    fn test_reduce_min() -> TractResult<()> {
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[4, 4], 1, 1.0)?;
        test_case::<f16>(Reducer::Min, TractReducer::Min, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Min, TractReducer::Min, &[1, 10], 0, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Min, TractReducer::Min, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Min, TractReducer::Min, &[2, 2, 82, 38], 1, -1.0 / 100.0)?;
        test_case::<f16>(Reducer::Min, TractReducer::Min, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[2, 2, 82, 38], 1, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[3, 4096], 1, 1.0 / 10000.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[3, 1029], 1, -1.0 / 10000.0)?;
        test_case::<f32>(Reducer::Min, TractReducer::Min, &[2, 1024, 3], 1, 1.0 / 10000.0)?;
        Ok(())
    }

    fn arg_case<F: Datum + Copy>(shape: &[usize], axis: usize, values: &[F]) -> TractResult<()> {
        with_borrowed_metal_stream(|stream| {
            let input = Tensor::from_shape(shape, values)?;
            let device = input.clone().into_device()?;
            let mut o_shape = shape.to_vec();
            o_shape[axis] = 1;
            for reducer in Reducer::ARG {
                let expected = match reducer {
                    Reducer::ArgMax(last) => TractReducer::ArgMax(last),
                    Reducer::ArgMin(last) => TractReducer::ArgMin(last),
                    _ => unreachable!(),
                }
                .reduce(&[axis], &input)?;
                let output =
                    unsafe { DeviceTensor::uninitialized_dt(i64::datum_type(), &o_shape)? };
                metal_reduce_launch(&reducer, &device, axis, &output)?;
                stream.wait_until_completed()?;
                let found = output.to_host()?.into_tensor();
                ensure!(
                    found == expected,
                    "{reducer} over axis {axis} of {:?}: metal {:?}, cpu {:?}",
                    input.dump(true),
                    found.dump(true),
                    expected.dump(true)
                );
            }
            Ok(())
        })
    }

    #[test]
    fn test_reduce_arg_ties_and_specials() -> TractResult<()> {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        for values in [
            vec![3.0, 1.0, 1.0, 3.0, 2.0, 1.0],
            vec![2.0f32; 6],
            vec![nan, 1.0, nan, -1.0, nan, 1.0],
            vec![nan; 6],
            vec![inf, inf, -inf, -inf, inf, -inf],
            vec![f32::MAX, f32::MIN, f32::MAX, nan, f32::MIN, 0.0],
        ] {
            arg_case::<f32>(&[6], 0, &values)?;
            arg_case::<f32>(&[2, 3], 1, &values)?;
            arg_case::<f32>(&[2, 3], 0, &values)?;
            let halves = values.iter().map(|v| f16::from_f32(*v)).collect_vec();
            arg_case::<f16>(&[3, 2], 0, &halves)?;
        }
        let halves = [f16::MAX, f16::MIN, f16::INFINITY, f16::MAX, f16::NAN, f16::MIN];
        arg_case::<f16>(&[6], 0, &halves)?;
        Ok(())
    }

    #[test]
    fn test_reduce_arg_long_rows() -> TractResult<()> {
        for (len, at) in [(1000usize, 999usize), (2048, 7), (5000, 2500), (40000, 39999)] {
            let mut values = (0..len).map(|i| ((i * 7919) % 97) as f32).collect_vec();
            values[at] = -1.0;
            values[len - 1 - at] = 200.0;
            arg_case::<f32>(&[1, len], 1, &values)?;
            arg_case::<f32>(&[len, 1], 0, &values)?;
            let halves = values.iter().map(|v| f16::from_f32(*v)).collect_vec();
            arg_case::<f16>(&[2, len / 2], 1, &halves)?;
        }
        Ok(())
    }

    proptest::proptest! {
        #[test]
        fn reduce_prop_f32(pb in any::<ReduceProblem<f32>>()) {
            fn run(pb: ReduceProblem<f32>) -> TractResult<()> {
                let out = pb.run()?;
                let reference = pb.reference()?;

                out.close_enough(&reference, Approximation::Approximate)
                   .with_context(|| format!("Cpu: {:?}, Metal: {:?}", reference.dump(true), out.dump(true)))
            }
            run(pb).map_err(|e| TestCaseError::Fail(format!("{:?}", e).into()))?;
        }

        #[test]
        fn reduce_prop_f16(pb in any::<ReduceProblem<f16>>()) {
            fn run(pb: ReduceProblem<f16>) -> TractResult<()> {
                let out = pb.run()?;
                let reference = pb.reference()?;

                out.close_enough(&reference, Approximation::Approximate)
                   .with_context(|| format!("Cpu: {:?}, Metal: {:?}", reference.dump(true), out.dump(true)))
            }

            run(pb).map_err(|e| TestCaseError::Fail(format!("{:?}", e).into()))?;
        }
    }

    #[derive(Debug, new)]
    pub struct ReduceProblem<F: Datum + Float>
    where
        F: Datum + Float,
        usize: AsPrimitive<F>,
    {
        pub op: Reducer,
        pub shape: Vec<usize>,
        pub axis: usize,
        pub input: Vec<F>,
    }

    impl<F> Arbitrary for ReduceProblem<F>
    where
        F: Datum + Float,
        usize: AsPrimitive<F>,
    {
        type Parameters = ();
        type Strategy = BoxedStrategy<Self>;

        fn arbitrary_with(_: ()) -> Self::Strategy {
            let reducers = Reducer::ALL
                .into_iter()
                .chain(Reducer::ARG)
                .filter(|r| !r.is_logic())
                .collect_vec();
            (0..reducers.len(), 0usize..3, 0usize..3)
                .prop_flat_map(move |(op_idx, left, right)| {
                    let axis = left;
                    let shape_len = usize::min(left + right + 1, 4);
                    let shape = 1usize..10;
                    let op = reducers[op_idx];
                    (Just(op), vec(shape, shape_len..=shape_len), Just(axis))
                })
                .prop_map(|(op, shape, axis)| {
                    let input = (0..shape.iter().product::<usize>())
                        .map(|f| f.as_() / 1000.as_())
                        .collect::<Vec<_>>();
                    Self { op, shape, axis, input }
                })
                .boxed()
        }
    }

    impl<F> ReduceProblem<F>
    where
        F: Datum + Float + std::ops::AddAssign,
        usize: AsPrimitive<F>,
    {
        pub fn reference(&self) -> TractResult<Tensor> {
            let a = Tensor::from_shape(self.shape.as_slice(), &self.input)?;
            let cpu_output = match self.op {
                Reducer::Sum => TractReducer::Sum.reduce(&[self.axis], &a)?,
                Reducer::Prod => TractReducer::Prod.reduce(&[self.axis], &a)?,
                Reducer::Mean => TractReducer::Mean.reduce(&[self.axis], &a)?,
                Reducer::MeanOfSquares => TractReducer::MeanOfSquares.reduce(&[self.axis], &a)?,
                Reducer::Min => TractReducer::Min.reduce(&[self.axis], &a)?,
                Reducer::Max => TractReducer::Max.reduce(&[self.axis], &a)?,
                Reducer::ArgMax(last) => TractReducer::ArgMax(last).reduce(&[self.axis], &a)?,
                Reducer::ArgMin(last) => TractReducer::ArgMin(last).reduce(&[self.axis], &a)?,
                _ => unreachable!(),
            };
            Ok(cpu_output)
        }

        pub fn run(&self) -> TractResult<Tensor> {
            with_borrowed_metal_stream(|stream| {
                let a = Tensor::from_shape(self.shape.as_slice(), &self.input)?.into_device()?;
                let mut o_shape = a.shape().to_vec();
                o_shape[self.axis] = 1;
                let output = unsafe {
                    DeviceTensor::uninitialized_dt(self.op.output_dt(a.datum_type()), &o_shape)?
                };
                metal_reduce_launch(&self.op, &a, self.axis, &output)?;
                stream.wait_until_completed()?;
                Ok(output.to_host()?.into_tensor())
            })
        }
    }
}
