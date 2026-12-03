use crate::context::cuda_context;
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, MAX_THREADS, get_cuda_view, launch_args, utils};
use cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

pub use tract_gpu::ops::reduce::Reducer;

fn cuda_reduce_is_supported_dt(reducer: &Reducer, dt: DatumType) -> bool {
    reducer.is_supported_dt(dt)
        || (matches!(reducer, Reducer::Sum | Reducer::Prod) && dt.is::<i64>())
        || (dt == DatumType::BF16 && reducer.is_supported_dt(DatumType::F16))
        || (reducer.is_arg() && matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16))
}

pub fn kernel_name(reducer: &Reducer, dt: DatumType, n_cols: usize) -> TractResult<String> {
    ensure!(
        cuda_reduce_is_supported_dt(reducer, dt),
        "Unsupported dt {dt:?} for cuda reduceop {:?}",
        reducer
    );
    let tname = DeviceTensor::tname(dt)?;
    if n_cols < 1024 {
        Ok(format!("reduce_{}_small_{tname}", reducer))
    } else {
        Ok(format!("reduce_{}_{tname}", reducer))
    }
}

pub fn cuda_reduce_launch(
    reducer: &Reducer,
    input: &DeviceTensor,
    axis: usize,
    output: &DeviceTensor,
) -> TractResult<()> {
    crate::with_cuda_stream(|stream| {
        ensure!(output.datum_type() == reducer.output_dt(input.datum_type()));
        ensure!(output.shape()[axis] == 1);

        let input_shape_nd3 = utils::reshape_to_rank_3(input.shape(), axis);
        let input_strides_nd3 = Tensor::natural_strides(&input_shape_nd3);
        let output_shape_nd3 = utils::reshape_to_rank_3(output.shape(), axis);
        let output_strides_nd3 = Tensor::natural_strides(&output_shape_nd3);

        let total = (input_shape_nd3[0] as u64) * (input_shape_nd3[2] as u64);

        let i_view = get_cuda_view(input);
        let o_view = get_cuda_view(output);

        let func = cuda_context().load_pipeline(
            LibraryName::NN,
            kernel_name(reducer, input.datum_type(), input_shape_nd3[1])?,
        )?;
        let mut launch_args = TractLaunchArgs::new(stream, &func);
        launch_args.push_view(&i_view);
        launch_args.push_view(&o_view);
        launch_args.push_slice_i32(&input_shape_nd3);
        launch_args.push_slice_i32(&input_strides_nd3);
        launch_args.push_slice_i32(&output_strides_nd3);

        let cfg = LaunchConfig {
            grid_dim: (total as u32, 1, 1),
            block_dim: if input_shape_nd3[1] < MAX_THREADS {
                (32, 1, 1)
            } else {
                (MAX_THREADS as _, 1, 1)
            },
            shared_mem_bytes: 0,
        };

        launch_args.launch(cfg)
    })
}

crate::register_cuda_op!(tract_core::ops::nn::Reduce, |source, node, op| {
    let dt = source.node_input_facts(node.id)?[0].datum_type;
    if let Ok(gpu_op) =
        tract_gpu::ops::reduce::GpuReduce::from_tract_core(op, "Cuda", cuda_reduce_launch)
        && cuda_reduce_is_supported_dt(&gpu_op.reducer, dt)
    {
        return Ok(Some(Box::new(gpu_op)));
    }
    Ok(None)
});

#[cfg(test)]
mod tests {

    use super::*;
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
        crate::with_cuda_stream(|stream| {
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
            let cuda_output_dt = unsafe {
                DeviceTensor::uninitialized_dt(reducer.output_dt(a.datum_type()), &o_shape)?
            };
            cuda_reduce_launch(&reducer, &a, axis, &cuda_output_dt)?;
            stream.synchronize()?;
            let cuda_output = cuda_output_dt;
            cpu_output
                .close_enough(&cuda_output.to_host()?.into_tensor(), Approximation::Approximate)
                .with_context(|| {
                    format!(
                        "A: {:?}, scale: {:?} Cpu: {:?}, Cuda: {:?}",
                        a.to_host().and_then(|it| it.dump(true)),
                        scale,
                        cpu_output.dump(true),
                        cuda_output.to_host().and_then(|it| it.dump(true))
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
        Ok(())
    }

    #[test]
    fn test_reduce_max() -> TractResult<()> {
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 2], 1, 1.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[4, 4], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[1, 10], 0, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[1, 10], 0, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 1], 1, -1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 1], 1, 1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 1, -1.0 / 100.0)?;
        test_case::<f16>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 2, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 1, 1.0 / 100.0)?;
        test_case::<f32>(Reducer::Max, TractReducer::Max, &[2, 2, 82, 38], 2, -1.0 / 100.0)?;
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
        Ok(())
    }

    fn arg_case<F: Datum + Copy>(shape: &[usize], axis: usize, values: &[F]) -> TractResult<()> {
        crate::with_cuda_stream(|stream| {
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
                cuda_reduce_launch(&reducer, &device, axis, &output)?;
                stream.synchronize()?;
                let found = output.to_host()?.into_tensor();
                ensure!(
                    found == expected,
                    "{reducer} over axis {axis} of {:?}: cuda {:?}, cpu {:?}",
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
                   .with_context(|| format!("Cpu: {:?}, Cuda: {:?}", reference.dump(true), out.dump(true)))
            }
            run(pb).map_err(|e| TestCaseError::Fail(format!("{:?}", e).into()))?;
        }

        #[test]
        fn reduce_prop_f16(pb in any::<ReduceProblem<f16>>()) {
            fn run(pb: ReduceProblem<f16>) -> TractResult<()> {
                let out = pb.run()?;
                let reference = pb.reference()?;

                out.close_enough(&reference, Approximation::Approximate)
                   .with_context(|| format!("Cpu: {:?}, Cuda: {:?}", reference.dump(true), out.dump(true)))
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
                .prop_flat_map(move |(op_ix, left, right)| {
                    let axis = left;
                    let shape_len = usize::min(left + right + 1, 4);
                    let shape = 1usize..10;
                    (Just(reducers[op_ix]), vec(shape, shape_len..=shape_len), Just(axis))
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
                Reducer::Any => TractReducer::Any.reduce(&[self.axis], &a)?,
                Reducer::All => TractReducer::All.reduce(&[self.axis], &a)?,
                Reducer::ArgMax(last) => TractReducer::ArgMax(last).reduce(&[self.axis], &a)?,
                Reducer::ArgMin(last) => TractReducer::ArgMin(last).reduce(&[self.axis], &a)?,
            };
            Ok(cpu_output)
        }

        pub fn run(&self) -> TractResult<Tensor> {
            crate::with_cuda_stream(|stream| {
                let a = Tensor::from_shape(self.shape.as_slice(), &self.input)?.into_device()?;
                let mut o_shape = a.shape().to_vec();
                o_shape[self.axis] = 1;
                let output = unsafe {
                    DeviceTensor::uninitialized_dt(self.op.output_dt(a.datum_type()), &o_shape)?
                };
                cuda_reduce_launch(&self.op, &a, self.axis, &output)?;
                stream.synchronize()?;
                Ok(output.to_host()?.into_tensor())
            })
        }
    }
}
