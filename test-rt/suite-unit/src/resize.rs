use infra::Test;
use infra::TestResult;
use infra::TestSuite;
use proptest::collection::vec;
use proptest::prelude::*;
use tract_core::internal::*;
use tract_core::ndarray::ArrayD;
use tract_core::num_traits::Float;
use tract_core::ops::cast::cast;
use tract_core::ops::nn::CoordTransformer;
use tract_core::ops::nn::Interpolator;
use tract_core::ops::nn::Nearest;
use tract_core::ops::nn::Resize;

use crate::tensor;

#[derive(Debug, Clone)]
pub struct ResizeHwProblem<F>
where
    F: Datum + Float,
{
    input: ArrayD<F>,
    sizes: [usize; 2],
    coord_transformer: CoordTransformer,
    interpolator: Interpolator,
}

impl<F> Arbitrary for ResizeHwProblem<F>
where
    F: Datum + Float,
{
    type Parameters = ();
    type Strategy = BoxedStrategy<ResizeHwProblem<F>>;

    fn arbitrary_with(_params: Self::Parameters) -> Self::Strategy {
        (
            vec(1usize..4, 2..=2),
            (1usize..12, 1usize..12),
            (1usize..16, 1usize..16),
            prop_oneof![
                Just(CoordTransformer::HalfPixel),
                Just(CoordTransformer::AlignCorners),
                Just(CoordTransformer::Asymmetric),
                Just(CoordTransformer::PytorchHalfPixel),
            ],
            prop_oneof![Just(Interpolator::Linear), Just(Interpolator::Nearest)],
        )
            .prop_flat_map(|(lead, (h, w), (ho, wo), coord_transformer, interpolator)| {
                let mut shape = lead;
                shape.extend([h, w]);
                tensor::<F>(&shape).prop_map(move |input| Self {
                    input,
                    sizes: [ho, wo],
                    coord_transformer: coord_transformer.clone(),
                    interpolator: interpolator.clone(),
                })
            })
            .boxed()
    }
}

impl<F> ResizeHwProblem<F>
where
    F: Datum + Float,
{
    fn resize(&self) -> Resize {
        Resize {
            coord_transformer: self.coord_transformer.clone(),
            interpolator: self.interpolator.clone(),
            nearest: Nearest::Floor,
            optional_scales_input: None,
            optional_sizes_input: Some(1),
        }
    }

    fn wire(
        &self,
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        sizes: [usize; 4],
    ) -> TractResult<OutletId> {
        let sizes = model.add_const(format!("sizes_{name}"), tensor1(&sizes.map(|s| s as i64)))?;
        Ok(model.wire_node(format!("resize_{name}"), self.resize(), &[input, sizes])?[0])
    }

    fn fused(&self) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let input = self.input.clone().into_tensor();
        let input = model.add_source("input", TypedFact::shape_and_dt_of(&input))?;
        let d = self.input.shape();
        let out =
            self.wire(&mut model, "fused", input, [d[0], d[1], self.sizes[0], self.sizes[1]])?;
        model.select_output_outlets(&[out])?;
        model.into_decluttered()
    }

    /// Height then width as two separate ops, which the fused path declines, computed in F32.
    fn per_axis(&self) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let input = self.input.clone().into_tensor();
        let input = model.add_source("input", TypedFact::shape_and_dt_of(&input))?;
        let d = self.input.shape();
        let wide = model.wire_node("wide", cast(f32::datum_type()), &[input])?[0];
        let rows = self.wire(&mut model, "rows", wide, [d[0], d[1], self.sizes[0], d[3]])?;
        let both =
            self.wire(&mut model, "cols", rows, [d[0], d[1], self.sizes[0], self.sizes[1]])?;
        let out = model.wire_node("narrow", cast(F::datum_type()), &[both])?[0];
        model.select_output_outlets(&[out])?;
        Ok(model)
    }
}

impl<F> Test for ResizeHwProblem<F>
where
    F: Datum + Float,
{
    fn run_with_approx(
        &self,
        id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TestResult {
        let input = tvec!(self.input.clone().into_tvalue());
        let reference =
            self.per_axis()?.into_runnable()?.run(input.clone())?.remove(0).into_tensor();
        let mut model = self.fused()?;
        model.properties.insert("tract-rt-test.id".to_string(), rctensor0(id.to_string()));
        let output = runtime.prepare(model)?.run(input)?.remove(0).into_tensor();
        if F::datum_type() == DatumType::F16 {
            output.close_enough(&reference, Approximation::VeryApproximate)
        } else {
            output.close_enough(&reference, approx)
        }
    }
}

pub fn suite() -> TractResult<TestSuite> {
    let mut suite = TestSuite::default();
    suite.add_arbitrary::<ResizeHwProblem<f32>>("proptest_f32", ());
    suite.add_arbitrary::<ResizeHwProblem<f16>>("proptest_f16", ());
    Ok(suite)
}
