use infra::Test;
use infra::TestResult;
use infra::TestSuite;
use proptest::collection::vec;
use proptest::prelude::*;
use tract_core::internal::*;
use tract_core::ndarray::ArrayD;
use tract_core::num_traits::Float;
use tract_core::ops::logic::Iff;
use tract_core::ops::math::is_nan;

use crate::tensor;

/// `Iff(IsNan(x), fill, x)`, the guard exporters put after an attention softmax whose rows may
/// be fully masked.
#[derive(Debug, Clone)]
pub struct NanReplaceProblem<F>
where
    F: Datum + Float,
{
    input: ArrayD<F>,
    fill: F,
}

impl<F> Arbitrary for NanReplaceProblem<F>
where
    F: Datum + Float,
{
    type Parameters = ();
    type Strategy = BoxedStrategy<NanReplaceProblem<F>>;

    fn arbitrary_with(_params: Self::Parameters) -> Self::Strategy {
        (0usize..5)
            .prop_flat_map(|rank| vec(1usize..10, rank..=rank))
            .prop_flat_map(|shape| {
                let len = shape.iter().product::<usize>();
                (tensor::<F>(&shape), vec(any::<bool>(), len..=len), -3i8..=3)
            })
            .prop_map(|(mut input, nans, fill)| {
                input.iter_mut().zip(nans).filter(|(_, nan)| *nan).for_each(|(x, _)| *x = F::nan());
                Self { input, fill: F::from(fill).unwrap() }
            })
            .boxed()
    }
}

impl<F> NanReplaceProblem<F>
where
    F: Datum + Float,
{
    fn tract(&self) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let input = self.input.clone().into_tensor();
        let input = model.add_source("input", TypedFact::shape_and_dt_of(&input))?;
        let nan = model.wire_node("is_nan", is_nan(), &[input])?[0];
        let fill =
            model.add_const("fill", tensor0(self.fill).broadcast_into_rank(self.input.ndim())?)?;
        let output = model.wire_node("nan_replace", Iff, &[nan, fill, input])?;
        model.select_output_outlets(&output)?;
        model.into_decluttered()
    }

    fn reference(&self) -> ArrayD<F> {
        self.input.mapv(|x| if x.is_nan() { self.fill } else { x })
    }
}

impl<F> Test for NanReplaceProblem<F>
where
    F: Datum + Float,
{
    fn run_with_approx(
        &self,
        id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TestResult {
        let reference = self.reference().into_tensor();
        let mut model = self.tract()?;
        model.properties.insert("tract-rt-test.id".to_string(), rctensor0(id.to_string()));
        let mut output = runtime.prepare(model)?.run(tvec!(self.input.clone().into_tvalue()))?;
        output.remove(0).into_tensor().close_enough(&reference, approx)
    }
}

pub fn suite() -> TractResult<TestSuite> {
    let mut suite = TestSuite::default();
    suite.add_arbitrary::<NanReplaceProblem<f32>>("proptest_f32", ());
    suite.add_arbitrary::<NanReplaceProblem<f16>>("proptest_f16", ());
    let row = |n: usize| -> ArrayD<f32> {
        ArrayD::from_shape_fn(vec![2, n], |ix| if ix[1] % 3 == 0 { f32::NAN } else { ix[1] as f32 })
    };
    suite.add_test("long_rows", NanReplaceProblem { input: row(5000), fill: 0.0f32 });
    suite.add_test(
        "all_nan",
        NanReplaceProblem { input: ArrayD::from_elem(vec![4, 7], f32::NAN), fill: -1.0f32 },
    );
    Ok(suite)
}
