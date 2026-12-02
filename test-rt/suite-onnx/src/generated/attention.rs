use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct CausalCache;

impl Test for CausalCache {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        let shape = &[1, 1, 2, 1];
        let zeros = Tensor::from_shape(shape, &[0.0f32, 0.0])?;
        super::check_with_opset(
            NodeProto {
                op_type: "Attention".into(),
                input: ["q", "k", "v", "", "past_k", "past_v"].map(String::from).into(),
                output: ["y", "present_k", "present_v"].map(String::from).into(),
                attribute: vec![super::int_attr("is_causal", 1)],
                ..Default::default()
            },
            vec![
                ("q", zeros.clone()),
                ("k", zeros.clone()),
                ("v", Tensor::from_shape(shape, &[2.0f32, 3.0])?),
                ("past_k", zeros),
                ("past_v", Tensor::from_shape(shape, &[0.0f32, 1.0])?),
            ],
            vec![],
            vec![
                Tensor::from_shape(shape, &[1.0f32, 1.5])?,
                Tensor::from_shape(&[1, 1, 4, 1], &[0.0f32; 4])?,
                Tensor::from_shape(&[1, 1, 4, 1], &[0.0f32, 1.0, 2.0, 3.0])?,
            ],
            runtime,
            approximation,
            24,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("causal_cache", CausalCache);
    suite
}
