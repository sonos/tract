use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct SwishCase(Option<f32>);

impl Test for SwishCase {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        _: Approximation,
    ) -> TractResult<()> {
        let values = [-2.0f32, 0.0, 2.0];
        let alpha = self.0.unwrap_or(1.0) as f64;
        let expected = values.map(|v| (v as f64 / (1.0 + (-alpha * v as f64).exp())) as f32);
        let attribute = self
            .0
            .map(|f| AttributeProto {
                name: "alpha".into(),
                f,
                r#type: attribute_proto::AttributeType::Float as i32,
                ..Default::default()
            })
            .into_iter()
            .collect();
        super::check_with_opset(
            NodeProto {
                op_type: "Swish".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                attribute,
                ..Default::default()
            },
            vec![("x", Tensor::from_shape(&[3], &values)?)],
            vec![],
            vec![Tensor::from_shape(&[3], &expected)?],
            runtime,
            Approximation::Custom(1e-6, 1e-6, 0.0),
            24,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    for (name, alpha) in [
        ("omitted_alpha", None),
        ("zero", Some(0.0)),
        ("negative", Some(-1.0)),
        ("positive", Some(2.0)),
    ] {
        suite.add_test(name, SwishCase(alpha));
    }
    suite
}
