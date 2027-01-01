use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Clone, Debug)]
enum MissingOutput {
    Dropout,
    MaxPool,
}

impl Test for MissingOutput {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TractResult<()> {
        let x = tensor3(&[[[1f32, 4., 2., 6., 3.]]]);
        let (op, attribute, expected) = match self {
            Self::Dropout => ("Dropout", vec![], x.clone()),
            Self::MaxPool => (
                "MaxPool",
                vec![AttributeProto {
                    name: "kernel_shape".into(),
                    r#type: 7,
                    ints: vec![2],
                    ..Default::default()
                }],
                tensor3(&[[[4f32, 4., 6., 6.]]]),
            ),
        };
        super::check(
            NodeProto {
                op_type: op.into(),
                input: vec!["x".into()],
                output: vec!["y".into(), String::new()],
                attribute,
                ..Default::default()
            },
            vec![("x", x)],
            vec![],
            vec![expected],
            runtime,
            approx,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("dropout_mask", MissingOutput::Dropout);
    suite.add_test("max_pool_indices", MissingOutput::MaxPool);
    suite
}
