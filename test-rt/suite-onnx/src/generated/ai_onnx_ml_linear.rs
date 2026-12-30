use infra::{Test, TestSuite};
use tract_hir::internal::*;
use tract_onnx::pb::attribute_proto::AttributeType;
use tract_onnx::pb::{AttributeProto, NodeProto};

#[derive(Debug, Clone)]
struct LinearModel {
    classifier: bool,
    batched: bool,
}

impl Test for LinearModel {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        let (input, scores) = if self.batched {
            (tensor2(&[[1f32, 2.], [3., 1.]]), tensor2(&[[0f32, 2., 1.], [2., 1., -1.]]))
        } else {
            (tensor1(&[1f32, 2.]), tensor2(&[[0f32, 2., 1.]]))
        };
        let mut attributes = vec![
            AttributeProto {
                name: "coefficients".into(),
                r#type: AttributeType::Floats as i32,
                floats: vec![1., 0., 0., 1., -1., 0.],
                ..Default::default()
            },
            AttributeProto {
                name: "intercepts".into(),
                r#type: AttributeType::Floats as i32,
                floats: vec![-1., 0., 2.],
                ..Default::default()
            },
        ];
        let (op, output, expected) = if self.classifier {
            attributes.push(AttributeProto {
                name: "classlabels_ints".into(),
                r#type: AttributeType::Ints as i32,
                ints: vec![7, 8, 9],
                ..Default::default()
            });
            let labels = if self.batched { tensor1(&[8i64, 7]) } else { tensor1(&[8i64]) };
            ("LinearClassifier", vec!["labels".into(), "scores".into()], vec![labels, scores])
        } else {
            attributes.push(super::int_attr("targets", 3));
            ("LinearRegressor", vec!["scores".into()], vec![scores])
        };
        super::check(
            NodeProto {
                op_type: op.into(),
                domain: "ai.onnx.ml".into(),
                input: vec!["x".into()],
                output,
                attribute: attributes,
                ..Default::default()
            },
            vec![("x", input)],
            vec![],
            expected,
            runtime,
            approximation,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("classify_vector", LinearModel { classifier: true, batched: false });
    suite.add_test("classify_batch", LinearModel { classifier: true, batched: true });
    suite.add_test("regress_vector", LinearModel { classifier: false, batched: false });
    suite.add_test("regress_batch", LinearModel { classifier: false, batched: true });
    suite
}
