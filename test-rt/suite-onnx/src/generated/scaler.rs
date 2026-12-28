use infra::{Test, TestSuite};
use tract_hir::internal::*;
use tract_onnx::pb::attribute_proto::AttributeType;
use tract_onnx::pb::{AttributeProto, NodeProto};

#[derive(Debug, Clone)]
struct Scaler {
    input: Tensor,
    offset: Vec<f32>,
    scale: Vec<f32>,
    expected: Vec<f32>,
}

fn floats_attr(name: &str, values: &[f32]) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Floats as i32,
        floats: values.to_vec(),
        ..Default::default()
    }
}

impl Test for Scaler {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        super::check(
            NodeProto {
                op_type: "Scaler".into(),
                domain: "ai.onnx.ml".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                attribute: vec![
                    floats_attr("offset", &self.offset),
                    floats_attr("scale", &self.scale),
                ],
                ..Default::default()
            },
            vec![("x", self.input.clone())],
            vec![],
            vec![Tensor::from_shape(self.input.shape(), &self.expected)?],
            runtime,
            approximation,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test(
        "per_feature",
        Scaler {
            input: tensor2(&[[12f32, 300.], [8., 100.], [10., 240.]]),
            offset: vec![10., 200.],
            scale: vec![0.5, 0.25],
            expected: vec![1., 25., -1., -25., 0., 10.],
        },
    );
    suite.add_test(
        "shared_i64",
        Scaler {
            input: tensor2(&[[13i64, 300], [8, 100]]),
            offset: vec![10.],
            scale: vec![0.5],
            expected: vec![1.5, 145., -1., 45.],
        },
    );
    suite.add_test(
        "vector_i32",
        Scaler {
            input: tensor1(&[12i32, 300, -2]),
            offset: vec![10., 200., 0.],
            scale: vec![0.5, 0.25, -2.],
            expected: vec![1., 25., 4.],
        },
    );
    suite.add_test(
        "f64_cancellation",
        Scaler {
            input: tensor1(&[16_777_217f64]),
            offset: vec![16_777_216.],
            scale: vec![1.],
            expected: vec![1.],
        },
    );
    suite
}
