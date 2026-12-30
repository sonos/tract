use infra::{Test, TestSuite};
use tract_hir::internal::*;
use tract_onnx::pb::attribute_proto::AttributeType;
use tract_onnx::pb::{AttributeProto, NodeProto};

#[derive(Debug, Clone)]
struct Normalizer {
    norm: &'static str,
    input: fn(&str) -> Tensor,
    expected: Tensor,
}

impl Test for Normalizer {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        super::check(
            NodeProto {
                op_type: "Normalizer".into(),
                domain: "ai.onnx.ml".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                attribute: vec![AttributeProto {
                    name: "norm".into(),
                    r#type: AttributeType::String as i32,
                    s: self.norm.into(),
                    ..Default::default()
                }],
                ..Default::default()
            },
            vec![("x", (self.input)(&runtime.name()))],
            vec![],
            vec![self.expected.clone()],
            runtime,
            approximation,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test(
        "signed_max",
        Normalizer {
            norm: "MAX",
            input: |_| tensor2(&[[-3f32, 2.], [-4., -2.], [-3., 0.]]),
            expected: tensor2(&[[-1.5f32, 1.], [2., 1.], [-3., 0.]]),
        },
    );
    for (name, norm, row) in [
        ("small_max", "MAX", [0.75f32, 1.]),
        ("small_l1", "L1", [3. / 7., 4. / 7.]),
        ("small_l2", "L2", [0.6, 0.8]),
    ] {
        suite.add_test(
            name,
            Normalizer {
                norm,
                input: |runtime| {
                    // Keep both the inputs and their squares for L2 in the normal f16 range.
                    let input = match runtime {
                        "run_as_f16" | "nnef_f16" => [3. / 256., 4. / 256.],
                        _ => [3e-15f32, 4e-15],
                    };
                    tensor2(&[input, [0., 0.]])
                },
                expected: tensor2(&[row, [0., 0.]]),
            },
        );
    }
    suite
}
