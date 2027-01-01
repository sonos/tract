use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct TopKCase {
    opset: i64,
    axis: Option<i64>,
}

impl Test for TopKCase {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TractResult<()> {
        let mut node = NodeProto {
            op_type: "TopK".into(),
            input: vec!["x".into()],
            output: vec!["values".into(), "indices".into()],
            ..Default::default()
        };
        let (k, values, indices) = if let Some(axis) = self.axis {
            node.attribute.push(super::int_attr("axis", axis));
            (1, tensor2(&[[8f32, 7., 9.]]), tensor2(&[[1i64, 0, 1]]))
        } else {
            (2, tensor2(&[[7f32, 4.], [9., 8.]]), tensor2(&[[1i64, 0], [2, 0]]))
        };
        let mut constants = vec![];
        if self.opset < 10 {
            node.attribute.push(super::int_attr("k", k));
        } else {
            node.input.push("k".into());
            constants.push(("k", tensor1(&[k])));
        }
        super::check_with_opset(
            node,
            vec![("x", tensor2(&[[4f32, 7., 2.], [8., 3., 9.]]))],
            constants,
            vec![values, indices],
            runtime,
            approx,
            self.opset,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("attribute", TopKCase { opset: 9, axis: None });
    suite.add_test("attribute_axis_zero", TopKCase { opset: 9, axis: Some(0) });
    suite.add_test("input", TopKCase { opset: 10, axis: None });
    suite
}
