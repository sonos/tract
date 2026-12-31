use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::AttributeProto;
use tract_onnx::pb::NodeProto;

#[derive(Debug, Clone)]
struct OmittedInput {
    op: &'static str,
    x: Tensor,
    constants: Vec<(&'static str, Tensor)>,
    attributes: Vec<AttributeProto>,
    expected: Vec<Tensor>,
}

impl Test for OmittedInput {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        let mut input = vec!["x".to_string()];
        input.extend(self.constants.iter().map(|(name, _)| name.to_string()));
        input.push(String::new());
        super::check_with_opset(
            NodeProto {
                op_type: self.op.into(),
                input,
                output: (0..self.expected.len()).map(|i| format!("y{i}")).collect(),
                attribute: self.attributes.clone(),
                ..Default::default()
            },
            vec![("x", self.x.clone())],
            self.constants.clone(),
            self.expected.clone(),
            runtime,
            approximation,
            18,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    // Backend support filters use the ONNX test name at the end of the path.
    let mut add = |case: OmittedInput| {
        suite.add_test(format!("test_{}", case.op.to_lowercase()), case);
    };
    for (op, expected) in [("ReduceSum", 6f32), ("ReduceMean", 3.)] {
        add(OmittedInput {
            op,
            x: tensor1(&[2f32, 4.]),
            constants: vec![],
            attributes: vec![],
            expected: vec![tensor1(&[expected])],
        });
    }
    add(OmittedInput {
        op: "Split",
        x: tensor1(&[1f32, 2., 3.]),
        constants: vec![],
        attributes: vec![super::int_attr("num_outputs", 2)],
        expected: vec![tensor1(&[1f32, 2.]), tensor1(&[3f32])],
    });
    for op in ["Conv", "ConvTranspose"] {
        add(OmittedInput {
            op,
            x: tensor3(&[[[1f32, 2.]]]),
            constants: vec![("w", tensor3(&[[[2f32]]]))],
            attributes: vec![],
            expected: vec![tensor3(&[[[2f32, 4.]]])],
        });
    }
    add(OmittedInput {
        op: "LayerNormalization",
        x: tensor2(&[[-1f32, 1.]]),
        constants: vec![("scale", tensor1(&[1f32, 1.]))],
        attributes: vec![],
        expected: vec![tensor2(&[[-0.999995f32, 0.999995]])],
    });
    add(OmittedInput {
        op: "DFT",
        x: tensor3(&[[[1f32], [2.]]]),
        constants: vec![],
        attributes: vec![],
        expected: vec![tensor3(&[[[3f32, 0.], [-1., 0.]]])],
    });
    add(OmittedInput {
        op: "QuantizeLinear",
        x: tensor1(&[1f32, 2.]),
        constants: vec![("scale", tensor0(0.5f32))],
        attributes: vec![],
        expected: vec![tensor1(&[2u8, 4])],
    });
    add(OmittedInput {
        op: "DequantizeLinear",
        x: tensor1(&[2u8, 4]),
        constants: vec![("scale", tensor0(0.5f32))],
        attributes: vec![],
        expected: vec![tensor1(&[1f32, 2.])],
    });
    add(OmittedInput {
        op: "QLinearConv",
        x: tensor3(&[[[1u8, 2]]]),
        constants: vec![
            ("xs", tensor0(1f32)),
            ("xz", tensor0(0u8)),
            ("w", tensor3(&[[[2u8]]])),
            ("ws", tensor0(1f32)),
            ("wz", tensor0(0u8)),
            ("ys", tensor0(1f32)),
            ("yz", tensor0(0u8)),
        ],
        attributes: vec![],
        expected: vec![tensor3(&[[[2u8, 4]]])],
    });
    suite
}
