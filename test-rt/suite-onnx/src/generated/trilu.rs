use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct TriluCase {
    upper: bool,
    k: Option<i64>,
    expected: [[f32; 2]; 2],
}

impl Test for TriluCase {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TractResult<()> {
        let mut inputs = vec![("x", tensor2(&[[1f32, 2.], [3., 4.]]))];
        let k = if let Some(offset) = self.k {
            inputs.push(("k", tensor0(offset)));
            "k"
        } else {
            ""
        };
        super::check(
            NodeProto {
                op_type: "Trilu".into(),
                input: vec!["x".into(), k.into()],
                output: vec!["y".into()],
                attribute: vec![super::int_attr("upper", i64::from(self.upper))],
                ..Default::default()
            },
            inputs,
            vec![],
            vec![tensor2(&self.expected)],
            runtime,
            approx,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("empty_k", TriluCase { upper: true, k: None, expected: [[1., 2.], [0., 4.]] });
    suite.add_test(
        "upper_max_k",
        TriluCase { upper: true, k: Some(i64::MAX), expected: [[0.; 2]; 2] },
    );
    suite.add_test(
        "lower_max_k",
        TriluCase { upper: false, k: Some(i64::MAX), expected: [[1., 2.], [3., 4.]] },
    );
    suite
}
