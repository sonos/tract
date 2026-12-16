use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

/// ConvTranspose of `[1, 2, 3]` by `[1, 10, 100]` at stride 2, whose unpadded output is
/// `[1, 10, 102, 20, 203, 30, 300]`, cut or extended to an explicit `output_shape`.
#[derive(Debug, Clone)]
struct OutputShape {
    auto_pad: &'static str,
    expected: &'static [f32],
}

impl Test for OutputShape {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        let len = self.expected.len();
        super::check(
            NodeProto {
                op_type: "ConvTranspose".into(),
                input: vec!["x".into(), "w".into()],
                output: vec!["y".into()],
                attribute: vec![
                    AttributeProto {
                        name: "strides".into(),
                        r#type: 7,
                        ints: vec![2],
                        ..Default::default()
                    },
                    AttributeProto {
                        name: "output_shape".into(),
                        r#type: 7,
                        ints: vec![len as i64],
                        ..Default::default()
                    },
                    AttributeProto {
                        name: "auto_pad".into(),
                        r#type: 3,
                        s: self.auto_pad.into(),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            vec![("x", Tensor::from_shape(&[1, 1, 3], &[1f32, 2., 3.])?)],
            vec![("w", Tensor::from_shape(&[1, 1, 3], &[1f32, 10., 100.])?)],
            vec![Tensor::from_shape(&[1, 1, len], self.expected)?],
            runtime,
            approximation,
        )
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    for (name, auto_pad, expected) in [
        ("notset_cut_1", "NOTSET", &[10f32, 102., 20., 203., 30., 300.][..]),
        ("notset_cut_2", "NOTSET", &[10., 102., 20., 203., 30.]),
        ("notset_extend", "NOTSET", &[1., 10., 102., 20., 203., 30., 300., 0.]),
        ("same_upper_cut_1", "SAME_UPPER", &[1., 10., 102., 20., 203., 30.]),
        ("same_upper_extend", "SAME_UPPER", &[1., 10., 102., 20., 203., 30., 300., 0.]),
        ("same_lower_cut_1", "SAME_LOWER", &[10., 102., 20., 203., 30., 300.]),
    ] {
        suite.add_test(name, OutputShape { auto_pad, expected });
    }
    suite
}
