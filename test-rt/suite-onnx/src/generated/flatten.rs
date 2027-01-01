use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct Flatten {
    shape: [usize; 3],
    axis: i64,
    expected: [usize; 2],
    symbolic: bool,
}

impl Test for Flatten {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        approximation: Approximation,
    ) -> TractResult<()> {
        let values: Vec<_> = (0..self.shape.iter().product()).map(|i: usize| i as f32).collect();
        let x = Tensor::from_shape(&self.shape, &values)?;
        let expected = Tensor::from_shape(&self.expected, &values)?;
        let mut input = super::info("x", &x);
        let names = ["N", "H", "W"];
        if self.symbolic
            && let Some(type_proto::Value::TensorType(t)) =
                &mut input.r#type.as_mut().unwrap().value
        {
            for (d, name) in t.shape.as_mut().unwrap().dim.iter_mut().zip(names) {
                d.value = Some(tensor_shape_proto::dimension::Value::DimParam(name.into()));
            }
        }
        let graph = GraphProto {
            input: vec![input],
            output: vec![ValueInfoProto { name: "y".into(), ..Default::default() }],
            node: vec![NodeProto {
                op_type: "Flatten".into(),
                input: vec!["x".into()],
                output: vec!["y".into()],
                attribute: vec![super::int_attr("axis", self.axis)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let proto = ModelProto {
            ir_version: 8,
            graph: Some(graph),
            opset_import: vec![OperatorSetIdProto { domain: "".into(), version: 17 }],
            ..Default::default()
        };
        let mut model = tract_onnx::onnx().model_for_proto_model(&proto)?;
        model.analyse(false)?;
        let model = model.incorporate()?.into_typed()?.into_decluttered()?;
        let mut options = RunOptions::default();
        if self.symbolic {
            let mut hints = SymbolValues::default();
            for (name, size) in names.into_iter().zip(self.shape) {
                hints.set(&model.symbols.sym(name), size as i64);
            }
            options.memory_sizing_hints = Some(hints);
        }
        let actual = runtime.prepare_with_options(model, &options)?.run(tvec!(x.into_tvalue()))?;
        ensure!(actual[0].shape() == self.expected);
        actual[0].close_enough(&expected, approximation)
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test(
        "symbolic",
        Flatten { shape: [2, 3, 4], axis: -1, expected: [6, 4], symbolic: true },
    );
    suite.add_test(
        "empty_suffix",
        Flatten { shape: [2, 3, 0], axis: 1, expected: [2, 0], symbolic: false },
    );
    suite.add_test(
        "empty_prefix",
        Flatten { shape: [2, 0, 3], axis: 2, expected: [0, 3], symbolic: false },
    );
    suite
}
