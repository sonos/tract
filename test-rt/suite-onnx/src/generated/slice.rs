use infra::Test;
use infra::TestSuite;
use tract_hir::internal::*;
use tract_onnx::pb::*;

#[derive(Debug, Clone)]
struct DynamicSlice {
    symbolic: bool,
}

impl Test for DynamicSlice {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        _approx: Approximation,
    ) -> TractResult<()> {
        let inputs = [
            ("x", Tensor::from_shape(&[1, 5, 2], &[0f32, 1., 2., 3., 4., 5., 6., 7., 8., 9.])?),
            ("starts", tensor1(&[3i64])),
            ("ends", tensor1(&[5i64])),
        ];
        let mut input: Vec<_> = inputs.iter().map(|(name, t)| super::info(name, t)).collect();
        if self.symbolic
            && let Some(type_proto::Value::TensorType(tensor_type)) =
                &mut input[0].r#type.as_mut().unwrap().value
        {
            tensor_type.shape.as_mut().unwrap().dim[1].value =
                Some(tensor_shape_proto::dimension::Value::DimParam("N".into()));
        }
        let graph = GraphProto {
            input,
            output: vec![ValueInfoProto { name: "y".into(), ..Default::default() }],
            initializer: vec![super::proto("axes", &tensor1(&[1i64]))],
            node: vec![NodeProto {
                op_type: "Slice".into(),
                input: ["x", "starts", "ends", "axes"].map(String::from).to_vec(),
                output: vec!["y".into()],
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
        let actual = runtime
            .prepare(model)?
            .run(inputs.into_iter().map(|(_, t)| t.into_tvalue()).collect())?;
        let expected = Tensor::from_shape(&[1, 2, 2], &[6f32, 7., 8., 9.])?;
        ensure!(actual[0].shape() == expected.shape());
        actual[0].close_enough(&expected, Approximation::Exact)
    }
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("dynamic_bounds", DynamicSlice { symbolic: false });
    suite.add_test("dynamic_bounds_symbolic_input", DynamicSlice { symbolic: true });
    suite
}
