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
        let expected = Tensor::from_shape(&[1, 2, 2], &[6f32, 7., 8., 9.])?;
        check_slice(
            graph,
            inputs.into_iter().map(|(_, t)| t.into_tvalue()).collect(),
            expected,
            runtime,
        )
    }
}

#[derive(Debug, Clone)]
enum ComputedSlice {
    RuntimeStart { symbolic: bool },
    ConstantTable { cast: bool },
}

impl Test for ComputedSlice {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        _approx: Approximation,
    ) -> TractResult<()> {
        let (x, symbolic, expected) = match *self {
            Self::RuntimeStart { symbolic } => (
                Tensor::from_shape(&[1, 5, 2], &[0f32, 1., 2., 3., 4., 5., 6., 7., 8., 9.])?,
                symbolic,
                Tensor::from_shape(&[1, 2, 2], &[6f32, 7., 8., 9.])?,
            ),
            Self::ConstantTable { .. } => (
                Tensor::from_shape(&[1, 5], &[0f32; 5])?,
                true,
                Tensor::from_shape(
                    &[5, 5],
                    &(0..5)
                        .flat_map(|r| (0..5).map(move |c| (r * 8 + c) as f32))
                        .collect::<Vec<_>>(),
                )?,
            ),
        };
        let mut x_info = super::info("x", &x);
        if symbolic
            && let Some(type_proto::Value::TensorType(tensor_type)) =
                &mut x_info.r#type.as_mut().unwrap().value
        {
            tensor_type.shape.as_mut().unwrap().dim[1].value =
                Some(tensor_shape_proto::dimension::Value::DimParam("N".into()));
        }
        let mut graph = GraphProto {
            input: vec![x_info],
            output: vec![ValueInfoProto { name: "y".into(), ..Default::default() }],
            initializer: vec![
                super::proto("axis_index", &tensor0(1i64)),
                super::proto("axis0", &tensor1(&[0i64])),
            ],
            node: vec![
                node("Shape", &["x"], "shape", vec![]),
                node("Gather", &["shape", "axis_index"], "n", vec![super::int_attr("axis", 0)]),
            ],
            ..Default::default()
        };
        let mut inputs = tvec!(x.into_tvalue());
        match *self {
            Self::RuntimeStart { .. } => {
                let k = tensor0(2i64);
                graph.input.push(super::info("k", &k));
                inputs.push(k.into_tvalue());
                graph.initializer.push(super::proto("axes", &tensor1(&[1i64])));
                graph.node.extend([
                    node("Sub", &["n", "k"], "start", vec![]),
                    node("Unsqueeze", &["start", "axis0"], "starts", vec![]),
                    node("Unsqueeze", &["n", "axis0"], "ends", vec![]),
                    node("Slice", &["x", "starts", "ends", "axes"], "y", vec![]),
                ]);
            }
            Self::ConstantTable { cast } => {
                let table =
                    Tensor::from_shape(&[8, 8], &(0..64).map(|n| n as f32).collect::<Vec<_>>())?;
                graph.initializer.extend([
                    super::proto("table", &table),
                    super::proto("starts", &tensor1(&[0i64, 0])),
                    super::proto("axes", &tensor1(&[0i64, 1])),
                ]);
                let end = if cast {
                    graph.node.extend([
                        node("Cast", &["n"], "n32", vec![super::int_attr("to", 6)]),
                        node("Cast", &["n32"], "n64", vec![super::int_attr("to", 7)]),
                    ]);
                    "n64"
                } else {
                    "n"
                };
                graph.node.extend([
                    node("Unsqueeze", &[end, "axis0"], "end", vec![]),
                    node("Concat", &["end", "end"], "ends", vec![super::int_attr("axis", 0)]),
                    node("Slice", &["table", "starts", "ends", "axes"], "y", vec![]),
                ]);
            }
        }
        check_slice(graph, inputs, expected, runtime)
    }
}

#[derive(Debug, Clone)]
struct StartPastEnd {
    start: i64,
    end: i64,
    step: i64,
}

impl Test for StartPastEnd {
    fn run_with_approx(
        &self,
        _id: &str,
        runtime: &dyn Runtime,
        _approx: Approximation,
    ) -> TractResult<()> {
        let x = tensor1(&[0f32, 1., 2., 3.]);
        let graph = GraphProto {
            input: vec![super::info("x", &x)],
            output: vec![ValueInfoProto { name: "y".into(), ..Default::default() }],
            initializer: vec![
                super::proto("starts", &tensor1(&[self.start])),
                super::proto("ends", &tensor1(&[self.end])),
                super::proto("axes", &tensor1(&[0i64])),
                super::proto("steps", &tensor1(&[self.step])),
            ],
            node: vec![node("Slice", &["x", "starts", "ends", "axes", "steps"], "y", vec![])],
            ..Default::default()
        };
        check_slice(graph, tvec!(x.into_tvalue()), tensor1::<f32>(&[]), runtime)
    }
}

fn node(op_type: &str, inputs: &[&str], output: &str, attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: op_type.into(),
        input: inputs.iter().map(|name| (*name).into()).collect(),
        output: vec![output.into()],
        attribute,
        ..Default::default()
    }
}

fn check_slice(
    graph: GraphProto,
    inputs: TVec<TValue>,
    expected: Tensor,
    runtime: &dyn Runtime,
) -> TractResult<()> {
    let proto = ModelProto {
        ir_version: 8,
        graph: Some(graph),
        opset_import: vec![OperatorSetIdProto { domain: "".into(), version: 17 }],
        ..Default::default()
    };
    let mut model = tract_onnx::onnx().model_for_proto_model(&proto)?;
    model.analyse(false)?;
    let model = model.incorporate()?.into_typed()?.into_decluttered()?;
    let options = RunOptions {
        memory_sizing_hints: model
            .symbols
            .get("N")
            .map(|n| SymbolValues::default().with(&n, inputs[0].shape()[1] as i64)),
        ..RunOptions::default()
    };
    let actual = runtime.prepare_with_options(model, &options)?.run(inputs)?;
    ensure!(actual[0].shape() == expected.shape());
    actual[0].close_enough(&expected, Approximation::Exact)
}

pub fn suite() -> TestSuite {
    let mut suite = TestSuite::default();
    suite.add_test("dynamic_bounds", DynamicSlice { symbolic: false });
    suite.add_test("dynamic_bounds_symbolic_input", DynamicSlice { symbolic: true });
    suite.add_test("computed_start", ComputedSlice::RuntimeStart { symbolic: false });
    suite.add_test("computed_start_symbolic_input", ComputedSlice::RuntimeStart { symbolic: true });
    suite.add_test("computed_table_ends_cast", ComputedSlice::ConstantTable { cast: true });
    suite.add_test("computed_table_ends", ComputedSlice::ConstantTable { cast: false });
    suite.add_test("start_past_end", StartPastEnd { start: 3, end: 1, step: 1 });
    suite.add_test("start_past_end_negative", StartPastEnd { start: -1, end: -3, step: 2 });
    suite.add_test("start_past_end_backward", StartPastEnd { start: 1, end: 3, step: -1 });
    suite
}
