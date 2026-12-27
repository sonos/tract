use crate::tflite::{Model, SubGraph};
use crate::tflite_generated::tflite::{TensorType, TensorType as BufferTensorType};
#[cfg(feature = "complex")]
use num_complex::Complex;
use tract_core::internal::*;
use tract_core::prelude::tract_itertools::Itertools;

impl TryFrom<BufferTensorType> for DatumType {
    type Error = TractError;
    fn try_from(t: BufferTensorType) -> TractResult<DatumType> {
        Ok(match t {
            BufferTensorType::FLOAT32 => DatumType::F32,
            BufferTensorType::FLOAT16 => DatumType::F16,
            BufferTensorType::INT32 => DatumType::I32,
            BufferTensorType::UINT8 => DatumType::U8,
            BufferTensorType::INT64 => DatumType::I64,
            BufferTensorType::STRING => DatumType::String,
            BufferTensorType::BOOL => DatumType::Bool,
            BufferTensorType::INT16 => DatumType::I16,
            #[cfg(feature = "complex")]
            BufferTensorType::COMPLEX64 => DatumType::ComplexF64, // TODO check this
            TensorType::INT8 => DatumType::I8,
            TensorType::FLOAT64 => DatumType::F64,
            //TensorType::COMPLEX128 => DatumType::ComplexF64,
            TensorType::UINT64 => DatumType::U64,
            TensorType::RESOURCE => DatumType::Blob, //TODO: check this
            TensorType::VARIANT => DatumType::Blob,  //TODO: check this
            TensorType::UINT32 => DatumType::U32,
            TensorType::UINT16 => DatumType::U16,
            //TensorType::COMPLEX128 => DatumType::ComplexF64,
            //TensorType::UINT4 => {DatumType::U4},
            _ => bail!("Unknown DatumType {:?}", t),
        })
    }
}

impl TryFrom<DatumType> for BufferTensorType {
    type Error = TractError;
    fn try_from(value: DatumType) -> Result<Self, Self::Error> {
        Ok(match value.unquantized() {
            DatumType::Bool => BufferTensorType::BOOL,
            DatumType::U8 => BufferTensorType::UINT8,
            DatumType::U16 => BufferTensorType::UINT16,
            DatumType::U32 => BufferTensorType::UINT32,
            DatumType::U64 => BufferTensorType::UINT64,
            DatumType::I8 => BufferTensorType::INT8,
            DatumType::I16 => BufferTensorType::INT16,
            DatumType::I32 => BufferTensorType::INT32,
            DatumType::I64 => BufferTensorType::INT64,
            DatumType::F16 => BufferTensorType::FLOAT16,
            DatumType::F32 => BufferTensorType::FLOAT32,
            DatumType::F64 => BufferTensorType::FLOAT64,
            _ => bail!("Unsupported DatumType {:?}", value),
        })
    }
}

#[allow(dead_code)]
fn create_tensor(dt: DatumType, shape: &[usize], data: &[u8]) -> TractResult<Tensor> {
    unsafe {
        match dt {
            DatumType::U8 => Tensor::from_raw::<u8>(shape, data),
            DatumType::U16 => Tensor::from_raw::<u16>(shape, data),
            DatumType::U32 => Tensor::from_raw::<u32>(shape, data),
            DatumType::U64 => Tensor::from_raw::<u64>(shape, data),
            DatumType::I8 => Tensor::from_raw::<i8>(shape, data),
            DatumType::I16 => Tensor::from_raw::<i16>(shape, data),
            DatumType::I32 => Tensor::from_raw::<i32>(shape, data),
            DatumType::I64 => Tensor::from_raw::<i64>(shape, data),
            DatumType::F16 => Tensor::from_raw::<f16>(shape, data),
            DatumType::F32 => Tensor::from_raw::<f32>(shape, data),
            DatumType::F64 => Tensor::from_raw::<f64>(shape, data),
            #[cfg(feature = "complex")]
            DatumType::ComplexF64 => Tensor::from_raw::<Complex<f64>>(&shape, data), // TODO check this
            DatumType::Bool => Ok(Tensor::from_raw::<u8>(shape, data)?
                .into_plain_array::<u8>()?
                .mapv(|x| x != 0)
                .into()),
            _ => bail!("Loading a {dt:?} constant from a TFLite buffer is not supported"),
        }
    }
}

/// Index that marks an optional operator input as omitted.
pub const OMITTED_TENSOR: i32 = -1;

/// The tensor `id` of `graph`, or an error if the graph has no such tensor.
pub fn flat_tensor<'m>(graph: &SubGraph<'m>, id: i32) -> TractResult<crate::tflite::Tensor<'m>> {
    let tensors = graph.tensors().context("TFLite subgraph has no tensors")?;
    let ix = usize::try_from(id)
        .ok()
        .filter(|&ix| ix < tensors.len())
        .with_context(|| format!("TFLite subgraph has no tensor {id}"))?;
    Ok(tensors.get(ix))
}

pub fn flat_tensor_uses_per_axis_q<'m>(graph: &'m SubGraph<'m>, id: i32) -> TractResult<bool> {
    let flat = flat_tensor(graph, id)?;
    if let Some(qp) = flat.quantization() {
        if let (Some(scale), Some(zp)) = (qp.scale(), qp.zero_point()) {
            return Ok(!scale.iter().all_equal() || !zp.iter().all_equal());
        }
    }
    Ok(false)
}

pub fn per_axis_q_params<'m>(
    graph: &'m SubGraph<'m>,
    id: i32,
) -> TractResult<(Vec<i32>, Vec<f32>)> {
    let flat = flat_tensor(graph, id)?;
    let Some(qp) = flat.quantization() else { bail!("Unquantized value") };
    let (Some(scale), Some(zp)) = (qp.scale(), qp.zero_point()) else { bail!("No ZP/scale found") };
    Ok((zp.iter().map(|i| i as i32).collect_vec(), scale.iter().collect_vec()))
}

pub fn flat_tensor_to_tract_fact<'m>(
    &model: &'m Model<'m>,
    graph: &'m SubGraph<'m>,
    id: i32,
) -> TractResult<(TypedFact, &'m str)> {
    let flat = flat_tensor(graph, id)?;
    let mut dt: DatumType = flat.type_().try_into()?;
    if let Some(qp) = flat.quantization() {
        if let (Some(scale), Some(zp)) = (qp.scale(), qp.zero_point()) {
            if !scale.is_empty() && !zp.is_empty() {
                dt = dt
                    .quantize(QParams::ZpScale { zero_point: zp.get(0) as _, scale: scale.get(0) })
            }
        }
    }
    let shape = flat
        .shape()
        .unwrap_or_default()
        .iter()
        .map(|d| {
            if d < 0 {
                bail!("Negative dimension in TFLite tensor shape: {d}")
            } else {
                Ok(d as usize)
            }
        })
        .collect::<TractResult<Vec<usize>>>()?;
    let mut fact = dt.fact(shape);
    let buffer_ix = flat.buffer() as usize;
    if buffer_ix != 0 {
        let buffers = model.buffers().context("TFLite model has no buffers")?;
        ensure!(buffer_ix < buffers.len(), "TFLite model has no buffer {buffer_ix}");
        let buffer = buffers.get(buffer_ix);
        if let Some(data) = buffer.data() {
            let mut data = create_tensor(
                fact.datum_type.unquantized(),
                fact.shape.as_concrete().expect("shape built from usizes above"),
                data.bytes(),
            )?;
            unsafe {
                data.set_datum_type(dt);
            };
            fact = TypedFact::try_from(data)?;
        }
    }
    Ok((fact, flat.name().with_context(|| format!("TFLite tensor {id} has no name"))?))
}

#[derive(Clone, Debug)]
pub struct PerAxisQ {
    axis: usize,
    zp: Vec<i32>,
    scale: Vec<f32>,
}

#[cfg(test)]
mod test {
    use crate::tflite::{
        ActivationFunctionType, AddOptions, AddOptionsArgs, Buffer, BufferArgs, BuiltinOperator,
        BuiltinOptions, Model, ModelArgs, Operator, OperatorArgs, OperatorCode, OperatorCodeArgs,
        SqueezeOptions, SqueezeOptionsArgs, SubGraph, SubGraphArgs, TensorArgs, TensorType,
    };
    use flatbuffers::FlatBufferBuilder;
    use tract_core::internal::*;

    struct FlatTensor<'a> {
        name: &'a str,
        shape: Option<&'a [i32]>,
        type_: TensorType,
        data: Option<Vec<u8>>,
    }

    fn float<'a>(name: &'a str, shape: Option<&'a [i32]>) -> FlatTensor<'a> {
        FlatTensor { name, shape, type_: TensorType::FLOAT32, data: None }
    }

    struct FlatOp<'a> {
        code: BuiltinOperator,
        opcode_index: u32,
        inputs: &'a [i32],
        outputs: &'a [i32],
        squeeze_dims: Option<&'a [i32]>,
    }

    /// A one-operator TFLite model. ADD and SQUEEZE get their options; other operators get none.
    fn model_bytes(tensors: &[FlatTensor], op: FlatOp, inputs: &[i32], outputs: &[i32]) -> Vec<u8> {
        let mut fb = FlatBufferBuilder::new();
        let mut buffers = vec![Buffer::create(&mut fb, &BufferArgs::default())];
        let mut flat_tensors = vec![];
        for t in tensors {
            let buffer = if let Some(data) = &t.data {
                let data = fb.create_vector(data);
                buffers.push(Buffer::create(&mut fb, &BufferArgs { data: Some(data) }));
                buffers.len() as u32 - 1
            } else {
                0
            };
            let name = Some(fb.create_string(t.name));
            let shape = t.shape.map(|s| fb.create_vector(s));
            flat_tensors.push(crate::tflite::Tensor::create(
                &mut fb,
                &TensorArgs { name, shape, type_: t.type_, buffer, ..TensorArgs::default() },
            ));
        }
        let buffers = fb.create_vector(&buffers);
        let tensors = fb.create_vector(&flat_tensors);
        let (builtin_options_type, builtin_options) = if op.code == BuiltinOperator::ADD {
            let add = AddOptions::create(
                &mut fb,
                &AddOptionsArgs {
                    fused_activation_function: ActivationFunctionType::NONE,
                    pot_scale_int16: false,
                },
            );
            (BuiltinOptions::AddOptions, Some(add.as_union_value()))
        } else if op.code == BuiltinOperator::SQUEEZE {
            let squeeze_dims = op.squeeze_dims.map(|dims| fb.create_vector(dims));
            let squeeze = SqueezeOptions::create(&mut fb, &SqueezeOptionsArgs { squeeze_dims });
            (BuiltinOptions::SqueezeOptions, Some(squeeze.as_union_value()))
        } else {
            (BuiltinOptions::NONE, None)
        };
        let (op_inputs, op_outputs) = (fb.create_vector(op.inputs), fb.create_vector(op.outputs));
        let operator = Operator::create(
            &mut fb,
            &OperatorArgs {
                opcode_index: op.opcode_index,
                inputs: Some(op_inputs),
                outputs: Some(op_outputs),
                builtin_options_type,
                builtin_options,
                ..OperatorArgs::default()
            },
        );
        let operators = fb.create_vector(&[operator]);
        let (inputs, outputs) = (fb.create_vector(inputs), fb.create_vector(outputs));
        let subgraph = SubGraph::create(
            &mut fb,
            &SubGraphArgs {
                tensors: Some(tensors),
                inputs: Some(inputs),
                outputs: Some(outputs),
                operators: Some(operators),
                name: None,
            },
        );
        let subgraphs = fb.create_vector(&[subgraph]);
        let code = OperatorCode::create(
            &mut fb,
            &OperatorCodeArgs {
                deprecated_builtin_code: op.code.0 as i8,
                builtin_code: op.code,
                version: 1,
                ..OperatorCodeArgs::default()
            },
        );
        let operator_codes = fb.create_vector(&[code]);
        let model = Model::create(
            &mut fb,
            &ModelArgs {
                version: 3,
                operator_codes: Some(operator_codes),
                subgraphs: Some(subgraphs),
                buffers: Some(buffers),
                ..ModelArgs::default()
            },
        );
        fb.finish(model, Some("TFL3"));
        fb.finished_data().to_vec()
    }

    fn load(bytes: &[u8]) -> TractResult<TypedModel> {
        crate::tflite().model_for_read(&mut std::io::Cursor::new(bytes))
    }

    fn add_tensors() -> Vec<FlatTensor<'static>> {
        vec![
            float("x", Some(&[2])),
            FlatTensor {
                name: "one",
                shape: None,
                type_: TensorType::FLOAT32,
                data: Some(1f32.to_le_bytes().to_vec()),
            },
            float("y", Some(&[2])),
        ]
    }

    fn add(inputs: &'static [i32], outputs: &'static [i32], opcode_index: u32) -> FlatOp<'static> {
        FlatOp { code: BuiltinOperator::ADD, opcode_index, inputs, outputs, squeeze_dims: None }
    }

    /// TFLite reads a tensor without a shape as a scalar: flatbuffers drops
    /// empty vectors, so converters may omit the shape of scalar constants.
    #[test]
    fn tensor_without_shape_is_a_scalar() -> TractResult<()> {
        let bytes = model_bytes(&add_tensors(), add(&[0, 1], &[2], 0), &[0], &[2]);
        let model = load(&bytes)?.into_runnable()?;
        let output = model.run(tvec!(tensor1(&[1f32, 2.]).into()))?;
        output[0].close_enough(&tensor1(&[2f32, 3.]), Approximation::Exact)
    }

    #[test]
    fn malformed_indices_are_errors() {
        let tensors = add_tensors();
        assert!(load(&model_bytes(&tensors, add(&[0, 9], &[2], 0), &[0], &[2])).is_err());
        assert!(load(&model_bytes(&tensors, add(&[0, -1], &[2], 0), &[0], &[2])).is_err());
        assert!(load(&model_bytes(&tensors, add(&[0, 1], &[9], 0), &[0], &[2])).is_err());
        assert!(load(&model_bytes(&tensors, add(&[0, 1], &[2], 7), &[0], &[2])).is_err());
        assert!(load(&model_bytes(&tensors, add(&[0, 1], &[2], 0), &[0], &[9])).is_err());
    }

    #[test]
    fn transpose_refuses_a_non_permutation() {
        let perm: Vec<u8> = [0i32, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let tensors = [
            float("x", Some(&[2, 3])),
            FlatTensor {
                name: "perm",
                shape: Some(&[2]),
                type_: TensorType::INT32,
                data: Some(perm),
            },
            float("y", Some(&[3, 2])),
        ];
        let op = FlatOp {
            code: BuiltinOperator::TRANSPOSE,
            opcode_index: 0,
            inputs: &[0, 1],
            outputs: &[2],
            squeeze_dims: None,
        };
        assert!(load(&model_bytes(&tensors, op, &[0], &[2])).is_err());
    }

    fn squeezed_shape(squeeze_dims: Option<&[i32]>) -> TractResult<TVec<usize>> {
        let tensors = [float("x", Some(&[2, 1, 1, 3, 1])), float("y", None)];
        let op = FlatOp {
            code: BuiltinOperator::SQUEEZE,
            opcode_index: 0,
            inputs: &[0],
            outputs: &[1],
            squeeze_dims,
        };
        let model = load(&model_bytes(&tensors, op, &[0], &[1]))?;
        let fact = model.outlet_fact(model.output_outlets()?[0])?;
        Ok(fact.shape.as_concrete().context("concrete shape")?.into())
    }

    #[test]
    fn squeeze_removes_the_listed_axes() -> TractResult<()> {
        assert_eq!(&*squeezed_shape(Some(&[1, 2]))?, &[2, 3, 1]);
        assert_eq!(&*squeezed_shape(Some(&[-1, 1]))?, &[2, 1, 3]);
        assert_eq!(&*squeezed_shape(None)?, &[2, 3]);
        Ok(())
    }
}
