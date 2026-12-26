use std::sync::Arc;

use tract_core::internal::*;
use tract_core::ops::matmul::dyn_quant::DynQuantLinear;
use tract_linalg::dyn_quant::DynQuantGemm;
use tract_nnef::internal::*;

fn round_trip(model: &TypedModel) -> TractResult<TypedModel> {
    let nnef = tract_nnef::nnef();
    let mut buffer = vec![];
    nnef.write_to_tar(model, &mut buffer)?;
    nnef.model_for_read(&mut &*buffer)
}

fn gemm(m: usize, k: usize) -> Arc<DynQuantGemm> {
    let w: Vec<i8> = (0..m * k).map(|i| ((i * 37 + 11) % 255) as i32 as i8 / 2).collect();
    let scale: Vec<f32> = (0..m).map(|i| 0.011 + i as f32 * 0.0017).collect();
    let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.07 - 0.4).collect();
    let offset: Vec<f32> = (0..m).map(|i| 0.13 - i as f32 * 0.011).collect();
    Arc::new(DynQuantGemm::new(&w, m, k, scale, Some(bias)).unwrap().with_offset(offset).unwrap())
}

fn values(n: usize, seed: usize) -> Tensor {
    let data: Vec<f32> = (0..n).map(|i| ((i * 53 + seed) % 201) as f32 / 40.0 - 2.5).collect();
    Tensor::from_shape(&[n], &data).unwrap()
}

#[test]
fn dyn_quant_linear_survives_nnef_round_trip() -> TractResult<()> {
    let shape = [1usize, 4, 3, 5];
    let mut model = TypedModel::default();
    let x = model.add_source("x", f32::fact(shape))?;
    let op = DynQuantLinear { gemm: gemm(6, 4), k_axis: 1 };
    let out = model.wire_node("dql", op, &[x])?;
    model.select_output_outlets(&out)?;

    let x = values(shape.iter().product(), 7).into_shape(&shape)?.into_tvalue();
    let run_inputs = tvec![x];
    let want = SimplePlan::new(model.clone())?.run(run_inputs.clone())?.remove(0).into_tensor();

    let reloaded = round_trip(&model)?;
    assert!(
        reloaded.nodes().iter().any(|n| n.op_is::<DynQuantLinear>()),
        "DynQuantLinear missing after round trip: {reloaded}"
    );
    let got = SimplePlan::new(reloaded)?.run(run_inputs)?.remove(0).into_tensor();
    got.close_enough(&want, Approximation::Approximate)
}
