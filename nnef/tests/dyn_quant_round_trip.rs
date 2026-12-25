use std::sync::Arc;

use tract_core::internal::*;
use tract_core::ops::matmul::dyn_quant::{DynQuantEpilogue, DynQuantLinear};
use tract_core::ops::nn::hard_swish;
use tract_linalg::dyn_quant::{DynQuantGemm, PostAct, PostBin};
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
    let out_shape = [1usize, 6, 3, 5];
    for with_epilogue in [false, true] {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(shape))?;
        let other = if with_epilogue {
            Some(model.add_source("other", f32::fact(out_shape))?)
        } else {
            None
        };
        let mut op = DynQuantLinear::new(gemm(6, 4), 1);
        let mut inputs = vec![x];
        if with_epilogue {
            op.epilogue = DynQuantEpilogue {
                row_scale: None,
                row_shift: None,
                act: PostAct::HardSwish,
                bin: PostBin::Add,
            };
            inputs.push(other.unwrap());
        }
        let out = model.wire_node("dql", op, &inputs)?;
        model.select_output_outlets(&out)?;

        let x = values(shape.iter().product(), 7).into_shape(&shape)?.into_tvalue();
        let mut run_inputs = tvec![x.clone()];
        if with_epilogue {
            run_inputs
                .push(values(out_shape.iter().product(), 9).into_shape(&out_shape)?.into_tvalue());
        }
        let want = SimplePlan::new(model.clone())?.run(run_inputs.clone())?.remove(0).into_tensor();

        let reloaded = round_trip(&model)?;
        assert!(
            reloaded.nodes().iter().any(|n| n.op_is::<DynQuantLinear>()),
            "DynQuantLinear missing after round trip: {reloaded}"
        );
        let got = SimplePlan::new(reloaded)?.run(run_inputs)?.remove(0).into_tensor();
        got.close_enough(&want, Approximation::Approximate)?;
    }
    Ok(())
}

#[test]
fn chained_dyn_quant_linear_survives_nnef_round_trip() -> TractResult<()> {
    let shape = [1usize, 4, 3, 5];
    let mut model = TypedModel::default();
    let x = model.add_source("x", f32::fact(shape))?;
    let y1 = model.wire_node("dql1", DynQuantLinear::new(gemm(8, 4), 1), &[x])?;
    let hs = model.wire_node("hs", hard_swish(), &[y1[0]])?;
    let y2 = model.wire_node("dql2", DynQuantLinear::new(gemm(4, 8), 1), &[hs[0]])?;
    model.select_output_outlets(&y2)?;

    let input = values(shape.iter().product(), 7).into_shape(&shape)?.into_tvalue();
    let want = SimplePlan::new(model.clone())?.run(tvec![input.clone()])?.remove(0).into_tensor();

    let mut fused = model;
    fused.declutter()?;
    assert!(
        fused
            .nodes()
            .iter()
            .filter_map(|n| n.op_as::<DynQuantLinear>())
            .any(|op| op.second.is_some()),
        "adjacent DynQuantLinear nodes did not fuse: {fused}"
    );

    let reloaded = round_trip(&fused)?;
    assert_eq!(
        reloaded.nodes().iter().filter(|n| n.op_is::<DynQuantLinear>()).count(),
        2,
        "chained DynQuantLinear did not unfuse on dump: {reloaded}"
    );
    let got = SimplePlan::new(reloaded)?.run(tvec![input])?.remove(0).into_tensor();
    got.close_enough(&want, Approximation::Approximate)
}
