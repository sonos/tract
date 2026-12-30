mod category_mapper;
mod linear_classifier;
mod linear_regressor;
mod normalizer;
mod scaler;
mod tree_ensemble_classifier;

use crate::model::OnnxOpRegister;
use tract_hir::internal::*;

pub fn register_all_ops(reg: &mut OnnxOpRegister) {
    category_mapper::register_all_ops(reg);
    linear_classifier::register_all_ops(reg);
    linear_regressor::register_all_ops(reg);
    normalizer::register_all_ops(reg);
    scaler::register_all_ops(reg);
    tree_ensemble_classifier::register_all_ops(reg);
}

/// Linear models treat a single feature vector as a batch of one.
fn linear_batch_size<'r, 'p: 'r>(
    s: &mut Solver<'r>,
    input: &'p TensorProxy,
    output: &'p TensorProxy,
) -> InferenceResult {
    s.given(&input.rank, move |s, rank| {
        if rank == 1 {
            s.equals(&output.shape[0], 1.to_dim())
        } else {
            s.equals(&output.shape[0], &input.shape[0])
        }
    })
}
