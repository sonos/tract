pub mod conv_nhwc;
pub mod deconv_as_matmul;
pub mod float_gather_indices;
pub mod fold_gdn_beta_sigmoid;
pub mod gather_elements;
pub mod layer_norm;
pub mod rewire_sdpa;
pub mod rewire_syncs;
pub mod rms_norm;
pub mod scaled_masked_softmax;
pub mod undo_widening;

#[macro_export]
macro_rules! rule_ensure {
    ($cond:expr) => {
        if !$cond {
            return Ok(None);
        }
    };
}
