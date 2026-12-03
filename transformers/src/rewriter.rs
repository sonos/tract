use tract_nnef::internal::*;
use tract_nnef::tract_core::transform::ModelTransform;

use crate::ops;

#[derive(Debug, Default)]
pub struct ApplyRopeTransform;

impl ModelTransform for ApplyRopeTransform {
    fn name(&self) -> StaticName {
        "detect_apply_rope".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("detect-rotate-half", ops::rotate_half_rule)
            .with_rule_for("detect-apply-rope", ops::apply_rope_rule)
            .rewrite(&(), model)
    }
}

#[derive(Debug, Default)]
pub struct ScaledMaskedSoftmaxTransform;

impl ModelTransform for ScaledMaskedSoftmaxTransform {
    fn name(&self) -> StaticName {
        "detect_scaled_masked_softmax".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("detect-scaled-masked-softmax", ops::scaled_masked_softmax_rule)
            .rewrite(&(), model)
    }
}

#[derive(Debug, Default)]
pub struct KeyValueCacheTransform;

impl ModelTransform for KeyValueCacheTransform {
    fn name(&self) -> StaticName {
        "detect_kv_cache".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        let inputs = model.inputs.clone();

        for input in inputs {
            ops::replace_kv_cache(model, input.node)?;
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct DetectSdpaTransform;

impl ModelTransform for DetectSdpaTransform {
    fn name(&self) -> StaticName {
        "detect_sdpa".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("detect-sdpa", ops::detect_sdpa_rule)
            .with_rule_for("detect-sdpa-chain", ops::detect_sdpa_chain_rule)
            .rewrite(&(), model)
    }
}

#[derive(Debug, Default)]
pub struct SdpaFuseKvCacheBroadcastTransform;

impl ModelTransform for SdpaFuseKvCacheBroadcastTransform {
    fn name(&self) -> StaticName {
        "detect_sdpa_kv_cache_broadcast".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("detect-sdpa-kv-cache-broadcast", ops::fuse_kv_cache_broadcast_rule)
            .rewrite(&(), model)
    }
}

#[derive(Debug, Default)]
pub struct UnfoldKeyValueCacheTransform;

impl ModelTransform for UnfoldKeyValueCacheTransform {
    fn name(&self) -> StaticName {
        "unfold_kv_cache".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        let kv_node_ids: Vec<usize> = model
            .nodes()
            .iter()
            .filter(|n| n.op_as::<ops::DynKeyValueCache>().is_some())
            .map(|n| n.id)
            .collect();
        for id in kv_node_ids {
            ops::unfold_kv_cache(model, id)?;
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct DetectDiagGatherTransform;

impl ModelTransform for DetectDiagGatherTransform {
    fn name(&self) -> StaticName {
        "detect_diag_gather".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("detect-diag-gather", ops::diag_gather_rule)
            .rewrite(&(), model)
    }
}

// TODO: This is why Transform should be renamed to Remodel
#[derive(Debug, Default)]
pub struct TransformersTransform;

impl ModelTransform for TransformersTransform {
    fn name(&self) -> StaticName {
        "transformers_detect_all".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        KeyValueCacheTransform.transform(model)?;

        Rewriter::default()
            .with_rule_for("detect-rotate-half", ops::rotate_half_rule)
            .with_rule_for("detect-apply-rope", ops::apply_rope_rule)
            .with_rule_for("detect-scaled-masked-softmax", ops::scaled_masked_softmax_rule)
            .with_rule_for("detect-sdpa", ops::detect_sdpa_rule)
            .with_rule_for("detect-sdpa-chain", ops::detect_sdpa_chain_rule)
            .with_rule_for("detect-sdpa-kv-cache-broadcast", ops::fuse_kv_cache_broadcast_rule)
            .with_rule_for("detect-diag-gather", ops::diag_gather_rule)
            .rewrite(&(), model)
    }
}

/// Opt-in recognition of split rotary embeddings using ApplyRope.
#[derive(Debug, Default)]
pub struct SplitRopeTransform;

impl ModelTransform for SplitRopeTransform {
    fn name(&self) -> StaticName {
        "experimental_split_rope".into()
    }
    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("split-rope", ops::apply_rope::split_apply_rope_rule)
            .rewrite(&(), model)
    }
}

/// Opt-in grouped and MHA conversion using SDPA accumulation and rounding.
#[derive(Debug, Default)]
pub struct GroupedMaskedSdpaTransform;

impl ModelTransform for GroupedMaskedSdpaTransform {
    fn name(&self) -> StaticName {
        "experimental_grouped_masked_sdpa".into()
    }
    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for(
                "grouped-masked-sdpa",
                ops::detect_grouped_masked_sdpa::detect_grouped_masked_sdpa_rule,
            )
            .with_rule_for(
                "masked-mha-sdpa",
                ops::detect_grouped_masked_sdpa::detect_masked_mha_sdpa_rule,
            )
            .rewrite(&(), model)
    }
}

/// Opt-in sink attention conversion using SDPA accumulation and rounding.
#[derive(Debug, Default)]
pub struct SinkSdpaTransform;

impl ModelTransform for SinkSdpaTransform {
    fn name(&self) -> StaticName {
        "experimental_sink_sdpa".into()
    }
    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        Rewriter::default()
            .with_rule_for("sink-sdpa", ops::detect_sink_sdpa::detect_sink_sdpa_rule)
            .rewrite(&(), model)
    }
}
