//! Layout planner: decides per region whether depthwise convolutions and the ops around them run channel-last.
//!
//! Declutter leaves convolutions channel-first. [`TypedModel::optimize`] first calls [`plan`] on the decluttered model
//! with [`LayoutPolicy::Rule`]; the Metal and CUDA transforms call it with [`LayoutPolicy::All`] before lowering. Each
//! depthwise convolution the host has a channel-last kernel for seeds a region: its channel-last request propagated as
//! far as `change_axes` goes, so the seeds of one block share a region. Under the rule, a region is flipped when most of
//! its depthwise work, weighted by multiply-adds, is in convolutions that [`prefer_channel_last`].
//! `TRACT_DISABLE_LAYOUT_PLANNER` keeps every region channel-first; `TRACT_LAYOUT_PLANNER_FLIP_ALL` turns the rule into
//! [`LayoutPolicy::All`].

use std::collections::HashSet;

use crate::internal::*;
use crate::ops::change_axes::AxisChange;
use crate::ops::cnn::Conv;
use crate::optim::change_axes::change_axes;

crate::declare_knob!(
    scopable TRACT_DISABLE_LAYOUT_PLANNER,
    bool,
    false,
    "Keep depthwise convolutions and their regions channel-first instead of letting the layout planner move some of \
     them channel-last. Read when the model is optimized or lowered to a GPU."
);

crate::declare_knob!(
    scopable TRACT_LAYOUT_PLANNER_FLIP_ALL,
    bool,
    false,
    "Make the layout planner move every region it can channel-last, ignoring its rule. A measurement aid. Read when \
     the model is optimized."
);

/// Which regions [`plan`] flips channel-last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutPolicy {
    /// The regions whose depthwise convolutions [`prefer_channel_last`].
    Rule,
    /// Every region.
    All,
}

/// Fewest channels for a depthwise convolution to prefer channel-last.
pub const MIN_CHANNEL_LAST_CHANNELS: usize = 128;

/// Whether a depthwise convolution with `channels` channels and output rows `width` long prefers channel-last, and its
/// multiply-adds. Channel-last vectorizes and threads along the channels and channel-first along the rows, so it
/// prefers the layout whose innermost axis is longer, with at least [`MIN_CHANNEL_LAST_CHANNELS`] channels to fill
/// vector lanes and cores. A strided convolution always prefers channel-last: channel-first reads its rows with a
/// stride, channel-last still reads contiguous channels.
pub fn prefer_channel_last(
    model: &TypedModel,
    conv: &TypedNode,
) -> TractResult<Option<(bool, usize)>> {
    let Some(op) = conv.op_as::<Conv>() else { return Ok(None) };
    let input =
        op.pool_spec.data_format.shape(model.outlet_fact(conv.inputs[0])?.shape.to_tvec())?;
    let output = op.pool_spec.data_format.shape(conv.outputs[0].fact.shape.to_tvec())?;
    let (Ok(channels), Some(Ok(width)), Ok(points)) = (
        input.c().to_usize(),
        output.hw_dims().last().map(|w| w.to_usize()),
        output.hw_dims().iter().product::<TDim>().to_usize(),
    ) else {
        return Ok(None);
    };
    let taps: usize = op.pool_spec.kernel_shape.iter().product();
    let strided = op.pool_spec.strides().iter().any(|s| *s > 1);
    let channel_last = strided || channels >= MIN_CHANNEL_LAST_CHANNELS.max(width);
    Ok(Some((channel_last, channels * points * taps)))
}

/// The patch propagating the channel-last request of convolution `conv` through the decluttered `model`, if it
/// propagates.
fn seed_patch(model: &TypedModel, conv: &str) -> TractResult<Option<TypedModelPatch>> {
    let node = model.node_by_name(conv)?;
    let Some((io, op)) = node.op_as::<Conv>().and_then(|c| c.channel_last_request()) else {
        return Ok(None);
    };
    let mut interfaces = model.output_outlets()?.to_vec();
    interfaces.extend(model.input_outlets()?.iter());
    let change = AxisChange { outlet: io.as_outlet(node), op };
    Ok(change_axes(model, &change, &interfaces, &[], &mut HashSet::default())?
        .map(|(patch, _)| patch))
}

fn is_channel_last(model: &TypedModel, conv: &str) -> bool {
    model
        .node_by_name(conv)
        .ok()
        .and_then(|n| n.op_as::<Conv>())
        .is_some_and(|c| c.pool_spec.data_format.c_is_last())
}

/// One region the planner considered: the depthwise convolutions it covers and the decision.
#[derive(Clone, Debug)]
pub struct RegionPlan {
    pub convs: Vec<String>,
    pub flipped: bool,
}

/// Flip the regions of the decluttered, channel-first `model` that `policy` selects, and return the regions considered.
/// No-op when the host has no channel-last depthwise kernel, no convolution asks for it, or
/// `TRACT_DISABLE_LAYOUT_PLANNER` is set.
pub fn plan(model: &mut TypedModel, policy: LayoutPolicy) -> TractResult<Vec<RegionPlan>> {
    if TRACT_DISABLE_LAYOUT_PLANNER.get() {
        return Ok(vec![]);
    }
    let policy = if TRACT_LAYOUT_PLANNER_FLIP_ALL.get() { LayoutPolicy::All } else { policy };
    let seeds: Vec<String> = model
        .nodes()
        .iter()
        .filter(|n| n.op_as::<Conv>().is_some_and(|c| c.channel_last_request().is_some()))
        .map(|n| n.name.clone())
        .collect();
    let mut regions: Vec<RegionPlan> = vec![];
    for seed in &seeds {
        if regions.iter().any(|r| r.convs.contains(seed)) {
            continue;
        }
        let Some(patch) = seed_patch(model, seed)? else { continue };
        let mut patched = model.clone();
        patch.apply(&mut patched)?;
        let convs: Vec<String> =
            seeds.iter().filter(|s| is_channel_last(&patched, s)).cloned().collect();
        if !convs.contains(seed) {
            continue;
        }
        let (mut for_cl, mut total) = (0, 0);
        for conv in &convs {
            if let Some((cl, work)) = prefer_channel_last(model, model.node_by_name(conv)?)? {
                total += work;
                for_cl += cl as usize * work;
            }
        }
        let flipped = policy == LayoutPolicy::All || (total > 0 && 2 * for_cl >= total);
        regions.push(RegionPlan { convs, flipped });
    }
    if regions.iter().any(|r| r.flipped) {
        for region in regions.iter().filter(|r| r.flipped) {
            if let Some(patch) = seed_patch(model, &region.convs[0])? {
                patch.apply(model)?;
            }
        }
        model.declutter()?;
    }
    for r in &regions {
        info!(
            "Layout region {:?}: {}",
            r.convs,
            if r.flipped { "channel-last" } else { "channel-first" }
        );
    }
    Ok(regions)
}
