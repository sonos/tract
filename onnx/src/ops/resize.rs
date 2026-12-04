use crate::model::ParsingContext;
use crate::pb::*;
use tract_hir::internal::*;
use tract_nnef::tract_core::ops::nn::resize::{CoordTransformer, Interpolator};
use tract_nnef::tract_num_traits::Zero as _;
use tract_onnx_opl::resize::{AspectRatio, CoordTransform, Nearest, Resize};

pub fn resize(
    ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let op = match ctx.onnx_operator_set_version {
        10 => resize_10(node)?,
        11..=12 => resize_11(node)?,
        13..=17 => resize_13(node)?,
        18.. => resize_18(node)?,
        v => bail!("Unsupported operator set for Resize operator ({v})"),
    };
    Ok((expand(ResizeInference(op)), vec![]))
}

fn resize_10(node: &NodeProto) -> TractResult<Resize> {
    Ok(Resize {
        coord_transformer: CoordTransform::Plain(CoordTransformer::Asymmetric),
        optional_roi_input: None,
        optional_scales_input: Some(1),
        optional_sizes_input: None,
        ..common(node)?
    })
}

fn resize_11(node: &NodeProto) -> TractResult<Resize> {
    let mut options = crate::model::optional_inputs(node).skip(3);
    Ok(Resize {
        optional_roi_input: Some(1),
        optional_scales_input: Some(2),
        optional_sizes_input: options.next().unwrap(),
        ..common(node)?
    })
}

fn resize_13(node: &NodeProto) -> TractResult<Resize> {
    let mut options = crate::model::optional_inputs(node).skip(1);
    Ok(Resize {
        optional_roi_input: options.next().unwrap(),
        optional_scales_input: options.next().unwrap(),
        optional_sizes_input: options.next().unwrap(),
        ..common(node)?
    })
}

fn resize_18(node: &NodeProto) -> TractResult<Resize> {
    let mut options = crate::model::optional_inputs(node).skip(1);
    Ok(Resize {
        axes: node.get_attr_opt_vec("axes")?,
        antialias: node.get_attr_opt::<i64>("antialias")?.unwrap_or(0) != 0,
        keep_aspect_ratio_policy: AspectRatio::parse(
            node.get_attr_opt("keep_aspect_ratio_policy")?.unwrap_or("stretch"),
        )?,
        optional_roi_input: options.next().unwrap(),
        optional_scales_input: options.next().unwrap(),
        optional_sizes_input: options.next().unwrap(),
        ..common(node)?
    })
}

/// The attributes every Resize opset shares. `axes`, `antialias` and
/// `keep_aspect_ratio_policy` arrive with opset 18 and stay at their neutral
/// value below it.
fn common(node: &NodeProto) -> TractResult<Resize> {
    let extrapolation_value: f32 = node.get_attr_opt("extrapolation_value")?.unwrap_or(0.0);
    Ok(Resize {
        axes: None,
        antialias: false,
        keep_aspect_ratio_policy: AspectRatio::Stretch,
        coord_transformer: coord_transformer_from_node(node)?,
        interpolator: interpolator_from_node(node)?,
        nearest: nearest_from_node(node)?,
        cubic_coeff_a_bits: cubic_coeff_a_from_node(node)?,
        exclude_outside: exclude_outside_from_node(node)?,
        extrapolation_value_bits: extrapolation_value.to_bits(),
        optional_roi_input: None,
        optional_scales_input: None,
        optional_sizes_input: None,
        runtime_dims: vec![],
    })
}

fn coord_transformer_from_node(node: &NodeProto) -> TractResult<CoordTransform> {
    CoordTransform::parse(
        node.get_attr_opt("coordinate_transformation_mode")?.unwrap_or("half_pixel"),
    )
}

fn interpolator_from_node(node: &NodeProto) -> TractResult<Interpolator> {
    Interpolator::parse(node.get_attr_opt("mode")?.unwrap_or("nearest"))
}

fn nearest_from_node(node: &NodeProto) -> TractResult<Nearest> {
    Nearest::parse(node.get_attr_opt("nearest_mode")?.unwrap_or("round_prefer_floor"))
}

fn cubic_coeff_a_from_node(node: &NodeProto) -> TractResult<u32> {
    let coeff: f32 = node.get_attr_opt("cubic_coeff_a")?.unwrap_or(-0.75);
    Ok(coeff.to_bits())
}

fn exclude_outside_from_node(node: &NodeProto) -> TractResult<bool> {
    Ok(node.get_attr_opt::<i64>("exclude_outside")?.unwrap_or(0) != 0)
}

#[derive(Clone, Debug)]
struct ResizeInference(Resize);

impl Expansion for ResizeInference {
    fn name(&self) -> StaticName {
        "Resize".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        let op = &self.0;
        check_output_arity(outputs, 1)?;
        s.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        s.equals(&inputs[0].rank, &outputs[0].rank)?;
        if let Some(scales) = op.optional_scales_input {
            s.given(&inputs[scales].shape[0], move |s, len| {
                if len.is_zero() {
                    rules_with_sizes(op, s, inputs, outputs)
                } else {
                    rules_with_scales(op, s, inputs, outputs)
                }
            })
        } else if op.optional_sizes_input.is_some() {
            rules_with_sizes(op, s, inputs, outputs)
        } else {
            bail!("Resize with neither scales nor sizes")
        }
    }

    fn wire(
        &self,
        name: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let mut op = self.0.clone();
        if op.runtime_dims.is_empty()
            && let Some(ix) = op.optional_scales_input
            && model.outlet_fact(inputs[ix])?.konst.is_none()
        {
            op.runtime_dims = runtime_resize_dims(model, inputs[ix], inputs[0], &op)?;
        }
        model.wire_node(name, op, inputs)
    }
}

/// Axes of a non-constant scale tensor that are not the constant 1.
///
/// A concat of a constant prefix and a runtime ratio keeps the constant-1
/// axes at the input length and mints a symbol for the rest.
/// The symbol is bound at eval to `floor(n * scale)`.
fn runtime_resize_dims(
    model: &TypedModel,
    scales: OutletId,
    input: OutletId,
    op: &Resize,
) -> TractResult<Vec<(usize, Symbol)>> {
    let rank = model.outlet_fact(input)?.rank();
    let axes = op.resized_axes(rank)?;
    let known = partial_scales(model, scales)?;
    ensure!(
        known.len() == axes.len(),
        "Resize scales length {} does not match resized axes {}",
        known.len(),
        axes.len()
    );
    let mut dims = vec![];
    for (&axis, slot) in axes.iter().zip(known) {
        match slot {
            Some(scale) if (scale - 1.0).abs() <= 1e-6 => {}
            Some(scale) => bail!(
                "Resize axis {axis} has constant scale {scale} beside a runtime scale. Fold the scale tensor, or leave every non-1 axis runtime."
            ),
            None => dims.push((axis, model.symbols.new_with_prefix("resize"))),
        }
    }
    Ok(dims)
}

fn partial_scales(model: &TypedModel, outlet: OutletId) -> TractResult<Vec<Option<f32>>> {
    let fact = model.outlet_fact(outlet)?;
    if let Some(konst) = &fact.konst {
        let values = konst.cast_to::<f32>()?;
        let values = values.try_as_plain_ram()?.as_slice::<f32>()?;
        return Ok(values.iter().copied().map(Some).collect());
    }
    let node = model.node(outlet.node);
    if outlet.slot == 0
        && let Some(concat) = node.op_as::<tract_hir::tract_core::ops::array::TypedConcat>()
        && concat.axis == 0
    {
        let mut acc = vec![];
        for input in &node.inputs {
            acc.extend(partial_scales(model, *input)?);
        }
        return Ok(acc);
    }
    let len = fact
        .shape
        .as_concrete()
        .filter(|s| s.len() == 1)
        .map(|s| s[0])
        .context("Resize runtime scales must be a vector of known length")?;
    Ok(vec![None; len])
}

fn rules_with_scales<'r, 'p: 'r, 's: 'r>(
    op: &'s Resize,
    s: &mut Solver<'r>,
    inputs: &'p [TensorProxy],
    outputs: &'p [TensorProxy],
) -> InferenceResult {
    let scales_input = op.optional_scales_input.unwrap();
    let scales = &inputs[scales_input];
    s.equals(&scales.datum_type, f32::datum_type())?;
    s.equals(&scales.rank, 1)?;
    s.given(&inputs[0].rank, move |s, rank| {
        s.equals(&scales.shape[0], op.resized_axes(rank as usize)?.len().to_dim())
    })?;
    s.given_2(&inputs[0].shape, &inputs[scales_input].value, move |s, input_shape, scales| {
        let output_size = op.compute_output_shape(&input_shape, Some(scales.as_ref()), None)?;
        let rank = input_shape.len();
        for i in 0..rank {
            s.equals(&outputs[0].shape[i], output_size[i].to_dim())?;
        }
        Ok(())
    })
}

fn rules_with_sizes<'r, 'p: 'r, 's: 'r>(
    op: &'s Resize,
    s: &mut Solver<'r>,
    inputs: &'p [TensorProxy],
    outputs: &'p [TensorProxy],
) -> InferenceResult {
    let sizes = &inputs[op.optional_sizes_input.unwrap()];
    s.equals(&sizes.rank, 1)?;
    s.given(&inputs[0].rank, move |s, rank| {
        s.equals(&sizes.shape[0], op.resized_axes(rank as usize)?.len().to_dim())
    })?;
    s.given_2(&inputs[0].shape, &sizes.value, move |s, input_shape, sizes| {
        let output_size = op.compute_output_shape(&input_shape, None, Some(sizes.as_ref()))?;
        for (i, dim) in output_size.iter().enumerate() {
            s.equals(&outputs[0].shape[i], dim.to_dim())?;
        }
        Ok(())
    })
}
