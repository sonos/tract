use crate::internal::*;
use crate::ops::array::MultiBroadcastTo;
use crate::ops::cnn::KernelFormat;
use crate::ops::cnn::PoolSpec;
use crate::ops::cnn::wire_reshape_bias_for_bin;
use crate::ops::einsum::EinSum;

/// Transposed convolution of `input` by `kernel`, plus `bias`. Float only.
///
/// The type fields follow [`EinSum`]'s: `compute_dt` is the accumulation type, `None` leaving
/// it to [`crate::ops::default_compute_dt`], the input type, the only one implemented, so an
/// explicit value must match it; `out_dt` is the output type, the input type.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct Deconv {
    pub pool_spec: PoolSpec,
    pub kernel_format: KernelFormat,
    pub adjustments: TVec<usize>,
    pub group: usize,
    pub compute_dt: Option<DatumType>,
    pub out_dt: DatumType,
}

impl Deconv {
    /// A deconvolution producing `out_dt`, its input type, with the compute type unspecified.
    pub fn with_default_compute(
        pool_spec: PoolSpec,
        kernel_format: KernelFormat,
        adjustments: TVec<usize>,
        group: usize,
        out_dt: DatumType,
    ) -> Deconv {
        Deconv { pool_spec, kernel_format, adjustments, group, compute_dt: None, out_dt }
    }

    /// Whether every output pixel receives exactly one kernel tap whatever the input size:
    /// on each spatial axis the kernel extent equals the stride, with no dilation, no
    /// adjustment and no padding. `DeconvSum` then takes the bias unbroadcast.
    fn taps_never_overlap(&self) -> bool {
        let strides = self.pool_spec.strides();
        let dilations = self.pool_spec.dilations();
        (0..self.pool_spec.rank()).all(|ax| {
            self.pool_spec.kernel_shape[ax] == strides[ax]
                && dilations[ax] == 1
                && self.adjustments[ax] == 0
                && self.pool_spec.padding.valid_dim(ax, false)
        })
    }

    fn wire_with_deconv_sum(
        &self,
        name: &str,
        target: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let input_shape = target.outlet_fact(inputs[0])?.shape.clone();
        let shape = self.pool_spec.data_format.shape(input_shape.to_tvec())?;
        let geo_dim = shape.hw_dims().iter().product();

        // collapse H and W together in input: (N) I HW or (N) HW I
        let mut input = target.wire_node(
            format!("{name}.reshaped_input"),
            AxisOp::Reshape(shape.h_axis(), shape.hw_dims().into(), tvec!(geo_dim)),
            &[inputs[0]],
        )?;

        // rework input to (N) (G) I/G HW or (N) (G) HW I/G
        if self.group != 1 {
            // input is (N) HW I or (N) I HW
            let i_axis = self.pool_spec.data_format.has_n() as usize
                + self.pool_spec.data_format.c_is_last() as usize;
            let i_dim = target.outlet_fact(input[0])?.shape[i_axis].clone();
            input = target.wire_node(
                format!("{name}.reshaped_input_for_group"),
                AxisOp::Reshape(
                    i_axis,
                    tvec![i_dim.clone()],
                    tvec!(self.group.to_dim(), i_dim / self.group),
                ),
                &input,
            )?;
            if self.pool_spec.data_format.c_is_last() {
                input = target.wire_node(
                    format!("{name}.group_axis_left"),
                    AxisOp::Move(
                        self.pool_spec.data_format.has_n() as usize + 1,
                        self.pool_spec.data_format.has_n() as usize,
                    ),
                    &input,
                )?;
            }
        }

        let mut kernel = tvec!(inputs[1]);
        let kernel_fact = target.outlet_fact(kernel[0])?.clone();
        for (ix, op) in self
            .kernel_format
            .kernel_as_group_o_i_hw_ops(&kernel_fact.shape, self.group)
            .into_iter()
            .enumerate()
        {
            kernel = target.wire_node(format!("{name}.kernel.{ix}"), op, &kernel)?;
        }

        kernel = target.wire_node(format!("{name}.kernel.mv_i"), AxisOp::Move(2, 3), &kernel)?;
        kernel =
            AxisOp::wire_collapse_axis(target, format!("{name}.kernel.col_ohw"), kernel[0], 1)?;
        if self.group == 1 {
            kernel = target.wire_node(format!("{name}.kernel.rm_g"), AxisOp::Rm(0), &kernel)?;
        }
        // Depthwise deconvolution: the einsum's contraction dim is I/G == 1, so it
        // degenerates to an outer product that materialises `[N, C, HkWk, HW]` for
        // DeconvSum to scatter -- and most of it lands out of bounds and is discarded
        // (GTCRN: 3267 products per channel for 33 outputs). Fold the multiply into the
        // accumulation instead.
        // Rank 2 only: that is the path with the specialised pointer walk. The generic
        // fused loop builds a coordinate per output element and is far slower than the
        // einsum it would replace, so anything else keeps the existing lowering.
        let is_depthwise = self.group > 1
            && self.group == self.pool_spec.input_channels
            && self.group == self.pool_spec.output_channels
            && self.pool_spec.rank() == 2;
        if is_depthwise
            && !self.pool_spec.data_format.c_is_last()
            && !super::deconv_sum::TRACT_DISABLE_DEPTHWISE_DECONV.get()
        {
            let mut bias = wire_reshape_bias_for_bin(
                target,
                format!("{name}.reshape_bias"),
                inputs[2],
                shape.rank(),
                shape.c_axis(),
                self.pool_spec.output_channels,
            )?[0];
            let output_shape =
                super::output_shape(&self.pool_spec, &shape.shape, &self.adjustments)?;
            bias = target.wire_node(
                format!("{name}.broadcast_bias"),
                MultiBroadcastTo { shape: output_shape.into() },
                &[bias],
            )?[0];
            return target.wire_node(
                format!("{name}.depthwise_deconv_sum"),
                super::deconv_sum::DepthwiseDeconv::new(
                    self.pool_spec.clone(),
                    self.kernel_format,
                    input_shape,
                    self.adjustments.clone(),
                    self.group,
                ),
                &[kernel[0], input[0], bias],
            );
        }

        let mut expr = if self.pool_spec.data_format.c_is_last() {
            "gmk,Ngnk->Ngmn".to_string()
        } else {
            "gmk,Ngkn->Ngmn".to_string()
        };
        if !self.pool_spec.data_format.has_n() {
            expr = expr.replace('N', "");
        }
        if self.group == 1 {
            expr = expr.replace('g', "");
        }
        let einsum = target.wire_node(
            format!("{name}.einsum"),
            EinSum::new(expr.parse()?, kernel_fact.datum_type),
            &[kernel[0], input[0]],
        )?;

        let mut bias = wire_reshape_bias_for_bin(
            target,
            format!("{name}.reshape_bias"),
            inputs[2],
            shape.rank(),
            shape.c_axis(),
            self.pool_spec.output_channels,
        )?[0];
        if !self.taps_never_overlap() {
            let output_shape =
                super::output_shape(&self.pool_spec, &shape.shape, &self.adjustments)?;
            bias = target.wire_node(
                format!("{name}.broadcast_bias"),
                MultiBroadcastTo { shape: output_shape.into() },
                &[bias],
            )?[0];
        }

        // einsum must be (N_)CHkWk_HW
        let deconv_sum = target.wire_node(
            format!("{name}.deconv_sum"),
            super::deconv_sum::DeconvSum::new(
                self.pool_spec.clone(),
                self.kernel_format,
                input_shape,
                self.adjustments.clone(),
                self.group,
            ),
            &[einsum[0], bias],
        )?;
        Ok(deconv_sum)
    }
}

impl Op for Deconv {
    fn name(&self) -> StaticName {
        "Deconv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("{:?}", self.pool_spec)])
    }

    op_as_typed_op!();
}

impl EvalOp for Deconv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 3);
        if inputs[0].datum_type() == DatumType::BF16 {
            return crate::ops::cast::eval_op_bf16_through_f32(inputs, |inputs| {
                self.eval(_ctx, inputs)
            });
        }
        let mut model = TypedModel::default();
        let inputs = inputs
            .into_iter()
            .enumerate()
            .map(|(ix, input)| model.add_const(format!("s{ix}"), input.into_tensor()))
            .collect::<TractResult<TVec<OutletId>>>()?;
        let output = self.wire_with_deconv_sum("adhoc", &mut model, &inputs)?;
        model.select_output_outlets(&output)?;
        model.into_runnable()?.run(tvec![]).context("In adhoc deconvolution eval")
    }
}

impl TypedOp for Deconv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 3);
        let x_fact = inputs[0];
        let k_fact = inputs[1];
        ensure!(
            &self.pool_spec.input_channels.to_dim()
                == self.pool_spec.data_format.shape(&inputs[0].shape)?.c()
        );
        ensure!(
            self.pool_spec.input_channels.to_dim()
                == *self.kernel_format.input_channels(&k_fact.shape, self.group)
        );
        let default_compute_dt = crate::ops::default_compute_dt(inputs.iter().copied(), false)?;
        ensure!(
            self.compute_dt.is_none_or(|dt| dt == default_compute_dt),
            "Deconvolution computes in {default_compute_dt:?}, got compute_dt {:?}",
            self.compute_dt
        );
        ensure!(
            self.out_dt == x_fact.datum_type,
            "Deconvolution out_dt must be its input type, got {:?} for {x_fact:?}",
            self.out_dt
        );
        let output_shape = super::output_shape(&self.pool_spec, &x_fact.shape, &self.adjustments)?;
        Ok(tvec!(self.out_dt.fact(&output_shape)))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        let fact = &inputs[0];
        let k_fact = &inputs[1];
        let shape = self.pool_spec.data_format.shape(&fact.shape)?;
        let mut axes = AxesMapping::disconnected(inputs, outputs)?
            .renaming((InOut::In(0), shape.c_axis()), 'I')?
            .renaming((InOut::Out(0), shape.c_axis()), 'O')?;
        if let Some(n_axis) = shape.n_axis() {
            axes = axes
                .renaming((InOut::In(0), n_axis), 'N')?
                .linking('N', (InOut::Out(0), n_axis))?;
        }
        let h_axis = shape.h_axis();
        let geo = "HWXYZ".chars().chain('a'..);
        let kernel_spatial_shape = self.kernel_format.spatial_shape(&k_fact.shape);
        for ((ix, dim), repr) in kernel_spatial_shape.iter().enumerate().zip(geo) {
            if dim.is_one()
                && self.pool_spec.stride(ix) == 1
                && self.pool_spec.padding.valid_dim(ix, true)
                && self.adjustments[ix] == 0
            {
                axes = axes
                    .renaming((InOut::In(0), ix + h_axis), repr)?
                    .linking((InOut::In(0), ix + h_axis), (InOut::Out(0), ix + h_axis))?;
            }
        }
        Ok(axes)
    }

    /// Channel moves and batch-axis changes on the data, through `PoolSpec::change_axes`. The
    /// kernel and bias keep their layout.
    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        rule_if!(io == InOut::In(0) || io == InOut::Out(0));
        let shape = model.outlet_fact(node.inputs[0])?.shape.to_tvec();
        rule_if_some!(pool_spec = self.pool_spec.change_axes(&shape, change)?);
        let op = Deconv { pool_spec, ..self.clone() };
        Ok(Some(AxisChangeConsequence::substitute(op).wire_in(0, change).wire_out(0, change)))
    }

    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if model.outlet_fact(node.inputs[0])?.datum_type == DatumType::BF16 {
            let f32_op = Deconv {
                compute_dt: Some(f32::datum_type()),
                out_dt: f32::datum_type(),
                ..self.clone()
            };
            return crate::ops::cast::wire_bf16_through_f32(model, node, f32_op, &[]).map(Some);
        }
        let mut patch = TypedModelPatch::default();
        let inputs = patch.taps(model, &node.inputs)?;
        let output = self
            .wire_with_deconv_sum(&node.name, &mut patch, &inputs)
            .context("In wire_with_deconv_sum")?;
        patch.shunt_outside(model, node.id.into(), output[0])?;
        Ok(Some(patch))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::PaddingSpec;
    use crate::ops::nn::DataFormat;

    #[test]
    fn channel_move_folds_into_deconv() -> TractResult<()> {
        let pool_spec = PoolSpec::new(
            DataFormat::NCHW,
            tvec![3, 3],
            PaddingSpec::Valid,
            None,
            Some(tvec![2, 2]),
            3,
            2,
        );
        let op = Deconv::with_default_compute(
            pool_spec,
            KernelFormat::OIHW,
            tvec![0, 0],
            1,
            f32::datum_type(),
        );
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 4, 5, 3]))?;
        let nchw = model.wire_node("to_nchw", AxisOp::Move(3, 1), &[x])?[0];
        let kernel = Tensor::from_shape(
            &[2, 3, 3, 3],
            &(0..54).map(|i| ((i * 5) % 7) as f32 - 3.0).collect::<Vec<_>>(),
        )?;
        let kernel = model.add_const("kernel", kernel)?;
        let bias = model.add_const("bias", tensor1(&[0.5f32, -1.0]))?;
        let deconv = model.wire_node("deconv", op, &[nchw, kernel, bias])?;
        let out = model.wire_node("to_nhwc", AxisOp::Move(1, 3), &deconv)?;
        model.select_output_outlets(&out)?;
        let input = Tensor::from_shape(
            &[1, 4, 5, 3],
            &(0..60).map(|i| (i % 9) as f32 - 4.0).collect::<Vec<_>>(),
        )?;
        let reference = model.clone().into_runnable()?.run(tvec!(input.clone().into_tvalue()))?;
        let decluttered = model.into_decluttered()?;
        ensure!(!decluttered.nodes().iter().any(|n| n.op_is::<AxisOp>()), "{decluttered}");
        let formats: Vec<_> = decluttered
            .nodes()
            .iter()
            .filter_map(|n| n.op_as::<Deconv>().map(|d| d.pool_spec.data_format))
            .collect();
        ensure!(formats == [DataFormat::NHWC], "{decluttered}");
        let found = decluttered.into_runnable()?.run(tvec!(input.into_tvalue()))?;
        found[0].close_enough(&reference[0], Approximation::Exact)
    }
}
