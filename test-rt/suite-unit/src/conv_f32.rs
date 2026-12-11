use std::ops::Range;

use super::*;
use infra::*;
use proptest::collection::vec;
use tract_itertools::izip;

#[derive(Debug, Clone, Default)]
pub struct ConvProblemParams {
    pub no_group: bool,
    pub no_stride: bool,
    pub no_arbitrary_grouping: bool,
    pub geo_rank: Option<Range<usize>>,
    pub no_batch: bool,
    pub no_dilations: bool,
    pub no_bias: bool,
}

#[derive(Debug, Clone)]
pub struct ConvProblem {
    pub shape_in: DataShape,
    pub kernel_format: KernelFormat,
    pub group: usize,
    pub data: ArrayD<f32>,
    pub kernel: ArrayD<f32>,
    pub bias: Option<ArrayD<f32>>,
    pub pad: PaddingSpec,
    pub strides: TVec<usize>,
    pub dilations: TVec<usize>,
}

impl ConvProblem {
    pub fn geo_ker(&self) -> &[usize] {
        &self.kernel.shape()[self.kernel_format.h_axis()..][..self.shape_in.hw_rank()]
    }

    pub fn reference(&self) -> ArrayD<f32> {
        assert_eq!(self.data.shape(), &*self.shape_in.shape, "inconsistent shapes in test");
        let n = *self.shape_in.n().unwrap_or(&1);
        let ci_per_g = self.shape_in.c() / self.group;
        let co_per_g = match self.kernel_format {
            KernelFormat::OIHW => self.kernel.shape()[0] / self.group,
            KernelFormat::HWIO => self.kernel.shape()[self.kernel.ndim() - 1],
            KernelFormat::OHWI => self.kernel.shape()[0],
        };
        assert_eq!(self.strides.len(), self.geo_ker().len());
        assert_eq!(self.dilations.len(), self.geo_ker().len());
        let (shape_out, left_pads): (TVec<_>, TVec<_>) = match &self.pad {
            PaddingSpec::Valid => {
                izip!(self.shape_in.hw_dims(), self.geo_ker(), &self.strides, &self.dilations)
                    .map(|(i, k, s, d)| {
                        let kf = (k - 1) * d + 1;
                        let out = (*i + 1).saturating_sub(kf).divceil(*s);
                        (out, 0)
                    })
                    .unzip()
            }
            PaddingSpec::SameUpper => {
                izip!(self.shape_in.hw_dims(), self.geo_ker(), &self.strides, &self.dilations)
                    .map(|(input, k, stride, d)| {
                        let kf = (k - 1) * d + 1;
                        let out = input.divceil(*stride);
                        let pad = ((out - 1) * stride + kf).saturating_sub(*input);
                        (out, pad / 2)
                    })
                    .unzip()
            }
            PaddingSpec::SameLower => {
                izip!(self.shape_in.hw_dims(), self.geo_ker(), &self.strides, &self.dilations)
                    .map(|(input, k, stride, d)| {
                        let kf = (k - 1) * d + 1;
                        let out = input.divceil(*stride);
                        let pad = ((out - 1) * stride + kf).saturating_sub(*input);
                        (out, pad.divceil(2))
                    })
                    .unzip()
            }
            PaddingSpec::Explicit(l, r) => {
                izip!(self.shape_in.hw_dims(), self.geo_ker(), &self.strides, &self.dilations, l, r)
                    .map(|(input, k, stride, d, l, r)| {
                        let kf = (k - 1) * d + 1;
                        let out = (input + l + r).saturating_sub(kf) / *stride + 1;
                        (out, *l)
                    })
                    .unzip()
            }
            PaddingSpec::ExplicitOnnxPool(l, r, ceil) => {
                izip!(self.shape_in.hw_dims(), self.geo_ker(), &self.strides, &self.dilations, l, r)
                    .map(|(input, k, stride, d, l, r)| {
                        let kf = (k - 1) * d + 1;
                        let mut out = if *ceil {
                            (input + l + r).saturating_sub(kf).divceil(*stride) + 1
                        } else {
                            (input + l + r).saturating_sub(kf) / *stride + 1
                        };

                        // pytorch semantics diverge from onnx (and onnx are super weird)
                        // https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/Pool.h#L48C2-L54C6
                        if *ceil && (out - 1) * stride >= input + l {
                            out -= 1;
                        }
                        (out, *l)
                    })
                    .unzip()
            }
        };
        let shape_out = self
            .shape_in
            .fmt
            .from_n_c_hw(self.shape_in.n().cloned().unwrap_or(1), co_per_g * self.group, shape_out)
            .unwrap();
        let mut out = ArrayD::zeros(&*shape_out.shape);
        for n in 0..n {
            for g in 0..self.group {
                for geo_out in indices(shape_out.hw_dims()) {
                    let mut output_coords: TVec<usize> = geo_out.slice().into();
                    if self.shape_in.fmt.has_n() {
                        output_coords.insert(0, n);
                    }
                    output_coords.insert(shape_out.c_axis(), 0);
                    for geo_ker in indices(self.geo_ker()) {
                        let input_coords: TVec<isize> = izip!(
                            geo_out.slice(),
                            geo_ker.slice(),
                            &left_pads,
                            &self.strides,
                            &self.dilations
                        )
                        .map(|(out, ker, pad, stride, dil)| {
                            *out as isize * *stride as isize + (ker * dil) as isize - *pad as isize
                        })
                        .collect();
                        if izip!(&input_coords, self.shape_in.hw_dims())
                            .any(|(c, i)| *c < 0 || *c >= *i as isize)
                        {
                            continue;
                        }
                        let mut input_coords: TVec<usize> =
                            input_coords.into_iter().map(|d| d as usize).collect();
                        if self.shape_in.fmt.has_n() {
                            input_coords.insert(0, n);
                        }
                        input_coords.insert(self.shape_in.c_axis(), 0);
                        let mut kernel_coords: TVec<usize> = geo_ker.slice().into();
                        let (o_range, i_range) = match self.kernel_format {
                            KernelFormat::OIHW => {
                                kernel_coords.insert(0, 0);
                                kernel_coords.insert(0, 0);
                                (g * co_per_g..(g + 1) * co_per_g, 0..ci_per_g)
                            }
                            KernelFormat::HWIO => {
                                kernel_coords.push(0);
                                kernel_coords.push(0);
                                (0..co_per_g, g * ci_per_g..(g + 1) * ci_per_g)
                            }
                            KernelFormat::OHWI => {
                                kernel_coords.insert(0, 0);
                                kernel_coords.push(0);
                                (0..co_per_g, g * ci_per_g..(g + 1) * ci_per_g)
                            }
                        };
                        let rank = kernel_coords.len();
                        let ker_io_axes = match self.kernel_format {
                            KernelFormat::OIHW => [0, 1],
                            KernelFormat::HWIO => [rank - 1, rank - 2],
                            KernelFormat::OHWI => [0, rank - 1],
                        };
                        let kernel =
                            keep_axes::<_, Ix2>(self.kernel.view(), &kernel_coords, &ker_io_axes)
                                .slice_move(s![o_range, i_range]);
                        let input = keep_axes::<_, Ix1>(
                            self.data.view(),
                            &input_coords,
                            &[self.shape_in.c_axis()],
                        )
                        .slice_move(s![g * ci_per_g..(g + 1) * ci_per_g]);
                        let mut output = keep_axes::<_, Ix1>(
                            out.view_mut(),
                            &output_coords,
                            &[shape_out.c_axis()],
                        )
                        .slice_move(s![g * co_per_g..(g + 1) * co_per_g]);
                        output += &kernel.dot(&input.insert_axis(Axis(1))).remove_axis(Axis(1));
                    }
                }
            }
        }
        if let Some(bias) = &self.bias {
            let mut shape = vec![1; out.ndim()];
            shape[shape_out.c_axis()] = bias.len();
            out += &bias.clone().into_shape_with_order(shape).unwrap();
        }
        out
    }

    pub fn tract(&self) -> TractResult<TypedModel> {
        assert_eq!(self.data.shape(), &*self.shape_in.shape, "inconsistent shapes in test");
        let mut model = TypedModel::default();
        let wire = model.add_source("input", f32::fact(&self.shape_in.shape))?;
        let ci = *self.shape_in.c();
        let co = match self.kernel_format {
            KernelFormat::OIHW => self.kernel.shape()[0],
            KernelFormat::HWIO => self.kernel.shape()[self.kernel.ndim() - 1] * self.group,
            KernelFormat::OHWI => self.kernel.shape()[0] * self.group,
        };
        let kernel = model.add_const("kernel", self.kernel.clone().into_arc_tensor())?;
        let bias = if let Some(bias) = &self.bias {
            bias.clone().into_arc_tensor()
        } else {
            rctensor0(0f32)
        };
        let bias = model.add_const("bias", bias)?;
        let op = Conv::with_default_compute(
            PoolSpec::new(
                self.shape_in.fmt,
                self.geo_ker().into(),
                self.pad.clone(),
                Some(self.dilations.clone()),
                Some(self.strides.clone()),
                ci,
                co,
            ),
            self.kernel_format,
            self.group,
            f32::datum_type(),
        );
        let wire = model.wire_node("conv", op, &[wire, kernel, bias])?[0];
        model.select_output_outlets(&[wire])?;
        Ok(model)
    }
}

impl Arbitrary for ConvProblem {
    type Parameters = ConvProblemParams;
    type Strategy = BoxedStrategy<ConvProblem>;
    fn arbitrary_with(params: Self::Parameters) -> Self::Strategy {
        let direct_spatial = params
            .geo_rank
            .as_ref()
            .is_none_or(|rank| rank.contains(&2))
            .then(|| direct_spatial(&params));
        let batch_range = if params.no_batch { 1usize..=1 } else { 1usize..=3 };
        let geo_rank = params.geo_rank.unwrap_or(1..4);
        let generic = (
            data_format(),
            kernel_format(),
            prop_oneof![Just(PaddingSpec::Valid), Just(PaddingSpec::SameUpper)],
            batch_range,
            1usize..=4,
            1usize..=4,
            1usize..=(if params.no_group { 1 } else { 3 }),
            geo_rank.prop_flat_map(shapes),
        )
            .prop_flat_map(
                move |(
                    df,
                    kf,
                    pad,
                    batch,
                    mut ci0,
                    mut co0,
                    group,
                    (mut ker_shape, data_shape),
                )| {
                    // FIXME in HWIO order, only regular and depthwise are supported
                    if params.no_arbitrary_grouping && group > 1 {
                        ci0 = 1;
                        co0 = 1;
                    }
                    if kf == KernelFormat::HWIO && group > 1 {
                        ci0 = 1;
                    }
                    let shape_in = df.from_n_c_hw(batch, ci0 * group, data_shape).unwrap();
                    match kf {
                        KernelFormat::HWIO => {
                            ker_shape.push(ci0 * group);
                            ker_shape.push(co0)
                        }
                        KernelFormat::OIHW => {
                            ker_shape.insert(0, ci0);
                            ker_shape.insert(0, co0 * group)
                        }
                        KernelFormat::OHWI => {
                            ker_shape.insert(0, co0);
                            ker_shape.push(ci0 * group);
                        }
                    };
                    let hw_rank = shape_in.hw_rank();
                    let max_stride = if params.no_stride { 1 } else { 3 };
                    let strides = vec(1usize..=max_stride, hw_rank..=hw_rank);
                    let max_dil = if params.no_dilations { 1 } else { 3 };
                    let dilations = vec(1usize..=max_dil, hw_rank..=hw_rank);
                    (
                        Just((kf, pad, shape_in, group)),
                        Just(ker_shape),
                        Just(co0),
                        strides,
                        dilations,
                    )
                },
            )
            .prop_flat_map(
                move |((kf, pad, shape_in, group), ker_shape, co0, strides, dilations)| {
                    let kernel = tensor(&ker_shape);
                    let data = tensor(&*shape_in.shape);
                    let bias = if params.no_bias {
                        Just(None).boxed()
                    } else {
                        proptest::option::of(tensor(&[co0 * group])).boxed()
                    };

                    (
                        Just((kf, pad, shape_in, group)),
                        data,
                        kernel,
                        bias,
                        Just(strides),
                        Just(dilations),
                    )
                },
            )
            .prop_map(
                |(
                    (kernel_format, pad, shape_in, group),
                    data,
                    kernel,
                    bias,
                    strides,
                    dilations,
                )| {
                    ConvProblem {
                        shape_in,
                        kernel_format,
                        group,
                        data,
                        kernel,
                        bias,
                        pad,
                        strides: strides.into(),
                        dilations: dilations.into(),
                    }
                },
            )
            .boxed();
        match direct_spatial {
            Some(direct_spatial) => prop_oneof![3 => generic, 1 => direct_spatial].boxed(),
            None => generic,
        }
    }
}

/// Group-1 NCHW problems with output rows long enough for the direct spatial convolution, which
/// the generic strategy's rows of a few points never reach.
fn direct_spatial(params: &ConvProblemParams) -> BoxedStrategy<ConvProblem> {
    let batch = if params.no_batch { 1usize..=1 } else { 1usize..=2 };
    let max_stride = if params.no_stride { 1 } else { 2 };
    let max_dil = if params.no_dilations { 1 } else { 2 };
    let no_bias = params.no_bias;
    (
        kernel_format(),
        prop_oneof![Just(PaddingSpec::Valid), Just(PaddingSpec::SameUpper)],
        batch,
        1usize..=4,
        prop_oneof![Just(4usize), Just(8), 1usize..=9],
        vec(1usize..=3, 2..=2),
        vec(1usize..=max_stride, 2..=2),
        vec(1usize..=max_dil, 2..=2),
        vec(0usize..=2, 2..=2),
    )
        .prop_flat_map(move |(kf, pad, n, ci, co, ker, strides, dilations, extra)| {
            let reach = |axis: usize| (ker[axis] - 1) * dilations[axis] + 1;
            let h = reach(0) + extra[0];
            let w = 128 * strides[1] + reach(1) + extra[1];
            let shape_in = DataFormat::NCHW.from_n_c_hw(n, ci, [h, w]).unwrap();
            let ker_shape = match kf {
                KernelFormat::HWIO => vec![ker[0], ker[1], ci, co],
                KernelFormat::OIHW => vec![co, ci, ker[0], ker[1]],
                KernelFormat::OHWI => vec![co, ker[0], ker[1], ci],
            };
            let bias = if no_bias {
                Just(None).boxed()
            } else {
                proptest::option::of(tensor(&[co])).boxed()
            };
            (
                Just((kf, pad, shape_in.clone(), strides, dilations)),
                tensor(&*shape_in.shape),
                tensor(&ker_shape),
                bias,
            )
        })
        .prop_map(|((kernel_format, pad, shape_in, strides, dilations), data, kernel, bias)| {
            ConvProblem {
                shape_in,
                kernel_format,
                group: 1,
                data,
                kernel,
                bias,
                pad,
                strides: strides.into(),
                dilations: dilations.into(),
            }
        })
        .boxed()
}

impl Test for ConvProblem {
    fn run_with_approx(
        &self,
        id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TestResult {
        let reference = self.reference().into_tensor();
        let mut model = self.tract()?;
        model.declutter()?;
        model.properties.insert("tract-rt-test.id".to_string(), rctensor0(id.to_string()));
        let mut output = runtime.prepare(model)?.run(tvec![self.data.clone().into_tvalue()])?;
        let output = output.remove(0).into_tensor();
        output.close_enough(&reference, approx)
    }
}

/// A 3x3 stride-1 conv large enough, in pixels and channels, for a GPU
/// backend to run it as Winograd, with extents that leave partial edge tiles.
/// Callers skew c and o: the gate only looks at c + o, and the CPU runtimes
/// pay for c * o (the wasm CI job runs these serially, twice).
pub fn winograd_sized(
    n: usize,
    hw: [usize; 2],
    c: usize,
    o: usize,
    pad: PaddingSpec,
    bias: bool,
) -> TractResult<ConvProblem> {
    Ok(ConvProblem {
        shape_in: DataFormat::NCHW.from_n_c_hw(n, c, hw)?,
        kernel_format: KernelFormat::OIHW,
        group: 1,
        data: ArrayD::from_shape_fn(vec![n, c, hw[0], hw[1]], |ix| {
            ((ix[0] * 5 + ix[1] * 3 + ix[2] * 7 + ix[3] * 11) % 9) as f32 * 0.25 - 1.0
        }),
        kernel: ArrayD::from_shape_fn(vec![o, c, 3, 3], |ix| {
            ((ix[0] * 5 + ix[1] * 3 + ix[2] * 2 + ix[3]) % 7) as f32 * 0.0078125 - 0.0234375
        }),
        bias: bias.then(|| ArrayD::from_shape_fn(vec![o], |ix| ix[0] as f32 * 0.125 - 4.0)),
        pad,
        strides: tvec!(1, 1),
        dilations: tvec!(1, 1),
    })
}

/// `view` reduced to the `keep` axes, in that order, every other axis fixed at its `coords` entry.
fn keep_axes<S: RawData, D: Dimension>(
    mut view: ArrayBase<S, IxDyn>,
    coords: &[usize],
    keep: &[usize],
) -> ArrayBase<S, D> {
    for axis in (0..coords.len()).rev() {
        if !keep.contains(&axis) {
            view = view.index_axis_move(Axis(axis), coords[axis]);
        }
    }
    let mut kept: TVec<usize> = keep.into();
    kept.sort();
    let order: TVec<usize> =
        keep.iter().map(|k| kept.iter().position(|x| x == k).unwrap()).collect();
    view.permuted_axes(&*order).into_dimensionality().unwrap()
}

pub fn suite() -> TractResult<TestSuite> {
    let mut suite = TestSuite::default();

    suite.add_arbitrary::<ConvProblem>("proptest", ConvProblemParams::default());

    let ramp = |shape: &[usize]| {
        ArrayD::from_shape_fn(shape, |ix| (ix.as_array_view().sum() % 11) as f32 - 5.0)
    };
    for (name, n, ci, co, h, w, ker, pad, strides) in [
        ("direct_spatial_stem", 1, 3, 16, 9, 260, [3, 3], PaddingSpec::SameUpper, [2, 2]),
        ("direct_spatial_fat_3x3", 2, 7, 8, 5, 130, [3, 3], PaddingSpec::SameUpper, [1, 1]),
        ("direct_spatial_oc_tail", 1, 2, 6, 4, 140, [2, 3], PaddingSpec::Valid, [1, 1]),
        (
            "direct_spatial_padding_only_windows",
            1,
            1,
            4,
            2,
            140,
            [1, 2],
            PaddingSpec::Explicit(tvec!(0, 3), tvec!(0, 3)),
            [1, 1],
        ),
    ] {
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::NCHW.from_n_c_hw(n, ci, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: 1,
                data: ramp(&[n, ci, h, w]),
                kernel: ramp(&[co, ci, ker[0], ker[1]]),
                bias: Some(ramp(&[co])),
                pad,
                strides: strides.into_iter().collect(),
                dilations: tvec!(1, 1),
            },
        );
    }

    for (name, n, ci, co, h, w, pad, edge) in [
        ("direct_3x3_co8_row_tail", 1, 5, 16, 9, 16, PaddingSpec::SameUpper, None),
        ("direct_3x3_co_tail_batch2", 2, 3, 7, 8, 20, PaddingSpec::SameUpper, None),
        ("direct_3x3_multi_workgroup", 1, 12, 24, 21, 64, PaddingSpec::SameUpper, None),
        (
            "direct_3x3_wider_output",
            1,
            4,
            8,
            8,
            16,
            PaddingSpec::Explicit(tvec!(1, 1), tvec!(1, 5)),
            None,
        ),
        ("direct_3x3_inf_top_row", 1, 3, 8, 9, 16, PaddingSpec::SameUpper, Some(0)),
        ("direct_3x3_inf_bottom_row", 1, 3, 8, 9, 16, PaddingSpec::SameUpper, Some(8)),
    ] {
        let mut data = ramp(&[n, ci, h, w]);
        if let Some(row) = edge {
            data[[0, ci / 2, row, w / 2 + 1]] = f32::INFINITY;
        }
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::NCHW.from_n_c_hw(n, ci, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: 1,
                data,
                kernel: ramp(&[co, ci, 3, 3]),
                bias: Some(ramp(&[co])),
                pad,
                strides: tvec!(1, 1),
                dilations: tvec!(1, 1),
            },
        );
    }

    for (name, n, ci, co, h, w, ker, bias) in [
        ("long_reduction_small_map_odd_channels", 1, 237, 37, 11, 13, [3, 3], true),
        ("long_reduction_small_map_5x5", 1, 200, 96, 7, 9, [5, 5], true),
        ("long_reduction_small_map_no_bias_batch", 2, 300, 33, 4, 5, [3, 3], false),
    ] {
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::NCHW.from_n_c_hw(n, ci, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: 1,
                data: ramp(&[n, ci, h, w]),
                kernel: ramp(&[co, ci, ker[0], ker[1]]),
                bias: bias.then(|| ramp(&[co])),
                pad: PaddingSpec::SameUpper,
                strides: tvec!(1, 1),
                dilations: tvec!(1, 1),
            },
        );
    }

    for (name, n, c, h, w, ker, pad, strides) in [
        ("depthwise_nhwc_mobilenet_3x3", 1, 32, 14, 14, [3, 3], PaddingSpec::SameUpper, [1, 1]),
        ("depthwise_nhwc_mobilenet_3x3_s2", 1, 96, 28, 28, [3, 3], PaddingSpec::SameUpper, [2, 2]),
        ("depthwise_nhwc_1x3_s2", 1, 64, 10, 32, [1, 3], PaddingSpec::SameUpper, [1, 2]),
        ("depthwise_nhwc_5x1_valid", 1, 64, 12, 8, [5, 1], PaddingSpec::Valid, [1, 1]),
        ("depthwise_nhwc_c_tail", 1, 7, 9, 9, [3, 3], PaddingSpec::Valid, [1, 1]),
        ("depthwise_nhwc_batch2", 2, 16, 6, 6, [3, 3], PaddingSpec::SameUpper, [1, 1]),
    ] {
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::NHWC.from_n_c_hw(n, c, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: c,
                data: ramp(&[n, h, w, c]),
                kernel: ramp(&[c, 1, ker[0], ker[1]]),
                bias: Some(ramp(&[c])),
                pad,
                strides: strides.into_iter().collect(),
                dilations: tvec!(1, 1),
            },
        );
    }

    for (name, c, h, w, ker, pad, strides) in [
        ("depthwise_hwc_mobilenet_3x3", 32, 14, 14, [3, 3], PaddingSpec::SameUpper, [1, 1]),
        ("depthwise_hwc_mobilenet_3x3_s2", 96, 28, 28, [3, 3], PaddingSpec::SameUpper, [2, 2]),
        ("depthwise_hwc_1x3_s2", 64, 10, 32, [1, 3], PaddingSpec::SameUpper, [1, 2]),
        ("depthwise_hwc_5x1_valid", 64, 12, 8, [5, 1], PaddingSpec::Valid, [1, 1]),
        ("depthwise_hwc_c_tail", 7, 9, 9, [3, 3], PaddingSpec::Valid, [1, 1]),
        ("depthwise_hwc_3x3_16ch", 16, 6, 6, [3, 3], PaddingSpec::SameUpper, [1, 1]),
    ] {
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::HWC.from_n_c_hw(1, c, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: c,
                data: ramp(&[h, w, c]),
                kernel: ramp(&[c, 1, ker[0], ker[1]]),
                bias: Some(ramp(&[c])),
                pad,
                strides: strides.into_iter().collect(),
                dilations: tvec!(1, 1),
            },
        );
    }

    suite.add(
        "depthwise_nhwc_5x5_dilated",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 24, [13, 15])?,
            kernel_format: KernelFormat::OIHW,
            group: 24,
            data: ramp(&[1, 13, 15, 24]),
            kernel: ramp(&[24, 1, 5, 5]),
            bias: Some(ramp(&[24])),
            pad: PaddingSpec::Explicit(tvec!(4, 4), tvec!(4, 4)),
            strides: tvec!(1, 1),
            dilations: tvec!(2, 2),
        },
    );

    for (name, n, c, h, w, ker, pad, strides, dilations, edge) in [
        (
            "depthwise_nchw_3x3_odd_rows",
            1,
            16,
            9,
            16,
            [3, 3],
            PaddingSpec::SameUpper,
            [1, 1],
            [1, 1],
            None,
        ),
        (
            "depthwise_nchw_3x3_s2",
            1,
            64,
            18,
            32,
            [3, 3],
            PaddingSpec::SameUpper,
            [2, 2],
            [1, 1],
            None,
        ),
        (
            "depthwise_nchw_5x5_dil2",
            1,
            24,
            23,
            40,
            [5, 5],
            PaddingSpec::Explicit(tvec!(4, 4), tvec!(4, 4)),
            [1, 1],
            [2, 2],
            None,
        ),
        (
            "depthwise_nchw_5x5_s2",
            1,
            8,
            12,
            24,
            [5, 5],
            PaddingSpec::SameUpper,
            [2, 2],
            [1, 1],
            None,
        ),
        ("depthwise_nchw_9x9", 1, 24, 20, 60, [9, 9], PaddingSpec::SameUpper, [1, 1], [1, 1], None),
        (
            "depthwise_nchw_width_tail",
            1,
            8,
            7,
            14,
            [3, 3],
            PaddingSpec::SameUpper,
            [1, 1],
            [1, 1],
            None,
        ),
        (
            "depthwise_nchw_valid_batch2",
            2,
            8,
            10,
            12,
            [3, 3],
            PaddingSpec::Valid,
            [1, 1],
            [1, 1],
            None,
        ),
        (
            "depthwise_nchw_inf_top_row",
            1,
            8,
            9,
            16,
            [3, 3],
            PaddingSpec::SameUpper,
            [1, 1],
            [1, 1],
            Some(0),
        ),
        (
            "depthwise_nchw_inf_right_col",
            1,
            8,
            9,
            16,
            [3, 3],
            PaddingSpec::SameUpper,
            [1, 1],
            [1, 1],
            Some(4),
        ),
    ] {
        let mut data = ramp(&[n, c, h, w]);
        if let Some(row) = edge {
            data[[0, c / 2, row, w - 1]] = f32::INFINITY;
        }
        suite.add(
            name,
            ConvProblem {
                shape_in: DataFormat::NCHW.from_n_c_hw(n, c, [h, w])?,
                kernel_format: KernelFormat::OIHW,
                group: c,
                data,
                kernel: ramp(&[c, 1, ker[0], ker[1]]),
                bias: Some(ramp(&[c])),
                pad,
                strides: strides.into_iter().collect(),
                dilations: dilations.into_iter().collect(),
            },
        );
    }

    // Grouped conv (group>1, ci_per_group>1) with a unit spatial axis: the
    // im2col matmul is batched over the group, and reshape_group carries a unit
    // axis entangled with that batch. Absorbing the reshape into the matmul
    // store must not fold a batch axis, else per-group packed inputs desync
    // (OOB in storage.rs).
    suite.add(
        "group_reshape_absorb",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 4, [1, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: ArrayD::zeros(vec![4, 1, 2]),
            kernel: ArrayD::zeros(vec![2, 2, 1, 2]),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "trivial_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1, 1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0f32]]]).into_dyn(),
            kernel: arr4(&[[[[0.0f32]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "trivial_1",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[1.0f32]]]).into_dyn(),
            kernel: arr3(&[[[1.0f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );
    suite.add(
        "trivial_2",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[1.0f32], [0.0]]]).into_dyn(),
            kernel: arr3(&[[[1.0f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "trivial_3",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0f32, 1.0]]]).into_dyn(),
            kernel: arr3(&[[[0.0f32], [1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "ker_3x1",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [3, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::zeros(vec![1, 1, 3, 3]),
            kernel: ArrayD::zeros(vec![1, 1, 1, 3]),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "nchw_0",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0f32, 1.0]]]).into_dyn(),
            kernel: arr3(&[[[1f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "nchw_2d_0",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0.0f32, 1.0]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0f32, 1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "group_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32], [0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0f32]], [[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32, 1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0f32]], [[1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_3",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32, 1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0f32]], [[1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );
    suite.add(
        "group_4",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32, 1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0f32]], [[0.0]], [[0.0]], [[1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );
    suite.add(
        "group_5",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1, 1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr3(&[[[0.0f32, 1.0]]]).into_dyn(),
            kernel: tensor4(&[[[[0.0f32]]], [[[0.0]]], [[[0.0]]], [[[0.0]]]])
                .into_plain_array::<f32>()
                .unwrap()
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );
    suite.add(
        "group_6",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr3(&[[[0.0f32, 1.0]]]).into_dyn(),
            kernel: tensor3(&[[[0.0f32]], [[0.0]], [[0.0]], [[0.0]]])
                .into_plain_array::<f32>()
                .unwrap()
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_7",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 2, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr3(&[[[0.0f32, 0.0], [0.0, 1.0]]]).into_dyn(),
            kernel: tensor3(&[[[0.0f32, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 1.0]]])
                .into_plain_array::<f32>()
                .unwrap()
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );
    suite.add(
        "group_8",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 4, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32, 0.0, 0.0, 1.0]]).into_dyn(),
            kernel: tensor3(&[[[0.0f32], [0.0]], [[0.0], [0.0]]])
                .into_plain_array::<f32>()
                .unwrap()
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_9",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0f32, 0.0], [0.0, 1.0]]).into_dyn(),
            kernel: tensor3(&[[[0.0f32]], [[0.0]], [[0.0]], [[1.0]]])
                .into_plain_array::<f32>()
                .unwrap()
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );
    suite.add(
        "group_10",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [2, 1, 4])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: ArrayD::<f32>::zeros(vec![2, 2, 1, 4]),
            kernel: ArrayD::from_elem(vec![4, 1, 1, 1, 2], 1.0f32),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1, 1),
            dilations: tvec!(1, 1, 1),
        },
    );
    suite.add(
        "group_11",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0, 1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[1.0]]])
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_12",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::HWIO,
            group: 2,
            data: arr2(&[[0.0, 0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0], [0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_13",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::HWIO,
            group: 2,
            data: arr2(&[[0.0, 1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0], [1.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_bias_0",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: ArrayD::<f32>::zeros(vec![1, 1, 2]),
            kernel: ArrayD::<f32>::zeros(vec![4, 1, 1]),
            bias: Some(ArrayD::<f32>::zeros(vec![4])),
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "group_bias_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 2,
            data: arr2(&[[0.0, 0.0]]).into_dyn(),
            kernel: ArrayD::<f32>::zeros(vec![4, 1, 1]),
            bias: Some(arr1(&[0.0, 0.0, 0.0, 1.0]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "bias_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![2, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 2]),
            bias: Some(ArrayD::<f32>::zeros(vec![1])),
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "bias_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            kernel: ArrayD::<f32>::zeros(vec![2, 1, 2]),
            data: ArrayD::<f32>::zeros(vec![2, 1]),
            bias: Some(arr1(&[0.0f32, 1.0]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "bias_2",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1, 2]),
            data: ArrayD::<f32>::zeros(vec![1, 1, 1, 2]),
            bias: Some(arr1(&[1.0]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "bias_dil_0",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [4, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 4, 1]),
            data: ArrayD::<f32>::zeros(vec![1, 1, 4, 2]),
            bias: Some(arr1(&[1.0]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(2, 1),
        },
    );

    suite.add(
        "bias_chw_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0f32, 0., 0.]]).into_dyn(),
            kernel: arr3(&[[[0f32]], [[0.]], [[0.]]]).into_dyn(),
            bias: Some(arr1(&[0f32, 0., 1.]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "batch_0",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(2, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![2, 2, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 2]),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "batch_1",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(2, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0f32]], [[1.0]]]).into_dyn(),
            kernel: arr3(&[[[1.0f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "batch_2",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(2, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0f32, 0.0]], [[0.0, 0.0]]]).into_dyn(),
            kernel: arr3(&[[[0.0f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "bias_3d_1",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [1, 1, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![1, 1, 1, 2]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1, 1, 1]),
            bias: Some(ArrayD::<f32>::ones(vec![1])),
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1, 1),
            dilations: tvec!(1, 1, 1),
        },
    );

    suite.add(
        "batch_3d",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [2, 2, 1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![1, 1, 2, 2, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1, 1, 1]),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1, 1),
            dilations: tvec!(1, 1, 1),
        },
    );

    suite.add(
        "same_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![1, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1]),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "same_1d_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![1, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1]),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "same_1d_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0], [1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 2.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "same_2",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0], [0.0]], [[0.0], [1.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0], [0.0]]], [[[0.0], [1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "same_2d_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0], [0.0], [1.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 0.0, 0.0]]], [[[0.0, 0.0, 1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "same_2d_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0], [0.0]], [[1.0], [0.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "same_2d_3",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [2, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "same_2d_4",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0.0, 0.0]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0], [0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0], [0.0], [1.0]]).into_dyn(),
            kernel: arr3(&[[[1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2_dnn_padding_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [6])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(1), tvec!(1)),
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2_dnn_padding_2",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(1), tvec!(1)),
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2_dnn_padding_ceil_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0), tvec!(1)),
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2_dnn_padding_ceil_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0], [0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0), tvec!(0)),
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0], [0.0], [1.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0, 1.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(3),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_2d_same_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0], [0.0], [1.0]]]).into_dyn(),
            kernel: arr4(&[[[[1.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 2),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_2d_same_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![2, 3, 1]),
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 1, 3]),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 2),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_2d_same_2",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0], [0.0], [1.0]], [[0.0], [0.0], [0.0]]]).into_dyn(),
            kernel: arr4(&[[[[1.0, 0.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 2),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_2d_same_3",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0.0]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_two_axes",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1, 1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(2, 2),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "strides_one_axis_explicit",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::ArrayD::<f32>::zeros(vec![3, 1]),
            kernel: tract_ndarray::ArrayD::<f32>::zeros(vec![1, 1, 3]),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(1), tvec!(0)),
            strides: tvec!(2),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_one_axis_explicit_prime",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::ArrayD::<f32>::zeros(vec![2, 1]),
            kernel: tract_ndarray::ArrayD::<f32>::zeros(vec![1, 1, 2]),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0), tvec!(0)),
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "strides_two_axes_explicit",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2, 3])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::ArrayD::<f32>::zeros(vec![2, 3, 1]),
            kernel: tract_ndarray::ArrayD::<f32>::zeros(vec![1, 1, 2, 3]),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0, 1), tvec!(0, 0)),
            strides: tvec!(1, 2),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "lazy_im2col_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0, 0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    let mut kernel = ArrayD::<f32>::zeros(vec![1, 4, 1, 3, 2]);
    let len = kernel.len();
    kernel.as_slice_mut().unwrap()[len - 1] = 1.0;
    suite.add(
        "lazy_im2col_big",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 4, [2, 5, 4])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![4, 2, 5, 4]),
            kernel,
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(2, 2, 2),
            dilations: tvec!(1, 1, 1),
        },
    );

    let mut kernel = ArrayD::<f32>::zeros(vec![1, 4, 1, 3, 2]);
    let len = kernel.len();
    kernel.as_slice_mut().unwrap()[len - 1] = 1.0;
    suite.add(
        "lazy_im2col_big_2",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(1, 4, [2, 5, 4])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: ArrayD::<f32>::zeros(vec![1, 2, 5, 4, 4]),
            kernel,
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(2, 3, 2),
            dilations: tvec!(1, 1, 1),
        },
    );

    let mut kernel = ArrayD::<f32>::zeros(vec![2, 2, 2, 1]);
    let len = kernel.len();
    kernel.as_slice_mut().unwrap()[len - 1] = 1.0;
    let mut data = ArrayD::<f32>::zeros(vec![2, 2, 2]);
    *data.as_slice_mut().unwrap().last_mut().unwrap() = 1.0;
    suite.add(
        "depthwise_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 2, [2, 2])?,
            kernel_format: KernelFormat::HWIO,
            group: 2,
            data,
            kernel,
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    let data = ArrayD::zeros(vec![2, 1]);
    let kernel = ArrayD::zeros(vec![1, 1, 1]);
    suite.add(
        "same_upper",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data,
            kernel,
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );
    suite.add(
        "explicit_dnn_left",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(2), tvec!(0)),
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );

    suite.add(
        "explicit_dnn_right_0",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0), tvec!(2)),
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );

    suite.add(
        "explicit_dnn_right_1",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [1])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: tract_ndarray::arr2(&[[0.0]]).into_dyn(),
            kernel: tract_ndarray::arr3(&[[[0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Explicit(tvec!(0), tvec!(1)),
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );

    suite.add(
        "dnn_2d",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 2, [1, 1]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0.0]], [[1.0]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0]], [[1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "group_owhi_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [1]).unwrap(),
            kernel_format: KernelFormat::OHWI,
            group: 2,
            data: arr2(&[[0.0], [0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );

    suite.add(
        "dw_k4_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [8]).unwrap(),
            kernel_format: KernelFormat::OHWI,
            group: 2,
            data: arr2(&[
                [0.0f32, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                [2.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0],
            ])
            .into_dyn(),
            kernel: arr3(&[[[1.0f32, 2.0], [-1.0, 1.0], [0.0, 3.0], [3.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1,),
        },
    );

    suite.add(
        "dw_k4_d2_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [6, 2]).unwrap(),
            kernel_format: KernelFormat::HWIO,
            group: 2,
            data: arr3(&[
                [[0.0f32, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
            ])
            .into_dyn(),
            kernel: arr4(&[[[[0.0f32], [0.0]], [[0.0], [0.0]]], [[[0.0], [0.0]], [[0.0], [-1.0]]]])
                .into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "from_1d_to_2d",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0f32, 0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0f32, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "trivial_nchw",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 1]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0.0f32]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0f32]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    let mut data = Tensor::zero::<f32>(&[1, 5, 6]).unwrap();
    *data.try_as_plain_ram_mut().unwrap().as_slice_mut::<f32>().unwrap().last_mut().unwrap() = 1.0;
    let mut kernel = Tensor::zero::<f32>(&[1, 1, 3, 2]).unwrap();
    *kernel.try_as_plain_ram_mut().unwrap().as_slice_mut::<f32>().unwrap().last_mut().unwrap() =
        1.0;
    suite.add(
        "pack_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [5, 6]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: data.into_plain_array::<f32>().unwrap(),
            kernel: kernel.into_plain_array::<f32>().unwrap(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 1),
        },
    );

    suite.add(
        "pack_1",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [5]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0f32, -2.0, 0.0, 0.0, 0.0]]).into_dyn(),
            kernel: arr3(&[[[1f32]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "dil_0",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [1]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[1.]]).into_dyn(),
            kernel: arr3(&[[[1.]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(2),
        },
    );

    suite.add(
        "dil_1",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [2, 3]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 0.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 2),
        },
    );

    suite.add(
        "dil_2",
        ConvProblem {
            shape_in: DataFormat::HWC.from_n_c_hw(1, 1, [2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0], [0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(2),
        },
    );

    suite.add(
        "dil_3",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 2, [1, 4]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0, -1.0]]]).into_dyn(),
            kernel: arr4(&[[[[0.0, 0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0, 0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::SameUpper,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 3),
        },
    );

    suite.add(
        "dil_4",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(2),
        },
    );

    suite.add(
        "dil_5",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr2(&[[0.0, 0.0]]).into_dyn(),
            kernel: arr3(&[[[0.0, 0.0]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(2),
        },
    );

    suite.add(
        "dil_6",
        ConvProblem {
            shape_in: DataFormat::CHW.from_n_c_hw(1, 1, [1, 2]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[8.0, 3.0]]]).into_dyn(),
            kernel: arr4(&[[[[1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(1, 2),
        },
    );

    suite.add(
        "dil_7",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 1]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0f32]]]]).into_dyn(),
            kernel: arr4(&[[[[0.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1, 1),
            dilations: tvec!(2, 2),
        },
    );

    suite.add(
        "dil_and_stride_2d",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [1, 1]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr4(&[[[[0f32]]]]).into_dyn(),
            kernel: arr4(&[[[[1.0]]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(3, 3),
            dilations: tvec!(2, 2),
        },
    );

    suite.add(
        "bug_metal_0",
        ConvProblem {
            shape_in: DataFormat::NHWC.from_n_c_hw(2, 1, [4]).unwrap(),
            kernel_format: KernelFormat::OIHW,
            group: 1,
            data: arr3(&[[[0f32], [0.], [0.], [0.]], [[0.], [0.], [0.], [1.]]]).into_dyn(),
            kernel: arr3(&[[[0f32]], [[1.]]]).into_dyn(),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(1),
            dilations: tvec!(1),
        },
    );

    suite.add(
        "bug_cuda_0",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(1, 1, [3, 2])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            kernel: ArrayD::<f32>::zeros(vec![1, 1, 3, 1]),
            data: ArrayD::<f32>::zeros(vec![1, 1, 3, 2]),
            bias: Some(arr1(&[1.0]).into_dyn()),
            pad: PaddingSpec::Valid,
            strides: tvec!(3, 1),
            dilations: tvec!(3, 1),
        },
    );

    suite.add(
        "bug_metal_bf16_0",
        ConvProblem {
            shape_in: DataFormat::NCHW.from_n_c_hw(2, 1, [1, 259])?,
            kernel_format: KernelFormat::OIHW,
            group: 1,
            kernel: ArrayD::from_shape_vec(
                vec![8, 1, 1, 1],
                vec![-7f32, 7., -8., 6., -1., -3., 2., 0.],
            )?,
            data: ArrayD::<f32>::zeros(vec![2, 1, 1, 259]),
            bias: None,
            pad: PaddingSpec::Valid,
            strides: tvec!(2, 2),
            dilations: tvec!(2, 2),
        },
    );

    let same = || PaddingSpec::Explicit(tvec!(1, 1), tvec!(1, 1));
    suite.add("winograd_same", winograd_sized(1, [67, 70], 9, 250, same(), false)?);
    suite.add("winograd_valid", winograd_sized(2, [50, 47], 250, 7, PaddingSpec::Valid, false)?);
    suite.add("winograd_bias", winograd_sized(1, [64, 64], 17, 240, same(), true)?);

    Ok(suite)
}
