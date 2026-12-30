use tract_data::itertools::izip;
use tract_linalg::block_quant::{BlockQuantFact, PackedBlockQuantFormat};
use tract_linalg::mmm::retain_best;
use tract_num_traits::Zero;

use crate::internal::*;
use crate::model::*;
use crate::ops;
use crate::ops::array::Pad;
use crate::ops::array::PadMode;
use crate::ops::binary::TypedBinOp;
use crate::ops::cast::cast;
use crate::ops::cnn::PaddingSpec::*;
use crate::ops::cnn::Patch;
use crate::ops::cnn::conv::block_quant::{BlockQuantIntoShape, SplitGroupBlockQuant};
use crate::ops::cnn::conv::lazy_im2col::DynamicLazyIm2Col;
use crate::ops::cnn::conv::lazy_im2col::LazyIm2Col;
use crate::ops::cnn::conv::lazy_im2col::LazyIm2colParams;
use crate::ops::cnn::wire_reshape_bias_for_bin;
use crate::ops::einsum::EinSum;
use crate::ops::math::{Add, Div, Mul, Sub};
use crate::ops::math::{add, div, mul, neg, sub};
use crate::ops::matmul::ModePicker;
use crate::ops::matmul::optimized::AddMatMulGeometry;
use crate::ops::matmul::optimized::MapOutputAxisToInput;
use crate::ops::matmul::optimized::MatMulOperand;
use crate::ops::matmul::pack::{OptMatMulPack, OptSimpleMatMulPack};
use crate::ops::matmul::quant::wire_ensure_q8_flavour;
use crate::ops::nn::Reduce;

use super::depth_wise::DepthWise;
use super::depth_wise_q::{DepthWiseQ, Requant};
use super::im2col::Im2Col;
use crate::ops::cnn::conv::KernelFormat;
use crate::ops::cnn::pools::{ConcretePoolGeometry, PoolGeometry, PoolSpec};
use crate::ops::matmul::optimized::{OptMatMul, ProtoFusedSpec};
use crate::ops::nn::{BaseDataShape, DataFormat, DataShape};

use tract_linalg::mmm::{MMMInputFormat, MatMatMul, Query};
use tract_linalg::pack::{PackedFormat, PackedI8K4};

/// Convolution of `input` by `kernel`, plus `bias`. Quantized convolutions take six more
/// inputs: the zero points and scales of the input, the kernel and the output.
///
/// The type fields follow [`EinSum`]'s:
/// - `compute_dt` is the accumulation type; `None` leaves it to
///   [`crate::ops::default_compute_dt`]: the input type for floats, i32 when quantized. Only that
///   default is implemented, so an explicit value must match it.
/// - `out_dt` is the output type: the input type for floats. When quantized, either the i32
///   accumulator (the output quantization inputs are then ignored) or a quantized type, whose
///   parameters are ignored in favour of the output quantization inputs.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct Conv {
    pub pool_spec: PoolSpec,
    pub kernel_fmt: KernelFormat,
    pub group: usize,
    pub compute_dt: Option<DatumType>,
    pub out_dt: DatumType,
    pub quantized: bool,
}

impl Conv {
    /// A float convolution producing `out_dt`, its input type, with the compute type
    /// unspecified.
    pub fn with_default_compute(
        pool_spec: PoolSpec,
        kernel_fmt: KernelFormat,
        group: usize,
        out_dt: DatumType,
    ) -> Conv {
        Conv { pool_spec, kernel_fmt, group, compute_dt: None, out_dt, quantized: false }
    }

    /// A quantized convolution, accumulating in i32 and producing `out_dt`.
    pub fn newq(
        pool_spec: PoolSpec,
        kernel_fmt: KernelFormat,
        group: usize,
        out_dt: DatumType,
    ) -> Conv {
        Conv {
            pool_spec,
            kernel_fmt,
            group,
            compute_dt: Some(i32::datum_type()),
            out_dt,
            quantized: true,
        }
    }

    pub fn input_channels(&self) -> usize {
        self.pool_spec.input_channels
    }

    pub fn output_channels(&self) -> usize {
        self.pool_spec.output_channels
    }

    pub fn wire_kernel_as_g_o_ihw(
        &self,
        model: &mut TypedModel,
        name: &str,
        mut kernel: OutletId,
    ) -> TractResult<TVec<OutletId>> {
        let fact = model.outlet_fact(kernel)?;
        if fact.is_exotic() {
            ensure!(self.kernel_fmt == KernelFormat::OIHW && fact.rank() >= 2);
            kernel = model.wire_node(
                format!("{name}.prep_kernel.g"),
                SplitGroupBlockQuant { group: self.group },
                &[kernel],
            )?[0];
            kernel = model.wire_node(
                format!("{name}.prep_kernel.ihw"),
                BlockQuantIntoShape {
                    shape: tvec!(
                        self.output_channels() / self.group,
                        self.input_channels() / self.group
                            * self.pool_spec.kernel_shape.iter().product::<usize>(),
                    ),
                },
                &[kernel],
            )?[0];
            Ok(tvec!(kernel))
        } else {
            for (ix, op) in self
                .kernel_fmt
                .kernel_as_group_o_ihw_ops(&fact.shape, self.group)
                .into_iter()
                .enumerate()
            {
                kernel = model.wire_node(format!("{name}.prep_kernel.{ix}"), op, &[kernel])?[0];
            }
            Ok(tvec!(kernel))
        }
    }

    fn wire_pack_g_o_ihw(
        &self,
        model: &mut TypedModel,
        name: &str,
        format: &dyn MMMInputFormat,
        kernel: OutletId,
    ) -> TractResult<OutletId> {
        let fact = model.outlet_fact(kernel)?;
        let wire = if fact.is_exotic() {
            let fact = model
                .outlet_fact(kernel)?
                .exotic_fact
                .as_ref()
                .and_then(|of| of.downcast_ref::<BlockQuantFact>())
                .context("Only manage BlockQuant")?;
            model.wire_node(
                format!("{name}.prep_kernel.pack"),
                OptSimpleMatMulPack {
                    packed_format: format
                        .downcast_ref::<PackedBlockQuantFormat>()
                        .context("Expect a block quant format")?
                        .clone(),
                    k: fact.k(),
                    m: fact.m(),
                },
                &[kernel],
            )?
        } else {
            // PackedFormat or a custom numeric packer (e.g. PackedI8K4).
            model.wire_node(
                format!("{name}.prep_kernel.pack"),
                OptMatMulPack {
                    packers: vec![dyn_clone::clone_box(format)],
                    k_axis: 2,
                    mn_axis: 1,
                    mode_picker: ModePicker::Single,
                    lazy_min_bytes: usize::MAX,
                },
                &[kernel],
            )?
        };
        Ok(wire[0])
    }

    // group,bias
    fn wire_bias_as_non_linear(
        &self,
        model: &mut TypedModel,
        name: &str,
        bias: OutletId,
        c_group_axis: usize,
        bias_ix: usize,
    ) -> TractResult<(ProtoFusedSpec, OutletId)> {
        use tract_linalg::BinOp::Add;
        let fact = model.outlet_fact(bias)?;
        if fact.shape.volume().is_one() {
            Ok((ProtoFusedSpec::BinScalar(bias_ix, Add), bias))
        } else {
            let bias = AxisOp::wire_split_axis(
                model,
                format!("{name}.reformat_bias"),
                bias,
                0,
                self.group,
            )?[0];
            let pfs = ProtoFusedSpec::BinPerRow(
                bias_ix,
                Add,
                MapOutputAxisToInput(tvec!((c_group_axis, 0))),
            );
            Ok((pfs, bias))
        }
    }

    pub unsafe fn wire_as_quant_im2col(
        &self,
        model: &mut TypedModel,
        name: &str,
        wires: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        ensure!(self.quantized);
        use crate::ops::matmul::quant as qmm;

        let c_dt = self.out_dt;
        let &[mut x, mut kernel, bias, mut x0, x_scale, mut k0, mut k_scale, y0, y_scale] = wires
        else {
            bail!("Wrong number of inputs")
        };
        wire_ensure_q8_flavour(model, name, &mut kernel, "k", &mut k0, i8::datum_type())?;
        wire_ensure_q8_flavour(model, name, &mut x, "x", &mut x0, i8::datum_type())?;

        let a_fact = model.outlet_fact(kernel)?.clone();
        let b_fact = model.outlet_fact(x)?.clone();

        let (_geo, m, k, n) = self.compute_geo(&b_fact)?;
        let (mmm, packing) = self.choose_impl(&b_fact, &a_fact, m, k, &n)?;
        let output_shape = self.pool_spec.output_shape(&b_fact.shape)?;

        let k0_fact = model.outlet_fact(k0)?;
        if k0_fact.rank() == 1 && !k0_fact.shape.volume().is_one() {
            k0 = model.wire_node(
                format!("{name}.k0_group_channels"),
                AxisOp::Reshape(
                    0,
                    k0_fact.shape.to_tvec(),
                    tvec!(self.group.to_dim(), (self.output_channels() / self.group).to_dim(),),
                ),
                &[k0],
            )?[0];
            if !output_shape.fmt.c_is_last() {
                k0 = model.wire_node(format!("{name}.k0_spatial_axis"), AxisOp::Add(2), &[k0])?[0];
            }
        }

        if !model.outlet_fact(k_scale)?.shape.volume().is_one() {
            // requant is performed before geo_reshape, so we need at most one geo axis to the
            // right
            if !output_shape.fmt.c_is_last() {
                k_scale = model.wire_node(
                    format!("{name}.a_scale_axis_fix"),
                    AxisOp::Add(1),
                    &[k_scale],
                )?[0];
            }
        }

        let abc_scale = qmm::combine_scales(model, name, k_scale, x_scale, y_scale)?;

        let im2col = model.wire_node(
            format!("{name}.im2col"),
            Im2Col::new(
                self.pool_spec.clone(),
                self.group,
                k,
                &b_fact.shape,
                mmm.clone(),
                packing,
            )?,
            &[x, x0],
        )?[0];

        let g_o_ihw = self.wire_kernel_as_g_o_ihw(model, name, kernel)?;
        let g_o_ihw_as_i32 =
            model.wire_node(format!("{name}.kernel_as_i32"), cast(i32::datum_type()), &g_o_ihw)?;
        let sum_ker_g_c_k = model.wire_node(
            format!("{name}.sum_ker_g_c_k"),
            Reduce::new(tvec!(2), ops::nn::Reducer::Sum),
            &g_o_ihw_as_i32,
        )?;
        let sum_ker_a_g_c =
            model.wire_node(format!("{name}.rm_k"), AxisOp::Rm(2), &sum_ker_g_c_k)?;
        // align sum_A from G,C to "C" shape: N,HW,G,C (or N,G,C,HW)
        let sum_ker_n_g_c = model.wire_node(
            format!("{name}.sum_ker_n_g_c.axis_0"),
            AxisOp::Add(0),
            &sum_ker_a_g_c,
        )?;
        let hw_position = if self.pool_spec.data_format.c_is_last() { 1 } else { 3 };
        let sum_ker = model.wire_node(
            format!("{name}.sum_ker_n_g_c"),
            AxisOp::Add(hw_position),
            &sum_ker_n_g_c,
        )?;

        ensure!(
            mmm.packings()[packing].1.downcast_ref::<PackedFormat>().is_some()
                || mmm.packings()[packing].1.downcast_ref::<PackedI8K4>().is_some(),
            "Im2Col/QSumB support PackedFormat or PackedI8K4 activation packings"
        );
        let mut sum_x = model.wire_node(
            format!("{name}.sum_x"),
            super::QSumB { dt: b_fact.datum_type, n, r: mmm.nr(), k },
            &[im2col],
        )?;
        // sum_b is N,G,HW. make it N,HW,G,C or N,G,C,HW
        sum_x = model.wire_node(format!("{name}.add_c"), AxisOp::Add(2), &sum_x)?;
        if self.pool_spec.data_format.c_is_last() {
            sum_x =
                model.wire_node(format!("{name}.transpose_sum_b"), AxisOp::Move(3, 1), &sum_x)?;
        }

        let (mmm_output_shape, c_axis, h_axis) = self.mmm_output_shape(&output_shape)?;
        let bias_name = &model.node(bias.node).name;
        let bias =
            model.wire_node(format!("{bias_name}.cast"), cast(mmm.internal_type()), &[bias])?[0];
        let wire = self.wire_mm_weights_bias(
            model,
            name,
            im2col,
            g_o_ihw[0],
            bias,
            mmm,
            packing,
            i32::datum_type(),
            mmm_output_shape.clone().into(),
            k,
            c_axis,
            h_axis,
        )?;

        let wire = qmm::compensate_zero_points(
            model,
            name,
            wire[0],
            k.to_dim(),
            k0,
            x0,
            sum_ker[0],
            sum_x[0],
        )?;

        let wire = self.wire_remove_group(model, name, &[wire], &mmm_output_shape, c_axis)?;
        let wire = self.wire_rm_n_if_needed(model, name, &wire)?;
        let wire = qmm::requant(model, name, wire[0], c_dt, abc_scale, y0)?;
        Self::wire_geo_reshape(model, name, &[wire], &output_shape)
    }

    pub fn wire_remove_group<D: DimLike>(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
        mmm_output_shape: &[D],
        c_axis: usize,
    ) -> TractResult<TVec<OutletId>> {
        let m = &mmm_output_shape[c_axis];
        let op = if self.group == 1 {
            AxisOp::Rm(c_axis - 1)
        } else {
            AxisOp::Reshape(
                c_axis - 1,
                tvec!(self.group.to_dim(), m.to_dim()),
                tvec!(m.to_dim() * self.group),
            )
        };
        model.wire_node(format!("{name}.reshape_group"), op, wire)
    }

    pub unsafe fn wire_as_im2col_pair(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let &[x, w, bias] = wire else { bail!("Wrong number of inputs") };
        let x_fact = model.outlet_fact(x)?.clone();
        let w_fact = model.outlet_fact(w)?.clone();
        let c_dt = crate::ops::matmul::output_type(x_fact.datum_type);

        let (geo, m, k, n) = self.compute_geo(&x_fact)?;
        let (mmm, packing) = self.choose_impl(&x_fact, &w_fact, m, k, &n)?;
        let geo_output_shape = self.pool_spec.output_shape(&x_fact.shape)?;
        let (mmm_output_shape, c_axis, h_axis) = self.mmm_output_shape(&geo_output_shape)?;

        let mut modes = vec![(mmm, packing)];
        let lazy = self.dynamic_lazy_im2col_packer(&x_fact, &w_fact, &*modes[0].0, modes[0].1);
        let mut picker = ModePicker::Single;
        if lazy.is_some()
            && TRACT_ENABLE_DYNAMIC_CONV_DISPATCH.get()
            && x_fact.datum_type == DatumType::F32
            && w_fact.datum_type == DatumType::F32
        {
            self.add_dynamic_conv_candidates(&x_fact, &w_fact, m, k, &mut modes);
            if modes.len() > 1 {
                picker = ModePicker::ConvSpatial {
                    dt: x_fact.datum_type,
                    m,
                    k,
                    kernels: modes.iter().map(|(mmm, p)| (mmm.name().to_owned(), *p)).collect(),
                };
            }
        }
        let mut wire: TVec<_> = wire.into();
        if lazy.is_some() {
            let variants = modes
                .iter()
                .map(|(mmm, packing)| {
                    let packer = self
                        .dynamic_lazy_im2col_packer(&x_fact, &w_fact, &**mmm, *packing)
                        .context("invalid dynamic convolution packing")?;
                    let eager = Im2Col::new(
                        self.pool_spec.clone(),
                        self.group,
                        k,
                        &x_fact.shape,
                        mmm.clone(),
                        *packing,
                    )?;
                    Ok((eager, packer))
                })
                .collect::<TractResult<Vec<_>>>()?;
            wire[0] = model.wire_node(
                format!("{name}.dynamicLazyIm2col"),
                DynamicLazyIm2Col::new(
                    variants,
                    picker.clone(),
                    geo,
                    TRACT_LAZY_IM2COL_ALIAS_MIN_CHANNELS.get(),
                ),
                &[wire[0]],
            )?[0];
        } else {
            let eager = Im2Col::new(
                self.pool_spec.clone(),
                self.group,
                k,
                &x_fact.shape,
                modes[0].0.clone(),
                modes[0].1,
            )?;
            let padding = model
                .add_const(format!("{name}.b0"), Tensor::zero_scalar_dt(x_fact.datum_type)?)?;
            wire[0] = model.wire_node(format!("{name}.im2col"), eager, &[wire[0], padding])?[0];
        }

        let g_o_ihw = self.wire_kernel_as_g_o_ihw(model, name, wire[1])?;

        let wire = self
            .wire_mm_weights_bias_modes(
                model,
                name,
                wire[0],
                g_o_ihw[0],
                bias,
                modes,
                picker,
                c_dt,
                mmm_output_shape.clone().into(),
                k.to_usize().unwrap(),
                c_axis,
                h_axis,
            )
            .context("in wire_opt_matmul")?;

        let wire = self.wire_remove_group(model, name, &wire, &mmm_output_shape, c_axis)?;
        let wire = self.wire_rm_n_if_needed(model, name, &wire)?;
        Self::wire_geo_reshape(model, name, &wire, &geo_output_shape)
    }

    fn dynamic_lazy_im2col_packer(
        &self,
        input: &TypedFact,
        weights: &TypedFact,
        mmm: &dyn MatMatMul,
        packing: usize,
    ) -> Option<PackedFormat> {
        if input.shape.is_concrete()
            || !TRACT_ENABLE_DYNAMIC_LAZY_IM2COL.get()
            || self.group != 1
            || self.pool_spec.rank() != 2
            || self.pool_spec.input_channels == 0
            || self.pool_spec.output_channels == 0
            || !matches!(input.datum_type, DatumType::F16 | DatumType::F32)
            || input.is_exotic()
            || weights.konst.is_none()
            || weights.is_exotic()
        {
            return None;
        }
        let taps: usize = self.pool_spec.kernel_shape.iter().product();
        if taps < lazy_im2col_min_kernel().max(2) || taps > 64 {
            return None;
        }
        let shape = self.pool_spec.data_format.shape(&*input.shape).ok()?;
        if shape.n().is_some_and(|n| n.as_usize() != Some(1))
            || shape.c().as_usize() != Some(self.pool_spec.input_channels)
        {
            return None;
        }
        let packer = mmm.packings()[packing].1.downcast_ref::<PackedFormat>()?;
        (packer.dt == input.datum_type && (1..=64).contains(&packer.r)).then(|| packer.clone())
    }

    /// Prepack eligible f32 kernels across the native tier, plus winners from small and
    /// large spatial extents. Mode zero is the ordinary symbolic fallback.
    fn add_dynamic_conv_candidates(
        &self,
        input: &TypedFact,
        weights: &TypedFact,
        m: usize,
        k: usize,
        modes: &mut Vec<(Box<dyn MatMatMul>, usize)>,
    ) {
        let dispatch = tract_linalg::MmmDispatch::native();
        let mut query = Query::plain(DatumType::F32, Some(m), Some(k), None);
        query.allow_extractor = false;
        let mut suitable = dispatch.suitable(&query);
        retain_best(&mut suitable);
        let mut add = |mmm: Box<dyn MatMatMul>, packing: usize| {
            if self.dynamic_lazy_im2col_packer(input, weights, &*mmm, packing).is_some()
                && mmm.packings()[packing].0.downcast_ref::<PackedFormat>().is_some()
                && !modes.iter().any(|(old, p)| old.name() == mmm.name() && *p == packing)
            {
                modes.push((mmm, packing));
            }
        };
        for (mmm, packing, _) in suitable {
            add(mmm, packing);
        }
        for n in (1..=64).chain((7..=18).flat_map(|p| [1usize << p, 3usize << (p - 1)])) {
            query.n = Some(n);
            if let Some((mmm, packing, _)) = dispatch.pick(&query) {
                add(mmm, packing);
            }
        }
    }

    // always have N and G. G is right before C, c_axis point to C, c_axis-1 points to G
    fn mmm_output_shape<D: DimLike>(
        &self,
        output_shape: &BaseDataShape<D, TVec<D>>,
    ) -> TractResult<(TVec<D>, usize, usize)> {
        let geo_collapsed_out: D = output_shape.hw_dims().iter().cloned().product();
        let shape: BaseDataShape<D, TVec<D>> = output_shape.fmt.with_n().from_n_c_hw(
            output_shape.n().cloned().unwrap_or_else(|| 1.into()),
            output_shape.c().clone(),
            tvec!(geo_collapsed_out),
        )?;
        let mut mmm_output_shape: TVec<D> = shape.shape.clone();
        let mut c_axis = shape.c_axis();
        let mut h_axis = shape.h_axis();
        mmm_output_shape[shape.c_axis()] = mmm_output_shape[c_axis].clone() / self.group;
        mmm_output_shape.insert(c_axis, self.group.into());
        if h_axis > c_axis {
            h_axis += 1;
        }
        c_axis += 1;
        Ok((mmm_output_shape, c_axis, h_axis))
    }

    fn wire_rm_n_if_needed(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        if self.pool_spec.data_format.has_n() {
            Ok(wire.into())
        } else {
            model.wire_node(format!("{name}.rm_n"), AxisOp::Rm(0), wire)
        }
    }

    fn wire_geo_reshape<D: DimLike>(
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
        output_shape: &BaseDataShape<D, TVec<D>>,
    ) -> TractResult<TVec<OutletId>> {
        let geo_collapsed_out: D = output_shape.hw_dims().iter().cloned().product();
        model
            .wire_node(
                name,
                AxisOp::Reshape(
                    output_shape.h_axis(),
                    tvec!(geo_collapsed_out.to_dim()),
                    output_shape.hw_dims().iter().map(|d| d.to_dim()).collect(),
                ),
                wire,
            )
            .context("in wire_geo_reshape")
    }

    pub unsafe fn wire_as_lazy_im2col(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let &[mut x, kernel, bias] = wire else { bail!("Wrong number of inputs") };
        let mut x_fact = model.outlet_fact(x)?.clone();
        let w_fact = model.outlet_fact(kernel)?.clone();
        let (geo, m, k, n) = self.compute_geo(&x_fact)?;
        let (mmm, packing) = self.choose_impl(&x_fact, &w_fact, m, k, &n)?;
        debug!("{name} as lazy_im2col: m={m} k={k} n={n} {mmm:?}");
        let input_shape = x_fact.shape.as_concrete().unwrap().to_vec();
        let mut geo = geo.to_concrete(&input_shape)?.into_owned();
        let mut input_shape: DataShape = self.pool_spec.data_format.shape(input_shape.into())?;
        let padding = self.pool_spec.computed_padding(input_shape.hw_dims());
        let padded = padding.iter().any(|axis| axis.pad_before != 0 || axis.pad_after != 0);
        let taps = geo.patch.standard_layout_data_field.len();
        let r = mmm.packings()[packing].1.r();
        // x86 and Apple cores gain from the unpadded read even on aliasing planes.
        let aliasing =
            !cfg!(any(target_arch = "x86", target_arch = "x86_64", target_vendor = "apple"))
                && geo.patch.spec.strides.iter().all(|&s| s == 1)
                && unpadded_planes_alias(
                    &tract_linalg::cache::cache_info(),
                    input_shape.c_stride() * x_fact.datum_type.size_of(),
                    self.input_channels() / self.group,
                );
        let axis_tap_masks =
            if padded && taps <= 64 && r <= 64 && !x_fact.datum_type.is_quantized() && !aliasing {
                let masks = axis_tap_masks(&geo.patch);
                Some(masks).filter(|masks| mostly_interior(masks, taps, r))
            } else {
                None
            };
        let masked = axis_tap_masks.is_some();
        if padded && !masked {
            let mut pads = vec![(0, 0); x_fact.rank()];
            for (ix, ax) in padding.iter().enumerate() {
                pads[input_shape.h_axis() + ix] = (ax.pad_before, ax.pad_after);
            }
            let op = crate::ops::array::Pad {
                mode: crate::ops::array::PadMode::Constant(
                    Tensor::zero_scalar_dt(x_fact.datum_type)?.into_arc_tensor(),
                ),
                pads,
            };
            x = model.wire_node(format!("{name}.pad"), op, &[x])?[0];
            let valid_pool_spec = PoolSpec { padding: Valid, ..self.pool_spec.clone() };
            x_fact = model.outlet_fact(x)?.clone();
            let concrete_shape = x_fact.shape.as_concrete().unwrap();
            input_shape = valid_pool_spec.data_format.shape(concrete_shape.into())?;
            geo = valid_pool_spec
                .compute_geo(&x_fact.shape)?
                .to_concrete(concrete_shape)?
                .into_owned();
        }
        let c_dt = crate::ops::matmul::output_type(x_fact.datum_type);
        let c_stride = input_shape.c_stride();
        let size_of_b = x_fact.datum_type.size_of() as isize;
        let n_byte_offsets: Vec<isize> =
            geo.patch.centers_offsets().into_iter().map(|x| x * size_of_b).collect();
        // For grouped convs, k offsets cover one group's input slice (ci_per_group channels);
        // each group reads from a different base offset (group_stride_bytes apart).
        let ci_per_group = self.input_channels() / self.group;
        let k_byte_offsets: Vec<isize> = (0..ci_per_group)
            .flat_map(|ici| {
                geo.patch
                    .standard_layout_data_field
                    .iter()
                    .map(move |x| (x + (ici * c_stride) as isize) * size_of_b)
            })
            .collect();
        let group_stride_bytes = (ci_per_group * c_stride) as isize * size_of_b;
        let (mmm_output_shape, c_axis, h_axis) = self.mmm_output_shape(&geo.output_shape)?;
        let packer = mmm.packings()[packing]
            .1
            .downcast_ref::<PackedFormat>()
            .with_context(|| {
                format_err!(
                    "Quand Im2Col expects regular packed format, got {:?}",
                    mmm.packings()[packing].1
                )
            })?
            .clone();
        let axis_tap_masks = axis_tap_masks.unwrap_or_default();
        let all = u64::MAX >> (64 - taps.clamp(1, 64));
        let axis_interior = axis_tap_masks
            .iter()
            .map(|axis| {
                let start = axis.iter().position(|m| *m == all).unwrap_or(axis.len());
                let end = axis.iter().rposition(|m| *m == all).map_or(start, |e| e + 1);
                start..end.max(start)
            })
            .collect();
        let params = LazyIm2colParams {
            packer,
            n_byte_offsets,
            k_byte_offsets,
            taps,
            axis_tap_masks,
            axis_interior,
        };
        let x = model.wire_node(
            format!("{name}.lazyIm2col"),
            LazyIm2Col { params: Arc::new(params), group: self.group, group_stride_bytes },
            &[x],
        )?[0];

        let kernel = self.wire_kernel_as_g_o_ihw(model, name, kernel)?[0];
        let wire = self.wire_mm_weights_bias(
            model,
            name,
            x,
            kernel,
            bias,
            mmm,
            packing,
            c_dt,
            mmm_output_shape.clone().into(),
            k,
            c_axis,
            h_axis,
        )?;

        let wire = self.wire_remove_group(model, name, &wire, &mmm_output_shape, c_axis)?;
        let wire = self.wire_rm_n_if_needed(model, name, &wire)?;
        Self::wire_geo_reshape(model, name, &wire, &geo.output_shape)
    }

    #[allow(clippy::type_complexity)]
    fn compute_geo(
        &self,
        input_fact: &TypedFact,
    ) -> TractResult<(PoolGeometry, usize, usize, TDim)> {
        let geo = self.pool_spec.compute_geo(&input_fact.shape)?;

        trace!("output channels: {:?}", self.output_channels());
        let m = self.output_channels() / self.group;
        let k = self.input_channels() * self.pool_spec.kernel_shape.iter().product::<usize>()
            / self.group;
        let n: TDim =
            self.pool_spec.output_shape(&input_fact.shape)?.hw_dims().iter().cloned().product();
        Ok((geo, m, k, n))
    }

    fn choose_impl(
        &self,
        input_fact: &TypedFact,
        weight_fact: &TypedFact,
        m: usize,
        k: usize,
        n: &TDim,
    ) -> TractResult<(Box<dyn MatMatMul>, usize)> {
        let x_dt = input_fact.datum_type;

        let acc = if x_dt.is_float() { x_dt } else { i32::datum_type() };
        // The weights are packed once, ahead of time, so a kernel reached through a panel
        // extractor would pay it on every panel of every call.
        let query = Query {
            weight: weight_fact
                .weight_type()
                .with_context(|| format!("Can not use {weight_fact:?} as convolution weights"))?,
            activation: x_dt,
            accumulators: tvec!(acc),
            store: None,
            allow_extractor: false,
            m: Some(m),
            k: Some(k),
            n: n.as_usize(),
        };
        if weight_fact.is_exotic() {
            let mut suitable = tract_linalg::MmmDispatch::native().suitable(&query);
            retain_best(&mut suitable);
            suitable
                .into_iter()
                .map(|(mmm, p, _)| (mmm, p))
                .max_by_key(|(mmm, _)| mmm.mr() * mmm.nr())
                .context("No matmul found")
        } else {
            let (mmm, packing, _) =
                tract_linalg::MmmDispatch::native().pick(&query).context("No matmul found")?;
            Ok((mmm, packing))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn wire_mm_weights_bias(
        &self,
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        g_o_ihw: OutletId,
        bias: OutletId,
        mmm: Box<dyn MatMatMul>,
        packing: usize,
        c_datum_type: DatumType,
        mmm_output_shape: ShapeFact,
        k: usize,
        c_m_axis: usize,
        c_n_axis: usize,
    ) -> TractResult<TVec<OutletId>> {
        self.wire_mm_weights_bias_modes(
            model,
            name,
            input,
            g_o_ihw,
            bias,
            vec![(mmm, packing)],
            ModePicker::Single,
            c_datum_type,
            mmm_output_shape,
            k,
            c_m_axis,
            c_n_axis,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn wire_mm_weights_bias_modes(
        &self,
        model: &mut TypedModel,
        name: &str,
        input: OutletId,
        g_o_ihw: OutletId,
        bias: OutletId,
        modes: Vec<(Box<dyn MatMatMul>, usize)>,
        picker: ModePicker,
        c_datum_type: DatumType,
        mmm_output_shape: ShapeFact,
        k: usize,
        c_m_axis: usize,
        c_n_axis: usize,
    ) -> TractResult<TVec<OutletId>> {
        ensure!(modes.iter().all(|(m, _)| {
            model.outlet_fact(bias).is_ok_and(|f| f.datum_type == m.internal_type())
        }));
        let mut wires: TVec<OutletId> = tvec!(input);
        let mut packed_formats: Vec<&dyn MMMInputFormat> = vec![];
        let mut a_inputs = vec![];
        for (mmm, packing) in &modes {
            let a_pack = &*mmm.packings()[*packing].0;
            let index = if let Some(ix) = packed_formats.iter().position(|p| p.dyn_eq(a_pack)) {
                ix + 1
            } else {
                let pack_name = if packed_formats.is_empty() {
                    name.to_owned()
                } else {
                    format!("{name}.mode{}", packed_formats.len())
                };
                let wire = self
                    .wire_pack_g_o_ihw(model, &pack_name, a_pack, g_o_ihw)
                    .context("in kernel_as_packed_as")?;
                let ix = wires.len();
                wires.push(wire);
                packed_formats.push(a_pack);
                ix
            };
            a_inputs.push(index);
        }
        let (mut c_to_a_axis_mapping, mut c_to_b_axis_mapping) = (tvec!(), tvec!());

        c_to_a_axis_mapping.push((c_m_axis - 1, 0)); // Group
        c_to_b_axis_mapping.push((0, 0)); // Batch
        c_to_b_axis_mapping.push((c_m_axis - 1, 1)); // Group

        let geo = AddMatMulGeometry {
            k: k.to_dim(),
            c_to_a_axis_mapping: MapOutputAxisToInput(c_to_a_axis_mapping),
            c_to_b_axis_mapping: MapOutputAxisToInput(c_to_b_axis_mapping),
        };
        let mut ops: Vec<ProtoFusedSpec> = vec![ProtoFusedSpec::AddMatMul {
            geo,
            a: if modes.len() == 1 {
                MatMulOperand::Input(1)
            } else {
                MatMulOperand::ModeInputs(a_inputs)
            },
            b: MatMulOperand::Input(0),
            packings: modes.iter().map(|(_, p)| (*p, None)).collect(),
        }];
        let bias_fact = model.outlet_fact(bias)?;
        if bias_fact.konst.is_none() || !bias_fact.konst.as_ref().unwrap().is_all_zero()? {
            let (fused, bias) =
                self.wire_bias_as_non_linear(model, name, bias, c_m_axis - 1, wires.len())?;
            wires.push(bias);
            ops.push(fused);
        }
        ops.push(ProtoFusedSpec::Store(
            modes
                .iter()
                .map(|(mmm, _)| unsafe { mmm.c_view(Some(c_m_axis), Some(c_n_axis)) })
                .collect(),
        ));
        let trivial_packing = modes.len() == 1 && modes[0].1 == 0 && self.group == 1;
        model.wire_node(
            format!("{name}.matmatmul"),
            OptMatMul::new(
                modes.into_iter().map(|(mmm, _)| mmm).collect(),
                picker,
                c_datum_type.fact(mmm_output_shape),
                Some(c_m_axis),
                Some(c_n_axis),
                ops,
                trivial_packing,
            )?,
            &wires,
        )
    }

    pub fn wire_as_depth_wise(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
    ) -> TractResult<OutletId> {
        let &[x, kernel, mut bias] = wire else { bail!("Wrong number of inputs") };
        let x_fact = model.outlet_fact(x)?.clone();
        let geometry =
            self.pool_spec.compute_geo(&x_fact.shape)?.optimize_if(x_fact.shape.as_concrete())?;
        let kernel = self.wire_kernel_as_g_o_ihw(model, name, kernel)?;
        // Channel-last DepthWise reads the kernel tap-major, [G, HW, O]: one channel vector per tap.
        let kernel = if self.pool_spec.data_format.c_is_last()
            && !model.outlet_fact(kernel[0])?.is_exotic()
        {
            model.wire_node(format!("{name}.kernel_c_inner"), AxisOp::Move(0, 2), &kernel)?
        } else {
            kernel
        };
        let c_axis = self.pool_spec.data_format.shape(&*x_fact.shape)?.c_axis();
        bias = wire_reshape_bias_for_bin(
            model,
            name,
            bias,
            x_fact.rank(),
            c_axis,
            self.output_channels(),
        )?[0];
        let op = DepthWise::new(geometry);
        Ok(model.wire_node(name, op, &[x, kernel[0], bias])?[0])
    }

    /// A quantized depthwise convolution with everything but its input constant, as a single
    /// [`DepthWiseQ`]; `None` for any other convolution.
    fn wire_as_depth_wise_q(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let channels = self.input_channels();
        rule_if!(!TRACT_DISABLE_DEPTHWISE_Q.get());
        rule_if!(self.group > 1 && self.group == channels && channels == self.output_channels());
        rule_if!(self.out_dt.unquantized().size_of() == 1);
        let facts = model.node_input_facts(node.id)?;
        rule_if!(!facts[1].is_exotic());
        let mut konsts = tvec!();
        for fact in &facts[1..] {
            rule_if_some!(k = &fact.konst);
            konsts.push(k);
        }
        let [kernel, bias, x0, x_scale, k0, k_scale, y0, y_scale] = &*konsts else {
            bail!("Wrong number of inputs")
        };
        rule_if!([x0, x_scale, y0, y_scale].iter().all(|t| t.len() == 1));
        let per_channel = |t: &Tensor| -> TractResult<Option<Tensor>> {
            Ok(match t.len() {
                1 => Some(t.clone().into_shape(&[1])?.broadcast_to_shape(&[channels])?),
                l if l == channels => Some(t.clone().into_shape(&[channels])?),
                _ => None,
            })
        };
        rule_if_some!(bias = per_channel(&*bias.cast_to::<i32>()?)?);
        rule_if_some!(k0 = per_channel(&*k0.cast_to::<i32>()?)?);
        rule_if_some!(k_scale = per_channel(&*k_scale.cast_to::<f32>()?)?);
        let signed = facts[0].datum_type.unquantized().is_signed();
        let x0 = x0.cast_to_scalar::<i32>()? - if signed { 0 } else { 128 };
        rule_if!(i8::try_from(x0).is_ok());

        let kernel = self.kernel_fmt.kernel_as_group_o_ihw(kernel, self.group)?;
        let taps = kernel.len() / channels;
        let kernel = kernel.try_as_plain_ram()?;
        let kernel: Vec<i32> = if kernel.datum_type().unquantized() == u8::datum_type() {
            kernel.as_slice::<u8>()?.iter().map(|k| *k as i32).collect()
        } else {
            kernel.as_slice::<i8>()?.iter().map(|k| *k as i32).collect()
        };
        let k0 = k0.try_as_plain_ram()?;
        let k0 = k0.as_slice::<i32>()?;
        let mut tap_major = vec![0i16; channels * taps];
        for c in 0..channels {
            for tap in 0..taps {
                rule_if_some!(k = i16::try_from(kernel[c * taps + tap] - k0[c]).ok());
                tap_major[tap * channels + c] = k;
            }
        }
        let (x_scale, y_scale) =
            (x_scale.cast_to_scalar::<f32>()?, y_scale.cast_to_scalar::<f32>()?);
        let scales: Vec<f32> = k_scale
            .try_as_plain_ram()?
            .as_slice::<f32>()?
            .iter()
            .map(|k| k * x_scale / y_scale)
            .collect();
        let requant = if scales.iter().all(|s| *s == scales[0]) {
            Requant::Uniform(tract_linalg::Scaler::new(
                scales[0],
                tract_linalg::mmm::RoundingPolicy::Even,
            ))
        } else {
            Requant::PerChannel(tensor1(&scales).into_arc_tensor())
        };

        let mut patch = TypedModelPatch::new("depth_wise_q");
        let mut x = patch.tap_model(model, node.inputs[0])?;
        let mut x_zp = patch.tap_model(model, node.inputs[3])?;
        wire_ensure_q8_flavour(&mut patch, &node.name, &mut x, "x", &mut x_zp, i8::datum_type())?;
        let op = DepthWiseQ {
            geometry: self
                .pool_spec
                .compute_geo(&facts[0].shape)?
                .optimize_if(facts[0].shape.as_concrete())?,
            pool_spec: self.pool_spec.clone(),
            kernel: tensor1(&tap_major).into_shape(&[taps, channels])?.into_arc_tensor(),
            bias: bias.into_arc_tensor(),
            x0: x0 as i8,
            requant,
            y0: y0.cast_to_scalar::<i32>()?,
            out_dt: self.out_dt,
        };
        let wire = patch.wire_node(&node.name, op, &[x])?;
        patch.shunt_outside(model, node.id.into(), wire[0])?;
        Ok(Some(patch))
    }

    /// Whether this convolution becomes a [`super::DirectSpatialConv`] on this host: group-1 f32
    /// NCHW over two spatial axes, at least two kernel taps, at most `MAX_DIRECT_SPATIAL_K` inputs
    /// per output point, a stride along W of at most `MAX_DIRECT_SPATIAL_W_STRIDE`, the kernels it
    /// needs, and an output row of at least `MIN_DIRECT_SPATIAL_W` points.
    fn can_direct_spatial(&self, input_fact: &TypedFact) -> bool {
        if self.quantized
            || input_fact.datum_type != f32::datum_type()
            || self.pool_spec.data_format != crate::ops::nn::DataFormat::NCHW
            || self.group != 1
            || self.pool_spec.rank() != 2
            || TRACT_DISABLE_DIRECT_SPATIAL.get()
        {
            return false;
        }
        let kvol = self.pool_spec.kernel_shape.iter().product::<usize>();
        if kvol < 2
            || self.input_channels() * kvol > MAX_DIRECT_SPATIAL_K
            || self.pool_spec.stride(1) > MAX_DIRECT_SPATIAL_W_STRIDE
        {
            return false;
        }
        if tract_linalg::routines::CONV_W4_F32.best_here().is_none()
            || (!self.output_channels().is_multiple_of(4)
                && tract_linalg::routines::DEPTHWISE_W_F32.best_here().is_none())
        {
            return false;
        }
        let Some(shape) = input_fact.shape.as_concrete() else {
            return false;
        };
        // Only padding wider than the kernel's reach makes the output row longer than the input
        // one, so the input row turns most candidates down before the output shape is computed.
        let w_in =
            self.pool_spec.data_format.shape(shape).ok().and_then(|s| s.hw_dims().last().copied());
        if w_in.is_some_and(|w| w < MIN_DIRECT_SPATIAL_W) {
            return false;
        }
        let Ok(output) = self.pool_spec.output_shape(shape) else {
            return false;
        };
        output.hw_dims().last().is_some_and(|w| *w >= MIN_DIRECT_SPATIAL_W)
    }

    fn wire_as_direct_spatial(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
    ) -> TractResult<OutletId> {
        let &[x, kernel, mut bias] = wire else { bail!("Wrong number of inputs") };
        let x_fact = model.outlet_fact(x)?.clone();
        let x_shape = x_fact.shape.as_concrete().unwrap();
        let ConcretePoolGeometry { input_shape, patch, output_shape } =
            self.pool_spec.compute_geo(&x_fact.shape)?.to_concrete(x_shape)?.into_owned();
        let kernel = self.wire_kernel_as_g_o_ihw(model, name, kernel)?;
        let c_axis = self.pool_spec.data_format.shape(x_shape)?.c_axis();
        bias = wire_reshape_bias_for_bin(
            model,
            name,
            bias,
            x_fact.rank(),
            c_axis,
            self.output_channels(),
        )?[0];
        let op = super::DirectSpatialConv::new(patch, input_shape, output_shape);
        Ok(model.wire_node(name, op, &[x, kernel[0], bias])?[0])
    }

    /// The Winograd F(2,3) form of this convolution, in f16 transforms and f16 products, when it
    /// is f16 with an f16 or unspecified compute type, NCHW, group 1, batch 1, 3x3,
    /// unit stride and dilation, symmetric padding, with constant kernel and bias, enough channels
    /// and output points for the transforms to pay, and an f16 matrix kernel on this host.
    fn winograd_f16(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<super::WinogradF16Conv>> {
        let input_fact = model.outlet_fact(node.inputs[0])?;
        let spec = &self.pool_spec;
        if self.quantized
            || self.group != 1
            || input_fact.datum_type != f16::datum_type()
            || self.out_dt != f16::datum_type()
            || self.compute_dt.is_some_and(|dt| dt != f16::datum_type())
            || !matches!(spec.data_format, DataFormat::NCHW | DataFormat::CHW)
            || spec.kernel_shape.as_slice() != [3, 3]
            || spec.strides().as_ref() != [1, 1]
            || spec.dilations().as_ref() != [1, 1]
            || TRACT_DISABLE_WINOGRAD_F16.get()
        {
            return Ok(None);
        }
        let Some(shape) = input_fact.shape.as_concrete() else { return Ok(None) };
        let (ci, co) = (self.input_channels(), self.output_channels());
        let data = spec.data_format.shape(shape)?;
        let pads = spec.computed_padding(data.hw_dims());
        if data.n().is_some_and(|n| *n != 1)
            || pads.iter().any(|p| p.pad_before != p.pad_after || p.pad_before > 2)
            || pads.iter().any(|p| p.convoluted == 0)
            || ci * co < MIN_WINOGRAD_CHANNEL_PRODUCT
            || data.hw_dims().iter().product::<usize>() < MIN_WINOGRAD_POINTS
        {
            return Ok(None);
        }
        let geo = tract_linalg::winograd_f16::Geometry {
            in_h: data.hw_dims()[0],
            in_w: data.hw_dims()[1],
            pad_h: pads[0].pad_before,
            pad_w: pads[1].pad_before,
            out_h: pads[0].convoluted,
            out_w: pads[1].convoluted,
        };
        if !tract_linalg::winograd_f16::WinogradF16Conv::supported((ci, co), &geo) {
            return Ok(None);
        }
        let konst = |ix: usize| model.outlet_fact(node.inputs[ix]).map(|f| f.konst.clone());
        let (Some(kernel), Some(bias)) = (konst(1)?, konst(2)?) else { return Ok(None) };
        if !kernel.is_plain() || !bias.is_plain() {
            return Ok(None);
        }
        let Ok(kernel) = kernel.cast_to::<f32>() else { return Ok(None) };
        let Ok(kernel) = kernel.to_plain_array_view::<f32>() else { return Ok(None) };
        let kernel = match self.kernel_fmt {
            KernelFormat::OIHW => kernel,
            KernelFormat::HWIO => kernel.permuted_axes(vec![3, 2, 0, 1]),
            KernelFormat::OHWI => kernel.permuted_axes(vec![0, 3, 1, 2]),
        };
        let kernel: Vec<f32> = kernel.iter().copied().collect();
        let Ok(bias) = bias.cast_to::<f32>() else { return Ok(None) };
        let Ok(bias) = bias.try_as_plain_ram() else { return Ok(None) };
        let Ok(bias) = bias.as_slice::<f32>() else { return Ok(None) };
        if bias.len() != co {
            return Ok(None);
        }
        let Ok(plan) = tract_linalg::winograd_f16::WinogradF16Conv::new(
            &kernel,
            bias,
            (ci, co),
            geo,
            TRACT_WINOGRAD_BLOCK_KIB.get().max(1) << 10,
        ) else {
            return Ok(None);
        };
        Ok(Some(super::WinogradF16Conv { plan: Arc::new(plan), geo, co }))
    }

    /// Eligibility for the direct register-blocked conv (see `blocked.rs`):
    /// f32 NCHW, kernel width 1 (extent on H only), unit stride/dilation on the
    /// contiguous W axis, grouped with a *small* number of out-channels per group
    /// (where the im2col matmul's M-tile would be mostly wasted). Concrete shape
    /// required. Returns the fully-parameterised op, or None to fall back.
    fn try_blocked_conv(&self, input_fact: &TypedFact) -> Option<super::BlockedConv> {
        // The direct blocked conv beats im2col on wasm (no AMX; the gather +
        // wasted-M-tile matmul is slow) but LOSES on native, where shape-aware
        // AMX dispatch already handles the tiny-M matmul well. So: on by default
        // on wasm, opt-in on native. Env overrides either way for A/B.
        let enabled = if cfg!(target_family = "wasm") {
            !TRACT_DISABLE_BLOCKED_CONV.get()
        } else {
            TRACT_ENABLE_BLOCKED_CONV.get()
        };
        if !enabled {
            return None;
        }
        if self.quantized {
            return None;
        }
        if input_fact.datum_type != f32::datum_type() {
            return None;
        }
        if self.pool_spec.data_format != crate::ops::nn::DataFormat::NCHW {
            return None;
        }
        if self.pool_spec.rank() != 2 || self.pool_spec.kernel_shape[1] != 1 {
            return None;
        }
        if self.pool_spec.stride(1) != 1 || self.pool_spec.dilation(1) != 1 {
            return None;
        }
        let group = self.group;
        let oc = self.output_channels();
        let c_in = self.input_channels();
        if group == 0 || !oc.is_multiple_of(group) || !c_in.is_multiple_of(group) {
            return None;
        }
        let ocg = oc / group;
        // Win condition: tiny per-group output count makes the im2col matmul's
        // m-tile wasteful. Large ocg packs the tile fine — leave it to im2col.
        if ocg == 0 || ocg > 8 {
            return None;
        }
        let concrete = input_fact.shape.as_concrete()?;
        let shape = self.pool_spec.data_format.shape(concrete).ok()?;
        let h_axis = shape.h_axis();
        let h_in = concrete[h_axis];
        let w = concrete[h_axis + 1];
        let pads = self.pool_spec.computed_padding(shape.hw_dims());
        Some(super::BlockedConv {
            n: *shape.n().unwrap_or(&1),
            c_in,
            h_in,
            w,
            oc,
            group,
            kh: self.pool_spec.kernel_shape[0],
            stride_h: self.pool_spec.stride(0),
            dil_h: self.pool_spec.dilation(0),
            pad_before_h: pads[0].pad_before,
            h_out: pads[0].convoluted,
        })
    }

    fn wire_as_blocked_conv(
        &self,
        model: &mut TypedModel,
        name: &str,
        wire: &[OutletId],
        op: super::BlockedConv,
    ) -> TractResult<OutletId> {
        let &[x, kernel, bias] = wire else { bail!("Wrong number of inputs") };
        // Kernel → [group, ocg, icg·kh] (group-major, i-major/h-minor); its flat
        // layout is exactly the [oc, icg·kh] the op indexes.
        let g_o_ihw = self.wire_kernel_as_g_o_ihw(model, name, kernel)?;
        Ok(model.wire_node(name, op, &[x, g_o_ihw[0], bias])?[0])
    }

    fn declutter_stride_slice_to_downsample(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let spatial_rank = self.pool_spec.rank();
        if let Some(axis) = (0..spatial_rank).find(|&ax| {
            self.pool_spec.stride(ax) > 1
                && self.pool_spec.padding.valid_dim(ax, self.pool_spec.stride(ax) == 1)
                && (self.pool_spec.kernel_shape[ax] == 1
                    || self.pool_spec.dilation(ax).is_multiple_of(self.pool_spec.stride(ax)))
        }) {
            let input_fact = model.outlet_fact(node.inputs[0])?;
            let downsample_factor = self.pool_spec.stride(axis);
            let mut new_op = self.clone();
            if new_op.pool_spec.dilation(axis) > 1 {
                new_op.pool_spec.dilations.as_mut().unwrap()[axis] =
                    new_op.pool_spec.dilations.as_mut().unwrap()[axis].divceil(downsample_factor);
            }
            new_op.pool_spec.strides.as_mut().unwrap()[axis] /= downsample_factor;
            let mut patch = TypedModelPatch::default();
            let mut taps = patch.taps(model, &node.inputs)?;
            let shape = self.pool_spec.data_format.shape(&input_fact.shape)?;
            taps[0] = patch.wire_node(
                format!("{}.downsample.{}", node.name, axis),
                crate::ops::Downsample::new(axis + shape.h_axis(), downsample_factor as isize, 0),
                &[taps[0]],
            )?[0];
            let id = patch.wire_node(&*node.name, new_op, &taps)?[0];
            patch.shunt_outside(model, OutletId::new(node.id, 0), id)?;
            return Ok(Some(patch));
        }
        Ok(None)
    }

    fn declutter_as_einsum(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let (input_facts, output_facts) = model.node_facts(node.id)?;
        let full_input_shape = input_facts[0].shape.to_tvec();
        let input_shape = self.pool_spec.data_format.shape(&full_input_shape)?;
        if self.group == 1
            && self.pool_spec.strides().iter().all(|s| *s == 1)
            && self.pool_spec.dilations().iter().all(|d| *d == 1)
            && self.pool_spec.kernel_shape.iter().product::<usize>() == 1
            && self
                .pool_spec
                .computed_padding(input_shape.hw_dims())
                .iter()
                .all(|pad| pad.pad_after.is_zero() && pad.pad_before.is_zero())
        {
            let mut axes = self.axes_mapping(&input_facts, &output_facts)?;
            let mut patch = TypedModelPatch::new("declutter_as_einsum");
            let mut taps = patch.taps(model, &node.inputs)?;
            let name = &node.name;
            let co = self.output_channels();
            taps[1] =
                self.wire_kernel_as_g_o_ihw(&mut patch, &format!("{name}.filters"), taps[1])?[0];
            taps[1] =
                patch.wire_node(format!("{name}.filters_as_co_ci"), AxisOp::Rm(0), &[taps[1]])?[0];

            while axes.rank(InOut::In(1)) > 0 {
                axes = axes.remove_axis_occurency(InOut::In(1), 0)?;
            }
            axes = axes
                .with_extra_axis_occurency('O', InOut::In(1), 0)?
                .with_extra_axis_occurency('I', InOut::In(1), 1)?;

            let bias_fact = input_facts[2];
            let wire = if self.quantized {
                if bias_fact.rank() == 1 {
                    axes = axes.linking('O', (InOut::In(2), 0))?;
                }
                let op = EinSum::newq(axes, i32::datum_type(), self.out_dt);
                patch.wire_node(format!("{name}.einsum"), op, &taps)?[0]
            } else {
                axes = axes.remove_slot(InOut::In(2))?;
                let op = EinSum {
                    compute_dt: self.compute_dt,
                    ..EinSum::with_default_compute(axes, self.out_dt)
                };
                let mut wire = patch.wire_node(format!("{name}.einsum"), op, &taps[0..2])?[0];

                if !bias_fact.konst.as_ref().map(|f| f.is_zero()).transpose()?.unwrap_or(false) {
                    let bias_current_shape =
                        if bias_fact.rank() == 0 { tvec!() } else { tvec!(co.to_dim()) };
                    let mut bias_shape = tvec!(1.to_dim(); input_shape.rank());
                    if bias_fact.rank() > 0 {
                        bias_shape[input_shape.c_axis()] = co.to_dim();
                    }
                    let b = patch.wire_node(
                        format!("{name}.bias.reshape"),
                        AxisOp::Reshape(0, bias_current_shape, bias_shape),
                        &[taps[2]],
                    )?[0];
                    wire = patch.wire_node(
                        format!("{name}.bias"),
                        crate::ops::math::add(),
                        &[wire, b],
                    )?[0];
                }
                wire
            };
            patch.node_mut(wire.node).name = node.name.to_string();
            patch.shunt_outside(model, node.id.into(), wire)?;
            return Ok(Some(patch));
        }
        Ok(None)
    }

    fn declutter_precursor_padding(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(!matches!(
            self.pool_spec.padding,
            ExplicitOnnxPool(_, _, _) | SameLower | SameUpper
        ));
        let prec = model.node(node.inputs[0].node);
        rule_if_some!(pad = prec.op_as::<Pad>());
        rule_if_let!(PadMode::Constant(value) = &pad.mode);
        let shape = self.pool_spec.data_format.shape(&model.outlet_fact(node.inputs[0])?.shape)?;
        rule_if!(value.is_zero()?);
        rule_if!(pad.pads[shape.c_axis()] == (0, 0));
        if self.pool_spec.data_format.has_n() {
            rule_if!(pad.pads[0] == (0, 0));
        }
        let mut before: TVec<usize> = pad.pads[shape.hw_axes()].iter().map(|pair| pair.0).collect();
        let mut after: TVec<usize> = pad.pads[shape.hw_axes()].iter().map(|pair| pair.1).collect();
        if let Explicit(bef, aft) = &self.pool_spec.padding {
            izip!(&mut before, bef).for_each(|(pad, cv)| *pad += cv);
            izip!(&mut after, aft).for_each(|(pad, cv)| *pad += cv);
        }
        let padding = Explicit(before, after);
        let mut new = self.clone();
        new.pool_spec.padding = padding;
        let mut patch = TypedModelPatch::default();
        let mut wire = patch.taps(model, &node.inputs)?;
        wire[0] = patch.tap_model(model, prec.inputs[0])?;
        let wire = patch.wire_node(&node.name, new, &wire)?;
        patch.shunt_outside(model, node.id.into(), wire[0])?;
        Ok(Some(patch))
    }

    fn declutter_channel_arithmetic_succ(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(!self.quantized);
        rule_if!(self.group == 1);
        rule_if_let!(&[succ_outlet] = &*node.outputs[0].successors);
        let succ = model.node(succ_outlet.node);
        rule_if_some!(bin = succ.op_as::<TypedBinOp>());
        let other_input = succ.inputs[1 - succ_outlet.slot];
        let axes_mapping = model.node_axes_mapping(succ.id)?;
        let input_shape =
            self.pool_spec.data_format.shape(&model.outlet_fact(node.inputs[0])?.shape)?;
        let conv_c_axis = input_shape.c_axis();
        rule_if!(
            axes_mapping.axis((InOut::In(succ_outlet.slot), conv_c_axis))?.inputs
                [1 - succ_outlet.slot]
                .len()
                == 1
        );
        let mut other_expected_shape = tvec!(1.to_dim(); input_shape.rank());
        other_expected_shape[conv_c_axis] = self.output_channels().to_dim();
        rule_if!(*other_expected_shape == *model.outlet_fact(other_input)?.shape);

        let mut patch = TypedModelPatch::default();
        let [input, mut kernel, mut bias] = *patch.taps(model, &node.inputs)? else {
            panic!("Expect three inputs");
        };
        let name = &node.name;
        let succ_name = &succ.name;

        let operand = patch.tap_model(model, other_input)?;

        let renamed_bias = format!("{name}.{succ_name}.bias");
        let renamed_kernel = format!("{name}.{succ_name}.kernel");
        bias = wire_reshape_bias_for_bin(
            &mut patch,
            format!("{renamed_bias}.reshape"),
            bias,
            1,
            0,
            self.output_channels(),
        )?[0];

        let operand = wire_reshape_bias_for_bin(
            &mut patch,
            format!("{renamed_bias}.reshape_operand"),
            operand,
            1,
            0,
            self.output_channels(),
        )?[0];

        let operand_fact = patch.outlet_fact(operand)?.shape.to_tvec();
        let kernel_fact = patch.outlet_fact(kernel)?;
        let mut operand_shape_for_kernel = tvec!(1.to_dim(); 2 + input_shape.hw_rank());
        operand_shape_for_kernel[self.kernel_fmt.o_axis(&kernel_fact.shape)] =
            self.output_channels().to_dim();
        let operand_for_kernel = patch.wire_node(
            format!("{renamed_kernel}.reshape_operand"),
            AxisOp::Reshape(0, operand_fact, operand_shape_for_kernel),
            &[operand],
        )?[0];

        if bin.0.is::<Sub>() && succ_outlet.slot == 0 {
            bias = patch.wire_node(&renamed_bias, sub(), &[bias, operand])?[0];
        } else if bin.0.is::<Sub>() {
            bias = patch.wire_node(&renamed_bias, sub(), &[operand, bias])?[0];
            kernel = patch.wire_node(&renamed_kernel, neg(), &[kernel])?[0];
        } else if bin.0.is::<Div>() && succ_outlet.slot == 0 {
            bias = patch.wire_node(&renamed_bias, div(), &[bias, operand])?[0];
            kernel = patch.wire_node(&renamed_kernel, div(), &[kernel, operand_for_kernel])?[0];
        } else if bin.0.is::<Add>() {
            bias = patch.wire_node(&renamed_bias, add(), &[bias, operand])?[0];
        } else if bin.0.is::<Mul>() {
            bias = patch.wire_node(&renamed_bias, mul(), &[bias, operand])?[0];
            kernel = patch.wire_node(&renamed_kernel, mul(), &[kernel, operand_for_kernel])?[0];
        } else {
            return Ok(None);
        };
        let wire = patch.wire_node(&node.name, self.clone(), &[input, kernel, bias])?[0];
        patch.shunt_outside(model, succ_outlet.node.into(), wire)?;
        Ok(Some(patch))
    }
}

impl Op for Conv {
    fn name(&self) -> StaticName {
        "Conv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = self.pool_spec.info();
        info.push(format!("Kernel {:?} (groups:{})", self.kernel_fmt, self.group));
        Ok(info)
    }

    fn validation(&self) -> Validation {
        Validation::Rounding
    }

    op_as_typed_op!();
}

impl EvalOp for Conv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        if inputs[0].datum_type() == DatumType::BF16 {
            return crate::ops::cast::eval_op_bf16_through_f32(inputs, |inputs| {
                self.eval(_ctx, inputs)
            });
        }
        let mut model = TypedModel::default();
        let wire: TVec<OutletId> = inputs
            .iter()
            .enumerate()
            .map(|(ix, v)| model.add_source(format!("source.{ix}"), v.datum_type().fact(v.shape())))
            .collect::<TractResult<_>>()?;
        let wire = unsafe {
            if self.quantized {
                self.wire_as_quant_im2col(&mut model, "im2col-adhoc", &wire)?
            } else {
                self.wire_as_im2col_pair(&mut model, "im2col-adhoc", &wire)?
            }
        };
        model.select_output_outlets(&wire)?;
        model.into_runnable()?.run(inputs)
    }
}

impl TypedOp for Conv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(self.quantized || inputs[0].datum_type.is_float());
        let default_compute_dt =
            crate::ops::default_compute_dt(inputs.iter().copied(), self.quantized)?;
        ensure!(
            self.compute_dt.is_none_or(|dt| dt == default_compute_dt),
            "Convolution computes in {default_compute_dt:?}, got compute_dt {:?}",
            self.compute_dt
        );
        let q_inputs = if self.quantized { 6 } else { 0 };
        ensure!(inputs[1].datum_type.is_number() || self.kernel_fmt == KernelFormat::OIHW);
        if inputs.len() != 3 + q_inputs {
            bail!("Wrong number of inputs: expected {} got {}", 3 + q_inputs, inputs.len());
        }
        if self.quantized {
            ensure!(inputs[2].datum_type == i32::datum_type());
            ensure!(inputs[3].datum_type == i32::datum_type());
            ensure!(inputs[4].datum_type.is_float());
            ensure!(inputs[5].datum_type == i32::datum_type());
            ensure!(inputs[6].datum_type.is_float());
            ensure!(inputs[7].datum_type == i32::datum_type());
            ensure!(inputs[8].datum_type.is_float());
        }
        ensure!(self.pool_spec.rank() + 2 == inputs[1].shape.len());
        if self.pool_spec.data_format.shape(&*inputs[0].shape)?.c()
            != &self.input_channels().to_dim()
        {
            bail!(
                "Inconsistent convolution: input is {:?}, but kernel expects {} input channels.\n{:?}",
                inputs[0],
                self.input_channels(),
                self
            );
        }
        if let ExplicitOnnxPool(bef, after, _) | Explicit(bef, after) = &self.pool_spec.padding {
            anyhow::ensure!(bef.len() == self.pool_spec.rank());
            anyhow::ensure!(after.len() == self.pool_spec.rank());
        }
        ensure!(
            inputs[2].rank() == 0
                || (inputs[2].rank() == 1
                    && inputs[2].shape.volume() == self.output_channels().to_dim()),
            "Bias should be scalar or a vector with one value per output channel. Output channels is {}, bias is {:?}",
            self.output_channels(),
            inputs[2]
        );
        let mut fact = self.pool_spec.output_facts(inputs)?.remove(0);
        if !self.quantized {
            ensure!(
                inputs[1].is_exotic() || inputs[0].datum_type == inputs[1].datum_type,
                "Convolution input, weights and bias must have the same type, got {inputs:?}",
            );
            ensure!(
                self.out_dt == inputs[0].datum_type,
                "Float convolution out_dt must be its input type, got {:?} for {inputs:?}",
                self.out_dt
            );
        }
        fact.datum_type = self.out_dt;
        Ok(tvec!(fact))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        let fact = &inputs[0];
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
        let kernel_spatial_shape = &self.pool_spec.kernel_shape;
        let padding = self.pool_spec.computed_padding(shape.hw_dims());
        for ((ix, &dim), repr) in kernel_spatial_shape.iter().enumerate().zip(geo) {
            if dim == 1
                && self.pool_spec.dilation(ix) == 1
                && self.pool_spec.stride(ix) == 1
                && padding[ix].pad_before.is_zero()
                && padding[ix].pad_after.is_zero()
            {
                axes = axes
                    .renaming((InOut::In(0), ix + h_axis), repr)?
                    .linking(repr, (InOut::Out(0), ix + h_axis))?;
            }
        }
        if self.quantized {
            for (qp_ix, qp) in inputs.iter().enumerate().skip(3) {
                if qp.rank() == 1 {
                    axes = match qp_ix {
                        3 | 4 => axes.linking('I', (InOut::In(qp_ix), 0))?,
                        5 | 6 => axes.linking('O', (InOut::In(qp_ix), 0))?,
                        7 | 8 => axes.linking('O', (InOut::In(qp_ix), 0))?,
                        _ => unreachable!(),
                    };
                }
            }
        }
        Ok(axes)
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        macro_rules! pass {
            ($func:ident) => {
                if let Some(mut r) = self.$func(model, node).context(stringify!($func))? {
                    trace!(stringify!($func));
                    r.push_context(stringify!($func));
                    return Ok(Some(r));
                }
            };
        }
        pass!(declutter_stride_slice_to_downsample);
        pass!(declutter_as_einsum);
        pass!(declutter_channel_arithmetic_succ);
        pass!(declutter_precursor_padding);
        Ok(None)
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let shape = self.pool_spec.data_format.shape(inputs[0].shape.to_tvec())?;
        let kernel_spatial_shape = &self.pool_spec.kernel_shape;
        let output_dims = self.pool_spec.padding.compute(
            shape.hw_dims(),
            kernel_spatial_shape,
            &self
                .pool_spec
                .dilations
                .clone()
                .unwrap_or_else(|| tvec!(1; kernel_spatial_shape.len())),
            &self.pool_spec.strides.clone().unwrap_or_else(|| tvec!(1; kernel_spatial_shape.len())),
        );
        let n_output_points: TDim =
            output_dims.iter().map(|d| d.convoluted.clone()).product::<TDim>();
        let n_output_channels = self.output_channels().to_dim();
        let kernel_surface = kernel_spatial_shape.iter().product::<usize>().to_dim();
        let one = 1.to_dim();
        Ok(tvec!((
            Cost::FMA(inputs[0].datum_type),
            shape.n().cloned().unwrap_or(one)
                * shape.c()
                * n_output_channels
                * n_output_points
                * kernel_surface
                / self.group
        )))
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        rule_if!(io != InOut::In(1));
        if io == InOut::In(2) {
            rule_if!(matches!(change, AxisOp::Rm(_)));
            return Ok(Some(AxisChangeConsequence::substitute(self.clone())));
        }
        let full_input_shape = model.outlet_fact(node.inputs[0])?.shape.to_tvec();
        let shape = self.pool_spec.data_format.shape(full_input_shape.clone())?;
        // an export collapsed to one stream carries no batch axis, and hosting
        // one is the inverse of disposing of it: the format gains its n.
        if shape.n_axis().is_none() && change == &AxisOp::Add(0) {
            let op = Conv { pool_spec: self.pool_spec.with_n_axis(), ..self.clone() };
            return Ok(Some(
                AxisChangeConsequence::substitute(op).wire_in(0, change).wire_out(0, change),
            ));
        }
        // remove n
        if let Some(n) = shape.n_axis() {
            assert_eq!(n, 0);
            if change == &AxisOp::Rm(n) {
                let op = Conv { pool_spec: self.pool_spec.dispose_n_axis(), ..self.clone() };
                return Ok(Some(
                    AxisChangeConsequence::substitute(op).wire_in(0, change).wire_out(0, change),
                ));
            }
            rule_if!(change.transform_axis(n).map(|axis| axis == 0).unwrap_or(false));
        }
        // format swap: chw <-> hwc
        let (new_format, axis_move) = match self.pool_spec.data_format {
            DataFormat::NCHW => {
                (DataFormat::NHWC, AxisOp::Move(shape.c_axis(), full_input_shape.len() - 1))
            }
            DataFormat::CHW => {
                (DataFormat::HWC, AxisOp::Move(shape.c_axis(), full_input_shape.len() - 1))
            }
            DataFormat::NHWC => (DataFormat::NCHW, AxisOp::Move(shape.c_axis(), 1)),
            DataFormat::HWC => (DataFormat::CHW, AxisOp::Move(shape.c_axis(), 0)),
        };
        if *change == axis_move {
            let mut new_op = self.clone();
            new_op.pool_spec.data_format = new_format;
            return Ok(Some(
                AxisChangeConsequence::substitute(new_op).wire_in(0, change).wire_out(0, change),
            ));
        }
        // geo axis manips
        rule_if!(!model.node_input_facts(node.id)?[1].is_exotic());
        use AxisOp::*;
        let h_axis = shape.h_axis();
        let hw_axes = shape.hw_axes();
        let kh_axis = self.kernel_fmt.h_axis();
        let (geo_adjusted, kernel_adjusted) = match change {
            Rm(a)
                if hw_axes.contains(a)
                    && hw_axes.len() > 1
                    && self.pool_spec.dilation(a - h_axis) == 1
                    && self.pool_spec.stride(a - h_axis) == 1
                    && self.pool_spec.kernel_shape[a - h_axis] == 1 =>
            {
                let geo_axis = a - h_axis;
                (Rm(geo_axis), Rm(kh_axis + geo_axis))
            }
            Add(a) if hw_axes.contains(a) => (Add(a - h_axis), Add(a - h_axis + kh_axis)),
            Move(f, t) if hw_axes.contains(f) && hw_axes.contains(t) => {
                (Move(f - h_axis, t - h_axis), Move(f - h_axis + kh_axis, t - h_axis + kh_axis))
            }
            _ => return Ok(None),
        };
        let pool_spec = self.pool_spec.change_geo_axes(&geo_adjusted)?;
        let new_op = Conv { pool_spec, ..self.clone() };
        Ok(Some(
            AxisChangeConsequence::substitute(new_op)
                .wire_in(0, change)
                .wire_in(1, &kernel_adjusted)
                .wire_out(0, change),
        ))
    }

    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let input_fact = model.outlet_fact(node.inputs[0])?;
        if input_fact.datum_type == DatumType::BF16 {
            let f32_op = Conv {
                compute_dt: Some(f32::datum_type()),
                out_dt: f32::datum_type(),
                ..self.clone()
            };
            return crate::ops::cast::wire_bf16_through_f32(model, node, f32_op, &[]).map(Some);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(patch) = super::ocr_winograd_avx2::try_wire(self, model, node, input_fact)? {
            return Ok(Some(patch));
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(patch) = super::winograd::try_wire(self, model, node, input_fact)? {
            return Ok(Some(patch));
        }
        unsafe {
            if self.quantized {
                if let Some(patch) = self.wire_as_depth_wise_q(model, node)? {
                    return Ok(Some(patch));
                }
                let mut patch = TypedModelPatch::new("quantized-codegen");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_quant_im2col(&mut patch, &node.name, &inputs)
                    .context("in wire_as_quant_im2col")?;
                patch.shunt_outside(model, node.id.into(), wire[0])?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else if let Some(op) = self.winograd_f16(model, node)? {
                let mut patch = TypedModelPatch::new("winograd-f16");
                let input = patch.tap_model(model, node.inputs[0])?;
                let wire = patch.wire_node(&node.name, op, &[input])?[0];
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else if let Some(op) = self.try_blocked_conv(input_fact) {
                // Direct register-blocked conv for the small-ocg NCHW kw=1 class;
                // beats lazy im2col by avoiding the gather + wasted M-tile matmul.
                let mut patch = TypedModelPatch::new("blocked-conv");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_blocked_conv(&mut patch, &node.name, &inputs, op)
                    .context("wire_as_blocked_conv")?;
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else if self.can_direct_spatial(input_fact) {
                let mut patch = TypedModelPatch::new("direct-spatial");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_direct_spatial(&mut patch, &node.name, &inputs)
                    .context("wire_as_direct_spatial")?;
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else if input_fact
                .shape
                .as_concrete()
                .map(|s| should_use_lazy(&self.pool_spec, self.group, s, input_fact.datum_type))
                .unwrap_or(false)
            {
                let mut patch = TypedModelPatch::new("lazy-im2col");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_lazy_im2col(&mut patch, &node.name, &inputs)
                    .context("wire_as_lazy_im2col")?[0];
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else if self.group != 1
                && self.group == self.output_channels()
                && self.group == self.input_channels()
            {
                let mut patch = TypedModelPatch::new("depth_wise");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_depth_wise(&mut patch, &node.name, &inputs)
                    .context("wire_as_depth_wise")?;
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            } else {
                let mut patch = TypedModelPatch::new("im2col");
                let inputs = patch.taps(model, &node.inputs)?;
                let wire = self
                    .wire_as_im2col_pair(&mut patch, &node.name, &inputs)
                    .context("in wire_as_im2col_pair")?[0];
                patch.shunt_outside(model, OutletId::new(node.id, 0), wire)?;
                patch.obliterate(node.id)?;
                Ok(Some(patch))
            }
        }
    }

    as_op!();
}

/// Per spatial axis and output coordinate along it, the kernel taps whose input coordinate on
/// that axis lands inside the unpadded input, tap `t` as bit `t`. At most 64 taps.
pub(super) fn axis_tap_masks(patch: &Patch) -> Vec<Vec<u64>> {
    let input = &patch.spec.input_shape;
    let strides = &patch.spec.strides;
    (0..patch.output_shape.len())
        .map(|ax| {
            (0..patch.output_shape[ax])
                .map(|o| {
                    patch.data_field.outer_iter().enumerate().fold(0u64, |mask, (t, rel)| {
                        let at = (o * strides[ax]) as isize + rel[ax];
                        mask | (((at >= 0 && at < input[ax] as isize) as u64) << t)
                    })
                })
                .collect()
        })
        .collect()
}

/// Whether at most a quarter of the `r`-wide panels over the output points of `axis_tap_masks`
/// have a point with a tap outside the input. Border panels take a checked gather, so a small
/// feature map, all border, gathers faster from a padded copy, which is cheap at that size.
pub(super) fn mostly_interior(axis_tap_masks: &[Vec<u64>], taps: usize, r: usize) -> bool {
    use crate::ops::cnn::conv::lazy_im2col::point_tap_masks;
    let points: usize = axis_tap_masks.iter().map(|axis| axis.len()).product();
    let mut masks = vec![0u64; r];
    let panels = points.div_ceil(r);
    let border = (0..panels)
        .filter(|p| {
            let range = p * r..((p + 1) * r).min(points);
            point_tap_masks(axis_tap_masks, taps, range.clone(), &mut masks[..range.len()])
        })
        .count();
    border * 4 <= panels
}

/// Whether a stride-1 lazy im2col gathering `channels` channel planes `plane_bytes` apart straight
/// from the unpadded input would thrash the L2, making the padded copy, whose planes are not page
/// multiples, the better source. Each panel reads every plane at the same in-page offset, so
/// page-multiple planes compete for the same L2 sets. The threshold is `l2 / alignment` channels,
/// the alignment being the largest power of two dividing the plane, capped by the L1 way span
/// (planes colliding in L1 too halve what L2 must hold) and at least a page. Without a detected
/// L1 and L2 geometry the threshold is `TRACT_LAZY_IM2COL_ALIAS_MIN_CHANNELS` (32, which covers a
/// 256 KiB L2).
fn unpadded_planes_alias(
    cache: &tract_linalg::cache::CacheInfo,
    plane_bytes: usize,
    channels: usize,
) -> bool {
    unpadded_planes_alias_with_min(
        cache,
        plane_bytes,
        channels,
        TRACT_LAZY_IM2COL_ALIAS_MIN_CHANNELS.get(),
    )
}

pub(super) fn unpadded_planes_alias_with_min(
    cache: &tract_linalg::cache::CacheInfo,
    plane_bytes: usize,
    channels: usize,
    min_channels: usize,
) -> bool {
    if plane_bytes == 0 || !plane_bytes.is_multiple_of(4096) {
        return false;
    }
    if cache.l1_data == 0 || cache.l1_data_ways == 0 || cache.l2 == 0 {
        return min_channels > 0 && channels >= min_channels;
    }
    let way_span = cache.l1_data / cache.l1_data_ways;
    let shared_alignment = (plane_bytes & plane_bytes.wrapping_neg()).min(way_span).max(4096);
    channels >= cache.l2 / shared_alignment
}

/// Default minimum kernel volume for picking LazyIm2col over eager Im2col.
///
/// LazyIm2col gathers each packed panel straight from the input; eager Im2col materialises the
/// whole patch matrix first, writing each input row across every packed panel. Both feed the
/// same packed values to the same kernel. Override via `TRACT_LAZY_IM2COL_MIN_KERNEL`.
const DEFAULT_LAZY_IM2COL_MIN_KERNEL: usize = 6;

/// The shortest output row a direct spatial convolution takes: its taps are repacked per zone and
/// per four output channels, which a shorter row does not pay back against im2col.
const MIN_DIRECT_SPATIAL_W: usize = 128;

/// The most inputs per output point a direct spatial convolution takes: past it, im2col's matrix
/// product reuses each input load across more output channels than the four `conv_w4` computes.
const MAX_DIRECT_SPATIAL_K: usize = 64;

/// The widest stride along W a direct spatial convolution takes: past it, `conv_w4` gathers or
/// reads its inputs one point at a time, where im2col packs each input once.
const MAX_DIRECT_SPATIAL_W_STRIDE: usize = 2;

/// Smallest `input channels x output channels` for which Winograd's input and output transforms
/// cost less than the multiplications they save.
const MIN_WINOGRAD_CHANNEL_PRODUCT: usize = 1024;

/// Fewest input points a Winograd convolution takes.
const MIN_WINOGRAD_POINTS: usize = 4096;

crate::declare_knob!(
    prepare TRACT_WINOGRAD_BLOCK_KIB,
    usize,
    512,
    "Working set, in KiB, of a block of tile rows of a Winograd convolution: the transformed input and the products."
);

crate::declare_knob!(
    prepare TRACT_DISABLE_WINOGRAD_F16,
    bool,
    false,
    "Disable the Winograd F(2,3) f16 convolution, falling back to im2col and a matrix product."
);

crate::declare_knob!(
    prepare TRACT_DISABLE_DEPTHWISE_Q,
    bool,
    false,
    "Disable the single-pass quantized depthwise convolution, falling back to im2col and one matrix product per channel."
);

crate::declare_knob!(
    prepare TRACT_DISABLE_DIRECT_SPATIAL,
    bool,
    false,
    "Disable the direct spatial convolution, falling back to im2col and a matrix product."
);

crate::declare_knob!(
    prepare TRACT_ENABLE_BLOCKED_CONV,
    bool,
    false,
    "Force-enable the direct blocked convolution on native targets (on by default on wasm)."
);
crate::declare_knob!(
    prepare TRACT_DISABLE_BLOCKED_CONV,
    bool,
    false,
    "Force-disable the direct blocked convolution on wasm targets (off by default on native)."
);
crate::declare_knob!(
    prepare TRACT_ENABLE_DYNAMIC_LAZY_IM2COL,
    bool,
    false,
    "Enable runtime-resolved lazy im2col for symbolic single-batch float convolutions."
);
crate::declare_knob!(
    prepare TRACT_ENABLE_DYNAMIC_CONV_DISPATCH,
    bool,
    false,
    "Select prepacked f32 convolution kernels by resolved symbolic spatial extent."
);
crate::declare_knob!(
    prepare TRACT_LAZY_IM2COL_MIN_KERNEL,
    usize,
    DEFAULT_LAZY_IM2COL_MIN_KERNEL,
    "Minimum convolution kernel volume before lazy im2col is preferred over eager."
);
crate::declare_knob!(
    prepare TRACT_LAZY_IM2COL_MAX_EAGER_BYTES,
    usize,
    DEFAULT_LAZY_IM2COL_MAX_EAGER_BYTES,
    "Eager-im2col scratch-size ceiling, in bytes, above which lazy im2col is preferred."
);
crate::declare_knob!(
    prepare TRACT_LAZY_IM2COL_ALIAS_MIN_CHANNELS,
    usize,
    32,
    "Input channels from which a stride-1 lazy im2col keeps the Pad over page-multiple channel planes when the cache geometry is unknown; 0 never keeps it."
);

fn lazy_im2col_min_kernel() -> usize {
    TRACT_LAZY_IM2COL_MIN_KERNEL.get()
}

/// Default for `TRACT_LAZY_IM2COL_MAX_ROW_PANELS`: two row panels on x86_64, where writing the
/// eager matrix costs about as much as a second gather, and one elsewhere.
fn default_lazy_im2col_max_row_panels() -> usize {
    if tract_linalg::isa::native().arch() == Some(tract_linalg::isa::Arch::X86_64) { 2 } else { 1 }
}

crate::declare_knob!(
    prepare TRACT_LAZY_IM2COL_MAX_ROW_PANELS,
    usize,
    default_lazy_im2col_max_row_panels(),
    "Row panels (output channels per group over the kernel's mr, rounded up) up to which a convolution below the lazy im2col kernel volume still runs lazy im2col; 0 never does. Defaults to 2 on x86_64, 1 elsewhere."
);

/// Default eager-Im2col scratch-size ceiling, in bytes, above which LazyIm2col is
/// preferred regardless of kernel volume.
///
/// Eager Im2col materialises a `[k, n]` packed scratch of `k·n·sizeof` bytes — it is
/// allocated, written, then read back by the matmul. While that scratch is small it
/// stays hot in cache and the round-trip is cheap, so the kernel-volume rule above
/// governs. Once it is large, the materialisation becomes a pure memory-bandwidth tax
/// (write + read of multiple MB every inference) that outweighs LazyIm2col's per-panel
/// gather indirection — so prefer lazy. The kernel-volume rule alone misses this case:
/// a *small* kernel over a *large* output (big `n`) still materialises multiple MB.
///
/// The crossover is target-dependent. On WASM the materialisation tax bites harder
/// (no hardware-prefetch help, bounds-checked stores), so lazy wins from ~1 MiB of
/// scratch upward. On native CPUs the caches and prefetchers absorb a few MB, so the
/// crossover sits higher (~4 MiB, measured on Apple Silicon). Hence the per-family
/// defaults below. Override on either target via `TRACT_LAZY_IM2COL_MAX_EAGER_BYTES`;
/// this value is the key knob for the canary-model regression gate.
#[cfg(target_family = "wasm")]
const DEFAULT_LAZY_IM2COL_MAX_EAGER_BYTES: usize = 1024 * 1024;
#[cfg(not(target_family = "wasm"))]
const DEFAULT_LAZY_IM2COL_MAX_EAGER_BYTES: usize = 4 * 1024 * 1024;

fn lazy_im2col_max_eager_bytes() -> usize {
    TRACT_LAZY_IM2COL_MAX_EAGER_BYTES.get()
}

fn should_use_lazy(
    pool_spec: &PoolSpec,
    group: usize,
    input_shape: &[usize],
    dt: DatumType,
) -> bool {
    // Depthwise convs (group == in_channels == out_channels) have a specialised
    // `DepthWise` op downstream that's much faster than the generic im2col + matmul
    // path on every backend we measured (Apple AMX, x64, aarch64). Don't intercept
    // them here — let the dispatch in `conv.rs` reach `wire_as_depth_wise`.
    let is_depthwise =
        group > 1 && group == pool_spec.input_channels && group == pool_spec.output_channels;
    if is_depthwise {
        return false;
    }
    let Ok(output_shape) = pool_spec.output_shape(input_shape) else { return false };
    // LazyIm2col's offset tables are built for a single batch.
    if output_shape.n().unwrap_or(&1) != &1 {
        return false;
    }
    let kernel_volume = pool_spec.kernel_shape.iter().product::<usize>();
    // Primary rule: kernel volume. LazyIm2col's per-output-position gather indirection
    // is cheap relative to materialising the scratch for a sizeable kernel.
    if kernel_volume >= lazy_im2col_min_kernel() {
        return true;
    }
    // Shape-aware rule: prefer lazy when the eager scratch (`k·n·sizeof`) is large,
    // even for a small kernel. `n` is the output spatial volume — the dimension the
    // kernel-volume rule ignores but which actually drives the materialisation cost.
    let n: usize = output_shape.hw_dims().iter().product();
    let k = pool_spec.input_channels * kernel_volume / group;
    let eager_scratch_bytes = k.saturating_mul(n).saturating_mul(dt.size_of());
    if eager_scratch_bytes >= lazy_im2col_max_eager_bytes() {
        return true;
    }
    // A 1x1 kernel has nothing to gather: its im2col is a reshape, so there is no
    // materialisation for lazy to save and its per-position indirection is pure loss.
    if kernel_volume == 1 {
        return false;
    }
    // Row-panel rule. Eager gathers the `k * n` patch elements once, writes them to scratch,
    // and the matmul streams that scratch once per row panel; lazy builds nothing and gathers
    // them again for every row panel. Lazy pays off only while there are few row panels to
    // amortise the scratch over. Ask the kernel that will actually run for its mr.
    let m = (pool_spec.output_channels / group).max(1);
    let mr = tract_linalg::MmmDispatch::native()
        .preferred_kernel(dt, Some(m), Some(k), Some(n))
        .map(|mmm| mmm.mr())
        .unwrap_or(1)
        .max(1);
    m.div_ceil(mr) <= TRACT_LAZY_IM2COL_MAX_ROW_PANELS.get()
}

#[allow(non_snake_case)]
#[cfg(test)]
mod test {
    use super::*;
    use crate::ops::array::Pad;
    use DataFormat::*;

    #[test]
    fn onnx_basic_convinteger() {
        let op = Conv {
            pool_spec: PoolSpec {
                data_format: NCHW,
                kernel_shape: tvec!(2, 2),
                padding: Valid,
                dilations: None,
                strides: None,
                input_channels: 1,
                output_channels: 1,
            },
            kernel_fmt: KernelFormat::OIHW,
            group: 1,
            compute_dt: Some(i32::datum_type()),
            out_dt: i32::datum_type(),
            quantized: true,
        };
        let input = tvec!(
            rctensor4(&[[[[1u8, 2, 3], [4, 5, 6], [7, 8, 9]]]]),
            rctensor4(&[[[[1u8, 1], [1, 1]]]]),
            rctensor0(0u32),
            rctensor0(1u8),
            rctensor0(1.0f32),
            rctensor0(0u8),
            rctensor0(1.0f32),
            rctensor0(0i32),
            rctensor0(1.0f32),
        );
        let input = input.into_iter().map(IntoTValue::into_tvalue).collect::<TVec<_>>();
        let output = op.eval(&EvalContext::out_of_plan(), input).unwrap();
        assert_eq!(*output[0], tensor4(&[[[[8i32, 12], [20, 24]]]]));
    }

    #[test]
    fn valid_conv_absorbs_precursor_pad() -> TractResult<()> {
        let mut model = TypedModel::default();
        let wire = tvec!(model.add_source("source", f32::fact(dims!(1, 10)))?);
        let wire = model.wire_node(
            "pad",
            Pad {
                pads: vec![(0, 0), (1, 0)],
                mode: ops::array::PadMode::Constant(rctensor0(0f32)),
            },
            &wire,
        )?;
        let kernel = model.add_const("kernel", rctensor3(&[[[1f32, 2f32]]]))?;
        let bias = model.add_const("bias", rctensor0(0f32))?;
        let wire = model.wire_node(
            "conv",
            Conv {
                pool_spec: PoolSpec {
                    data_format: crate::ops::nn::DataFormat::CHW,
                    dilations: None,
                    strides: None,
                    kernel_shape: tvec![2],
                    padding: Explicit(tvec![0], tvec![0]),
                    input_channels: 1,
                    output_channels: 1,
                },
                kernel_fmt: crate::ops::cnn::KernelFormat::OIHW,
                group: 1,
                compute_dt: None,
                out_dt: f32::datum_type(),
                quantized: false,
            },
            &[wire[0], kernel, bias],
        )?;
        model.select_output_outlets(&wire)?;
        model.declutter()?;
        assert_eq!(model.nodes().len(), 4); // source + conv + kernel + bias
        let cv = model.nodes()[3].op_as::<Conv>().unwrap();
        assert_eq!(cv.pool_spec.padding, Explicit(tvec![1], tvec![0])); // source + conv
        Ok(())
    }

    fn filled(shape: &[usize], mut f: impl FnMut(usize) -> f32) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| f(i)).collect();
        Tensor::from_shape(shape, &data).unwrap()
    }

    /// A padded NCHW conv run by lazy im2col matches a naive convolution, border panels and
    /// row-straddling panels included. `unpadded` asserts it reads its input without a Pad,
    /// which holds for maps wide enough that border panels stay rare at any panel width.
    #[allow(clippy::too_many_arguments)]
    fn check_padded_lazy(
        half: bool,
        unpadded: bool,
        (ic, h, w): (usize, usize, usize),
        oc: usize,
        (kh, kw): (usize, usize),
        padding: crate::ops::cnn::PaddingSpec,
        stride: usize,
        dilation: usize,
        group: usize,
    ) -> TractResult<()> {
        let input = filled(&[1, ic, h, w], |i| ((i * 7 % 23) as f32 - 11.0) * 0.1);
        let kernel = filled(&[oc, ic / group, kh, kw], |i| ((i * 5 % 13) as f32 - 6.0) * 0.1);
        let spatial = Some(tvec![stride, stride]);
        let dils = Some(tvec![dilation, dilation]);
        let (model, got) = run_lazy(
            NCHW,
            &input,
            &kernel,
            padding.clone(),
            spatial.clone(),
            dils.clone(),
            group,
            ic,
            oc,
            tvec![kh, kw],
            half,
        )?;
        assert!(
            model.nodes().iter().any(|n| n.op_is::<LazyIm2Col>()),
            "{ic}x{h}x{w} k{kh}x{kw} s{stride} g{group}: not run by lazy im2col"
        );
        if unpadded {
            assert!(!model.nodes().iter().any(|n| n.op_is::<crate::ops::array::Pad>()), "padded");
        }
        let spec = PoolSpec {
            data_format: NCHW,
            kernel_shape: tvec![kh, kw],
            padding,
            dilations: dils,
            strides: spatial,
            input_channels: ic,
            output_channels: oc,
        };
        let dims = spec.computed_padding(&[h, w]);
        let (oh, ow) = (dims[0].convoluted, dims[1].convoluted);
        let (ph, pw) = (dims[0].pad_before as isize, dims[1].pad_before as isize);
        let x = input.to_plain_array_view::<f32>()?;
        let k = kernel.to_plain_array_view::<f32>()?;
        let (icg, ocg) = (ic / group, oc / group);
        let mut want = vec![0f32; oc * oh * ow];
        for o in 0..oc {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0f32;
                    for c in 0..icg {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let y = (oy * stride + ky * dilation) as isize - ph;
                                let xx = (ox * stride + kx * dilation) as isize - pw;
                                if y >= 0 && y < h as isize && xx >= 0 && xx < w as isize {
                                    let ci = o / ocg * icg + c;
                                    sum += x[[0, ci, y as usize, xx as usize]] * k[[o, c, ky, kx]];
                                }
                            }
                        }
                    }
                    want[(o * oh + oy) * ow + ox] = sum;
                }
            }
        }
        let want = Tensor::from_shape(&[1, oc, oh, ow], &want)?;
        got.close_enough(
            &want,
            if half { Approximation::VeryApproximate } else { Approximation::Approximate },
        )
    }

    fn small_kernel_lazy(input_channels: usize, output_channels: usize, frames: usize) -> bool {
        let spec = PoolSpec {
            data_format: NCHW,
            kernel_shape: tvec![3],
            padding: crate::ops::cnn::PaddingSpec::Valid,
            dilations: None,
            strides: None,
            input_channels,
            output_channels,
        };
        should_use_lazy(&spec, 1, &[1, input_channels, frames], f32::datum_type())
    }

    #[test]
    fn small_kernel_lazy_im2col_follows_row_panels() {
        // Keep the kernel-volume and eager-scratch rules out of the way: the eager ceiling is
        // target-dependent (1 MiB on wasm, below this case's 1.5 MiB scratch).
        let rule = tract_data::knobs::KnobScope::new([
            ("TRACT_LAZY_IM2COL_MIN_KERNEL", "6"),
            ("TRACT_LAZY_IM2COL_MAX_EAGER_BYTES", "1073741824"),
        ])
        .unwrap();
        rule.enter(|| {
            let default =
                tract_data::knobs::KnobScope::new([("TRACT_LAZY_IM2COL_MAX_ROW_PANELS", "1")])
                    .unwrap();
            assert!(!default.enter(|| small_kernel_lazy(512, 512, 260)));
            assert!(default.enter(|| small_kernel_lazy(512, 1, 260)));
            let never =
                tract_data::knobs::KnobScope::new([("TRACT_LAZY_IM2COL_MAX_ROW_PANELS", "0")])
                    .unwrap();
            assert!(!never.enter(|| small_kernel_lazy(512, 1, 260)));
            let many =
                tract_data::knobs::KnobScope::new([("TRACT_LAZY_IM2COL_MAX_ROW_PANELS", "1000")])
                    .unwrap();
            assert!(many.enter(|| small_kernel_lazy(512, 512, 260)));
        });
    }

    #[test]
    fn padded_lazy_im2col_reads_unpadded_input() -> TractResult<()> {
        use crate::ops::cnn::PaddingSpec::*;
        // Eight or more input channels keep the 3x3 cases off the direct spatial path.
        let pad1 = || Explicit(tvec![1, 1], tvec![1, 1]);
        let asym = || Explicit(tvec![2, 0], tvec![0, 1]);
        for half in [false, true] {
            check_padded_lazy(half, true, (8, 24, 256), 5, (3, 3), SameUpper, 1, 1, 1)?;
            check_padded_lazy(half, true, (8, 24, 256), 4, (3, 3), pad1(), 2, 1, 1)?;
            check_padded_lazy(half, true, (8, 33, 513), 4, (3, 3), pad1(), 2, 1, 1)?;
            check_padded_lazy(half, true, (3, 64, 256), 3, (5, 5), SameUpper, 1, 2, 1)?;
            check_padded_lazy(half, true, (4, 24, 256), 6, (3, 3), pad1(), 1, 1, 2)?;
            check_padded_lazy(half, true, (8, 24, 256), 4, (3, 3), asym(), 1, 1, 1)?;
            check_padded_lazy(half, true, (2, 64, 256), 3, (7, 7), SameUpper, 1, 1, 1)?;
            check_padded_lazy(half, false, (5, 20, 20), 7, (3, 3), SameUpper, 1, 1, 1)?;
            check_padded_lazy(half, false, (4, 15, 17), 6, (3, 3), pad1(), 2, 1, 1)?;
            check_padded_lazy(half, false, (4, 12, 9), 6, (3, 3), pad1(), 1, 1, 2)?;
            check_padded_lazy(half, false, (2, 20, 20), 3, (9, 9), SameUpper, 1, 1, 1)?;
        }
        Ok(())
    }

    /// A stride-2 f16 conv with a 3x3 kernel gathers 16-bit panels at a 4-byte point step,
    /// exercising the strided gather and its border panels.
    #[test]
    fn lazy_im2col_stride_two_f16_gather() -> TractResult<()> {
        use crate::ops::cnn::PaddingSpec::*;
        let pad1 = || Explicit(tvec![1, 1], tvec![1, 1]);
        check_padded_lazy(true, false, (16, 40, 96), 16, (3, 3), pad1(), 2, 1, 1)?;
        check_padded_lazy(true, false, (16, 33, 97), 8, (3, 3), pad1(), 2, 1, 1)?;
        Ok(())
    }

    #[test]
    fn unpadded_planes_alias_thresholds() {
        use tract_linalg::cache::CacheInfo;
        let a53 = |l2| CacheInfo { l1_data: 32 << 10, l1_data_ways: 4, l2, ..Default::default() };
        let plane16 = 128 * 128 * 4;
        let plane25 = 160 * 160 * 4;
        let off_page = 161 * 161 * 4;
        assert!(!unpadded_planes_alias(&a53(256 << 10), plane16, 16));
        assert!(unpadded_planes_alias(&a53(256 << 10), plane16, 32));
        assert!(!unpadded_planes_alias(&a53(256 << 10), plane25, 48));
        assert!(unpadded_planes_alias(&a53(256 << 10), plane25, 64));
        assert!(!unpadded_planes_alias(&a53(512 << 10), plane16, 32));
        assert!(unpadded_planes_alias(&a53(512 << 10), plane16, 64));
        assert!(!unpadded_planes_alias(&a53(512 << 10), plane25, 96));
        assert!(unpadded_planes_alias(&a53(512 << 10), plane25, 128));
        assert!(!unpadded_planes_alias(&a53(256 << 10), off_page, 512));
        let unknown = CacheInfo::default();
        assert!(!unpadded_planes_alias(&unknown, plane25, 16));
        assert!(unpadded_planes_alias(&unknown, plane25, 32));
        assert!(!unpadded_planes_alias(&unknown, off_page, 512));
        let off =
            tract_data::knobs::KnobScope::new([("TRACT_LAZY_IM2COL_ALIAS_MIN_CHANNELS", "0")])
                .unwrap();
        assert!(!off.enter(|| unpadded_planes_alias(&unknown, plane25, 512)));
    }

    fn run_lazy(
        fmt: DataFormat,
        input: &Tensor,
        kernel: &Tensor,
        padding: crate::ops::cnn::PaddingSpec,
        strides: Option<TVec<usize>>,
        dilations: Option<TVec<usize>>,
        group: usize,
        ic: usize,
        oc: usize,
        kernel_shape: TVec<usize>,
        half: bool,
    ) -> TractResult<(TypedModel, Tensor)> {
        let mut model = TypedModel::default();
        let wire = tvec!(model.add_source("input", f32::fact(input.shape().to_vec()))?);
        let k = model.add_const("kernel", kernel.clone().into_arc_tensor())?;
        let bias = model.add_const("bias", rctensor0(0f32))?;
        let op = Conv {
            pool_spec: PoolSpec {
                data_format: fmt,
                kernel_shape,
                padding,
                dilations,
                strides,
                input_channels: ic,
                output_channels: oc,
            },
            kernel_fmt: KernelFormat::OIHW,
            group,
            compute_dt: None,
            out_dt: f32::datum_type(),
            quantized: false,
        };
        let wire = model.wire_node("conv", op, &[wire[0], k, bias])?;
        model.select_output_outlets(&wire)?;
        if half {
            crate::transform::get_transform("f32_to_f16")?.unwrap().transform(&mut model)?;
        }
        let model = model.into_optimized()?;
        let input = if half { input.cast_to::<f16>()?.into_owned() } else { input.clone() };
        let out = model.clone().into_runnable()?.run(tvec!(input.into_tvalue()))?;
        Ok((model, out[0].cast_to::<f32>()?.into_owned()))
    }

    /// 1x1 NCHW is an einsum. When the SME 32x32 kernel runs it, the activation
    /// packer is a strided view and the result still matches a scalar 1x1.
    #[test]
    fn pointwise_nchw_strided_pack() -> TractResult<()> {
        // Large enough that the M4 model picks sme_mmm_f32_32x32. 81*79 = 6399,
        // so the last panel has 31 live lanes.
        check_pointwise(81, 79, 16, 32, true)?;
        check_pointwise(5, 7, 3, 5, false)?;
        check_pointwise(4, 16, 4, 8, false)?;
        Ok(())
    }

    fn sme_on_this_cpu() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            tract_linalg::arm64::has_sme()
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    }

    fn check_pointwise(
        h: usize,
        w: usize,
        ic: usize,
        oc: usize,
        require_sme: bool,
    ) -> TractResult<()> {
        use tract_linalg::strided_panel::StridedKMajor;
        let input = filled(&[1, ic, h, w], |i| (i % 7) as f32 + 1.0);
        let kernel = filled(&[oc, ic, 1, 1], |i| (i % 5) as f32 - 2.0);
        let (model, out) =
            run_lazy(NCHW, &input, &kernel, Valid, None, None, 1, ic, oc, tvec![1, 1], false)?;
        let uses_sme = model.nodes().iter().any(|n| {
            n.op_as::<OptMatMul>()
                .is_some_and(|op| op.mmm.iter().any(|m| m.name() == "sme_mmm_f32_32x32"))
        });
        if require_sme && sme_on_this_cpu() {
            let names: Vec<_> = model
                .nodes()
                .iter()
                .filter_map(|n| n.op_as::<OptMatMul>())
                .flat_map(|op| op.mmm.iter().map(|m| m.name().to_string()))
                .collect();
            ensure!(uses_sme, "{h}x{w} ic{ic} oc{oc} picked {names:?}");
        }
        if uses_sme {
            ensure!(
                model.nodes().iter().any(|n| {
                    n.op_as::<OptMatMulPack>().is_some_and(|op| {
                        op.packers.iter().any(|p| p.downcast_ref::<StridedKMajor>().is_some())
                    })
                }),
                "{h}x{w}: SME matmul still packs the activation"
            );
            ensure!(
                model
                    .nodes()
                    .iter()
                    .any(|n| { n.op_as::<OptMatMul>().is_some_and(|op| op.trivial_path) }),
                "{h}x{w}: strided pack turned off the trivial matmul path"
            );
        }
        let want = pointwise_reference(&input, &kernel);
        out.close_enough(&want, Approximation::Approximate)
            .with_context(|| format!("pointwise {h}x{w} ic{ic} oc{oc}"))?;
        Ok(())
    }

    fn pointwise_reference(input: &Tensor, kernel: &Tensor) -> Tensor {
        let (ic, h, w) = (input.shape()[1], input.shape()[2], input.shape()[3]);
        let oc = kernel.shape()[0];
        let iv = input.to_plain_array_view::<f32>().unwrap();
        let iv = iv.as_slice().unwrap();
        let kv = kernel.to_plain_array_view::<f32>().unwrap();
        let kv = kv.as_slice().unwrap();
        let mut out = vec![0f32; oc * h * w];
        for o in 0..oc {
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0f32;
                    for c in 0..ic {
                        acc += iv[c * h * w + y * w + x] * kv[o * ic + c];
                    }
                    out[o * h * w + y * w + x] = acc;
                }
            }
        }
        Tensor::from_shape(&[1, oc, h, w], &out).unwrap()
    }

    /// The optimized model of a quantized conv, checked against a naive one. The input and the
    /// kernel are u8, both with a zero point.
    fn check_quantized(
        (ic, h, w): (usize, usize, usize),
        oc: usize,
        kernel_size: usize,
        stride: usize,
        group: usize,
    ) -> TractResult<TypedModel> {
        let pad = kernel_size / 2;
        let bytes = |shape: &[usize], step: usize| {
            let data = (0..shape.iter().product()).map(|i: usize| (i * step % 251) as u8);
            tract_ndarray::ArrayD::from_shape_vec(shape, data.collect()).unwrap()
        };
        let input = bytes(&[1, ic, h, w], 7);
        let kernel = bytes(&[oc, ic / group, kernel_size, kernel_size], 31);
        let (x0, k0) = (113u8, 90u8);
        let mut model = TypedModel::default();
        let x = model.add_source("x", u8::fact([1, ic, h, w]))?;
        let mut inputs = tvec!(x);
        for (ix, tensor) in [
            kernel.clone().into_tensor(),
            tensor0(0i32),
            tensor0(x0 as i32),
            tensor0(1f32),
            tensor0(k0 as i32),
            tensor0(1f32),
            tensor0(0i32),
            tensor0(1f32),
        ]
        .into_iter()
        .enumerate()
        {
            inputs.push(model.add_const(format!("c{ix}"), tensor)?);
        }
        let op = Conv {
            pool_spec: PoolSpec {
                data_format: NCHW,
                kernel_shape: tvec!(kernel_size, kernel_size),
                padding: Explicit(tvec![pad, pad], tvec![pad, pad]),
                dilations: None,
                strides: Some(tvec![stride, stride]),
                input_channels: ic,
                output_channels: oc,
            },
            kernel_fmt: KernelFormat::OIHW,
            group,
            compute_dt: Some(i32::datum_type()),
            out_dt: i32::datum_type(),
            quantized: true,
        };
        let y = model.wire_node("conv", op, &inputs)?;
        model.select_output_outlets(&y)?;
        let model = model.into_optimized()?;
        let found =
            model.clone().into_runnable()?.run(tvec!(input.clone().into_tensor().into_tvalue()))?;
        let at = |c: usize, y: usize, x: usize| {
            let inside = (pad..h + pad).contains(&y) && (pad..w + pad).contains(&x);
            if inside { input[[0, c, y - pad, x - pad]] as i32 - x0 as i32 } else { 0 }
        };
        let icg = ic / group;
        for (ix, found) in found[0].to_plain_array_view::<i32>()?.indexed_iter() {
            let mut expected = 0;
            for (c, ky, kx) in tract_itertools::iproduct!(0..icg, 0..kernel_size, 0..kernel_size) {
                let weight = kernel[[ix[1], c, ky, kx]] as i32 - k0 as i32;
                let c = ix[1] / (oc / group) * icg + c;
                expected += weight * at(c, ix[2] * stride + ky, ix[3] * stride + kx);
            }
            ensure!(*found == expected, "{ix:?}: {found} instead of {expected}");
        }
        Ok(model)
    }

    #[test]
    fn quantized_pointwise_conv_is_one_product() -> TractResult<()> {
        let model = check_quantized((35, 6, 7), 9, 1, 1, 1)?;
        let product = model.nodes().iter().find(|n| n.op_is::<OptMatMul>()).unwrap();
        ensure!(product.outputs[0].fact.shape.iter().any(|dim| *dim == 42.to_dim()));
        Ok(())
    }
}
