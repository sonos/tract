use crate::internal::*;
use tract_linalg::winograd_f16::{Geometry, WinogradF16Conv as Plan};

/// Winograd F(2,3) 3x3 stride 1 convolution of an `[1, ci, h, w]` f16 image by a constant kernel
/// and bias, in cache-sized blocks of tile rows. Built by [`super::Conv`] at codegen.
#[derive(Debug, Clone)]
pub struct WinogradF16Conv {
    pub plan: Arc<Plan>,
    pub geo: Geometry,
    pub co: usize,
}

impl PartialEq for WinogradF16Conv {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.plan, &other.plan)
    }
}

impl Eq for WinogradF16Conv {}

impl std::hash::Hash for WinogradF16Conv {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.plan).hash(state)
    }
}

impl WinogradF16Conv {
    /// `[co, out_h, out_w]`, with a leading batch of one when the input has a rank of four.
    fn output_shape(&self, input_rank: usize) -> TVec<usize> {
        let mut shape = tvec!(self.co, self.geo.out_h, self.geo.out_w);
        if input_rank == 4 {
            shape.insert(0, 1);
        }
        shape
    }
}

impl Op for WinogradF16Conv {
    fn name(&self) -> StaticName {
        "WinogradF16Conv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![
            format!("{:?}", self.geo),
            format!(
                "{} tile rows per block on {}",
                self.plan.block_rows(),
                self.plan.kernel_name()
            ),
        ])
    }

    fn validation(&self) -> Validation {
        Validation::Rounding
    }

    op_as_typed_op!();
}

impl EvalOp for WinogradF16Conv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut y = Tensor::zero::<f16>(&self.output_shape(input.rank()))?;
        self.plan.run(
            input.try_as_plain_ram()?.as_slice::<f16>()?,
            y.try_as_plain_ram_mut()?.as_slice_mut()?,
        )?;
        Ok(tvec!(y.into_tvalue()))
    }
}

impl TypedOp for WinogradF16Conv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type == f16::datum_type());
        Ok(tvec!(f16::fact(self.output_shape(inputs[0].rank()))))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        Ok(tvec!((Cost::FMA(f16::datum_type()), self.plan.fmas().to_dim())))
    }

    as_op!();
}
