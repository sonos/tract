use tract_core::internal::*;
use tract_core::tract_linalg::WeightType;
use tract_core::tract_linalg::block_quant::BlockQuant;
use tract_core::tract_linalg::block_quant::BlockQuantFact;
use tract_core::tract_linalg::block_quant::Q2_0_T;
use tract_core::tract_linalg::block_quant::Q4_0;
use tract_core::tract_linalg::block_quant::Q4_K;
use tract_core::tract_linalg::block_quant::Q5_K;
use tract_core::tract_linalg::block_quant::Q6_K;
use tract_core::tract_linalg::block_quant::Q8_0;

/// The weight formats the GPU backends know: the closed subset of [`WeightType`] they may read.
/// Backends name their per-format kernels with [`GpuWeightFormat::name`] and match on it
/// exhaustively, so a new format shows every kernel it needs; a format a backend has no kernel
/// for is refused by that backend's support predicates and stays on the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuWeightFormat {
    Q40,
    Q20T,
    Q80,
    Q4K,
    Q5K,
    Q6K,
    F16,
    BF16,
    F32,
}

impl GpuWeightFormat {
    /// The suffix of this format's kernels: `q4_0`, `q2_0_t`, `q8_0`, `q4_k`, `q5_k`, `q6_k`,
    /// `f16`, `bf16` or `f32`.
    pub fn name(self) -> &'static str {
        match self {
            GpuWeightFormat::Q40 => "q4_0",
            GpuWeightFormat::Q20T => "q2_0_t",
            GpuWeightFormat::Q80 => "q8_0",
            GpuWeightFormat::Q4K => "q4_k",
            GpuWeightFormat::Q5K => "q5_k",
            GpuWeightFormat::Q6K => "q6_k",
            GpuWeightFormat::F16 => "f16",
            GpuWeightFormat::BF16 => "bf16",
            GpuWeightFormat::F32 => "f32",
        }
    }

    /// The block format of a block-quantized format.
    pub fn block_quant(self) -> Option<&'static dyn BlockQuant> {
        match self {
            GpuWeightFormat::Q40 => Some(&Q4_0),
            GpuWeightFormat::Q20T => Some(&Q2_0_T),
            GpuWeightFormat::Q80 => Some(&Q8_0),
            GpuWeightFormat::Q4K => Some(&Q4_K),
            GpuWeightFormat::Q5K => Some(&Q5_K),
            GpuWeightFormat::Q6K => Some(&Q6_K),
            GpuWeightFormat::F16 | GpuWeightFormat::BF16 | GpuWeightFormat::F32 => None,
        }
    }

    /// The format of weights of this [`WeightType`], if the GPU backends know it.
    pub fn of(weight_type: &WeightType) -> Option<GpuWeightFormat> {
        match weight_type {
            WeightType::Plain(DatumType::F16) => Some(GpuWeightFormat::F16),
            WeightType::Plain(DatumType::BF16) => Some(GpuWeightFormat::BF16),
            WeightType::Plain(DatumType::F32) => Some(GpuWeightFormat::F32),
            WeightType::Plain(_) => None,
            WeightType::BlockQuant(bq) => GpuWeightFormat::of_block_quant(&**bq),
        }
    }

    /// The format of weights in this block format, if the GPU backends know it.
    pub fn of_block_quant(format: &dyn BlockQuant) -> Option<GpuWeightFormat> {
        [
            GpuWeightFormat::Q40,
            GpuWeightFormat::Q20T,
            GpuWeightFormat::Q80,
            GpuWeightFormat::Q4K,
            GpuWeightFormat::Q5K,
            GpuWeightFormat::Q6K,
        ]
        .into_iter()
        .find(|f| f.block_quant().is_some_and(|b| b.dyn_eq(format)))
    }

    /// The format of block-quantized weights, when their rows are whole blocks.
    pub fn of_block_quant_fact(fact: &BlockQuantFact) -> Option<GpuWeightFormat> {
        GpuWeightFormat::of_block_quant(&*fact.format)
            .filter(|_| fact.k().is_multiple_of(fact.format.block_len()))
    }

    /// The format of weights with this fact: plain ones through [`TypedFact::weight_type`],
    /// block-quantized ones through [`GpuWeightFormat::of_block_quant_fact`].
    pub fn of_fact(fact: &TypedFact) -> Option<GpuWeightFormat> {
        match fact.exotic_fact() {
            Some(exotic) => GpuWeightFormat::of_block_quant_fact(exotic.downcast_ref()?),
            None => GpuWeightFormat::of(&fact.weight_type()?),
        }
    }
}
