pub mod de_block_quant;
pub mod dyn_quant;
pub mod optimized;
pub mod pack;
pub mod quant;

use crate::internal::*;

pub fn output_type(input: DatumType) -> DatumType {
    if input.is_float() { input } else { i32::datum_type() }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum ModePicker {
    Single,
    VecVsMat,
    /// Select a prepacked convolution candidate using the actual spatial extent.
    ConvSpatial {
        dt: DatumType,
        m: usize,
        k: usize,
        kernels: Vec<(String, usize)>,
    },
}

impl ModePicker {
    #[inline]
    pub fn pick(&self, n: usize) -> TractResult<usize> {
        match self {
            ModePicker::Single => Ok(0),
            ModePicker::VecVsMat => Ok((n > 1) as usize),
            ModePicker::ConvSpatial { dt, m, k, kernels } => {
                if n == 0 {
                    return Ok(0);
                }
                let mut query = tract_linalg::mmm::Query::plain(*dt, Some(*m), Some(*k), Some(n));
                query.allow_extractor = false;
                let selected = tract_linalg::MmmDispatch::native().pick(&query);
                Ok(selected
                    .as_ref()
                    .and_then(|(mmm, packing, _)| {
                        kernels.iter().position(|(name, p)| name == mmm.name() && p == packing)
                    })
                    .unwrap_or(0))
            }
        }
    }
}
