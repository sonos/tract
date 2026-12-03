use askama::Template;
use tract_core::internal::*;

const PREAMBLE: &str = r#"#include <cuda_runtime.h>
#include <math_constants.h>
#include "common.cuh"

"#;

/// One instantiation of the generic direct convolution kernel, by geometric rank and
/// datum type. The template is compiled into the binary; the parameters are runtime
/// values, so a rank or a type the build did not enumerate still renders.
#[derive(Template)]
#[template(path = "cnn.cu.j2", escape = "none")]
pub struct ConvSource {
    rank: usize,
    dtype: &'static str,
    ctype: &'static str,
    load: &'static str,
    load_close: &'static str,
    store: &'static str,
    store_close: &'static str,
    axes: Vec<usize>,
    /// Every axis but the last, in the order the linear thread index unwinds.
    axes_rev: Vec<usize>,
}

impl ConvSource {
    pub fn new(rank: usize, dt: DatumType) -> TractResult<Self> {
        let (dtype, ctype, load, load_close, store, store_close) = match dt {
            DatumType::F32 => ("f32", "float", "", "", "", ""),
            DatumType::F16 => ("f16", "__half", "__half2float(", ")", "__float2half(", ")"),
            DatumType::BF16 => {
                ("bf16", "__nv_bfloat16", "__bfloat162float(", ")", "__float2bfloat16(", ")")
            }
            _ => bail!("No CUDA direct convolution for {dt:?}"),
        };
        Ok(ConvSource {
            rank,
            dtype,
            ctype,
            load,
            load_close,
            store,
            store_close,
            axes: (1..=rank).collect(),
            axes_rev: (1..rank).rev().collect(),
        })
    }
}

/// Every instantiation the Cnn library carries: the ranks and types `Conv` dispatches to,
/// and the `Deconv` kernels.
pub fn conv_library_source() -> String {
    let mut source = String::from(PREAMBLE);
    for dt in [DatumType::F32, DatumType::F16, DatumType::BF16] {
        for rank in 1..=4 {
            // Both types are supported and rendering into a String never fails.
            source.push_str(&ConvSource::new(rank, dt).unwrap().render().unwrap());
            source.push('\n');
        }
    }
    source.push_str(include_str!("cu/deconv.cu"));
    source.push_str(include_str!("cu/depthwise.cu"));
    source
}
