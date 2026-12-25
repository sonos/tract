mod byte_sum;
pub mod clamped_swiglu;
mod data_formats;
pub(crate) mod detect_hard_swish;
pub mod gelu_approximate;
pub mod gelu_exact;
pub mod grid_sample;
pub mod group_norm;
pub mod layer_norm;
mod reduce;
pub mod resize;
pub mod rms_norm;
pub mod silu;
mod softmax;

pub use self::byte_sum::OptByteSum;
pub use self::clamped_swiglu::ClampedSwiGlu;
pub use self::data_formats::{BaseDataShape, DataFormat, DataShape, SymDataShape};
pub use self::gelu_approximate::GeluApproximate;
pub use self::gelu_exact::GeluExact;
pub use self::grid_sample::{GridSample, InterpolationMode, PaddingMode};
pub use self::group_norm::GroupNorm;
pub use self::layer_norm::LayerNorm;
pub use self::reduce::{Reduce, Reducer, expand_mean_of_squares};
pub use self::resize::{
    CoordTransformer, Interpolator, Nearest, NearestUpsample, Resize,
    rewrite_nearest_upsample_to_broadcast,
};
pub use self::rms_norm::{RmsNorm, ScaledRmsNorm};
pub use self::silu::Silu;
pub use self::softmax::{Softmax, SoftmaxKind};

pub use crate::internal::*;

use tract_linalg::routines::{
    HARDSWISH_F16, HARDSWISH_F32, LEAKY_RELU_F16, LEAKY_RELU_F32, SIGMOID_F16, SIGMOID_F32,
};
use tract_num_traits::AsPrimitive;

element_wise!(sigmoid, Sigmoid,
 [f16] => |_, xs| { SIGMOID_F16.ew().run(xs); Ok(()) },
 [f32] => |_, xs| { SIGMOID_F32.ew().run(xs); Ok(()) };
 q: [i8, u8, i32, i32] => |x: f32| 1.0 / (1.0+(-x).exp());
 cost: |dt| {tvec!((Cost::FMA(dt), 11), (Cost::Div(dt), 1))};
 declutter: silu::detect_silu
);

element_wise!(hard_swish, HardSwish,
 [f16] => |_, xs| { HARDSWISH_F16.ew().run(xs); Ok(()) },
 [f32] => |_, xs| { HARDSWISH_F32.ew().run(xs); Ok(()) }
);

element_wise!(leaky_relu, LeakyRelu { alpha: f32 },
 [f16] => |op, xs| { LEAKY_RELU_F16.ew().run_with_params(xs, f16::from_f32(op.alpha)); Ok(()) },
 [f32] => |op, xs| { LEAKY_RELU_F32.ew().run_with_params(xs, op.alpha); Ok(()) }
);
