use infra::Test;
use infra::TestResult;
use infra::TestSuite;
use tract_core::internal::*;
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cnn::KernelFormat;
use tract_core::ops::cnn::PaddingSpec;
use tract_core::ops::math::add;
use tract_core::ops::math::div;
use tract_core::ops::math::mul;
use tract_core::ops::math::sub;
use tract_core::ops::nn::DataFormat;
use tract_ndarray::ArrayD;
use tract_ndarray::arr1;

use crate::conv_f32::ConvProblem;

type BinaryFn = fn(f32, f32) -> f32;

/// A convolution followed by a binary operator with a per-channel constant, on either side.
#[derive(Debug, Clone)]
struct ConvBinaryProblem {
    conv: ConvProblem,
    op: TypedBinOp,
    apply: BinaryFn,
    operand: ArrayD<f32>,
    operand_first: bool,
}

impl Test for ConvBinaryProblem {
    fn run_with_approx(
        &self,
        id: &str,
        runtime: &dyn Runtime,
        approx: Approximation,
    ) -> TestResult {
        let conv = self.conv.reference();
        let operand = self.operand.broadcast(conv.raw_dim()).unwrap();
        let mut reference = conv.clone();
        reference.zip_mut_with(&operand, |conv, operand| {
            *conv = if self.operand_first {
                (self.apply)(*operand, *conv)
            } else {
                (self.apply)(*conv, *operand)
            }
        });
        let mut model = self.conv.tract()?;
        let conv = model.output_outlets()?[0];
        let operand = model.add_const("operand", self.operand.clone().into_tensor())?;
        let inputs = if self.operand_first { [operand, conv] } else { [conv, operand] };
        let output = model.wire_node("binary", self.op.clone(), &inputs)?;
        model.select_output_outlets(&output)?;
        model.declutter()?;
        model.properties.insert("tract-rt-test.id".to_string(), rctensor0(id.to_string()));
        let mut output =
            runtime.prepare(model)?.run(tvec!(self.conv.data.clone().into_tvalue()))?;
        output.remove(0).into_tensor().close_enough(&reference.into_tensor(), approx)
    }
}

pub fn suite() -> TractResult<TestSuite> {
    let mut suite = TestSuite::default();
    let conv = ConvProblem {
        shape_in: DataFormat::NCHW.from_n_c_hw(1, 2, [4, 4])?,
        kernel_format: KernelFormat::OIHW,
        group: 1,
        data: ArrayD::from_shape_fn(vec![1, 2, 4, 4], |ix| (ix[1] + ix[2] * 2 + ix[3]) as f32),
        kernel: ArrayD::from_shape_fn(vec![3, 2, 3, 3], |ix| {
            (1 + ix[0] + ix[1] + ix[2] * ix[3]) as f32 * 0.125
        }),
        bias: Some(arr1(&[1.0, 2.0, 3.0]).into_dyn()),
        pad: PaddingSpec::Valid,
        strides: tvec!(1, 1),
        dilations: tvec!(1, 1),
    };
    let operand = ArrayD::from_shape_fn(vec![1, 3, 1, 1], |ix| (ix[1] + 2) as f32);
    let ops: [(&str, TypedBinOp, BinaryFn); 4] = [
        ("add", add(), |a, b| a + b),
        ("sub", sub(), |a, b| a - b),
        ("mul", mul(), |a, b| a * b),
        ("div", div(), |a, b| a / b),
    ];
    for (name, op, apply) in ops {
        for operand_first in [false, true] {
            let side = if operand_first { "operand_first" } else { "conv_first" };
            suite.add(
                format!("{name}_{side}"),
                ConvBinaryProblem {
                    conv: conv.clone(),
                    op: op.clone(),
                    apply,
                    operand: operand.clone(),
                    operand_first,
                },
            );
        }
    }
    Ok(suite)
}
