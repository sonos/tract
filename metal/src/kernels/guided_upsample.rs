use crate::MetalStream;
use crate::encoder::EncoderExt;
use crate::kernels::LibraryName;
use metal::MTLSize;
use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

/// Bilinear upsample of the two 4-channel maps, the residual add onto the
/// 3-channel image, and the clip, in one launch. `y_axis` and `x_axis` are the
/// spatial axes of every tensor. `channel_axis` is the image channel axis.
/// Sampling tables are row indices, then column indices, and weights in that
/// order. The fourth map channel multiplies the per-pixel mean of the image.
#[allow(clippy::too_many_arguments)]
pub fn metal_guided_upsample_dispatch(
    stream: &MetalStream,
    src: &DeviceTensor,
    coeff_a: &DeviceTensor,
    coeff_b: &DeviceTensor,
    indices: &DeviceTensor,
    weights: &DeviceTensor,
    fgr: &DeviceTensor,
    pha: &DeviceTensor,
    channel_axis: usize,
    y_axis: usize,
    x_axis: usize,
    lo: f32,
    hi: f32,
) -> TractResult<()> {
    for tensor in [src, coeff_a, coeff_b, indices, weights, fgr, pha] {
        stream.retain_tensor(tensor);
    }
    let dt = src.datum_type();
    ensure!(matches!(dt, DatumType::F16 | DatumType::F32));
    ensure!(coeff_a.datum_type() == dt && coeff_b.datum_type() == dt);
    ensure!(fgr.datum_type() == dt && pha.datum_type() == dt);
    ensure!(indices.datum_type() == i32::datum_type());
    ensure!(weights.datum_type() == f32::datum_type());
    ensure!(src.rank() == 4 && coeff_a.shape() == coeff_b.shape());
    ensure!(src.shape()[channel_axis] == 3);
    ensure!(coeff_a.shape()[channel_axis] == 4);
    ensure!(fgr.shape() == src.shape());
    let mut pha_shape = src.shape().to_vec();
    pha_shape[channel_axis] = 1;
    ensure!(pha.shape() == pha_shape);
    let h_out = src.shape()[y_axis];
    let w_out = src.shape()[x_axis];
    if h_out == 0 || w_out == 0 {
        return Ok(());
    }
    let row_elems = h_out * 2;
    ensure!(indices.len() == row_elems + w_out * 2);
    ensure!(weights.len() == indices.len());
    ensure!(
        h_out <= i32::MAX as usize && w_out <= i32::MAX as usize && row_elems <= i32::MAX as usize
    );

    let stride = |tensor: &DeviceTensor, axis: usize| -> TractResult<i32> {
        let value = tensor.strides()[axis];
        ensure!(
            value >= i32::MIN as isize && value <= i32::MAX as isize,
            "guided upsample stride {value} does not fit i32"
        );
        Ok(value as i32)
    };
    let mut params = [0i32; 19];
    params[0] = h_out as i32;
    params[1] = w_out as i32;
    params[2] = row_elems as i32;
    params[3] = stride(src, channel_axis)?;
    params[4] = stride(src, y_axis)?;
    params[5] = stride(src, x_axis)?;
    params[6] = stride(coeff_a, channel_axis)?;
    params[7] = stride(coeff_a, y_axis)?;
    params[8] = stride(coeff_a, x_axis)?;
    params[9] = stride(coeff_b, channel_axis)?;
    params[10] = stride(coeff_b, y_axis)?;
    params[11] = stride(coeff_b, x_axis)?;
    params[12] = stride(fgr, channel_axis)?;
    params[13] = stride(fgr, y_axis)?;
    params[14] = stride(fgr, x_axis)?;
    params[15] = stride(pha, y_axis)?;
    params[16] = stride(pha, x_axis)?;
    params[17] = lo.to_bits() as i32;
    params[18] = hi.to_bits() as i32;

    let kernel = format!("guided_upsample_{}", DeviceTensor::tname(dt)?);
    let pipeline = stream.load_pipeline(LibraryName::GuidedUpsample, &kernel)?;
    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, src, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, coeff_a, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, coeff_b, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(3, indices, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(4, weights, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(5, fgr, metal::MTLResourceUsage::Write);
        encoder.set_metal_tensor(6, pha, metal::MTLResourceUsage::Write);
        encoder.set_slice(7, &params);
        encoder.dispatch_threads(
            MTLSize { width: w_out as u64, height: h_out as u64, depth: 1 },
            MTLSize { width: 8, height: 8, depth: 1 },
        );
    });
    Ok(())
}
