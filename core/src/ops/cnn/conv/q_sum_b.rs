use crate::internal::*;
use tract_linalg::mmm::{MMMInputValue, PackedMatrixStorage};
use tract_linalg::pack::PackedI8K4;
use tract_ndarray::prelude::*;

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct QSumB {
    pub dt: DatumType,
    pub r: usize,
    pub n: TDim,
    pub k: usize,
}

impl Op for QSumB {
    fn name(&self) -> StaticName {
        "QSumB".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("r:{}, n:{}, k:{}", self.r, self.n, self.k)])
    }

    op_as_typed_op!();
}

impl EvalOp for QSumB {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let n = self.n.eval_to_i64(ctx.symbols)? as usize;
        self.eval(inputs, n)
    }
}

impl TypedOp for QSumB {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut shape: TVec<TDim> = inputs[0].shape.to_tvec();
        shape.push(self.n.to_dim());
        Ok(tvec!(i32::fact(shape)))
    }
}

impl QSumB {
    fn eval(&self, inputs: TVec<TValue>, n: usize) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let storage = input
            .try_storage_as::<PackedMatrixStorage>()
            .context("Expected PackedMatrixStorage")?;
        let batch_shape = storage.batch_shape();
        let mut shape: TVec<usize> = batch_shape.into();
        shape.push(n);
        let mut output = ArrayD::<i32>::zeros(&*shape);
        for b in 0..batch_shape[0] {
            let mut output_view = output.index_axis_mut(Axis(0), b);
            for g in 0..batch_shape[1] {
                let mut output_view = output_view.index_axis_mut(Axis(0), g);
                let output_slice = output_view.as_slice_mut().unwrap();
                let payload = storage.value_at(&[b, g]);
                match self.dt.unquantized() {
                    DatumType::I8 => self.eval_t::<i8>(payload, output_slice)?,
                    DatumType::U8 => self.eval_t::<u8>(payload, output_slice)?,
                    dt => bail!("Unsupported input type in quantized operation ({:?})", dt),
                }
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }

    fn eval_t<T: Datum + tract_num_traits::AsPrimitive<i32>>(
        &self,
        input: &dyn MMMInputValue,
        output: &mut [i32],
    ) -> TractResult<()> {
        let (r, k, n) = (input.format().r(), input.k(), input.mn());
        // PackedI8K4 is K=4-inner: element (ik, ir) at (ik/4)*r*4 + ir*4 + ik%4,
        // and the panel is k padded up to a multiple of 4. PackedFormat is K-major.
        let is_k4 = input.format().downcast_ref::<PackedI8K4>().is_some();
        let panel_len = if is_k4 { r * k.div_ceil(4) * 4 } else { r * k };
        let panels = n.divceil(r);
        let mut acc = vec![0i32; r];
        for ipanel in 0..panels {
            let panel = input.panel_bytes(ipanel, None)?;
            let panel: &[T] = unsafe { std::slice::from_raw_parts(panel as *const T, panel_len) };
            sum_panel(panel, r, k, is_k4, &mut acc);
            let len = r.min(n - r * ipanel);
            output[r * ipanel..][..len].copy_from_slice(&acc[..len]);
        }
        Ok(())
    }
}

fn sum_panel<T: Datum + tract_num_traits::AsPrimitive<i32>>(
    panel: &[T],
    r: usize,
    k: usize,
    is_k4: bool,
    acc: &mut [i32],
) {
    acc[..r].fill(0);
    if is_k4 {
        sum_panel_k4(panel, r, k, acc);
    } else {
        sum_panel_k_major(panel, r, k, acc);
    }
}

fn sum_panel_k4<T: Datum + tract_num_traits::AsPrimitive<i32>>(
    panel: &[T],
    r: usize,
    k: usize,
    acc: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    if r % 4 == 0 && r > 0 {
        if T::datum_type() == i8::datum_type() {
            unsafe { sum_k4_i8_neon(panel.as_ptr() as *const i8, r, k, acc) };
            return;
        }
        if T::datum_type() == u8::datum_type() {
            unsafe { sum_k4_u8_neon(panel.as_ptr() as *const u8, r, k, acc) };
            return;
        }
    }
    sum_panel_k4_scalar(panel, r, k, acc);
}

fn sum_panel_k_major<T: Datum + tract_num_traits::AsPrimitive<i32>>(
    panel: &[T],
    r: usize,
    k: usize,
    acc: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    if r % 8 == 0 && r > 0 {
        if T::datum_type() == i8::datum_type() {
            unsafe { sum_k_major_i8_neon(panel.as_ptr() as *const i8, r, k, acc) };
            return;
        }
        if T::datum_type() == u8::datum_type() {
            unsafe { sum_k_major_u8_neon(panel.as_ptr() as *const u8, r, k, acc) };
            return;
        }
    }
    sum_panel_k_major_scalar(panel, r, k, acc);
}

fn sum_panel_k4_scalar<T: tract_num_traits::AsPrimitive<i32>>(
    panel: &[T],
    r: usize,
    k: usize,
    acc: &mut [i32],
) {
    let acc = &mut acc[..r];
    if r == 0 {
        return;
    }
    let panel = &panel[..r * k.div_ceil(4) * 4];
    let groups = k / 4;
    for group in panel.chunks_exact(r * 4).take(groups) {
        for (acc, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
            *acc += quad.iter().map(|v| v.as_()).sum::<i32>();
        }
    }
    if let Some(group) = panel.chunks_exact(r * 4).nth(groups) {
        for (acc, quad) in acc.iter_mut().zip(group.chunks_exact(4)) {
            *acc += quad[..k % 4].iter().map(|v| v.as_()).sum::<i32>();
        }
    }
}

fn sum_panel_k_major_scalar<T: tract_num_traits::AsPrimitive<i32>>(
    panel: &[T],
    r: usize,
    k: usize,
    acc: &mut [i32],
) {
    if r == 0 {
        return;
    }
    let acc = &mut acc[..r];
    for row in panel[..r * k].chunks_exact(r) {
        for (acc, v) in acc.iter_mut().zip(row) {
            *acc += v.as_();
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hsum4_i8(v: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let pair = vpaddq_s16(vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
    vmovl_s16(vget_low_s16(vpaddq_s16(pair, pair)))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn hsum4_u8(v: std::arch::aarch64::uint8x16_t) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let pair = vpaddq_u16(vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vpaddq_u16(pair, pair))))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k4_i8_neon(panel: *const i8, r: usize, k: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let groups = k / 4;
        let chunks = r / 4;
        // Keep the column accumulators in registers across K so each group
        // only reads the packed bytes. Sixteen vectors cover r up to 64.
        if chunks <= 16 {
            let mut regs = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                for c in 0..chunks {
                    let v = vld1q_s8(base.add(c * 16));
                    regs[c] = vaddq_s32(regs[c], hsum4_i8(v));
                }
            }
            for c in 0..chunks {
                vst1q_s32(acc.as_mut_ptr().add(c * 4), regs[c]);
            }
        } else {
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                let mut ir = 0;
                while ir < r {
                    let v = vld1q_s8(base.add(ir * 4));
                    let prev = vld1q_s32(acc.as_ptr().add(ir));
                    vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev, hsum4_i8(v)));
                    ir += 4;
                }
            }
        }
        for ik in (groups * 4)..k {
            let kbase = (ik / 4) * r * 4 + ik % 4;
            for ir in 0..r {
                acc[ir] += *panel.add(kbase + ir * 4) as i32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k4_u8_neon(panel: *const u8, r: usize, k: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let groups = k / 4;
        let chunks = r / 4;
        if chunks <= 16 {
            let mut regs = [vdupq_n_s32(0); 16];
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                for c in 0..chunks {
                    let v = vld1q_u8(base.add(c * 16));
                    regs[c] = vaddq_s32(regs[c], hsum4_u8(v));
                }
            }
            for c in 0..chunks {
                vst1q_s32(acc.as_mut_ptr().add(c * 4), regs[c]);
            }
        } else {
            for g in 0..groups {
                let base = panel.add(g * r * 4);
                let mut ir = 0;
                while ir < r {
                    let v = vld1q_u8(base.add(ir * 4));
                    let prev = vld1q_s32(acc.as_ptr().add(ir));
                    vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev, hsum4_u8(v)));
                    ir += 4;
                }
            }
        }
        for ik in (groups * 4)..k {
            let kbase = (ik / 4) * r * 4 + ik % 4;
            for ir in 0..r {
                acc[ir] += *panel.add(kbase + ir * 4) as i32;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_i8_row(row: *const i8, r: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut ir = 0;
        while ir < r {
            let v = vld1_s8(row.add(ir));
            let wide = vmovl_s8(v);
            let lo = vmovl_s16(vget_low_s16(wide));
            let hi = vmovl_high_s16(wide);
            let prev_lo = vld1q_s32(acc.as_ptr().add(ir));
            let prev_hi = vld1q_s32(acc.as_ptr().add(ir + 4));
            vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev_lo, lo));
            vst1q_s32(acc.as_mut_ptr().add(ir + 4), vaddq_s32(prev_hi, hi));
            ir += 8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_u8_row(row: *const u8, r: usize, acc: &mut [i32]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut ir = 0;
        while ir < r {
            let v = vld1_u8(row.add(ir));
            let wide = vmovl_u8(v);
            let lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(wide)));
            let hi = vreinterpretq_s32_u32(vmovl_high_u16(wide));
            let prev_lo = vld1q_s32(acc.as_ptr().add(ir));
            let prev_hi = vld1q_s32(acc.as_ptr().add(ir + 4));
            vst1q_s32(acc.as_mut_ptr().add(ir), vaddq_s32(prev_lo, lo));
            vst1q_s32(acc.as_mut_ptr().add(ir + 4), vaddq_s32(prev_hi, hi));
            ir += 8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k_major_i8_neon(panel: *const i8, r: usize, k: usize, acc: &mut [i32]) {
    unsafe {
        for ik in 0..k {
            add_i8_row(panel.add(ik * r), r, acc);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_k_major_u8_neon(panel: *const u8, r: usize, k: usize, acc: &mut [i32]) {
    unsafe {
        for ik in 0..k {
            add_u8_row(panel.add(ik * r), r, acc);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference<T: tract_num_traits::AsPrimitive<i32>>(
        panel: &[T],
        r: usize,
        k: usize,
        is_k4: bool,
    ) -> Vec<i32> {
        (0..r)
            .map(|ir| {
                (0..k)
                    .map(|ik| {
                        let at =
                            if is_k4 { (ik / 4) * r * 4 + ir * 4 + ik % 4 } else { ik * r + ir };
                        panel[at].as_()
                    })
                    .sum()
            })
            .collect()
    }

    fn check_i8(r: usize, k: usize, is_k4: bool) {
        let panel_len = if is_k4 { r * k.div_ceil(4) * 4 } else { r * k };
        let panel: Vec<i8> = (0..panel_len).map(|i| ((i * 17 + 3) % 251) as u8 as i8).collect();
        let mut fast = vec![0i32; r];
        let mut slow = vec![0i32; r];
        sum_panel(&panel, r, k, is_k4, &mut fast);
        if is_k4 {
            sum_panel_k4_scalar(&panel, r, k, &mut slow);
        } else {
            sum_panel_k_major_scalar(&panel, r, k, &mut slow);
        }
        let expected = reference(&panel, r, k, is_k4);
        assert_eq!(fast, expected, "r={r} k={k} k4={is_k4}");
        assert_eq!(slow, expected, "scalar r={r} k={k} k4={is_k4}");
    }

    fn check_u8(r: usize, k: usize, is_k4: bool) {
        let panel_len = if is_k4 { r * k.div_ceil(4) * 4 } else { r * k };
        let panel: Vec<u8> = (0..panel_len).map(|i| ((i * 13 + 9) % 251) as u8).collect();
        let mut fast = vec![0i32; r];
        let mut slow = vec![0i32; r];
        sum_panel(&panel, r, k, is_k4, &mut fast);
        if is_k4 {
            sum_panel_k4_scalar(&panel, r, k, &mut slow);
        } else {
            sum_panel_k_major_scalar(&panel, r, k, &mut slow);
        }
        let expected = reference(&panel, r, k, is_k4);
        assert_eq!(fast, expected, "u8 r={r} k={k} k4={is_k4}");
        assert_eq!(slow, expected, "u8 scalar r={r} k={k} k4={is_k4}");
    }

    #[test]
    fn qsumb_matches_reference() {
        for r in [1usize, 3, 4, 8, 12, 32] {
            for k in [0usize, 1, 3, 4, 5, 7, 16, 144, 576, 577] {
                check_i8(r, k, true);
                check_i8(r, k, false);
                check_u8(r, k, true);
                check_u8(r, k, false);
            }
        }
    }
}
