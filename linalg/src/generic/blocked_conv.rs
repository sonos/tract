use crate::routines::BlockedConvGeometry;

/// Width of the block of the contiguous W axis whose accumulators stay in registers.
const WB: usize = 16;

/// The portable blocked convolution, register-blocked for the `ocg` values convolutions of this
/// class have and plain for the others.
///
/// # Safety
/// As [`crate::routines::BlockedConvF32`].
pub unsafe fn blocked_conv_f32(
    geometry: &BlockedConvGeometry,
    x: &[f32],
    kernel: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    match geometry.ocg() {
        1 => run::<1>(geometry, x, kernel, bias, out),
        2 => run::<2>(geometry, x, kernel, bias, out),
        3 => run::<3>(geometry, x, kernel, bias, out),
        4 => run::<4>(geometry, x, kernel, bias, out),
        5 => run::<5>(geometry, x, kernel, bias, out),
        6 => run::<6>(geometry, x, kernel, bias, out),
        8 => run::<8>(geometry, x, kernel, bias, out),
        _ => run_generic(geometry, x, kernel, bias, out),
    }
}

/// Const-OCG fast path: `ocg` accumulators of WB lanes held in registers.
///
/// The hot loop (full WB-wide blocks) touches `acc` ONLY at compile-time
/// constant offsets `[ocl][j]` (ocl<OCG, j<WB, both const) and stores it
/// whole — so LLVM's SROA promotes the OCG·WB accumulators to SSA registers
/// and keeps them resident across the runtime `(kh, icg)` reduction (this is
/// what makes it ~2.4× faster than a runtime-length-access variant, matching
/// the standalone microbench). `get_unchecked` keeps the runtime-derived
/// input/kernel/output indices bounds-check-free; all are provably in range
/// from the shape invariants. The `w % WB` remainder uses a scalar tail.
// Index loops are deliberate here: const offsets into `acc` are what let SROA
// keep the accumulators register-resident; iterator forms regressed codegen.
#[allow(clippy::needless_range_loop)]
// Kept out of the dispatch: inlined there together, the instances compile to slower code.
#[inline(never)]
fn run<const OCG: usize>(
    g: &BlockedConvGeometry,
    x: &[f32],
    kernel: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    let (icg, w, h_in, h_out, kh) = (g.icg(), g.w, g.h_in, g.h_out, g.kh);
    let (sh, dh, pb) = (g.stride_h as isize, g.dil_h as isize, g.pad_before_h as isize);
    let kstride_oc = icg * kh; // weights row stride per output channel
    let n_full = w / WB; // full WB-wide blocks; remainder handled after
    for ni in 0..g.n {
        let x_n = &x[ni * g.c_in * h_in * w..];
        let out_n = &mut out[ni * g.oc * h_out * w..];
        for g in 0..g.group {
            let oc0 = g * OCG;
            let ic0 = g * icg;
            for oh in 0..h_out {
                // ---- full WB blocks: all-const acc access -> register-resident ----
                for blk in 0..n_full {
                    let wb = blk * WB;
                    let mut acc = [[0f32; WB]; OCG];
                    for ocl in 0..OCG {
                        let b = bias[oc0 + ocl];
                        for j in 0..WB {
                            acc[ocl][j] = b;
                        }
                    }
                    for kh_i in 0..kh {
                        let ih = oh as isize * sh + kh_i as isize * dh - pb;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let row0 = ((ic0 * h_in + ih as usize) * w + wb) as isize;
                        for icl in 0..icg {
                            let row_base = (row0 + (icl * h_in * w) as isize) as usize;
                            for ocl in 0..OCG {
                                let wv = unsafe {
                                    *kernel
                                        .get_unchecked((oc0 + ocl) * kstride_oc + icl * kh + kh_i)
                                };
                                let a = &mut acc[ocl];
                                for j in 0..WB {
                                    a[j] += unsafe { *x_n.get_unchecked(row_base + j) } * wv;
                                }
                            }
                        }
                    }
                    for ocl in 0..OCG {
                        let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                        for j in 0..WB {
                            unsafe { *out_n.get_unchecked_mut(ob + j) = acc[ocl][j] };
                        }
                    }
                }
                // ---- remainder (w % WB != 0): scalar tail accumulated in place ----
                let wb = n_full * WB;
                if wb < w {
                    let rem = w - wb;
                    for ocl in 0..OCG {
                        let b = bias[oc0 + ocl];
                        let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                        for j in 0..rem {
                            out_n[ob + j] = b;
                        }
                    }
                    for kh_i in 0..kh {
                        let ih = oh as isize * sh + kh_i as isize * dh - pb;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let ih = ih as usize;
                        for icl in 0..icg {
                            let row_base = ((ic0 + icl) * h_in + ih) * w + wb;
                            for ocl in 0..OCG {
                                let wv = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                                let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                                for j in 0..rem {
                                    out_n[ob + j] += x_n[row_base + j] * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Generic fallback for `ocg` outside the const-dispatched set. Correct but
/// not register-blocked (heap accumulators). Rarely hit for the eligible class.
#[allow(clippy::needless_range_loop)]
// Kept out of the dispatch: inlined there together, the instances compile to slower code.
#[inline(never)]
fn run_generic(g: &BlockedConvGeometry, x: &[f32], kernel: &[f32], bias: &[f32], out: &mut [f32]) {
    let (icg, ocg, w, h_in, h_out, kh) = (g.icg(), g.ocg(), g.w, g.h_in, g.h_out, g.kh);
    let (sh, dh, pb) = (g.stride_h as isize, g.dil_h as isize, g.pad_before_h as isize);
    let kstride_oc = icg * kh;
    let mut acc = vec![0f32; ocg * w];
    for ni in 0..g.n {
        let x_n = &x[ni * g.c_in * h_in * w..];
        let out_n = &mut out[ni * g.oc * h_out * w..];
        for g in 0..g.group {
            let oc0 = g * ocg;
            let ic0 = g * icg;
            for oh in 0..h_out {
                for ocl in 0..ocg {
                    let b = bias[oc0 + ocl];
                    for j in 0..w {
                        acc[ocl * w + j] = b;
                    }
                }
                for kh_i in 0..kh {
                    let ih = oh as isize * sh + kh_i as isize * dh - pb;
                    if ih < 0 || ih >= h_in as isize {
                        continue;
                    }
                    let ih = ih as usize;
                    for icl in 0..icg {
                        let ic = ic0 + icl;
                        let row = &x_n[(ic * h_in + ih) * w..(ic * h_in + ih) * w + w];
                        for ocl in 0..ocg {
                            let wv = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                            let a = &mut acc[ocl * w..ocl * w + w];
                            for j in 0..w {
                                a[j] += row[j] * wv;
                            }
                        }
                    }
                }
                for ocl in 0..ocg {
                    let ob = ((oc0 + ocl) * h_out + oh) * w;
                    out_n[ob..ob + w].copy_from_slice(&acc[ocl * w..ocl * w + w]);
                }
            }
        }
    }
}

submit_routine!(BlockedConvF32, BlockedConv, "generic_blocked_conv_f32", blocked_conv_f32);
