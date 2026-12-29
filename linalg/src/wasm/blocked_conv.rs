use crate::routines::BlockedConvGeometry;

/// Width of the block of the contiguous W axis whose accumulators stay in registers: four
/// `v128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const WB: usize = 16;

/// The blocked convolution in simd128, fused multiply-adds when the build has `relaxed-simd`.
///
/// # Safety
/// As [`crate::routines::BlockedConvF32`].
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub unsafe fn blocked_conv_f32(
    geometry: &BlockedConvGeometry,
    x: &[f32],
    kernel: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    match geometry.ocg() {
        1 => run_simd::<1>(geometry, x, kernel, bias, out),
        2 => run_simd::<2>(geometry, x, kernel, bias, out),
        3 => run_simd::<3>(geometry, x, kernel, bias, out),
        4 => run_simd::<4>(geometry, x, kernel, bias, out),
        5 => run_simd::<5>(geometry, x, kernel, bias, out),
        6 => run_simd::<6>(geometry, x, kernel, bias, out),
        8 => run_simd::<8>(geometry, x, kernel, bias, out),
        _ => run_simd_generic(geometry, x, kernel, bias, out),
    }
}

/// The const-OCG path of the portable kernel, vectorised.
///
/// Each output channel holds 4 `v128` accumulators (16 f32 lanes = WB).
/// The inner reduction over `(kh, icg)` uses 4-wide `f32x4` load/madd/store
/// per output channel instead of 16 scalar multiplies. When `+relaxed-simd`
/// is active, `madd_f32x4!` emits `f32x4_relaxed_madd` (FMA); otherwise
/// plain `f32x4_mul` + `f32x4_add`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::needless_range_loop)]
// Kept out of the dispatch: inlined there together, the instances compile to slower code.
#[inline(never)]
fn run_simd<const OCG: usize>(
    g: &BlockedConvGeometry,
    x: &[f32],
    kernel: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    use std::arch::wasm32::*;

    let (icg, w, h_in, h_out, kh) = (g.icg(), g.w, g.h_in, g.h_out, g.kh);
    let (sh, dh, pb) = (g.stride_h as isize, g.dil_h as isize, g.pad_before_h as isize);
    let kstride_oc = icg * kh;
    let n_full = w / WB;
    for ni in 0..g.n {
        let x_n = &x[ni * g.c_in * h_in * w..];
        let out_n = &mut out[ni * g.oc * h_out * w..];
        for g in 0..g.group {
            let oc0 = g * OCG;
            let ic0 = g * icg;
            for oh in 0..h_out {
                for blk in 0..n_full {
                    let wb = blk * WB;
                    let mut acc: [[v128; 4]; OCG] = {
                        let z = f32x4_splat(0.0);
                        [[z; 4]; OCG]
                    };
                    for ocl in 0..OCG {
                        let b = f32x4_splat(bias[oc0 + ocl]);
                        acc[ocl][0] = b;
                        acc[ocl][1] = b;
                        acc[ocl][2] = b;
                        acc[ocl][3] = b;
                    }
                    for kh_i in 0..kh {
                        let ih = oh as isize * sh + kh_i as isize * dh - pb;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let row0 = ((ic0 * h_in + ih as usize) * w + wb) as usize;
                        for icl in 0..icg {
                            let row_base = row0 + (icl * h_in * w);
                            let x_slice = &x_n[row_base..row_base + WB];
                            for ocl in 0..OCG {
                                let wv =
                                    f32x4_splat(kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i]);
                                unsafe {
                                    let xp = x_slice.as_ptr() as *const v128;
                                    let ap = acc[ocl].as_mut_ptr();
                                    let a0 = v128_load(ap.add(0));
                                    let a1 = v128_load(ap.add(1));
                                    let a2 = v128_load(ap.add(2));
                                    let a3 = v128_load(ap.add(3));
                                    let x0 = v128_load(xp.add(0));
                                    let x1 = v128_load(xp.add(1));
                                    let x2 = v128_load(xp.add(2));
                                    let x3 = v128_load(xp.add(3));
                                    v128_store(ap.add(0), madd_f32x4!(a0, x0, wv));
                                    v128_store(ap.add(1), madd_f32x4!(a1, x1, wv));
                                    v128_store(ap.add(2), madd_f32x4!(a2, x2, wv));
                                    v128_store(ap.add(3), madd_f32x4!(a3, x3, wv));
                                }
                            }
                        }
                    }
                    for ocl in 0..OCG {
                        let ob = ((oc0 + ocl) * h_out + oh) * w + wb;
                        let out_slice = &mut out_n[ob..ob + WB];
                        unsafe {
                            let op = out_slice.as_mut_ptr() as *mut v128;
                            v128_store(op.add(0), acc[ocl][0]);
                            v128_store(op.add(1), acc[ocl][1]);
                            v128_store(op.add(2), acc[ocl][2]);
                            v128_store(op.add(3), acc[ocl][3]);
                        }
                    }
                }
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

/// The portable kernel's fallback for other `ocg`, vectorised.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::needless_range_loop)]
// Kept out of the dispatch: inlined there together, the instances compile to slower code.
#[inline(never)]
fn run_simd_generic(
    g: &BlockedConvGeometry,
    x: &[f32],
    kernel: &[f32],
    bias: &[f32],
    out: &mut [f32],
) {
    use std::arch::wasm32::*;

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
                    let a = &mut acc[ocl * w..ocl * w + w];
                    for j in 0..w {
                        a[j] = b;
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
                            let wv_scalar = kernel[(oc0 + ocl) * kstride_oc + icl * kh + kh_i];
                            let a = &mut acc[ocl * w..ocl * w + w];
                            let n4 = w & !3;
                            if n4 > 0 {
                                unsafe {
                                    let wv = f32x4_splat(wv_scalar);
                                    let xp = row.as_ptr() as *const v128;
                                    let ap = a.as_mut_ptr() as *mut v128;
                                    for j in 0..n4 / 4 {
                                        let av = v128_load(ap.add(j));
                                        let xv = v128_load(xp.add(j));
                                        v128_store(ap.add(j), madd_f32x4!(av, xv, wv));
                                    }
                                }
                            }
                            for j in n4..w {
                                a[j] += row[j] * wv_scalar;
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

bail_stub!(wasm32; pub unsafe fn blocked_conv_f32(
    &BlockedConvGeometry, &[f32], &[f32], &[f32], &mut [f32]
));

submit_routine!(wasm32; BlockedConvF32, BlockedConv, "wasm_simd128_blocked_conv_f32", blocked_conv_f32);
