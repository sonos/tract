use tract_core::internal::*;
use tract_gpu::tensor::DeviceTensor;

use crate::kernels::shaders::{EntryPoint, LayoutKind, ShaderDtype, pack_u32s, preamble};
use crate::utils::{element_offset, get_wgpu_buffer};
use crate::with_wgpu_queue;

const WG: [u32; 3] = [8, 8, 1];

/// Bilinear upsample of the two 4-channel maps, the residual add onto the
/// 3-channel image, and the clip, in one launch. The fourth map channel
/// multiplies the per-pixel mean of the image. Sampling tables are the resize
/// plans (`window` 2 on both axes). Batch is one.
#[allow(clippy::too_many_arguments)]
pub fn wgpu_guided_upsample_dispatch(
    src: &DeviceTensor,
    coeff_a: &DeviceTensor,
    coeff_b: &DeviceTensor,
    indices: &DeviceTensor,
    weights: &DeviceTensor,
    fgr: &DeviceTensor,
    pha: &DeviceTensor,
    lo: f32,
    hi: f32,
) -> TractResult<()> {
    with_wgpu_queue(|q| {
        for t in [src, coeff_a, coeff_b, indices, weights, fgr, pha] {
            q.retain_tensor(t);
        }
        let dt = ShaderDtype::from_datum(src.datum_type())?;
        ensure!(
            coeff_a.datum_type() == src.datum_type() && coeff_b.datum_type() == src.datum_type()
        );
        let src_s = stride3(src)?;
        let a_s = stride3(coeff_a)?;
        let b_s = stride3(coeff_b)?;
        let f_s = stride3(fgr)?;
        let p_s = stride3(pha)?;
        let h_out = fgr.shape()[2] as u32;
        let w_out = fgr.shape()[3] as u32;
        if h_out == 0 || w_out == 0 {
            return Ok(());
        }
        let grid = [w_out.div_ceil(WG[0]), h_out.div_ceil(WG[1]), 1];
        ensure!(grid.iter().all(|g| *g <= 65535));
        let layout = LayoutKind::TailWrites { n: 7, writes: 2 };
        let pipeline = q.context().chain_pipeline(
            ("guided_upsample", dt),
            layout,
            EntryPoint::typed("guided_upsample", dt),
            || guided_upsample_module(dt),
        )?;
        let buffers = tvec![
            get_wgpu_buffer(src),
            get_wgpu_buffer(coeff_a),
            get_wgpu_buffer(coeff_b),
            get_wgpu_buffer(indices),
            get_wgpu_buffer(weights),
            get_wgpu_buffer(fgr),
            get_wgpu_buffer(pha),
        ];
        let bg = q.context().bind_group(layout, &buffers, q.uniform())?;
        let params = [
            element_offset(src, 0) as u32,
            element_offset(coeff_a, 0) as u32,
            element_offset(coeff_b, 0) as u32,
            element_offset(indices, 0) as u32,
            element_offset(weights, 0) as u32,
            element_offset(fgr, 0) as u32,
            element_offset(pha, 0) as u32,
            h_out,
            w_out,
            h_out * 2,
            src_s[0],
            src_s[1],
            src_s[2],
            a_s[0],
            a_s[1],
            a_s[2],
            b_s[0],
            b_s[1],
            b_s[2],
            f_s[0],
            f_s[1],
            f_s[2],
            p_s[1],
            p_s[2],
            lo.to_bits(),
            hi.to_bits(),
        ];
        let dyn_off = q.alloc_uniform(&pack_u32s(&params))?;
        q.dispatch_grid("guided_upsample", &pipeline, &bg, dyn_off, grid)
    })
}

fn stride3(t: &DeviceTensor) -> TractResult<[u32; 3]> {
    let s = t.strides();
    ensure!(s.len() >= 3);
    let s = &s[s.len() - 3..];
    ensure!(s.iter().all(|v| *v > 0), "guided upsample wants positive strides");
    Ok([s[0] as u32, s[1] as u32, s[2] as u32])
}

fn guided_upsample_module(dt: ShaderDtype) -> String {
    let t = dt.wgsl();
    let suf = dt.suffix();
    let [wx, wy, _wz] = WG;
    let mut s = preamble(dt);
    s.push_str(&format!(
        r#"
struct Params {{
    off_src: u32,
    off_a: u32,
    off_b: u32,
    off_idx: u32,
    off_wt: u32,
    off_fgr: u32,
    off_pha: u32,
    h_out: u32,
    w_out: u32,
    row_elems: u32,
    ss_c: u32, ss_h: u32, ss_w: u32,
    sa_c: u32, sa_h: u32, sa_w: u32,
    sb_c: u32, sb_h: u32, sb_w: u32,
    sf_c: u32, sf_h: u32, sf_w: u32,
    sp_h: u32, sp_w: u32,
    lo: u32,
    hi: u32,
}}

@group(0) @binding(0) var<storage, read> src: array<{t}>;
@group(0) @binding(1) var<storage, read> coeff_a: array<{t}>;
@group(0) @binding(2) var<storage, read> coeff_b: array<{t}>;
@group(0) @binding(3) var<storage, read> idx: array<i32>;
@group(0) @binding(4) var<storage, read> wt: array<f32>;
@group(0) @binding(5) var<storage, read_write> fgr: array<{t}>;
@group(0) @binding(6) var<storage, read_write> pha: array<{t}>;
@group(0) @binding(7) var<uniform> params: Params;

fn sample_a(c: u32, ih0: u32, ih1: u32, iw0: u32, iw1: u32, wh0: f32, wh1: f32, ww0: f32, ww1: f32) -> f32 {{
    let base = params.off_a + c * params.sa_c;
    let r0 = base + ih0 * params.sa_h;
    let r1 = base + ih1 * params.sa_h;
    return f32(coeff_a[r0 + iw0 * params.sa_w]) * wh0 * ww0 + f32(coeff_a[r0 + iw1 * params.sa_w]) * wh0 * ww1
        + f32(coeff_a[r1 + iw0 * params.sa_w]) * wh1 * ww0 + f32(coeff_a[r1 + iw1 * params.sa_w]) * wh1 * ww1;
}}
fn sample_b(c: u32, ih0: u32, ih1: u32, iw0: u32, iw1: u32, wh0: f32, wh1: f32, ww0: f32, ww1: f32) -> f32 {{
    let base = params.off_b + c * params.sb_c;
    let r0 = base + ih0 * params.sb_h;
    let r1 = base + ih1 * params.sb_h;
    return f32(coeff_b[r0 + iw0 * params.sb_w]) * wh0 * ww0 + f32(coeff_b[r0 + iw1 * params.sb_w]) * wh0 * ww1
        + f32(coeff_b[r1 + iw0 * params.sb_w]) * wh1 * ww0 + f32(coeff_b[r1 + iw1 * params.sb_w]) * wh1 * ww1;
}}

@compute @workgroup_size({wx}, {wy}, 1)
fn guided_upsample_{suf}(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
    let yo = wgid.y * {wy}u + lid.y;
    let xo = wgid.x * {wx}u + lid.x;
    if (yo >= params.h_out || xo >= params.w_out) {{ return; }}
    let ih0 = u32(idx[params.off_idx + yo * 2u]);
    let ih1 = u32(idx[params.off_idx + yo * 2u + 1u]);
    let wh0 = wt[params.off_wt + yo * 2u];
    let wh1 = wt[params.off_wt + yo * 2u + 1u];
    let iw0 = u32(idx[params.off_idx + params.row_elems + xo * 2u]);
    let iw1 = u32(idx[params.off_idx + params.row_elems + xo * 2u + 1u]);
    let ww0 = wt[params.off_wt + params.row_elems + xo * 2u];
    let ww1 = wt[params.off_wt + params.row_elems + xo * 2u + 1u];
    let r = f32(src[params.off_src + yo * params.ss_h + xo * params.ss_w]);
    let g = f32(src[params.off_src + params.ss_c + yo * params.ss_h + xo * params.ss_w]);
    let b = f32(src[params.off_src + 2u * params.ss_c + yo * params.ss_h + xo * params.ss_w]);
    let mean = (r + g + b) / 3.0;
    let pix = array<f32, 4>(r, g, b, mean);
    let lo = bitcast<f32>(params.lo);
    let hi = bitcast<f32>(params.hi);
    let at = yo * params.sf_h + xo * params.sf_w;
    for (var c = 0u; c < 3u; c++) {{
        let av = sample_a(c, ih0, ih1, iw0, iw1, wh0, wh1, ww0, ww1);
        let bv = sample_b(c, ih0, ih1, iw0, iw1, wh0, wh1, ww0, ww1);
        fgr[params.off_fgr + c * params.sf_c + at] = {t}(clamp(av * pix[c] + bv + pix[c], lo, hi));
    }}
    let av = sample_a(3u, ih0, ih1, iw0, iw1, wh0, wh1, ww0, ww1);
    let bv = sample_b(3u, ih0, ih1, iw0, iw1, wh0, wh1, ww0, ww1);
    pha[params.off_pha + yo * params.sp_h + xo * params.sp_w] = {t}(clamp(av * mean + bv, lo, hi));
}}
"#,
        t = t,
        suf = suf,
        wx = wx,
        wy = wy
    ));
    s
}
