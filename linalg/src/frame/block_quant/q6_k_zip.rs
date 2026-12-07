//! Q6_K panels interleaving `r` rows, for kernels that hold one row per vector lane.
//!
//! Per 256-value super-block, a panel stores the `r` f16 `d`, then for each of the sixteen
//! 16-value sub-blocks the `r` signed scales followed by 16 steps. A step holds the 6-bit level
//! of every row at one `k`: `r / 2` bytes of low nibbles in Q4_0's zipped order, then `r / 4`
//! bytes of high crumbs, row `row` in bits `2 * (row / (r / 4))` of byte `row % (r / 4)`. A row
//! takes 210 bytes per super-block, as in the native layout.
use super::ggml_k::QK_K;
use super::opaque::load_f16;
use super::q4_k_zip::{format, lanes};
use super::*;
use crate::mmm::PackedExoticFact;

pub(super) use super::q4_k_zip::is_zipped;

const NATIVE_BYTES: usize = 210;
const SUB: usize = 16;
const SUBS: usize = QK_K / SUB;

/// Bytes one row takes per super-block in a zipped panel.
pub(super) const ROW_BLOCK_BYTES: usize = 210;

/// Level of value `v` of a native Q6_K block, in `0..64`.
fn native_level(native: &[u8], v: usize) -> u8 {
    let (half, w) = (v / 128, v % 128);
    let (quarter, l) = (w / 32, w % 32);
    let ql = native[64 * half + l + 32 * (quarter % 2)];
    let low = if quarter < 2 { ql & 0xF } else { ql >> 4 };
    let high = (native[128 + 32 * half + l] >> (2 * quarter)) & 3;
    low | (high << 4)
}

fn sub_bytes(r: usize) -> usize {
    r + SUB * step_bytes(r)
}

fn step_bytes(r: usize) -> usize {
    r / 2 + r / 4
}

/// Packs `input`, rows of `k` values in native Q6_K blocks, into zipped panels of `r` rows.
pub(super) fn pack(
    input: &[u8],
    k: usize,
    r: usize,
    zip: usize,
    scales_at_end: bool,
) -> TractResult<EagerPackedInput> {
    ensure!(!scales_at_end, "zipped Q6_K panels store scales first");
    ensure!(
        zip > 0 && r % (2 * zip) == 0 && r % 4 == 0,
        "zipped Q6_K needs r a multiple of 2 * zip"
    );
    ensure!(k % QK_K == 0, "K {k} is not a multiple of Q6_K blocks");
    let blocks = k / QK_K;
    let row_bytes = blocks * NATIVE_BYTES;
    let m = if row_bytes == 0 {
        ensure!(input.is_empty());
        0
    } else {
        ensure!(input.len() % row_bytes == 0);
        input.len() / row_bytes
    };
    let panel_bytes = blocks * r * ROW_BLOCK_BYTES;
    let mut blob =
        unsafe { Blob::for_layout(Layout::from_size_align(panel_bytes * m.div_ceil(r), 128)?) };
    blob.fill(0);
    let lanes = lanes(r, zip);
    let crumb_bytes = r / 4;
    for (mn, native_row) in input.chunks_exact(row_bytes.max(1)).enumerate().take(m) {
        let (panel, row) = (mn / r, mn % r);
        let lane = lanes[row];
        for (b, native) in native_row.as_chunks::<NATIVE_BYTES>().0.iter().enumerate() {
            let out =
                &mut blob[panel * panel_bytes + b * r * ROW_BLOCK_BYTES..][..r * ROW_BLOCK_BYTES];
            out[2 * row..][..2].copy_from_slice(&native[208..210]);
            for s in 0..SUBS {
                let sub = &mut out[2 * r + s * sub_bytes(r)..][..sub_bytes(r)];
                sub[row] = native[192 + s];
                for l in 0..SUB {
                    let q = native_level(native, s * SUB + l);
                    let step = &mut sub[r + l * step_bytes(r)..][..step_bytes(r)];
                    step[lane / 2] |= if lane % 2 == 0 { q & 0xF } else { (q & 0xF) << 4 };
                    step[r / 2 + row % crumb_bytes] |= (q >> 4) << (2 * (row / crumb_bytes));
                }
            }
        }
    }
    Ok(EagerPackedInput {
        fact: PackedExoticFact {
            format: Box::new(PackedBlockQuantFormat::new(&Q6_K, r, zip, false)),
            mn: m.to_dim(),
            k,
        },
        packed: blob.into(),
        panel_bytes,
        mn: m,
    })
}

/// Value `l` of sub-block `s` of `row`, from one zipped super-block, as `dequant_q6_k`
/// computes it.
fn dequant_at(block: &[u8], r: usize, row: usize, lane: usize, s: usize, l: usize) -> f32 {
    let d = load_f16(&block[2 * row..]);
    let sub = &block[2 * r + s * sub_bytes(r)..];
    let step = &sub[r + l * step_bytes(r)..];
    let nibble = step[lane / 2];
    let low = if lane % 2 == 0 { nibble & 0xF } else { nibble >> 4 };
    let crumb_bytes = r / 4;
    let high = (step[r / 2 + row % crumb_bytes] >> (2 * (row / crumb_bytes))) & 3;
    let q = (low | (high << 4)) as i8 - 32;
    d * (sub[row] as i8) as f32 * q as f32
}

/// Dequantizes one zipped panel of `k` values into `out`, `[k, r]` row-minor.
fn dequant_panel<T>(
    panel: &[u8],
    k: usize,
    r: usize,
    zip: usize,
    out: &mut [T],
    conv: impl Fn(f32) -> T,
) {
    let lanes = lanes(r, zip);
    for (b, block) in panel.chunks_exact(r * ROW_BLOCK_BYTES).take(k / QK_K).enumerate() {
        for s in 0..SUBS {
            for l in 0..SUB {
                let at = (b * QK_K + s * SUB + l) * r;
                for (row, &lane) in lanes.iter().enumerate() {
                    out[at + row] = conv(dequant_at(block, r, row, lane, s, l));
                }
            }
        }
    }
}

/// # Safety
///
/// `scratch` must be valid for writes of `k * r` values of `target.dt`.
pub(super) unsafe fn extract_packed_panel(
    value: &EagerPackedInput,
    target: &PackedFormat,
    panel: usize,
    scratch: *mut u8,
) -> TractResult<()> {
    let pbqf = format(value)?;
    ensure!(pbqf.r == target.r);
    let (k, r) = (value.fact.k, pbqf.r);
    let src = &value.packed[panel * value.panel_bytes..][..value.panel_bytes];
    if target.dt == f32::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f32, k * r) };
        dequant_panel(src, k, r, pbqf.zip, out, |v| v);
    } else if target.dt == f16::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f16, k * r) };
        dequant_panel(src, k, r, pbqf.zip, out, f16::from_f32);
    } else {
        bail!("Q6_K panels extract to f32 or f16, not {:?}", target.dt);
    }
    Ok(())
}

fn extract_at_mn<T>(
    value: &EagerPackedInput,
    mn: usize,
    target: &mut [T],
    conv: impl Fn(f32) -> T,
) -> TractResult<()> {
    let pbqf = format(value)?;
    ensure!(value.fact.k == target.len());
    ensure!(mn < value.mn);
    let (r, row) = (pbqf.r, mn % pbqf.r);
    let lane = lanes(r, pbqf.zip)[row];
    let panel = &value.packed[mn / r * value.panel_bytes..][..value.panel_bytes];
    for (b, block) in panel.chunks_exact(r * ROW_BLOCK_BYTES).take(value.fact.k / QK_K).enumerate()
    {
        for s in 0..SUBS {
            for l in 0..SUB {
                target[b * QK_K + s * SUB + l] = conv(dequant_at(block, r, row, lane, s, l));
            }
        }
    }
    Ok(())
}

pub(super) fn extract_at_mn_f32(
    value: &EagerPackedInput,
    mn: usize,
    target: &mut [f32],
) -> TractResult<()> {
    extract_at_mn(value, mn, target, |v| v)
}

pub(super) fn extract_at_mn_f16(
    value: &EagerPackedInput,
    mn: usize,
    target: &mut [f16],
) -> TractResult<()> {
    extract_at_mn(value, mn, target, f16::from_f32)
}
