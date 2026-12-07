//! Q4_K panels interleaving `r` rows, for kernels that hold one row per vector lane.
//!
//! Per 256-value super-block, a panel stores the `r` f16 `d`, the `r` f16 `dmin`, then for
//! each of the eight 32-value sub-blocks the `r` scales and `r` mins as plain bytes followed
//! by 32 steps of `r / 2` bytes. Each step holds the level of every row at one `k`, two rows
//! per byte in Q4_0's zipped order. A row takes 148 bytes per super-block instead of 144: the
//! 6-bit scales and mins are unpacked once here rather than in every kernel call.
use super::ggml_k::{QK_K, scale_min_k4};
use super::opaque::load_f16;
use super::q4_0::zipped_order;
use super::*;
use crate::mmm::PackedExoticFact;

const NATIVE_BYTES: usize = 144;
const SUB: usize = 32;
const SUBS: usize = QK_K / SUB;

/// Bytes one row takes per super-block in a zipped panel.
pub(super) const ROW_BLOCK_BYTES: usize = 148;

pub(super) fn lanes(r: usize, zip: usize) -> Vec<usize> {
    let order = zipped_order(r, zip);
    (0..r).map(|row| order.iter().position(|&o| o == row).unwrap()).collect()
}

pub(super) fn is_zipped(value: &EagerPackedInput) -> bool {
    value.fact.format.downcast_ref::<PackedBlockQuantFormat>().is_some_and(|f| f.zip != 0)
}

/// Packs `input`, rows of `k` values in native Q4_K blocks, into zipped panels of `r` rows.
pub(super) fn pack(
    input: &[u8],
    k: usize,
    r: usize,
    zip: usize,
    scales_at_end: bool,
) -> TractResult<EagerPackedInput> {
    ensure!(!scales_at_end, "zipped Q4_K panels store scales first");
    ensure!(zip > 0 && r % (2 * zip) == 0, "zipped Q4_K needs r a multiple of 2 * zip");
    ensure!(k % QK_K == 0, "K {k} is not a multiple of Q4_K blocks");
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
    for (mn, native_row) in input.chunks_exact(row_bytes.max(1)).enumerate().take(m) {
        let (panel, row) = (mn / r, mn % r);
        let lane = lanes[row];
        for (b, native) in native_row.as_chunks::<NATIVE_BYTES>().0.iter().enumerate() {
            let out =
                &mut blob[panel * panel_bytes + b * r * ROW_BLOCK_BYTES..][..r * ROW_BLOCK_BYTES];
            out[2 * row..][..2].copy_from_slice(&native[0..2]);
            out[2 * r + 2 * row..][..2].copy_from_slice(&native[2..4]);
            for s in 0..SUBS {
                let sub = &mut out[4 * r + s * 18 * r..][..18 * r];
                (sub[row], sub[r + row]) = scale_min_k4(&native[4..16], s);
                for l in 0..SUB {
                    let byte = native[16 + (s / 2) * SUB + l];
                    let q = if s % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    sub[2 * r + l * (r / 2) + lane / 2] |= if lane % 2 == 0 { q } else { q << 4 };
                }
            }
        }
    }
    Ok(EagerPackedInput {
        fact: PackedExoticFact {
            format: Box::new(PackedBlockQuantFormat::new(&Q4_K, r, zip, false)),
            mn: m.to_dim(),
            k,
        },
        packed: blob.into(),
        panel_bytes,
        mn: m,
    })
}

/// Value `l` of sub-block `s` of `row`, from one zipped super-block, as `dequant_q4_k`
/// computes it.
fn dequant_at(block: &[u8], r: usize, row: usize, lane: usize, s: usize, l: usize) -> f32 {
    let d = load_f16(&block[2 * row..]);
    let dmin = load_f16(&block[2 * r + 2 * row..]);
    let sub = &block[4 * r + s * 18 * r..];
    let byte = sub[2 * r + l * (r / 2) + lane / 2];
    let q = if lane % 2 == 0 { byte & 0xF } else { byte >> 4 };
    d * sub[row] as f32 * q as f32 - dmin * sub[r + row] as f32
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

pub(super) fn format(value: &EagerPackedInput) -> TractResult<&PackedBlockQuantFormat> {
    value
        .fact
        .format
        .downcast_ref::<PackedBlockQuantFormat>()
        .context("expected a PackedBlockQuantFormat")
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
        bail!("Q4_K panels extract to f32 or f16, not {:?}", target.dt);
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
