//! Q8_0 panels interleaving `r` rows, for kernels that hold one row per vector lane.
//!
//! Per 32-value block, a panel stores the `r` f16 `d`, then 32 steps of `r` signed bytes, the
//! values of every row at one `k` in row order. Bytes need no nibble pairing, so `zip` only
//! selects this layout and must be 1. A row takes 34 bytes per block, as in the native layout.
use super::opaque::load_f16;
use super::q4_k_zip::format;
use super::*;
use crate::mmm::PackedExoticFact;

pub(super) use super::q4_k_zip::is_zipped;

const QK: usize = 32;

/// Bytes one row takes per block in a zipped panel.
pub(super) const ROW_BLOCK_BYTES: usize = 34;

/// Packs `input`, rows of `k` values in native Q8_0 blocks, into zipped panels of `r` rows.
pub(super) fn pack(
    input: &[u8],
    k: usize,
    r: usize,
    zip: usize,
    scales_at_end: bool,
) -> TractResult<EagerPackedInput> {
    ensure!(!scales_at_end, "zipped Q8_0 panels store scales first");
    ensure!(zip == 1, "zipped Q8_0 panels keep rows in order, zip must be 1");
    ensure!(k % QK == 0, "K {k} is not a multiple of Q8_0 blocks");
    let blocks = k / QK;
    let row_bytes = blocks * ROW_BLOCK_BYTES;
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
    for (mn, native_row) in input.chunks_exact(row_bytes.max(1)).enumerate().take(m) {
        let (panel, row) = (mn / r, mn % r);
        for (b, native) in native_row.as_chunks::<ROW_BLOCK_BYTES>().0.iter().enumerate() {
            let out =
                &mut blob[panel * panel_bytes + b * r * ROW_BLOCK_BYTES..][..r * ROW_BLOCK_BYTES];
            out[2 * row..][..2].copy_from_slice(&native[..2]);
            for (l, &q) in native[2..].iter().enumerate() {
                out[2 * r + l * r + row] = q;
            }
        }
    }
    Ok(EagerPackedInput {
        fact: PackedExoticFact {
            format: Box::new(PackedBlockQuantFormat::new(&Q8_0, r, zip, false)),
            mn: m.to_dim(),
            k,
        },
        packed: blob.into(),
        panel_bytes,
        mn: m,
    })
}

/// Value `l` of `row`, from one zipped block, as `dequant_q8_0` computes it.
fn dequant_at(block: &[u8], r: usize, row: usize, l: usize) -> f32 {
    (block[2 * r + l * r + row] as i8) as f32 * load_f16(&block[2 * row..])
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
    let values = src.chunks_exact(r * ROW_BLOCK_BYTES).take(k / QK).flat_map(|block| {
        (0..QK).flat_map(move |l| (0..r).map(move |row| dequant_at(block, r, row, l)))
    });
    if target.dt == f32::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f32, k * r) };
        out.iter_mut().zip(values).for_each(|(o, v)| *o = v);
    } else if target.dt == f16::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f16, k * r) };
        out.iter_mut().zip(values).for_each(|(o, v)| *o = f16::from_f32(v));
    } else {
        bail!("Q8_0 panels extract to f32 or f16, not {:?}", target.dt);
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
    let panel = &value.packed[mn / r * value.panel_bytes..][..value.panel_bytes];
    for (b, block) in panel.chunks_exact(r * ROW_BLOCK_BYTES).take(value.fact.k / QK).enumerate() {
        for l in 0..QK {
            target[b * QK + l] = conv(dequant_at(block, r, row, l));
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
