//! Packing for block-quant formats whose bytes stay in ggml block order.
//!
//! A packed panel is `r` consecutive rows of native blocks, so the packed blob is the
//! row-major input followed by zeroed padding rows. Extraction dequantizes a panel
//! into the `[k, r]` layout the f32 and f16 matmul kernels consume.
use super::*;
use crate::mmm::{MatMatMul, PackedExoticFact, PanelExtractKernel, PanelExtractor};

pub(super) fn store_f16(dst: &mut [u8], v: f32) {
    dst[..2].copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
}

pub(super) fn load_f16(src: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32()
}

fn row_bytes(bq: &dyn BlockQuant, k: usize) -> usize {
    k / bq.block_len() * bq.block_bytes()
}

/// The block-quant formats packed in ggml block order by this module.
pub fn ggml_formats() -> [&'static dyn BlockQuant; 5] {
    [&Q8_0, &Q4_K, &Q5_K, &Q6_K, &IQ2_S]
}

/// One portable extractor per ggml format onto every packing a native f32 or f16 kernel in
/// `kernels` takes in its own compute type, so any arch tile can run ggml weights. Generic
/// kernels are skipped: they consume the ggml panels directly. A pair already served by one of
/// the `declared` extractors is skipped too, so a dedicated routine for a format and a tile
/// always takes precedence over the portable one.
pub fn ggml_extractors(
    kernels: &[Box<dyn MatMatMul>],
    declared: &[PanelExtractor],
) -> Vec<PanelExtractor> {
    let targets = kernels
        .iter()
        .filter(|k| k.arch().is_some())
        .filter(|k| {
            k.internal_type() == f32::datum_type() || k.internal_type() == f16::datum_type()
        })
        .flat_map(|k| {
            k.packings()
                .iter()
                .filter_map(|(a, _)| a.downcast_ref::<PackedFormat>())
                .filter(move |a| a.dt == k.internal_type())
        })
        .unique();
    targets
        .cartesian_product(ggml_formats())
        .filter(|(to, bq)| {
            !declared.iter().any(|pe| {
                pe.to == **to && pe.from.precursor() == WeightType::BlockQuant(clone_box(*bq))
            })
        })
        .map(|(to, bq)| PanelExtractor {
            name: format!("{bq}_to_{to:?}"),
            from: Box::new(PackedBlockQuantFormat::new(bq, to.r, 0, false)),
            to: to.clone(),
            kernel: PanelExtractKernel::BlockQuant,
            built: true,
            isa: crate::isa::IsaReq::ANY,
        })
        .collect()
}

/// Packs `input`, rows of `k` values in `bq` blocks, into panels of `r` rows.
pub(super) fn pack(
    bq: &dyn BlockQuant,
    input: &[u8],
    k: usize,
    r: usize,
    zip: usize,
    scales_at_end: bool,
) -> TractResult<EagerPackedInput> {
    ensure!(zip == 0, "{bq} packing does not interleave rows");
    ensure!(k % bq.block_len() == 0, "K {k} is not a multiple of {bq} blocks");
    let row_bytes = row_bytes(bq, k);
    let m = if row_bytes == 0 {
        ensure!(input.is_empty());
        0
    } else {
        ensure!(input.len() % row_bytes == 0);
        input.len() / row_bytes
    };
    let panel_bytes = row_bytes * r;
    let mut blob =
        unsafe { Blob::for_layout(Layout::from_size_align(panel_bytes * m.div_ceil(r), 128)?) };
    blob[..input.len()].copy_from_slice(input);
    blob[input.len()..].fill(0);
    Ok(EagerPackedInput {
        fact: PackedExoticFact {
            format: Box::new(PackedBlockQuantFormat::new(bq, r, zip, scales_at_end)),
            mn: m.to_dim(),
            k,
        },
        packed: blob.into(),
        panel_bytes,
        mn: m,
    })
}

/// Dequantizes `panel` of `value` into `scratch`, a `[k, r]` buffer of `target.dt`.
///
/// # Safety
///
/// `scratch` must be valid for writes of `k * r` values of `target.dt`.
pub(super) unsafe fn extract_packed_panel(
    bq: &dyn BlockQuant,
    value: &EagerPackedInput,
    target: &PackedFormat,
    panel: usize,
    scratch: *mut u8,
) -> TractResult<()> {
    let pbqf = value
        .fact
        .format
        .downcast_ref::<PackedBlockQuantFormat>()
        .context("expected a PackedBlockQuantFormat")?;
    ensure!(pbqf.r == target.r);
    ensure!(*pbqf.bq == *bq);
    let (k, r) = (value.fact.k, pbqf.r);
    let src = &value.packed[panel * value.panel_bytes..][..value.panel_bytes];
    if target.dt == f32::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f32, k * r) };
        dequant_panel(bq, src, r, out, |q, b| bq.dequant_block_f32(q, b));
    } else if target.dt == f16::datum_type() {
        let out = unsafe { std::slice::from_raw_parts_mut(scratch as *mut f16, k * r) };
        dequant_panel(bq, src, r, out, |q, b| bq.dequant_block_f16(q, b));
    } else {
        bail!("{bq} panels extract to f32 or f16, not {:?}", target.dt);
    }
    Ok(())
}

fn dequant_panel<T: Copy + Zero>(
    bq: &dyn BlockQuant,
    panel: &[u8],
    r: usize,
    out: &mut [T],
    dequant_block: impl Fn(&[u8], &mut [T]),
) {
    const ROWS: usize = 16;
    let (bl, bb) = (bq.block_len(), bq.block_bytes());
    let row_bytes = panel.len() / r;
    let mut tile = vec![T::zero(); ROWS * bl];
    for (b, out) in out.chunks_exact_mut(bl * r).enumerate() {
        for row0 in (0..r).step_by(ROWS) {
            let rows = ROWS.min(r - row0);
            for (row, block) in tile.chunks_exact_mut(bl).take(rows).enumerate() {
                dequant_block(&panel[(row0 + row) * row_bytes + b * bb..][..bb], block);
            }
            for (i, out) in out.chunks_exact_mut(r).enumerate() {
                for (row, v) in out[row0..][..rows].iter_mut().enumerate() {
                    *v = tile[row * bl + i];
                }
            }
        }
    }
}

fn packed_row<'a>(
    bq: &dyn BlockQuant,
    value: &'a EagerPackedInput,
    mn: usize,
    k: usize,
) -> TractResult<&'a [u8]> {
    ensure!(value.fact.k == k);
    ensure!(mn < value.mn);
    let row_bytes = row_bytes(bq, k);
    Ok(&value.packed[mn * row_bytes..][..row_bytes])
}

/// Dequantizes row `mn` of `value` into `target`, which holds `k` values.
pub(super) fn extract_at_mn_f32(
    bq: &dyn BlockQuant,
    value: &EagerPackedInput,
    mn: usize,
    target: &mut [f32],
) -> TractResult<()> {
    let row = packed_row(bq, value, mn, target.len())?;
    for (q, block) in
        row.chunks_exact(bq.block_bytes()).zip(target.chunks_exact_mut(bq.block_len()))
    {
        bq.dequant_block_f32(q, block);
    }
    Ok(())
}

/// Dequantizes row `mn` of `value` into `target`, which holds `k` values.
pub(super) fn extract_at_mn_f16(
    bq: &dyn BlockQuant,
    value: &EagerPackedInput,
    mn: usize,
    target: &mut [f16],
) -> TractResult<()> {
    let row = packed_row(bq, value, mn, target.len())?;
    for (q, block) in
        row.chunks_exact(bq.block_bytes()).zip(target.chunks_exact_mut(bq.block_len()))
    {
        bq.dequant_block_f16(q, block);
    }
    Ok(())
}

/// Implements [`BlockQuant`] for a ggml block of `$len` values in `$bytes` bytes.
///
/// `$quant` and `$dequant` are the f32 reference routines, `fn(&[f32], &mut [u8])` and
/// `fn(&[u8], &mut [f32])`. f16 goes through f32, and packing keeps the ggml bytes. With
/// `zipped = module`, packings with a nonzero `zip` use that module's interleaved layout
/// instead: its `pack`, `extract_packed_panel`, `extract_at_mn_f16` / `_f32`, `is_zipped`
/// and `ROW_BLOCK_BYTES`.
macro_rules! impl_opaque_block_quant {
    ($ty:ty, $name:literal, $len:expr, $bytes:expr, $quant:path, $dequant:path $(, zipped = $zipped:path)?) => {
        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str($name)
            }
        }

        impl BlockQuant for $ty {
            fn block_len(&self) -> usize {
                $len
            }

            fn block_bytes(&self) -> usize {
                $bytes
            }

            $(
                fn packed_block_bytes(&self, zip: usize) -> usize {
                    use $zipped as zipped;
                    if zip != 0 { zipped::ROW_BLOCK_BYTES } else { $bytes }
                }
            )?

            fn quant_block_f32(&self, block: &[f32], quant: &mut [u8]) {
                assert_eq!(block.len(), $len);
                assert_eq!(quant.len(), $bytes);
                $quant(block, quant);
            }

            fn quant_block_f16(&self, block: &[f16], quant: &mut [u8]) {
                let mut tmp = [0f32; $len];
                for (dst, src) in tmp.iter_mut().zip(block) {
                    *dst = src.to_f32();
                }
                self.quant_block_f32(&tmp, quant);
            }

            fn dequant_block_f32(&self, quant: &[u8], block: &mut [f32]) {
                assert_eq!(block.len(), $len);
                assert_eq!(quant.len(), $bytes);
                $dequant(quant, block);
            }

            fn dequant_block_f16(&self, quant: &[u8], block: &mut [f16]) {
                let mut tmp = [0f32; $len];
                self.dequant_block_f32(quant, &mut tmp);
                for (dst, src) in block.iter_mut().zip(tmp) {
                    *dst = f16::from_f32(src);
                }
            }

            fn pack(
                &self,
                input: &[u8],
                k: usize,
                r: usize,
                zip: usize,
                scales_at_end: bool,
            ) -> TractResult<EagerPackedInput> {
                $(
                    use $zipped as zipped;
                    if zip != 0 {
                        return zipped::pack(input, k, r, zip, scales_at_end);
                    }
                )?
                super::opaque::pack(self, input, k, r, zip, scales_at_end)
            }

            unsafe fn extract_packed_panel(
                &self,
                value: &EagerPackedInput,
                target: &PackedFormat,
                panel: usize,
                scratch: *mut u8,
            ) -> TractResult<()> {
                $(
                    use $zipped as zipped;
                    if zipped::is_zipped(value) {
                        return unsafe { zipped::extract_packed_panel(value, target, panel, scratch) };
                    }
                )?
                unsafe { super::opaque::extract_packed_panel(self, value, target, panel, scratch) }
            }

            fn extract_at_mn_f16(
                &self,
                value: &EagerPackedInput,
                mn: usize,
                target: &mut [f16],
            ) -> TractResult<()> {
                $(
                    use $zipped as zipped;
                    if zipped::is_zipped(value) {
                        return zipped::extract_at_mn_f16(value, mn, target);
                    }
                )?
                super::opaque::extract_at_mn_f16(self, value, mn, target)
            }

            fn extract_at_mn_f32(
                &self,
                value: &EagerPackedInput,
                mn: usize,
                target: &mut [f32],
            ) -> TractResult<()> {
                $(
                    use $zipped as zipped;
                    if zipped::is_zipped(value) {
                        return zipped::extract_at_mn_f32(value, mn, target);
                    }
                )?
                super::opaque::extract_at_mn_f32(self, value, mn, target)
            }
        }
    };
}
pub(super) use impl_opaque_block_quant;

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_then_extract(bq: &dyn BlockQuant) -> TractResult<()> {
        pack_then_extract_with(bq, 5, 4, 0)
    }

    fn pack_then_extract_with(
        bq: &dyn BlockQuant,
        m: usize,
        r: usize,
        zip: usize,
    ) -> TractResult<()> {
        let k = 2 * bq.block_len();
        let input: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 41) as f32 - 20.0) / 8.0).collect();
        let quant = bq.quant_f32(&input)?;
        let reference = bq.dequant_f32(&quant)?.into_shape(&[m, k])?;
        let packed = bq.pack(&quant, k, r, zip, false)?;
        assert_eq!(packed.panel_bytes, k / bq.block_len() * r * bq.packed_block_bytes(zip));
        let f32_packer = PackedFormat::new(f32::datum_type(), r, 128);
        let f32_packed = f32_packer.pack_tensor(&reference, 1, 0)?;
        for panel in 0..f32_packed.panels_count() {
            let mut extracted = vec![0f32; k * r];
            unsafe {
                bq.extract_packed_panel(&packed, &f32_packer, panel, extracted.as_mut_ptr() as _)?;
                let expected = f32_packed.panel_bytes(panel, None)? as *const f32;
                assert_eq!(extracted, std::slice::from_raw_parts(expected, k * r));
            }
        }
        let reference = reference.try_as_plain_ram()?;
        let reference = reference.as_slice::<f32>()?;
        for mn in 0..m {
            let expected = &reference[mn * k..][..k];
            let mut row = vec![0f32; k];
            bq.extract_at_mn_f32(&packed, mn, &mut row)?;
            assert_eq!(row, expected);
            let mut row = vec![f16::zero(); k];
            bq.extract_at_mn_f16(&packed, mn, &mut row)?;
            assert!(row.iter().zip(expected).all(|(a, b)| *a == f16::from_f32(*b)));
        }
        Ok(())
    }

    #[test]
    fn iq2_s_pack_then_extract() -> TractResult<()> {
        pack_then_extract(&IQ2_S)
    }

    #[test]
    fn q4_k_zipped_pack_then_extract() -> TractResult<()> {
        pack_then_extract_with(&Q4_K, 37, 32, 16)
    }

    #[test]
    fn q6_k_zipped_pack_then_extract() -> TractResult<()> {
        pack_then_extract_with(&Q6_K, 37, 32, 16)
    }

    #[test]
    fn q5_k_zipped_pack_then_extract() -> TractResult<()> {
        pack_then_extract_with(&Q5_K, 37, 32, 16)
    }

    #[test]
    fn q8_0_pack_then_extract() -> TractResult<()> {
        pack_then_extract(&Q8_0)
    }

    #[test]
    fn q8_0_zipped_pack_then_extract() -> TractResult<()> {
        pack_then_extract_with(&Q8_0, 37, 32, 1)
    }

    #[test]
    fn q4_k_pack_then_extract() -> TractResult<()> {
        pack_then_extract(&Q4_K)
    }

    #[test]
    fn q5_k_pack_then_extract() -> TractResult<()> {
        pack_then_extract(&Q5_K)
    }

    #[test]
    fn q6_k_pack_then_extract() -> TractResult<()> {
        pack_then_extract(&Q6_K)
    }

    #[test]
    fn native_ggml_extractors() -> TractResult<()> {
        use crate::frame::mmm::panel_extract::test::test_packing;
        let extractors = ggml_extractors(crate::mmm::MmmDispatch::native().runnable(), &[]);
        for pe in &extractors {
            for (blocks, panels) in [(0, 1), (1, 0), (1, 1), (2, 1), (1, 2), (2, 2)] {
                test_packing(pe, blocks, panels).with_context(|| format!("{pe}"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn declared_extractor_shadows_portable_one() {
        unsafe fn dedicated(_: *const u8, _: *mut u8, _: usize) {}
        let kernels = crate::mmm::MmmDispatch::native().runnable();
        let portable = ggml_extractors(kernels, &[]);
        let Some(shadowed) = portable.first() else { return };
        let declared = PanelExtractor {
            name: "dedicated".into(),
            from: Box::new(PackedBlockQuantFormat::new(&Q8_0, shadowed.to.r, 16, true)),
            to: shadowed.to.clone(),
            kernel: PanelExtractKernel::Native(dedicated),
            built: true,
            isa: crate::isa::IsaReq::ANY,
        };
        let kept = ggml_extractors(kernels, &[declared]);
        assert_eq!(kept.len(), portable.len() - 1);
        assert!(!kept.iter().any(|pe| pe == shadowed));
    }
}
