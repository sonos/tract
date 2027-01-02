use tract_data::internal::*;

use crate::WeightType;
use crate::frame::mmm::EagerPackedInput;
use crate::frame::mmm::MMMInputFormat;
use crate::frame::mmm::MMMInputValue;
use crate::frame::mmm::PackedExoticFact;
use crate::frame::mmm::PackedMatrixStorage;
use crate::pack::PackedI8K4;

/// Rows of a panel.
const ROWS: usize = 8;
/// Bytes of a block: 4 K of each row.
const BLOCK: usize = 4 * ROWS;
/// Bytes of a panel before the offsets of its blocks: a bias by row, and 4 numbers of groups.
const HEADER: usize = 4 * ROWS + 4 * 4;

/// Panels of 8 rows of i8 for VPMADDUBSW, which multiplies u8 by i8 and sums the products by pairs
/// in i16. The other operand, [`PackedI8K4`] of 8 columns, is made u8 by an offset of 128.
///
/// The blocks of a panel are not in the order of K, but by groups whose products can be summed in
/// i16 whatever the other operand is: groups of 3 blocks, of 2, single blocks, then turned ones,
/// where a pair of products may not even fit alone.
///
/// The products of a turned block are those of the magnitudes of its values by the i8 values of the
/// other operand, whose bits are flipped where the value is negative. A pair of these always fits,
/// from -128 * 256 to 127 * 256. As `!b == -b - 1`, they lack the magnitude of each negative value.
///
/// A panel holds:
/// * an i32 by row, to subtract from the sum of its products: 128 times its values that are not in
///   turned blocks, minus the magnitudes of the negative ones that are,
/// * 4 u32, the number of groups of each sort,
/// * a u32 by block, the offset in bytes of the block of the same K in a panel of the other operand,
/// * zeros up to a multiple of 32 bytes,
/// * the blocks.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedI8K4Maddubs;

impl PackedI8K4Maddubs {
    fn single_panel_len(&self, k: usize) -> usize {
        let blocks = k.div_ceil(4);
        (HEADER + blocks * 4).next_multiple_of(BLOCK) + blocks * BLOCK
    }

    fn pack_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        let (k, mn) = (t.shape()[k_axis], t.shape()[mn_axis]);
        ensure!(u32::try_from(k.next_multiple_of(4) * ROWS).is_ok(), "k is too large ({k})");
        let by_k = PackedI8K4::new(ROWS).pack_view(t, k_axis, mn_axis)?;
        let by_k = by_k.downcast_ref::<EagerPackedInput>().context("Expected eager panels")?;
        let panel_bytes = self.single_panel_len(k);
        let len = mn.div_ceil(ROWS) * panel_bytes;
        let mut blob = unsafe { Blob::new_for_size_and_align(len, BLOCK) };
        blob.as_bytes_mut().fill(0);
        for (ix, panel) in blob.as_bytes_mut().chunks_exact_mut(panel_bytes).enumerate() {
            group_blocks(&by_k.packed[ix * by_k.panel_bytes..][..by_k.panel_bytes], panel)?;
        }
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }
}

impl std::fmt::Display for PackedI8K4Maddubs {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "I8K4Maddubs[{ROWS}]")
    }
}

impl MMMInputFormat for PackedI8K4Maddubs {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }

    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        self.pack_view(t, k_axis, mn_axis)
    }

    fn precursor(&self) -> WeightType {
        WeightType::Plain(i8::datum_type())
    }

    fn r(&self) -> usize {
        ROWS
    }

    fn k_alignment(&self) -> usize {
        4
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        let blocks = k.divceil(4);
        let header = (blocks.clone() * 4 + HEADER).divceil(BLOCK);
        mn.divceil(ROWS) * (header + blocks) * BLOCK
    }

    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }

    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("no f32 extract")
    }
}

#[cfg(target_arch = "x86_64")]
fn group_blocks(blocks: &[u8], panel: &mut [u8]) -> TractResult<()> {
    ensure!(is_x86_feature_detected!("avx2"), "maddubs panels need AVX2");
    unsafe { avx2::group_blocks(blocks, panel) };
    Ok(())
}

#[cfg(not(target_arch = "x86_64"))]
fn group_blocks(_blocks: &[u8], _panel: &mut [u8]) -> TractResult<()> {
    bail!("maddubs panels need AVX2")
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::BLOCK;
    use super::HEADER;
    use super::ROWS;

    /// The most that the positive values of a pair, and the negative ones, can sum to over a group:
    /// 255 * 128 fits in an i16.
    const BOUND: i8 = 128u8 as i8;
    /// The most blocks in a group.
    const GROUP: usize = 3;
    /// How many groups wait at once for a block that fits them.
    const OPEN: usize = 8;

    /// A group that a block fitting it can still enter.
    #[derive(Clone, Copy)]
    struct Group {
        sums: __m256i,
        blocks: [u32; GROUP],
        len: usize,
    }

    /// Writes in `panel`, all zeros, the 8 rows that `blocks` holds in the order of K. A block
    /// enters the oldest of the open groups that it fits in.
    #[target_feature(enable = "avx2")]
    pub(super) fn group_blocks(blocks: &[u8], panel: &mut [u8]) {
        let mut sorts: [Vec<u32>; GROUP + 1] = Default::default();
        let mut open = [Group { sums: _mm256_setzero_si256(), blocks: [0; GROUP], len: 0 }; OPEN];
        let mut opened = 0;
        let mut biases = _mm256_setzero_si256();
        for (ix, block) in blocks.as_chunks::<BLOCK>().0.iter().enumerate() {
            let ix = ix as u32;
            let block = unsafe { _mm256_loadu_si256(block.as_ptr() as *const __m256i) };
            let (positives, negatives) = sum_pairs(block);
            let sums = _mm256_packus_epi16(positives, negatives);
            if !fits(sums) {
                let missing = _mm256_madd_epi16(negatives, _mm256_set1_epi16(1));
                biases = _mm256_sub_epi32(biases, missing);
                sorts[GROUP].push(ix);
                continue;
            }
            let pairs = _mm256_sub_epi16(positives, negatives);
            biases = _mm256_add_epi32(biases, _mm256_madd_epi16(pairs, _mm256_set1_epi16(128)));
            let with = |group: &Group| _mm256_adds_epu8(group.sums, sums);
            if let Some(i) = open[..opened].iter().position(|group| fits(with(group))) {
                let group = &mut open[i];
                group.sums = with(group);
                group.blocks[group.len] = ix;
                group.len += 1;
                if group.len == GROUP {
                    sorts[0].extend(group.blocks);
                    open[i..opened].rotate_left(1);
                    opened -= 1;
                }
                continue;
            }
            if opened == OPEN {
                sorts[GROUP - open[0].len].extend(&open[0].blocks[..open[0].len]);
                open.rotate_left(1);
                opened -= 1;
            }
            open[opened] = Group { sums, blocks: [ix, 0, 0], len: 1 };
            opened += 1;
        }
        for group in &open[..opened] {
            sorts[GROUP - group.len].extend(&group.blocks[..group.len]);
        }

        let (header, values) = panel.split_at_mut(panel.len() - blocks.len());
        let (header, offsets) = header.split_at_mut(HEADER);
        let (bias_bytes, counts) = header.split_at_mut(4 * ROWS);
        unsafe { _mm256_storeu_si256(bias_bytes.as_mut_ptr() as *mut __m256i, biases) };
        let lens = [3, 2, 1, 1];
        for ((count, sort), len) in counts.as_chunks_mut().0.iter_mut().zip(&sorts).zip(lens) {
            *count = ((sort.len() / len) as u32).to_ne_bytes();
        }
        let slots = values.as_chunks_mut::<BLOCK>().0.iter_mut().zip(offsets.as_chunks_mut().0);
        for (ix, (value, offset)) in sorts.iter().flatten().zip(slots) {
            value.copy_from_slice(&blocks[*ix as usize * BLOCK..][..BLOCK]);
            *offset = (*ix * BLOCK as u32).to_ne_bytes();
        }
    }

    /// For each pair of values, the sum of the positive ones, and that of the magnitudes of the
    /// negative ones.
    #[target_feature(enable = "avx2")]
    fn sum_pairs(block: __m256i) -> (__m256i, __m256i) {
        let (zero, ones) = (_mm256_setzero_si256(), _mm256_set1_epi8(1));
        let negatives = _mm256_abs_epi8(_mm256_min_epi8(block, zero));
        (
            _mm256_maddubs_epi16(_mm256_max_epi8(block, zero), ones),
            _mm256_maddubs_epi16(negatives, ones),
        )
    }

    /// Whether these u8 are all within [`BOUND`].
    #[target_feature(enable = "avx2")]
    fn fits(sums: __m256i) -> bool {
        let over = _mm256_subs_epu8(sums, _mm256_set1_epi8(BOUND));
        _mm256_testz_si256(over, over) == 1
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Checks a panel against the blocks it was made from. Returns the number of groups of each
    /// sort.
    fn group(blocks: &[[i8; BLOCK]]) -> TractResult<[u32; 4]> {
        let source: Vec<u8> = blocks.as_flattened().iter().map(|value| *value as u8).collect();
        let mut panel = vec![0; PackedI8K4Maddubs.single_panel_len(blocks.len() * 4)];
        group_blocks(&source, &mut panel)?;
        let (header, values) = panel.split_at(panel.len() - source.len());
        assert_eq!(header.len() % BLOCK, 0);
        let words: Vec<u32> =
            header.as_chunks().0.iter().map(|word| u32::from_ne_bytes(*word)).collect();
        let counts: [u32; 4] = words[ROWS..][..4].try_into()?;
        let mut left = values.as_chunks::<BLOCK>().0.iter().zip(&words[ROWS + 4..]);
        let mut seen = vec![false; blocks.len()];
        let mut biases = [0i32; ROWS];
        for (sort, len) in [3, 2, 1, 1].into_iter().enumerate() {
            let turned = sort == 3;
            for _ in 0..counts[sort] {
                let mut extremes = [[0i32; 2]; ROWS * 2];
                for (value, offset) in left.by_ref().take(len) {
                    let ix = *offset as usize / BLOCK;
                    assert!(!std::mem::replace(&mut seen[ix], true));
                    assert_eq!(value, &source[ix * BLOCK..][..BLOCK]);
                    for (i, value) in blocks[ix].iter().map(|value| *value as i32).enumerate() {
                        let ends = if turned {
                            biases[i / 4] += value.min(0);
                            [value.abs() * -128, value.abs() * 127]
                        } else {
                            biases[i / 4] += value * 128;
                            [value.min(0) * 255, value.max(0) * 255]
                        };
                        extremes[i / 2][0] += ends[0];
                        extremes[i / 2][1] += ends[1];
                    }
                }
                assert!(extremes.iter().flatten().all(|sum| i16::try_from(*sum).is_ok()));
            }
        }
        assert!(seen.iter().all(|seen| *seen));
        assert!(biases.iter().zip(&words).all(|(bias, word)| *bias as u32 == *word));
        Ok(counts)
    }

    #[test]
    fn values_of_all_magnitudes() -> TractResult<()> {
        if !is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let mut state = 1u32;
        for bits in 0..8 {
            for len in [1, 2, 3, 4, 17, 500] {
                let mut blocks = vec![[0i8; BLOCK]; len];
                for value in blocks.as_flattened_mut() {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *value = (state >> 24) as i8 >> bits;
                }
                group(&blocks)?;
            }
        }
        Ok(())
    }

    #[test]
    fn blocks_at_the_bound() -> TractResult<()> {
        if !is_x86_feature_detected!("avx2") {
            return Ok(());
        }
        let groups = |rows: &[[i8; 4]]| {
            let mut blocks = vec![[0i8; BLOCK]; rows.len()];
            for (block, row) in blocks.iter_mut().zip(rows) {
                block[BLOCK - 8..][..4].copy_from_slice(row);
            }
            group(&blocks)
        };
        assert_eq!(groups(&[[0; 4]; 7])?, [2, 0, 1, 0]);
        assert_eq!(groups(&[[0; 4]; 8])?, [2, 1, 0, 0]);
        assert_eq!(groups(&[[-128; 4]])?, [0, 0, 0, 1]);
        assert_eq!(groups(&[[127, 1, 0, 0]])?, [0, 0, 1, 0]);
        assert_eq!(groups(&[[127, 2, 0, 0]])?, [0, 0, 0, 1]);
        assert_eq!(groups(&[[0, 0, -128, 127]])?, [0, 0, 1, 0]);
        assert_eq!(groups(&[[0, 0, -128, -1]])?, [0, 0, 0, 1]);
        assert_eq!(groups(&[[64, -64, 0, 0], [64, -64, 0, 0]])?, [0, 1, 0, 0]);
        assert_eq!(groups(&[[64, -64, 0, 0], [64, -65, 0, 0]])?, [0, 0, 2, 0]);
        assert_eq!(groups(&[[64, 0, 0, 0], [0, 0, 65, 0]])?, [0, 1, 0, 0]);
        assert_eq!(groups(&[[100, 0, 0, 0], [127, 9, 0, 0], [28, 0, 0, 0]])?, [0, 1, 0, 1]);
        Ok(())
    }

    #[test]
    fn the_size_of_symbolic_panels_is_that_of_the_packed_ones() -> TractResult<()> {
        for (k, mn) in [(1usize, 1usize), (4, 8), (17, 9), (20, 30), (384, 24)] {
            let expected = mn.div_ceil(ROWS) * PackedI8K4Maddubs.single_panel_len(k);
            assert_eq!(PackedI8K4Maddubs.mem_size(k.to_dim(), mn.to_dim()), expected.to_dim());
        }
        Ok(())
    }
}
