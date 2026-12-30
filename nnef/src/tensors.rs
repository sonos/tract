use std::io::{Read, Write};
use std::path::PathBuf;

use byteorder::{LE, ReadBytesExt, WriteBytesExt};
use tract_core::internal::*;
use tract_core::tract_linalg::block_quant::Q8_1;
use tract_linalg::block_quant::{
    BlockQuant, BlockQuantStorage, IQ2_S, Q2_0_T, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0,
};

const TRACT_ITEM_TYPE_VENDOR: u16 = ((b'T' as u16) << 8u16) | b'R' as u16;
const TRACT_ITEM_TYPE_BF16: u16 = 0x0100;

#[repr(C)]
#[derive(Debug)]
struct Header {
    magic: [u8; 2],
    version_maj: u8,
    version_min: u8,
    data_size_bytes: u32,
    rank: u32,
    dims: [u32; 8],
    bits_per_item: u32,
    item_type: u16,
    item_type_vendor: u16,
    item_type_params_deprecated: [u8; 32],
    padding: [u32; 11],
}

impl Default for Header {
    fn default() -> Self {
        let mut header: Header = unsafe { std::mem::zeroed() };
        header.magic = [0x4e, 0xef];
        header.version_maj = 1;
        header.version_min = 0;
        header
    }
}

impl Header {
    pub fn write(&self, w: &mut impl Write) -> TractResult<()> {
        let slice = unsafe { std::mem::transmute::<&Header, &[u8; 128]>(self) };
        w.write_all(slice)?;
        Ok(())
    }

    pub fn read(reader: &mut impl Read) -> TractResult<Header> {
        let mut header: Header = unsafe { std::mem::zeroed() };
        reader.read_exact(unsafe {
            std::mem::transmute::<&mut Header, &mut [u8; 128]>(&mut header)
        })?;
        if header.magic != [0x4e, 0xef] {
            bail!("Wrong magic number");
        };
        if header.version_maj != 1 && header.version_min != 0 {
            bail!("Wrong version number");
        }
        if header.rank > 8 {
            bail!("Wrong tensor rank {}", header.rank);
        }
        Ok(header)
    }
}

/// The shape of the tensor a file's header describes, checked against its payload size.
fn header_shape(header: &Header) -> TractResult<TVec<usize>> {
    let shape: TVec<usize> = header.dims[0..header.rank as usize].iter().map(|d| *d as _).collect();
    let Some(len) = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
        bail!("Tensor shape product overflows usize: {:?}", shape);
    };

    if header.item_type == 5 {
        let expected_bit_size = len.checked_mul(header.bits_per_item as usize);
        let real_bit_size = header.data_size_bytes as usize * 8;
        if expected_bit_size
            .is_none_or(|e| !(real_bit_size.saturating_sub(8) <= e && e <= real_bit_size))
        {
            bail!(
                "Shape and len mismatch: shape:{:?}, bits_per_item:{}, bytes:{} ",
                shape,
                header.bits_per_item,
                header.data_size_bytes
            );
        }
    } else if header.bits_per_item != u32::MAX
        && len.checked_mul(header.bits_per_item as usize / 8)
            != Some(header.data_size_bytes as usize)
    {
        bail!(
            "Shape and len mismatch: shape:{:?}, bits_per_item:{}, bytes:{} ",
            shape,
            header.bits_per_item,
            header.data_size_bytes
        );
    }
    if header.item_type_vendor != 0 && header.item_type_vendor != TRACT_ITEM_TYPE_VENDOR {
        bail!("Unknownn item type vendor {}", header.item_type_vendor);
    }
    Ok(shape)
}

/// The datum type of the payload a header describes, or None for a block-quantized one.
fn header_dt(header: &Header) -> TractResult<Option<DatumType>> {
    // last checked with spec 1.0.5: https://registry.khronos.org/NNEF/specs/1.0/nnef-1.0.5.html
    //
    // Quantized types are not instanciated as DatumType::Q* here since
    // quant infos are joined later from .quant file (
    //  see: ops/nnef/deser.rs
    // )
    let dt = match (header.item_type_vendor, header.item_type, header.bits_per_item) {
        // 0 - 0b0000 - float values in IEEE format, valid bits per item is 16, 32, 64
        (0, 0, 16) => DatumType::F16,
        (0, 0, 32) => DatumType::F32,
        (0, 0, 64) => DatumType::F64,

        // 1 - 0b0001 - unsigned integer values, maximum bits per item is 64.
        (0, 1, 8) => DatumType::U8,
        (0, 1, 16) => DatumType::U16,
        (0, 1, 32) => DatumType::U32,
        (0, 1, 64) => DatumType::U64,

        // 2 - 0b0010 - quantized unsigned integer values, maximum bits per item is 64.
        (0, 2, 8) => DatumType::U8,
        (0, 2, 16) => DatumType::U16,
        (0, 2, 32) => DatumType::U32,
        (0, 2, 64) => DatumType::U64,

        // 3 - 0b0011 - quantized signed integer values, maximum bits per item is 64.
        (0, 3, 8) => DatumType::I8,
        (0, 3, 16) => DatumType::I16,
        (0, 3, 32) => DatumType::I32,
        (0, 3, 64) => DatumType::I64,

        // 4 - 0b0100 - signed integer values, maximum bits per item is 64.
        (0, 4, 8) => DatumType::I8,
        (0, 4, 16) => DatumType::I16,
        (0, 4, 32) => DatumType::I32,
        (0, 4, 64) => DatumType::I64,

        // 5 - 0b0101 - bool values, 1 bit or 8 bits (0 means false, non-zero means true)
        (0, 5, 1 | 8) => DatumType::Bool,
        (TRACT_ITEM_TYPE_VENDOR, 0x1000, _) => DatumType::String,
        (TRACT_ITEM_TYPE_VENDOR, TRACT_ITEM_TYPE_BF16, 16) => DatumType::BF16,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 0, 32) => DatumType::ComplexF16,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 0, 64) => DatumType::ComplexF32,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 0, 128) => DatumType::ComplexF64,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 4, 32) => DatumType::ComplexI16,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 4, 64) => DatumType::ComplexI32,
        #[cfg(feature = "complex")]
        (TRACT_ITEM_TYPE_VENDOR, 4, 128) => DatumType::ComplexI64,
        (TRACT_ITEM_TYPE_VENDOR, it, _)
            if ((it & 0x2000) == 0x2000) || ((it & 0x3000) == 0x3000) =>
        {
            return Ok(None);
        }
        _ => bail!(
            "Unsupported type in tensor type:{} bits_per_item:{}",
            header.item_type,
            header.bits_per_item
        ),
    };
    Ok(Some(dt))
}

/// The datum type and shape of a tensor file from its 128-byte header, when the payload after
/// the header is the tensor's bytes as they lie in memory, so it can be read in place. None for
/// the payloads that need decoding: bools (any non-zero byte is true), strings, block-quantized
/// weights.
pub fn plain_payload_layout(header: &[u8; 128]) -> TractResult<Option<(DatumType, TVec<usize>)>> {
    let header = Header::read(&mut &header[..])?;
    let shape = header_shape(&header)?;
    let Some(dt) = header_dt(&header)? else { return Ok(None) };
    let len = shape.iter().product::<usize>();
    let in_place = dt.is_copy()
        && dt != DatumType::Bool
        && dt.size_of() * 8 == header.bits_per_item as usize
        && len * dt.size_of() == header.data_size_bytes as usize;
    Ok(in_place.then_some((dt, shape)))
}

/// The payload of a tensor file laid out in place (see [`plain_payload_layout`]), read from
/// `path` at `offset`, the start of the payload: in a directory, the file itself past its
/// header; in an uncompressed tar, the same within the archive.
#[derive(Debug)]
pub struct DatPayloadSource {
    pub path: PathBuf,
    pub offset: u64,
}

impl DatPayloadSource {
    fn open(&self) -> TractResult<std::fs::File> {
        use std::io::Seek;
        let mut file =
            std::fs::File::open(&self.path).with_context(|| format!("Opening {:?}", self.path))?;
        file.seek(std::io::SeekFrom::Start(self.offset))?;
        Ok(file)
    }
}

impl WeightSource for DatPayloadSource {
    fn load(&self, name: &str, dt: DatumType, shape: &[usize]) -> TractResult<Tensor> {
        let mut tensor = Tensor::zero_dt(dt, shape)?;
        self.open()?
            .read_exact(tensor.as_bytes_mut()?)
            .with_context(|| format!("Reading {name:?} from {:?}", self.path))?;
        Ok(tensor)
    }

    fn stream(
        &self,
        name: &str,
        dt: DatumType,
        shape: &[usize],
        sink: &mut dyn WeightSink,
    ) -> TractResult<()> {
        let len = shape.iter().product::<usize>() * dt.size_of();
        let mut file = self.open()?;
        let mut done = 0;
        while done < len {
            let buffer = sink.buffer(len - done)?;
            ensure!(!buffer.is_empty(), "Weight sink handed out an empty buffer");
            let piece = buffer.len().min(len - done);
            file.read_exact(&mut buffer[..piece])
                .with_context(|| format!("Reading {name:?} from {:?}", self.path))?;
            sink.filled(piece)?;
            done += piece;
        }
        Ok(())
    }
}

pub fn read_tensor(mut reader: impl Read) -> TractResult<Tensor> {
    let header = Header::read(&mut reader)?;
    let shape = header_shape(&header)?;
    let Some(dt) = header_dt(&header)? else {
        return read_block_quant_value(&mut reader, &header);
    };
    if dt.is_copy() {
        // `Read::read` may inspect the buffer before writing it, so the bytes
        // handed to `read_exact` have to be initialized.
        let mut tensor = Tensor::zero_dt(dt, &shape)?;
        let mut plain = tensor.try_as_plain_ram_mut()?;
        if dt == DatumType::Bool && header.bits_per_item == 1 {
            let buf = plain.as_slice_mut::<bool>()?;

            let mut current_byte = 0;
            for (ix, value) in buf.iter_mut().enumerate() {
                let bit_ix = ix % 8;
                if bit_ix == 0 {
                    current_byte = reader.read_u8()?;
                }
                *value = ((current_byte >> (7 - bit_ix)) & 0x1) != 0;
            }
        } else if dt == DatumType::Bool {
            let mut bytes = vec![0u8; plain.len()];
            reader.read_exact(&mut bytes)?;
            for (value, byte) in plain.as_slice_mut::<bool>()?.iter_mut().zip(bytes) {
                *value = byte != 0;
            }
        } else {
            reader.read_exact(plain.as_bytes_mut()?)?;
        }
        Ok(tensor)
    } else if dt == DatumType::String {
        let mut tensor = Tensor::zero_dt(dt, &shape)?;
        let mut plain = tensor.try_as_plain_ram_mut()?;
        for item in plain.as_slice_mut::<String>()? {
            let len: u32 = reader.read_u32::<LE>()?;
            // SECURITY: `len` is read from the (untrusted) NNEF file. Do NOT pre-allocate or
            // `set_len` an unbounded buffer from it (CWE-770): a malicious file advertising a
            // multi-gigabyte string length forces a huge *upfront* allocation (abort on OOM, or
            // memory exhaustion) before any byte is read, and the previous `unsafe set_len` also
            // left the buffer uninitialized. Read at most `len` bytes, growing the buffer from what
            // actually arrives, then verify the real length matches the declaration.
            let mut bytes = Vec::new();
            (&mut reader).take(len as u64).read_to_end(&mut bytes)?;
            if bytes.len() != len as usize {
                bail!("NNEF string item declared {len} bytes but only {} readable", bytes.len());
            }
            *item = String::from_utf8(bytes)?;
        }
        Ok(tensor)
    } else {
        todo!()
    }
}

pub fn write_tensor(w: &mut impl Write, tensor: &Tensor) -> TractResult<()> {
    ensure!(tensor.datum_type() != TDim::datum_type());
    if tensor.storage_as::<BlockQuantStorage>().is_some() {
        return write_block_quant_value(w, tensor);
    }
    let plain = tensor.try_as_plain_ram()?;
    let mut header = Header::default();
    if tensor.rank() > 8 {
        bail!("Only rank up to 8 are supported");
    }
    header.rank = tensor.rank() as u32;
    for (hd, &d) in header.dims.iter_mut().zip(tensor.shape()) {
        *hd = d as u32;
    }
    header.data_size_bytes = (tensor.len() * tensor.datum_type().size_of()) as u32;
    header.bits_per_item = (tensor.datum_type().size_of() * 8) as u32;

    let (itv, it) = match tensor.datum_type() {
        DatumType::F16 | DatumType::F32 | DatumType::F64 => (0, 0),
        DatumType::BF16 => (TRACT_ITEM_TYPE_VENDOR, TRACT_ITEM_TYPE_BF16),
        DatumType::U8 | DatumType::U16 | DatumType::U32 | DatumType::U64 | DatumType::QU8(_) => {
            (0, 2)
        }
        DatumType::I8
        | DatumType::I16
        | DatumType::I32
        | DatumType::I64
        | DatumType::QI8(_)
        | DatumType::QI32(_) => (0, 3),
        DatumType::String => {
            header.bits_per_item = u32::MAX;
            (TRACT_ITEM_TYPE_VENDOR, 0x1000)
        }
        #[cfg(feature = "complex")]
        DatumType::ComplexF16 | DatumType::ComplexF32 | DatumType::ComplexF64 => {
            (TRACT_ITEM_TYPE_VENDOR, 0)
        }
        #[cfg(feature = "complex")]
        DatumType::ComplexI16 | DatumType::ComplexI32 | DatumType::ComplexI64 => {
            (TRACT_ITEM_TYPE_VENDOR, 4)
        }
        DatumType::Bool => (0, 5),
        DatumType::TDim | DatumType::Blob => {
            bail!("Don't know how to serialize {:?}", tensor.datum_type())
        }
    };
    header.item_type = it;
    header.item_type_vendor = itv;
    header.write(w)?;
    if tensor.datum_type().is_copy() {
        w.write_all(plain.as_bytes())?;
    } else if tensor.datum_type() == DatumType::String {
        for s in plain.as_slice::<String>()? {
            w.write_u32::<LE>(s.len() as u32)?;
            w.write_all(s.as_bytes())?;
        }
    }
    Ok(())
}

pub fn tract_to_gguf_q4_0_packing(data: &mut Blob) -> TractResult<()> {
    let block_size = Q4_0.block_bytes();
    ensure!(data.layout().size() % block_size == 0);

    let n_block = data.layout().size() / block_size;
    let data_bytes = data.as_bytes_mut();

    for b in 0..n_block {
        let offset = b * block_size + 2;
        let nibbles = &mut data_bytes[offset..offset + 16];
        let second_part: &mut [u8; 8] = &mut [0; 8];
        second_part.clone_from_slice(&nibbles[8..]);
        for i in (0..16).rev() {
            let lsb = if i % 2 == 0 { nibbles[i / 2] & 0x0F } else { (nibbles[i / 2] & 0xF0) >> 4 };
            let msb = if i % 2 == 0 {
                (second_part[i / 2] & 0x0F) << 4
            } else {
                second_part[i / 2] & 0xF0
            };
            nibbles[i] = msb | lsb;
        }
    }
    Ok(())
}

fn read_block_quant_value(r: &mut impl Read, header: &Header) -> TractResult<Tensor> {
    let format: Box<dyn BlockQuant> = match header.item_type {
        0x2040 | 0x3040 => Box::new(Q4_0),
        0x3020 => Box::new(Q2_0_T),
        0x3080 => Box::new(Q8_0),
        0x3081 => Box::new(Q8_1),
        0x3140 => Box::new(Q4_K),
        0x3150 => Box::new(Q5_K),
        0x3160 => Box::new(Q6_K),
        0x3222 => Box::new(IQ2_S),
        other => bail!("Unexpected block quant format {other:#x}"),
    };
    ensure!(header.rank >= 2);
    let shape: TVec<_> =
        header.dims.iter().take(header.rank as usize).map(|d| *d as usize).collect();
    let q_m = shape[0];
    let Some(q_k) = shape.iter().skip(1).try_fold(1usize, |a, &d| a.checked_mul(d)) else {
        bail!("Block-quant shape product overflows usize: {:?}", shape);
    };
    ensure!(q_k % format.block_len() == 0);
    let Some(expected_len) =
        q_m.checked_mul(q_k).map(|n| n / format.block_len() * format.block_bytes())
    else {
        bail!("Block-quant length overflows usize: {:?}", shape);
    };
    ensure!(expected_len == header.data_size_bytes as usize);
    let mut blob = unsafe { Blob::new_for_size_and_align(expected_len, 128) };
    blob.as_bytes_mut().fill(0);
    r.read_exact(&mut blob)?;
    if header.item_type == 0x2040 {
        tract_to_gguf_q4_0_packing(&mut blob)?;
    }
    let tensor = BlockQuantStorage::new(format, q_m, q_k, Arc::new(blob))?
        .into_tensor_with_shape(f32::datum_type(), &shape);
    Ok(tensor)
}

/// Item type of a block-quant `.dat` tensor: 0x30 for ggml Q formats, 0x31 for K-quants,
/// 0x32 for IQ formats, then the bit width and the variant.
fn block_quant_item_type(format: &dyn BlockQuant) -> TractResult<u16> {
    if format.dyn_eq(&Q4_0) {
        Ok(0x3040)
    } else if format.dyn_eq(&Q2_0_T) {
        Ok(0x3020)
    } else if format.dyn_eq(&Q8_0) {
        Ok(0x3080)
    } else if format.dyn_eq(&Q8_1) {
        Ok(0x3081)
    } else if format.dyn_eq(&Q4_K) {
        Ok(0x3140)
    } else if format.dyn_eq(&Q5_K) {
        Ok(0x3150)
    } else if format.dyn_eq(&Q6_K) {
        Ok(0x3160)
    } else if format.dyn_eq(&IQ2_S) {
        Ok(0x3222)
    } else {
        bail!("Unsupported block quant format {format}")
    }
}

#[allow(clippy::field_reassign_with_default)]
fn write_block_quant_value(w: &mut impl Write, tensor: &Tensor) -> TractResult<()> {
    let bqs = tensor.try_storage_as::<BlockQuantStorage>()?;
    let format = bqs.format();
    let item_type = block_quant_item_type(format)?;
    let s = tensor.shape();
    let flat_shape: [usize; 2] = [s[..s.len() - 1].iter().product(), *s.last().unwrap()];

    let mut header = Header::default();
    header.rank = flat_shape.len() as u32;
    for (h, v) in header.dims.iter_mut().zip(flat_shape.iter()) {
        *h = *v as u32;
    }
    header.bits_per_item = u32::MAX;
    header.data_size_bytes = bqs.value().len() as _;
    header.item_type_vendor = TRACT_ITEM_TYPE_VENDOR;
    header.item_type = item_type;
    header.write(w)?;
    w.write_all(bqs.value())?;
    Ok(())
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn header_is_128_bytes() {
        assert_eq!(std::mem::size_of::<Header>(), 128);
    }

    /// `Read` is allowed to look at the destination before filling it.
    struct PeekRead<'a> {
        inner: &'a [u8],
    }

    impl Read for PeekRead<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if !buf.is_empty() {
                std::hint::black_box((buf[0], buf[buf.len() - 1]));
            }
            self.inner.read(buf)
        }
    }

    #[test]
    fn read_tensor_accepts_a_reader_that_peeks() -> TractResult<()> {
        let t = tensor1(&[1.0f32, 2.0]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let back = read_tensor(PeekRead { inner: &buffer })?;
        assert_eq!(t, back);
        Ok(())
    }

    #[test]
    fn eight_bit_bools_read_as_zero_or_one() -> TractResult<()> {
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &tensor1(&[false, true, true]))?;
        buffer[129] = 2;
        buffer[130] = 0xff;
        let header: &[u8; 128] = buffer[..128].try_into()?;
        assert!(plain_payload_layout(header)?.is_none());
        let back = read_tensor(buffer.as_slice())?;
        assert_eq!(back.try_as_plain_ram()?.as_bytes(), &[0, 1, 1]);
        Ok(())
    }

    #[test]
    fn read_block_quant_accepts_a_reader_that_peeks() -> TractResult<()> {
        // Q8_0, shape [1, 32]: 34 payload bytes. Built by hand so the test does
        // not go through the quantizer.
        let mut buffer = vec![0u8; 128 + 34];
        buffer[0..4].copy_from_slice(&[0x4e, 0xef, 1, 0]);
        buffer[4..8].copy_from_slice(&34u32.to_le_bytes());
        buffer[8] = 2;
        buffer[12..16].copy_from_slice(&1u32.to_le_bytes());
        buffer[16..20].copy_from_slice(&32u32.to_le_bytes());
        buffer[44..48].copy_from_slice(&u32::MAX.to_le_bytes());
        buffer[48..50].copy_from_slice(&0x3080u16.to_le_bytes());
        buffer[50..52].copy_from_slice(&TRACT_ITEM_TYPE_VENDOR.to_le_bytes());
        buffer[128..].fill(0x5a);
        let back = read_tensor(PeekRead { inner: &buffer })?;
        let read = back.try_storage_as::<BlockQuantStorage>()?;
        assert!(read.format().dyn_eq(&Q8_0));
        assert_eq!(back.shape(), &[1, 32]);
        assert_eq!(read.value().as_bytes(), &buffer[128..]);
        Ok(())
    }

    fn block_quant_round_trip(format: Box<dyn BlockQuant>) -> TractResult<()> {
        let (m, k) = (4, 2 * format.block_len());
        let input: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let blob = format.quant_f32(&input)?;
        let t = BlockQuantStorage::new(format, m, k, Arc::new(blob))?
            .into_tensor_with_shape(f32::datum_type(), &[m, k]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let back = read_tensor(buffer.as_slice())?;
        let (written, read) =
            (t.try_storage_as::<BlockQuantStorage>()?, back.try_storage_as::<BlockQuantStorage>()?);
        assert!(read.format().dyn_eq(written.format()));
        assert_eq!(back.shape(), t.shape());
        assert_eq!(read.value().as_bytes(), written.value().as_bytes());
        Ok(())
    }

    #[test]
    fn serde_block_quant_q2_0_t() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q2_0_T))
    }

    #[test]
    fn serde_block_quant_q4_0() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q4_0))
    }

    #[test]
    fn serde_block_quant_q8_0() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q8_0))
    }

    #[test]
    fn serde_block_quant_q8_1() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q8_1))
    }

    #[test]
    fn serde_block_quant_q4_k() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q4_K))
    }

    #[test]
    fn serde_block_quant_q5_k() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q5_K))
    }

    #[test]
    fn serde_block_quant_q6_k() -> TractResult<()> {
        block_quant_round_trip(Box::new(Q6_K))
    }

    #[test]
    fn serde_block_quant_iq2_s() -> TractResult<()> {
        block_quant_round_trip(Box::new(IQ2_S))
    }

    #[test]
    #[cfg(feature = "complex")]
    fn serde_tensor_complex_f32() -> TractResult<()> {
        let t = tensor2(&[
            [Complex::new(1.0f32, 2.0), Complex::new(2.0, 1.0), Complex::new(3.5, 2.4)],
            [Complex::new(3.0, 4.5), Complex::new(3.0, 2.5), Complex::new(1.5, 2.5)],
        ]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let serde_tensor = read_tensor(buffer.as_slice())?;
        assert_eq!(t, serde_tensor);
        Ok(())
    }

    #[test]
    #[cfg(feature = "complex")]
    fn serde_tensor_complex_f64() -> TractResult<()> {
        let t = tensor2(&[
            [Complex::new(1.0f64, 2.0), Complex::new(2.0, 1.0), Complex::new(3.5, 2.4)],
            [Complex::new(3.0, 4.5), Complex::new(3.0, 2.5), Complex::new(1.5, 2.5)],
        ]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let serde_tensor = read_tensor(buffer.as_slice())?;
        assert_eq!(t, serde_tensor);
        Ok(())
    }

    #[test]
    #[cfg(feature = "complex")]
    fn serde_tensor_complex_i32() -> TractResult<()> {
        let t = tensor2(&[
            [Complex::new(1i32, 2), Complex::new(2, 1), Complex::new(3, 2)],
            [Complex::new(3, 4), Complex::new(3, 2), Complex::new(1, 2)],
        ]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let serde_tensor = read_tensor(buffer.as_slice())?;
        assert_eq!(t, serde_tensor);
        Ok(())
    }

    #[test]
    #[cfg(feature = "complex")]
    fn serde_tensor_complex_i64() -> TractResult<()> {
        let t = tensor2(&[
            [Complex::new(1i64, 2), Complex::new(2, 1), Complex::new(3, 2)],
            [Complex::new(3, 4), Complex::new(3, 2), Complex::new(1, 2)],
        ]);
        let mut buffer = Vec::<u8>::new();
        write_tensor(&mut buffer, &t)?;
        let serde_tensor = read_tensor(buffer.as_slice())?;
        assert_eq!(t, serde_tensor);
        Ok(())
    }
}
