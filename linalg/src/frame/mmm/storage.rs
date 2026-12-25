use std::fmt;
use std::fmt::Debug;
use tract_data::internal::*;

use super::MMMInputValue;

/// Non-plain tensor storage for packed matrices.
///
/// Holds one or more `Box<dyn MMMInputValue>` values with an optional batch
/// shape, replacing the previous `Tensor` + double-downcast pattern.
#[derive(Clone, PartialEq, Eq)]
pub struct PackedMatrixStorage {
    values: TVec<Box<dyn MMMInputValue>>,
    batch_shape: TVec<usize>,
    batch_strides: TVec<isize>,
}

impl PackedMatrixStorage {
    /// Scalar storage (one value, empty shape).
    pub fn new(value: Box<dyn MMMInputValue>) -> Self {
        PackedMatrixStorage { values: tvec![value], batch_shape: tvec![], batch_strides: tvec![] }
    }

    /// Batched storage (shape like `[batch, group]`).
    pub fn new_batched(shape: &[usize], values: TVec<Box<dyn MMMInputValue>>) -> Self {
        let expected: usize = shape.iter().product();
        assert_eq!(values.len(), expected, "values length must match shape product");
        let strides = Self::compute_strides(shape);
        PackedMatrixStorage { values, batch_shape: shape.into(), batch_strides: strides }
    }

    fn compute_strides(shape: &[usize]) -> TVec<isize> {
        let mut strides: TVec<isize> = tvec![0; shape.len()];
        if !shape.is_empty() {
            strides[shape.len() - 1] = 1;
            for i in (0..shape.len() - 1).rev() {
                strides[i] = strides[i + 1] * shape[i + 1] as isize;
            }
        }
        strides
    }

    /// Scalar access (asserts single value).
    #[inline]
    pub fn value(&self) -> &dyn MMMInputValue {
        debug_assert_eq!(self.values.len(), 1);
        &*self.values[0]
    }

    /// Batched access by coordinates.
    pub fn value_at(&self, coords: &[usize]) -> &dyn MMMInputValue {
        let idx = self.flat_index(coords);
        &*self.values[idx]
    }

    /// Batched access by flat (pre-computed) index.
    #[inline]
    pub fn value_at_flat(&self, idx: usize) -> &dyn MMMInputValue {
        &*self.values[idx]
    }

    pub fn values(&self) -> &[Box<dyn MMMInputValue>] {
        &self.values
    }

    pub fn values_mut(&mut self) -> &mut [Box<dyn MMMInputValue>] {
        &mut self.values
    }

    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    pub fn batch_strides(&self) -> &[isize] {
        &self.batch_strides
    }

    /// Convert to a Tensor with the given logical datum type.
    pub fn into_tensor(self, dt: DatumType) -> Tensor {
        let shape: TVec<usize> = self.batch_shape.clone();
        // SAFETY: this storage never exposes plain bytes.
        unsafe { Tensor::from_storage(dt, &shape, self) }
    }

    fn flat_index(&self, coords: &[usize]) -> usize {
        coords.iter().zip(self.batch_strides.iter()).map(|(c, s)| *c as isize * s).sum::<isize>()
            as usize
    }
}

impl fmt::Debug for PackedMatrixStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PackedMatrixStorage({} values, shape={:?})", self.values.len(), self.batch_shape)
    }
}

impl fmt::Display for PackedMatrixStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PackedMatrixStorage({} values, shape={:?})", self.values.len(), self.batch_shape)
    }
}

impl TensorStorage for PackedMatrixStorage {
    fn byte_len(&self) -> usize {
        // Approximate: sum of individual value sizes isn't precise but gives a ballpark
        self.values.len() * std::mem::size_of::<Box<dyn MMMInputValue>>()
    }

    fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    fn deep_clone(&self) -> Box<dyn TensorStorage> {
        Box::new(self.clone())
    }

    fn as_plain_ram(&self) -> Option<&PlainStorage> {
        None
    }

    unsafe fn as_plain_ram_mut(&mut self) -> Option<&mut PlainStorage> {
        None
    }

    fn into_plain_ram(self: Box<Self>) -> Option<PlainStorage> {
        None
    }

    fn dyn_hash(&self, state: &mut dyn std::hash::Hasher) {
        for v in &self.values {
            v.dyn_hash(state);
        }
    }

    fn exotic_fact(&self, _shape: &[usize]) -> TractResult<Option<Box<dyn ExoticFact>>> {
        if self.values.len() == 1 {
            Ok(Some(dyn_clone::clone_box(self.values[0].exotic_fact())))
        } else {
            let facts: TVec<Box<dyn ExoticFact>> =
                self.values.iter().map(|v| dyn_clone::clone_box(v.exotic_fact())).collect();
            Ok(Some(Box::new(facts)))
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum OutputStoreSpec {
    View { m_axis: Option<usize>, n_axis: Option<usize>, mr: usize, nr: usize },
    Strides { row_byte_stride: isize, col_byte_stride: isize, mr: usize, nr: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct OutputStore {
    pub(crate) ptr: *mut u8,
    pub(crate) row_byte_stride: isize,
    pub(crate) col_byte_stride: isize,
    pub(crate) panel_row_byte_stride: isize,
    pub(crate) panel_col_byte_stride: isize,
    pub(crate) item_size: usize,
    pub(crate) item_count: usize,
    pub(crate) datum_type: DatumType,
    /// [`ker_item_size`] of `datum_type`, what each [`OutputStoreKer`] carries.
    pub(crate) ker_item_size: usize,
}

unsafe impl Send for OutputStore {}
unsafe impl Sync for OutputStore {}

impl OutputStoreSpec {
    /// A store writing into `tensor`. The pointer outlives the borrow: the caller keeps
    /// `tensor` alive and otherwise untouched while the store is in use.
    #[inline]
    pub unsafe fn wrap(&self, tensor: &mut TensorViewMut) -> OutputStore {
        let ptr = unsafe { tensor.as_ptr_mut_unchecked::<u8>() };
        self.store(ptr, tensor.strides(), tensor.datum_type(), tensor.len())
    }

    /// Like [`Self::wrap`], for an operand the kernel only reads (`AddUnicast`): the
    /// store must never be the target of a `Store`.
    #[inline]
    pub unsafe fn wrap_read(&self, tensor: &TensorView) -> OutputStore {
        let ptr = unsafe { tensor.as_ptr_unchecked::<u8>() } as *mut u8;
        self.store(ptr, tensor.strides(), tensor.datum_type(), tensor.len())
    }

    #[inline]
    fn store(&self, ptr: *mut u8, strides: &[isize], dt: DatumType, len: usize) -> OutputStore {
        let size_of = dt.size_of() as isize;
        let (mr, nr, row_byte_stride, col_byte_stride) = match self {
            OutputStoreSpec::View { m_axis, n_axis, mr, nr, .. } => {
                let row_item_stride = m_axis.map(|ax| strides[ax]).unwrap_or(0);
                let col_item_stride = n_axis.map(|ax| strides[ax]).unwrap_or(0);
                (*mr, *nr, row_item_stride * size_of, col_item_stride * size_of)
            }
            OutputStoreSpec::Strides { row_byte_stride, col_byte_stride, mr, nr, .. } => {
                (*mr, *nr, *row_byte_stride, *col_byte_stride)
            }
        };
        OutputStore {
            ptr,
            row_byte_stride,
            col_byte_stride,
            panel_row_byte_stride: row_byte_stride * mr as isize,
            panel_col_byte_stride: col_byte_stride * nr as isize,
            item_size: dt.size_of(),
            item_count: len,
            datum_type: dt,
            ker_item_size: ker_item_size(dt),
        }
    }
}

impl OutputStore {
    /// Retarget this store at `tensor`'s buffer, reusing the cached strides and
    /// layout. Valid only when `tensor` has the same shape and datum type as the
    /// one the store was built from (via [`OutputStoreSpec::wrap`]); the caller
    /// must uphold that. Skips the stride/size recomputation `wrap` performs.
    #[inline]
    pub unsafe fn with_tensor(&self, tensor: &mut TensorViewMut) -> OutputStore {
        OutputStore { ptr: unsafe { tensor.as_ptr_mut_unchecked::<u8>() }, ..*self }
    }

    #[inline]
    pub(super) unsafe fn tile_c(&self, down: usize, right: usize) -> OutputStoreKer {
        unsafe {
            let (down, right) = (down as isize, right as isize);
            OutputStoreKer {
                ptr: self
                    .ptr
                    .offset(self.panel_row_byte_stride * down + self.panel_col_byte_stride * right)
                    as *mut _,
                row_byte_stride: self.row_byte_stride,
                col_byte_stride: self.col_byte_stride,
                item_size: self.ker_item_size,
            }
        }
    }

    #[inline]
    pub fn item_size(&self) -> usize {
        self.item_size
    }

    #[inline]
    pub(super) unsafe fn set_from_tile(
        &self,
        down: usize,
        right: usize,
        height: usize,
        width: usize,
        tile: &OutputStoreKer,
    ) {
        unsafe {
            if self.item_size() == 1 {
                self.set_from_tile_t::<i8>(down, right, height, width, tile)
            } else if self.item_size() == 2 {
                self.set_from_tile_t::<i16>(down, right, height, width, tile)
            } else if self.item_size() == 4 {
                self.set_from_tile_t::<i32>(down, right, height, width, tile)
            } else {
                self.set_from_tile_t::<i64>(down, right, height, width, tile)
            }
        }
    }

    #[inline]
    unsafe fn set_from_tile_t<T: Datum + Copy>(
        &self,
        down: usize,
        right: usize,
        height: usize,
        width: usize,
        tile: &OutputStoreKer,
    ) {
        unsafe {
            let src = tile.ptr as *const u8;
            let src_rs = tile.row_byte_stride;
            let src_cs = tile.col_byte_stride;
            let dst = self.ptr.add(
                self.panel_row_byte_stride as usize * down
                    + self.panel_col_byte_stride as usize * right,
            );
            let item = std::mem::size_of::<T>() as isize;
            if src_rs == item && self.row_byte_stride == item {
                for x in 0..width as isize {
                    let src = src.offset(x * src_cs) as *const T;
                    let dst = dst.offset(x * self.col_byte_stride) as *mut T;
                    dst.copy_from_nonoverlapping(src, height);
                }
            } else if src_cs == item && self.col_byte_stride == item {
                for y in 0..height as isize {
                    let src = src.offset(y * src_rs) as *const T;
                    let dst = dst.offset(y * self.row_byte_stride) as *mut T;
                    dst.copy_from_nonoverlapping(src, width);
                }
            } else {
                for y in 0..height as isize {
                    for x in 0..width as isize {
                        let value = src.offset(y * src_rs + x * src_cs) as *const T;
                        let dst = dst.offset(y * self.row_byte_stride + x * self.col_byte_stride);
                        *(dst as *mut T) = *value;
                    }
                }
            }
        }
    }
}

/// [`OutputStoreKer::item_size`] of a bf16 store. f16 owns the plain `2`; the low byte still
/// reads as the item byte size.
pub const BF16_ITEM_SIZE: usize = 0x102;

/// [`OutputStoreKer::item_size`] for items of type `dt`: their byte size, except for bf16
/// ([`BF16_ITEM_SIZE`]). Only kernels whose `stores()` list bf16 understand the bf16 tag.
pub fn ker_item_size(dt: DatumType) -> usize {
    if dt == DatumType::BF16 { BF16_ITEM_SIZE } else { dt.size_of() }
}

#[repr(C)]
#[derive(PartialEq, Eq, Copy, Clone, Debug)]
pub struct OutputStoreKer {
    pub ptr: *mut u8,
    pub row_byte_stride: isize,
    pub col_byte_stride: isize,
    /// Item byte size, or [`BF16_ITEM_SIZE`]: see [`ker_item_size`].
    pub item_size: usize,
}

#[cfg(test)]
mod test {
    use super::*;

    /// The live part of a tile of 4 rows by 5 columns, the second one both ways, reaches C and
    /// nothing else does, whichever of rows and columns are contiguous in the tile and in C.
    #[test]
    fn partial_tile_whatever_is_contiguous() -> TractResult<()> {
        let (mr, nr, height, width) = (4, 5, 3, 2);
        let tile: Vec<i32> = (1..=20).collect();
        for (tile_row, tile_col) in [(1, mr), (nr, 1)] {
            for (c_row, c_col) in [(1, 8), (10, 1), (2, 20)] {
                let mut c = Tensor::zero::<i32>(&[200])?;
                let store = OutputStoreSpec::Strides {
                    row_byte_stride: 4 * c_row,
                    col_byte_stride: 4 * c_col,
                    mr,
                    nr,
                };
                let from = OutputStoreKer {
                    ptr: tile.as_ptr() as _,
                    row_byte_stride: 4 * tile_row as isize,
                    col_byte_stride: 4 * tile_col as isize,
                    item_size: 4,
                };
                unsafe { store.wrap(&mut c.view_mut()).set_from_tile(1, 1, height, width, &from) };
                let mut expected = vec![0; 200];
                for (row, col) in tract_data::itertools::iproduct!(0..height, 0..width) {
                    let at = (mr + row) as isize * c_row + (nr + col) as isize * c_col;
                    expected[at as usize] = tile[row * tile_row + col * tile_col];
                }
                assert_eq!(unsafe { c.as_slice_unchecked::<i32>() }, expected);
            }
        }
        Ok(())
    }
}
