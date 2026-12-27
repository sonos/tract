use num_traits::Zero;

use crate::buffer_cache;
use crate::{TractError, TractResult};
use std::alloc::*;
use std::collections::VecDeque;
use std::fmt::Display;
use std::hash::Hash;
use std::ptr::NonNull;
use std::ptr::null_mut;
use std::sync::Mutex;

crate::declare_knob!(
    global TRACT_BLOB_CACHE_BYTES,
    usize,
    0,
    "Bytes of freed large tensor buffers kept for reuse by a later allocation of the same layout, sparing the page faults of fresh memory on every run at the cost of keeping that memory resident; 0, the default, frees them at once."
);

/// The smallest buffer kept by the freed-buffer cache: below it the allocator recycles memory
/// without returning it to the system.
const MIN_CACHED_BLOB_BYTES: usize = 256 << 10;

struct FreeBlocks {
    blocks: VecDeque<(Layout, usize)>,
    bytes: usize,
}

static FREE_BLOCKS: Mutex<FreeBlocks> =
    Mutex::new(FreeBlocks { blocks: VecDeque::new(), bytes: 0 });

fn take_cached(layout: Layout) -> Option<*mut u8> {
    if layout.size() < MIN_CACHED_BLOB_BYTES || TRACT_BLOB_CACHE_BYTES.get() == 0 {
        return None;
    }
    let mut free = FREE_BLOCKS.lock().ok()?;
    let ix = free.blocks.iter().rposition(|(l, _)| *l == layout)?;
    let (_, addr) = free.blocks.remove(ix)?;
    free.bytes -= layout.size();
    Some(addr as *mut u8)
}

/// A block for `layout` and its size: a kept large buffer of the same layout if there is one,
/// else one from the thread's [`buffer_cache`].
unsafe fn allocate_block(layout: Layout) -> (*mut u8, usize) {
    match take_cached(layout) {
        Some(data) => (data, layout.size()),
        None => unsafe { buffer_cache::allocate(layout) },
    }
}

/// Gives a block back: large ones to the freed-buffer cache, the rest to the thread's
/// [`buffer_cache`].
unsafe fn free_block(data: NonNull<u8>, layout: Layout) {
    if layout.size() < MIN_CACHED_BLOB_BYTES {
        unsafe { buffer_cache::release(data, layout) }
    } else {
        unsafe { release(data.as_ptr(), layout) }
    }
}

/// Keeps `data` for reuse, or frees it, along with the oldest kept buffers past the cache size.
unsafe fn release(data: *mut u8, layout: Layout) {
    let cap = if layout.size() < MIN_CACHED_BLOB_BYTES { 0 } else { TRACT_BLOB_CACHE_BYTES.get() };
    if layout.size() > cap {
        unsafe { dealloc(data, layout) };
        return;
    }
    let mut evicted = vec![];
    if let Ok(mut free) = FREE_BLOCKS.lock() {
        free.blocks.push_back((layout, data as usize));
        free.bytes += layout.size();
        while free.bytes > cap {
            let Some(oldest) = free.blocks.pop_front() else { break };
            free.bytes -= oldest.0.size();
            evicted.push(oldest);
        }
    } else {
        evicted.push((layout, data as usize));
    }
    for (layout, addr) in evicted {
        unsafe { dealloc(addr as *mut u8, layout) };
    }
}

#[derive(Eq)]
pub struct Blob {
    layout: std::alloc::Layout,
    block: usize,
    data: *mut u8,
}

impl Default for Blob {
    #[inline]
    fn default() -> Blob {
        Blob::from_bytes(&[]).unwrap()
    }
}

impl Clone for Blob {
    #[inline]
    fn clone(&self) -> Self {
        Blob::from_bytes_alignment(self, self.layout.align()).unwrap()
    }
}

impl Drop for Blob {
    #[inline]
    fn drop(&mut self) {
        if let Some(data) = NonNull::new(self.data) {
            unsafe { free_block(data, self.block_layout()) }
        }
    }
}

impl PartialEq for Blob {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout && self.as_bytes() == other.as_bytes()
    }
}

impl Hash for Blob {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.layout.align().hash(state);
        self.as_bytes().hash(state);
    }
}

#[inline]
fn checked_layout(size: usize, align: usize) -> Layout {
    match Layout::from_size_align(size, align) {
        Ok(layout) => layout,
        Err(_) => invalid_layout(size, align),
    }
}

#[cold]
#[inline(never)]
fn invalid_layout(size: usize, align: usize) -> ! {
    panic!("invalid blob layout: {size} bytes aligned to {align}")
}

impl Blob {
    /// Allocate `size` uninitialized bytes aligned to `align`.
    ///
    /// Panics if `align` is not a power of two or the size overflows when rounded up to it.
    ///
    /// # Safety
    /// The bytes are uninitialized: write them before reading.
    #[inline]
    pub unsafe fn new_for_size_and_align(size: usize, align: usize) -> Blob {
        unsafe { Self::for_layout(checked_layout(size, align)) }
    }

    #[inline]
    pub unsafe fn ensure_size_and_align(&mut self, size: usize, align: usize) {
        if size > self.layout.size() || align > self.layout.align() {
            let layout = checked_layout(size, align);
            if let Some(data) = NonNull::new(self.data) {
                unsafe { free_block(data, self.block_layout()) };
            }
            self.layout = layout;
            (self.data, self.block) = unsafe { allocate_block(self.layout) };
            assert!(!self.data.is_null());
        }
    }

    #[inline]
    pub unsafe fn for_layout(layout: Layout) -> Blob {
        let (mut data, mut block) = (null_mut(), 0);
        if layout.size() > 0 {
            (data, block) = unsafe { allocate_block(layout) };
            assert!(!data.is_null(), "failed to allocate {layout:?}");
        }
        Blob { layout, block, data }
    }

    fn block_layout(&self) -> Layout {
        unsafe { Layout::from_size_align_unchecked(self.block, self.layout.align()) }
    }

    #[inline]
    pub fn from_bytes(s: &[u8]) -> TractResult<Blob> {
        Self::from_bytes_alignment(s, 128)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        if self.data.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.data.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.data, self.layout.size()) }
        }
    }

    #[inline]
    pub fn from_bytes_alignment(s: &[u8], alignment: usize) -> TractResult<Blob> {
        unsafe {
            let layout = Layout::from_size_align(s.len(), alignment)?;
            let blob = Self::for_layout(layout);
            if s.len() > 0 {
                std::ptr::copy_nonoverlapping(s.as_ptr(), blob.data, s.len());
            }
            Ok(blob)
        }
    }

    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl std::ops::Deref for Blob {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl std::ops::DerefMut for Blob {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_bytes_mut()
    }
}

impl std::fmt::Display for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        assert!(self.data.is_null() == self.layout.size().is_zero());
        write!(
            fmt,
            "Blob of {} bytes (align @{}): {} {}",
            self.len(),
            self.layout.align(),
            String::from_utf8(
                self.iter()
                    .take(20)
                    .copied()
                    .flat_map(std::ascii::escape_default)
                    .collect::<Vec<u8>>()
            )
            .unwrap(),
            if self.len() >= 20 { "[...]" } else { "" }
        )
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        <Self as Display>::fmt(self, fmt)
    }
}

impl TryFrom<&[u8]> for Blob {
    type Error = TractError;
    #[inline]
    fn try_from(s: &[u8]) -> Result<Blob, Self::Error> {
        Blob::from_bytes(s)
    }
}

unsafe impl Send for Blob {}
unsafe impl Sync for Blob {}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn zero_alignment_is_refused() {
        assert!(Tensor::zero_aligned::<u8>(&[4], 0).is_err());
    }

    #[test]
    fn non_power_of_two_alignment_is_refused() {
        assert!(Tensor::zero_aligned::<u8>(&[4], 3).is_err());
    }

    #[test]
    fn size_overflowing_its_alignment_is_refused() {
        assert!(Tensor::zero_aligned::<u8>(&[isize::MAX as usize], 64).is_err());
    }
}
