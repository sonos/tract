//! Per-thread reuse of host tensor buffers from one model run to the next.
//!
//! Inside [`scope`], a [`Blob`](crate::blob::Blob) allocated on the scope's
//! thread takes the most recently released cached block of its alignment whose
//! size class lies between the request's own and twice it, and a blob dropped on
//! that thread gives its block to the cache instead of the allocator. Sizes are
//! rounded up to four classes per doubling. Blocks of
//! [`TRACT_BUFFER_CACHE_MAX_BLOCK`] bytes or more always go to the allocator, which
//! handles large regions better than a block cache can. Outside a scope blobs use
//! the global allocator, and so does any other thread. A scope entered inside
//! another one on the same thread is part of the outer one.
//!
//! When the outermost scope ends, the blocks that sat in the cache through all
//! of it without being taken go back to the allocator, so between scopes a
//! thread holds at most what one scope churned. The rest goes when the thread
//! exits.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

use crate::declare_knob;

declare_knob!(
    global TRACT_BUFFER_CACHE_MAX_BLOCK,
    usize,
    32768,
    "Size in bytes from which a host tensor buffer goes back to the allocator instead of the thread's buffer cache; zero disables the cache."
);

thread_local! {
    /// The cap read from [`TRACT_BUFFER_CACHE_MAX_BLOCK`] when the thread's scope
    /// started; zero while no scope is active.
    static ACTIVE_MAX_BLOCK: Cell<usize> = const { Cell::new(0) };
    static CACHE: RefCell<BufferCache> =
        const { RefCell::new(BufferCache { buckets: Vec::new(), clock: 0 }) };
}

#[derive(Default, Debug)]
struct BufferCache {
    buckets: Vec<Bucket>,
    clock: u64,
}

/// The cached blocks of one size class and alignment, each with the clock
/// value of its release. `idle` counts the blocks at the bottom of `blocks`
/// that no allocation has taken since the bucket's last trim.
#[derive(Debug)]
struct Bucket {
    size: usize,
    align: usize,
    blocks: Vec<(NonNull<u8>, u64)>,
    idle: usize,
}

/// Run `f` with the thread's buffer cache serving its blob allocations and
/// collecting its blob drops, then release the blocks `f` left idle.
pub fn scope<R>(f: impl FnOnce() -> R) -> R {
    if active_max_block() > 0 {
        return f();
    }
    let max_block = TRACT_BUFFER_CACHE_MAX_BLOCK.get();
    if max_block == 0 || ACTIVE_MAX_BLOCK.try_with(|m| m.set(max_block)).is_err() {
        return f();
    }
    let _guard = ScopeGuard;
    f()
}

/// Round `layout` up to its size class: four classes per doubling.
fn size_class(layout: Layout) -> Layout {
    let size = layout.size();
    let step = (size.next_power_of_two() / 8).max(layout.align()).max(16);
    unsafe { Layout::from_size_align_unchecked(size.next_multiple_of(step), layout.align()) }
}

impl BufferCache {
    fn find(&self, size: usize, align: usize) -> Result<usize, usize> {
        self.buckets.binary_search_by(|b| (b.size, b.align).cmp(&(size, align)))
    }

    /// Take the most recently released block of `class`'s alignment and of a
    /// size between `class` and twice it: the one most likely still in cache.
    fn pop(&mut self, class: Layout) -> Option<(NonNull<u8>, usize)> {
        let first = self.find(class.size(), class.align()).unwrap_or_else(|ix| ix);
        let ix = self.buckets[first..]
            .iter()
            .take_while(|b| b.size < 2 * class.size())
            .enumerate()
            .filter(|(_, b)| b.align == class.align())
            .filter_map(|(ix, b)| Some((first + ix, b.blocks.last()?.1)))
            .max_by_key(|(_, stamp)| *stamp)?
            .0;
        let bucket = &mut self.buckets[ix];
        let (block, _) = bucket.blocks.pop()?;
        bucket.idle = bucket.idle.min(bucket.blocks.len());
        // A reused block holds a previous tensor's bytes: debug builds scramble them so
        // reading an uninitialized tensor shows up instead of passing on stale data.
        #[cfg(debug_assertions)]
        unsafe {
            std::ptr::write_bytes(block.as_ptr(), 0xa5, bucket.size)
        };
        Some((block, bucket.size))
    }

    fn push(&mut self, block: NonNull<u8>, layout: Layout) {
        self.clock += 1;
        let entry = (block, self.clock);
        match self.find(layout.size(), layout.align()) {
            Ok(ix) => self.buckets[ix].blocks.push(entry),
            Err(ix) => self.buckets.insert(
                ix,
                Bucket { size: layout.size(), align: layout.align(), blocks: vec![entry], idle: 0 },
            ),
        }
    }

    fn trim(&mut self) {
        for bucket in &mut self.buckets {
            let layout = unsafe { Layout::from_size_align_unchecked(bucket.size, bucket.align) };
            for (block, _) in bucket.blocks.drain(..bucket.idle) {
                unsafe { dealloc(block.as_ptr(), layout) };
            }
            bucket.idle = bucket.blocks.len();
        }
        self.buckets.retain(|b| !b.blocks.is_empty());
    }
}

impl Drop for BufferCache {
    fn drop(&mut self) {
        for bucket in &mut self.buckets {
            bucket.idle = bucket.blocks.len();
        }
        self.trim();
    }
}

struct ScopeGuard;

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        let _ = CACHE.try_with(|cache| cache.borrow_mut().trim());
        let _ = ACTIVE_MAX_BLOCK.try_with(|m| m.set(0));
    }
}

fn active_max_block() -> usize {
    ACTIVE_MAX_BLOCK.try_with(Cell::get).unwrap_or(0)
}

fn with_cache<R>(f: impl FnOnce(&mut BufferCache) -> R) -> Option<R> {
    CACHE.try_with(|cache| Some(f(&mut *cache.try_borrow_mut().ok()?))).ok().flatten()
}

/// Allocate a block for `layout` (non-zero size). Inside a scope, a block under
/// the cap is rounded up to its size class and taken from the thread's cache if
/// it holds one; any other block comes from the global allocator at the exact
/// size. Returns the block and its size, at least `layout.size()`: the size to
/// give [`release`].
pub(crate) unsafe fn allocate(layout: Layout) -> (*mut u8, usize) {
    let class = size_class(layout);
    if class.size() >= active_max_block() {
        return (unsafe { alloc(layout) }, layout.size());
    }
    match with_cache(|cache| cache.pop(class)).flatten() {
        Some((block, size)) => (block.as_ptr(), size),
        None => (unsafe { alloc(class) }, class.size()),
    }
}

/// Release `block`, of the layout `allocate` gave it: to the thread's cache if a
/// scope is active on it and the block is under its cap, to the global
/// allocator otherwise.
pub(crate) unsafe fn release(block: NonNull<u8>, layout: Layout) {
    if layout.size() >= active_max_block()
        || with_cache(|cache| cache.push(block, layout)).is_none()
    {
        unsafe { dealloc(block.as_ptr(), layout) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blob::Blob;

    fn blob(size: usize) -> Blob {
        unsafe { Blob::new_for_size_and_align(size, 64) }
    }

    fn cached() -> usize {
        CACHE.with_borrow(|cache| cache.buckets.iter().map(|b| b.blocks.len()).sum())
    }

    fn reset() {
        CACHE.with_borrow_mut(|cache| *cache = BufferCache::default());
    }

    #[test]
    fn dropped_buffer_serves_the_next_allocation_of_its_size_class() {
        reset();
        let ptr = scope(|| blob(1000).as_ptr());
        scope(|| {
            let other_class = blob(1100);
            assert_ne!(other_class.as_ptr(), ptr);
            assert_eq!(blob(1001).as_ptr(), ptr);
        });
    }

    #[test]
    fn most_recently_released_block_up_to_twice_the_class_is_taken_first() {
        reset();
        scope(|| {
            let (small, big, huge) = (blob(1000), blob(1500), blob(2100));
            let (big_ptr, huge_ptr) = (big.as_ptr(), huge.as_ptr());
            drop(small);
            drop(huge);
            drop(big);
            assert_eq!(blob(1000).as_ptr(), big_ptr);
            assert_ne!(blob(1000).as_ptr(), huge_ptr);
        });
    }

    #[test]
    fn allocations_outside_a_scope_keep_their_exact_size() {
        let layout = Layout::from_size_align(1000, 64).unwrap();
        let (block, size) = unsafe { allocate(layout) };
        assert_eq!(size, 1000);
        unsafe { release(NonNull::new(block).unwrap(), layout) };
    }

    #[test]
    fn large_blocks_bypass_the_cache() {
        reset();
        scope(|| drop(blob(TRACT_BUFFER_CACHE_MAX_BLOCK.get())));
        assert_eq!(cached(), 0);
    }

    #[test]
    fn inactive_outside_scope() {
        reset();
        let a = blob(1000);
        drop(a);
        assert_eq!(cached(), 0);
        scope(|| drop(blob(1000)));
        assert_eq!(cached(), 1);
        drop(blob(1000));
        assert_eq!(cached(), 1);
    }

    #[test]
    fn scope_releases_blocks_it_left_idle() {
        reset();
        scope(|| {
            drop(blob(1000));
            drop(blob(2000));
        });
        assert_eq!(cached(), 2);
        scope(|| drop(blob(1000)));
        assert_eq!(cached(), 1);
        CACHE.with_borrow(|cache| assert_eq!(cache.buckets[0].size, 1024));
        scope(|| ());
        assert_eq!(cached(), 0);
    }

    #[test]
    fn nested_scope_is_part_of_the_outer_one() {
        reset();
        scope(|| {
            scope(|| drop(blob(1000)));
            scope(|| ());
            assert_eq!(cached(), 1);
        });
        assert_eq!(cached(), 1);
    }

    #[test]
    fn other_threads_are_unaffected() {
        reset();
        scope(|| {
            std::thread::spawn(|| drop(blob(1000))).join().unwrap();
            assert_eq!(cached(), 0);
        });
    }

    #[test]
    fn scope_survives_a_panic() {
        reset();
        let caught = std::panic::catch_unwind(|| {
            scope(|| {
                drop(blob(1000));
                panic!("boom");
            })
        });
        assert!(caught.is_err());
        assert_eq!(cached(), 1);
        scope(|| drop(blob(1000)));
        assert_eq!(cached(), 1);
    }
}
