//! Per-thread reuse of host tensor buffers from one model run to the next.
//!
//! Inside [`scope`], a [`Blob`](crate::blob::Blob) allocated on the scope's
//! thread takes a cached block of its own size class and alignment if there is
//! one, else the most recently released one of its alignment among the next
//! three classes (all under twice its own), and a blob dropped on that thread
//! gives its block to the cache instead of the allocator. Sizes are rounded up
//! to four classes per doubling, from 16 bytes. Blocks of
//! [`TRACT_BUFFER_CACHE_MAX_BLOCK`] bytes or more, or aligned on more than 128
//! bytes, always go to the allocator, which handles large regions
//! better than a block cache can. Outside a scope blobs use the global
//! allocator, and so does any other thread. A scope entered inside another one
//! on the same thread is part of the outer one.
//!
//! When the outermost scope ends, the blocks that sat in the cache through all
//! of it without being taken go back to the allocator, so between scopes a
//! thread holds at most what one scope churned. The rest goes when the thread
//! exits.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::ptr::NonNull;

use crate::declare_knob;

declare_knob!(
    global TRACT_BUFFER_CACHE_MAX_BLOCK,
    usize,
    32768,
    "Size in bytes from which a host tensor buffer goes back to the allocator instead of the thread's buffer cache; zero disables the cache."
);

/// The largest alignment the cache serves: one bucket per power of two up to it.
const MAX_ALIGN: usize = 128;
const ALIGNS: usize = MAX_ALIGN.trailing_zeros() as usize + 1;

thread_local! {
    static CACHE: RefCell<BufferCache> = const {
        RefCell::new(BufferCache { max_block: 0, buckets: Vec::new(), live: Vec::new(), clock: 0 })
    };
}

/// Buckets indexed by size class and alignment (see [`Slot`]), grown on demand.
#[derive(Default, Debug)]
struct BufferCache {
    /// The cap read from [`TRACT_BUFFER_CACHE_MAX_BLOCK`] when the thread's scope
    /// started; zero while no scope is active.
    max_block: usize,
    buckets: Vec<Bucket>,
    /// Indices of the buckets holding blocks, for trimming.
    live: Vec<usize>,
    clock: u64,
}

/// The cached blocks of one size class and alignment, each with the clock
/// value of its release. `idle` counts the blocks at the bottom of `blocks`
/// that no allocation has taken since the bucket's last trim.
#[derive(Default, Debug)]
struct Bucket {
    blocks: Vec<(NonNull<u8>, u64)>,
    idle: usize,
    live: bool,
}

/// A size class and alignment: `size` is the request rounded up to four classes
/// per doubling (at least 16 bytes), `ix` its bucket index.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Slot {
    size: usize,
    ix: usize,
}

impl Slot {
    /// The slot of `layout`, or None when its alignment is over [`MAX_ALIGN`].
    #[inline]
    fn of(layout: Layout) -> Option<Slot> {
        if layout.align() > MAX_ALIGN {
            return None;
        }
        let last = layout.size().max(16) - 1;
        let shift = (usize::BITS - last.leading_zeros()) as usize - 3;
        let quarter = last >> shift;
        let class = shift * 4 + quarter - 4;
        Some(Slot {
            size: (quarter + 1) << shift,
            ix: class * ALIGNS + layout.align().trailing_zeros() as usize,
        })
    }

    fn layout(ix: usize) -> Layout {
        let (class, align) = (ix / ALIGNS, 1 << (ix % ALIGNS));
        let size = (class % 4 + 5) << (class / 4);
        unsafe { Layout::from_size_align_unchecked(size, align) }
    }
}

/// Run `f` with the thread's buffer cache serving its blob allocations and
/// collecting its blob drops, then release the blocks `f` left idle.
pub fn scope<R>(f: impl FnOnce() -> R) -> R {
    let entered = with_cache(|cache| {
        if cache.max_block > 0 {
            return false;
        }
        cache.max_block = TRACT_BUFFER_CACHE_MAX_BLOCK.get();
        cache.max_block > 0
    });
    if entered != Some(true) {
        return f();
    }
    let _guard = ScopeGuard;
    f()
}

impl BufferCache {
    fn stamp(&self, ix: usize) -> Option<u64> {
        Some(self.buckets.get(ix)?.blocks.last()?.1)
    }

    /// Take the last released block of `ix`'s bucket, else the most recently
    /// released block of the next three classes of its alignment.
    fn pop(&mut self, ix: usize) -> Option<(NonNull<u8>, usize)> {
        let ix = if self.stamp(ix).is_some() {
            ix
        } else {
            (1..4)
                .map(|step| ix + step * ALIGNS)
                .filter_map(|ix| Some((ix, self.stamp(ix)?)))
                .max_by_key(|(_, stamp)| *stamp)?
                .0
        };
        let bucket = &mut self.buckets[ix];
        let (block, _) = bucket.blocks.pop()?;
        bucket.idle = bucket.idle.min(bucket.blocks.len());
        let size = Slot::layout(ix).size();
        // A reused block holds a previous tensor's bytes: debug builds scramble them so
        // reading an uninitialized tensor shows up instead of passing on stale data.
        #[cfg(debug_assertions)]
        unsafe {
            std::ptr::write_bytes(block.as_ptr(), 0xa5, size)
        };
        Some((block, size))
    }

    fn push(&mut self, block: NonNull<u8>, ix: usize) {
        if ix >= self.buckets.len() {
            self.buckets.resize_with(ix + 1, Bucket::default);
        }
        self.clock += 1;
        let bucket = &mut self.buckets[ix];
        bucket.blocks.push((block, self.clock));
        if !bucket.live {
            bucket.live = true;
            self.live.push(ix);
        }
    }

    fn trim(&mut self) {
        let buckets = &mut self.buckets;
        self.live.retain(|&ix| {
            let bucket = &mut buckets[ix];
            let layout = Slot::layout(ix);
            for (block, _) in bucket.blocks.drain(..bucket.idle) {
                unsafe { dealloc(block.as_ptr(), layout) };
            }
            bucket.idle = bucket.blocks.len();
            bucket.live = !bucket.blocks.is_empty();
            bucket.live
        });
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
        with_cache(|cache| {
            cache.trim();
            cache.max_block = 0;
        });
    }
}

fn with_cache<R>(f: impl FnOnce(&mut BufferCache) -> R) -> Option<R> {
    CACHE.try_with(|cache| Some(f(&mut *cache.try_borrow_mut().ok()?))).ok().flatten()
}

/// Allocate a block for `layout` (non-zero size). Inside a scope, a block under
/// the cap and aligned on at most [`MAX_ALIGN`] is rounded up to its size class
/// and taken from the thread's cache if it holds one; any other block comes from
/// the global allocator at the exact size. Returns the block and its size, at
/// least `layout.size()`: the size to give [`release`].
pub(crate) unsafe fn allocate(layout: Layout) -> (*mut u8, usize) {
    let Some(slot) = Slot::of(layout) else {
        return (unsafe { alloc(layout) }, layout.size());
    };
    match with_cache(|cache| (slot.size < cache.max_block).then(|| cache.pop(slot.ix))).flatten() {
        Some(Some((block, size))) => (block.as_ptr(), size),
        Some(None) => {
            let class = unsafe { Layout::from_size_align_unchecked(slot.size, layout.align()) };
            (unsafe { alloc(class) }, slot.size)
        }
        None => (unsafe { alloc(layout) }, layout.size()),
    }
}

/// Release `block`, of the layout `allocate` gave it: to the thread's cache if a
/// scope is active on it and the block is a size class under its cap, to the
/// global allocator otherwise.
pub(crate) unsafe fn release(block: NonNull<u8>, layout: Layout) {
    let kept = Slot::of(layout).filter(|slot| slot.size == layout.size()).and_then(|slot| {
        with_cache(|cache| {
            let fits = slot.size < cache.max_block;
            if fits {
                cache.push(block, slot.ix);
            }
            fits
        })
    });
    if kept != Some(true) {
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

    fn cached_sizes() -> Vec<usize> {
        CACHE.with_borrow(|cache| {
            cache.live.iter().map(|&ix| Slot::layout(ix).size()).collect::<Vec<_>>()
        })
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
    fn own_class_first_then_most_recently_released_block_up_to_twice_the_class() {
        reset();
        scope(|| {
            let (small, big, bigger, huge) = (blob(1000), blob(1500), blob(1200), blob(2100));
            let (small_ptr, big_ptr, huge_ptr) = (small.as_ptr(), big.as_ptr(), huge.as_ptr());
            drop(small);
            drop(huge);
            drop(bigger);
            drop(big);
            let first = blob(1000);
            assert_eq!(first.as_ptr(), small_ptr);
            let second = blob(1000);
            assert_eq!(second.as_ptr(), big_ptr);
            assert_ne!(blob(1000).as_ptr(), huge_ptr);
        });
    }

    #[test]
    fn size_classes_are_four_per_doubling_and_map_back() {
        let class = |size| Slot::of(Layout::from_size_align(size, 16).unwrap()).unwrap();
        let sizes: Vec<usize> =
            [1, 16, 17, 20, 21, 1000, 1024, 1025, 1100].map(|s| class(s).size).into();
        assert_eq!(sizes, [16, 16, 20, 20, 24, 1024, 1024, 1280, 1280]);
        for size in 1..5000 {
            for align in [1, 8, 16, 64, 128] {
                let slot = Slot::of(Layout::from_size_align(size, align).unwrap()).unwrap();
                assert!(slot.size >= size && slot.size < 2 * size.max(16));
                assert_eq!(Slot::layout(slot.ix).size(), slot.size);
                assert_eq!(Slot::layout(slot.ix).align(), align);
            }
        }
        assert!(Slot::of(Layout::from_size_align(64, 256).unwrap()).is_none());
    }

    #[test]
    fn blocks_off_the_size_classes_or_over_aligned_bypass_the_cache() {
        reset();
        let exact = blob(1000);
        let wide = unsafe { Blob::new_for_size_and_align(1024, 256) };
        scope(|| {
            drop(exact);
            drop(wide);
            drop(unsafe { Blob::new_for_size_and_align(1024, 256) });
        });
        assert_eq!(cached(), 0);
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
        assert_eq!(cached_sizes(), [1024]);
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
