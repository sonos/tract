use std::fmt::{self, Display};
use std::sync::OnceLock;

use tract_core::internal::*;

use super::DeviceTensor;
use crate::device::get_context;

/// Host storage for a tensor whose bytes are still on a device.
///
/// A device tensor crosses the model boundary wrapped in one of these. The
/// result is a host tensor as far as facts, datum type and shape go, but
/// nothing is copied back until something reads the bytes: `as_bytes`,
/// `as_slice`, `try_as_plain_ram` and friends materialize it once and keep the
/// result, and a caller that only hands it to the next `run()` never pays a
/// readback at all, because `DeviceSync` takes the device tensor back out of
/// it.
///
/// Only owned device tensors belong here. A view borrows a buffer whose
/// contents are only good for the turn, so it is copied out at the boundary
/// rather than held.
#[derive(Debug)]
pub struct LazyHostStorage {
    /// Dropped once the host side is written to: a mutated tensor is a plain
    /// host tensor and must not alias a device buffer anyone else holds.
    device: Option<DeviceTensor>,
    host: OnceLock<Arc<Tensor>>,
}

impl LazyHostStorage {
    /// Wrap a device tensor whose bytes are to be read later.
    ///
    /// Waits for the work producing those bytes before wrapping: the wait
    /// belongs to the thread that queued the work, and a reader is free to be
    /// another one -- a Metal stream is thread-local, so a wait deferred to the
    /// reader would be a wait on an empty queue and the bytes would be read
    /// before the device wrote them.
    pub fn new(device: DeviceTensor) -> TractResult<Self> {
        ensure!(
            !device.is_exotic(),
            "A lazy host tensor stands in for plain host bytes, and {device:?} would come back as its own storage"
        );
        get_context()?.synchronize()?;
        Ok(LazyHostStorage { device: Some(device), host: OnceLock::new() })
    }

    /// The device tensor still backing this storage, if it has not been
    /// detached by a host-side mutation.
    pub fn device(&self) -> Option<&DeviceTensor> {
        self.device.as_ref()
    }

    /// True once the bytes have been brought back to host.
    pub fn is_materialized(&self) -> bool {
        self.host.get().is_some()
    }

    pub fn datum_type(&self) -> DatumType {
        match (&self.device, self.host.get()) {
            (Some(d), _) => d.datum_type(),
            (None, Some(h)) => h.datum_type(),
            (None, None) => DatumType::U8,
        }
    }

    pub fn shape(&self) -> TVec<usize> {
        match (&self.device, self.host.get()) {
            (Some(d), _) => d.shape().into(),
            (None, Some(h)) => h.shape().into(),
            (None, None) => tvec![],
        }
    }

    /// Wrap into a `Tensor` carrying the device tensor's datum type and shape.
    pub fn into_tensor(self) -> Tensor {
        let dt = self.datum_type();
        let shape = self.shape();
        // SAFETY: the plain bytes exposed are the readback of the device tensor this `dt` and
        // `shape` come from.
        unsafe { Tensor::from_storage(dt, &shape, self) }
    }

    /// The host tensor, brought back from the device on the first call.
    ///
    /// Kept as the `Arc` the device tensor handed out rather than a tensor of
    /// our own: on a unified-memory backend the device buffer wraps that very
    /// allocation and the backend keeps a share of it, so taking ownership is
    /// never possible and copying would spend a full readback to own bytes we
    /// can already read. Sharing them is free, and safe because everything
    /// handed out from here is immutable -- a write goes through `as_plain_ram_mut`,
    /// which copies out of the `Arc` first.
    fn materialize(&self) -> TractResult<&Arc<Tensor>> {
        if let Some(host) = self.host.get() {
            return Ok(host);
        }
        let device = self
            .device
            .as_ref()
            .context("Lazy host storage has neither a device tensor nor host bytes")?;
        let host = device.to_host().context("While materializing a lazy host tensor")?;
        Ok(self.host.get_or_init(|| host))
    }
}

impl PartialEq for LazyHostStorage {
    fn eq(&self, other: &Self) -> bool {
        match (&self.device, &other.device) {
            (Some(a), Some(b)) => a == b,
            (None, None) => self.host.get() == other.host.get(),
            _ => false,
        }
    }
}

impl Eq for LazyHostStorage {}

impl Display for LazyHostStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.host.get() {
            Some(host) => write!(f, "LazyHost(materialized): {{ {host:?} }}"),
            None => {
                write!(f, "LazyHost(on device): {{ {:?} {:?} }}", self.datum_type(), self.shape())
            }
        }
    }
}

impl TensorStorage for LazyHostStorage {
    fn byte_len(&self) -> usize {
        match (&self.device, self.host.get()) {
            (Some(d), _) => d.len() * d.datum_type().size_of(),
            (None, Some(h)) => h.len() * h.datum_type().size_of(),
            (None, None) => 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.byte_len() == 0
    }

    fn deep_clone(&self) -> Box<dyn TensorStorage> {
        // Shares whatever has been materialized; a write on either side copies
        // it out first, so the two stay independent as the contract requires.
        let host = OnceLock::new();
        if let Some(h) = self.host.get() {
            let _ = host.set(Arc::clone(h));
        }
        Box::new(LazyHostStorage { device: self.device.clone(), host })
    }

    fn as_plain_ram(&self) -> Option<&PlainStorage> {
        // Cheap predicate: answers what is here now, never triggers a readback.
        self.host.get().and_then(|h| h.as_plain_ram_storage())
    }

    unsafe fn as_plain_ram_mut(&mut self) -> Option<&mut PlainStorage> {
        self.materialize().ok()?;
        // Writing to the host side detaches the device tensor: from here on
        // this is an ordinary host tensor, and nothing aliases device memory.
        // make_mut copies the bytes out only if the backend is still sharing
        // them, which is exactly when writing through would reach the device.
        self.device = None;
        // SAFETY: forwards this method's own contract to the host tensor it stands for.
        unsafe { Arc::make_mut(self.host.get_mut()?).as_plain_ram_storage_mut() }
    }

    fn into_plain_ram(self: Box<Self>) -> Option<PlainStorage> {
        let me = *self;
        me.materialize().ok()?;
        let host = me.host.into_inner()?;
        let host = Arc::try_unwrap(host).unwrap_or_else(|shared| (*shared).clone());
        host.into_blob().ok().map(PlainStorage::from)
    }

    fn dyn_hash(&self, _state: &mut dyn std::hash::Hasher) {
        // no meaningful hash for device memory, as for DeviceTensor
    }

    fn exotic_fact(&self, _shape: &[usize]) -> TractResult<Option<Box<dyn ExoticFact>>> {
        // A lazily-materialized host tensor is a plain host tensor: it carries
        // its real datum type and shape, and no exotic fact.
        Ok(None)
    }

    fn is_exotic(&self) -> bool {
        false
    }

    fn in_ram(&self) -> bool {
        self.is_materialized()
    }

    fn materialize_plain_ram(&self) -> TractResult<&PlainStorage> {
        self.materialize()?
            .as_plain_ram_storage()
            .context("Device readback did not produce plain storage")
    }

    /// Bytes still on the device are sliced there, and the slice stays lazy: an
    /// application truncating state it hands straight back to the next `run()`
    /// never brings either side across. Once they are here the generic copy is
    /// the cheaper path, and a host-side write has detached the device tensor,
    /// leaving nothing to ask.
    fn slice(
        &self,
        dt: DatumType,
        shape: &[usize],
        axis: usize,
        start: usize,
        end: usize,
    ) -> TractResult<Option<Tensor>> {
        if self.is_materialized() {
            return Ok(None);
        }
        let Some(device) = self.device.as_ref() else { return Ok(None) };
        let Some(sliced) = device.slice_on_device(dt, shape, axis, start, end)? else {
            return Ok(None);
        };
        Ok(Some(Self::new(sliced)?.into_tensor()))
    }
}
