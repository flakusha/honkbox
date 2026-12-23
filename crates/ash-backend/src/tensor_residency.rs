//! Device-local persistent tensor residency.
//!
//! One bounded device-local pool per request: a single backing allocation is
//! split by [`SubAllocator`] into aligned tensor regions, and each region is
//! handed out through a generation-checked [`TensorHandle`]. Handles are
//! request-scoped, so a handle from one [`TensorStore`] can never resolve
//! against another, and a freed handle can never touch a reused region.
//!
//! The store owns the region/lifetime bookkeeping and the observability
//! counters ([`TensorStats`]); a [`TensorBackend`] owns the actual transfers.
//! [`VulkanTensorArena`] is the device-local implementation (one
//! `DEVICE_LOCAL` storage buffer plus a host-visible staging buffer and
//! `vkCmdCopyBuffer` transfers). Tests drive the same store through a
//! recording backend, so sizing, lifetime, refusal and reuse are provable
//! without a GPU.
//!
//! Allocation demand plugs into the existing admission surfaces rather than
//! a second ledger: [`TensorStoreConfig::capacity_requirements`] feeds
//! [`crate::device::PhysicalDeviceInfo::admit`], and
//! [`TensorStoreConfig::demand`] is the existing `honkbox-residency`
//! [`Demand`] the server already leases against.

use crate::{VkError, device::CapacityRequirements};
use honkbox_residency::{Capacities, Demand};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Round `value` up to the next multiple of `alignment`.
///
/// `alignment` must be a non-zero power of two; `None` on a bad alignment or
/// when the rounded value would overflow `u64`.
pub fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if !alignment.is_power_of_two() {
        return None;
    }
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
}

fn refuse(capability: &'static str, required: u64, available: u64) -> VkError {
    VkError::InsufficientCapacity {
        capability,
        required,
        available,
    }
}

/// Split a transfer of `len` bytes at `offset` into binding ranges of at most
/// `limit` bytes.
///
/// Refuses an empty transfer or a zero limit, naming the bounding capability,
/// so an oversized binding is either chunked explicitly or rejected with the
/// limit that refused it.
fn binding_ranges(
    offset: u64,
    len: u64,
    limit: u64,
) -> Result<impl Iterator<Item = Region>, VkError> {
    if len == 0 {
        return Err(refuse("tensorBindingBytes", 1, 0));
    }
    if limit == 0 {
        return Err(refuse("tensorBindingLimit", 1, 0));
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse("tensorBindingBytes", offset, u64::MAX))?;
    let mut next = offset;
    Ok(std::iter::from_fn(move || {
        if next >= end {
            return None;
        }
        let size = (end - next).min(limit);
        let range = Region { offset: next, size };
        next += size;
        Some(range)
    }))
}

/// A byte span inside the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    /// Byte offset from the start of the pool.
    pub offset: u64,
    /// Region size in bytes (already aligned).
    pub size: u64,
}

/// What to allocate: a diagnostic name and the unaligned payload size.
///
/// The pool's alignment is applied to `bytes`; the handle's region is always
/// at least `bytes` long and starts on the pool alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpec {
    /// Stable diagnostic name (`"qwen.layer0.qkv.weight"`).
    pub name: &'static str,
    /// Unaligned payload size in bytes.
    pub bytes: u64,
}

impl TensorSpec {
    /// A tensor of `bytes` payload bytes under `name`.
    pub const fn new(name: &'static str, bytes: u64) -> Self {
        Self { name, bytes }
    }
}

/// Storage type of a resident tensor region.
///
/// Only layouts the native backend can already name are listed; a new GGUF
/// code is added here with its block geometry instead of a per-code weight
/// enum and loader copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageDtype {
    /// Opaque bytes with no element interpretation.
    Bytes,
    /// 32-bit float, 4 bytes per element.
    F32,
    /// IEEE 16-bit float, 2 bytes per element.
    F16,
    /// bfloat16, 2 bytes per element.
    Bf16,
    /// Q8_0 blocks: 32 values in 34 bytes (16-bit scale plus 32 `i8`).
    Q8_0,
}

impl StorageDtype {
    /// Bytes needed for `elements` values.
    ///
    /// `None` when the dtype has no fixed element layout ([`Self::Bytes`]) or
    /// the size overflows `u64`.
    pub fn byte_len(self, elements: u64) -> Option<u64> {
        match self {
            Self::Bytes => None,
            Self::F32 => elements.checked_mul(4),
            Self::F16 | Self::Bf16 => elements.checked_mul(2),
            Self::Q8_0 => elements.checked_add(31)?.checked_div(32)?.checked_mul(34),
        }
    }
}

/// Typed metadata for one resident tensor region.
///
/// `generation` is the store generation the bytes were written at. Lookup is
/// keyed by identity plus generation ([`TensorIdentity`]), so a mutated tensor
/// can never resolve to stale device data: mutation bumps the generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorMeta {
    dtype: StorageDtype,
    elements: u64,
    byte_len: u64,
    generation: u64,
}

impl TensorMeta {
    /// Validate typed metadata: non-empty storage that fits `dtype`'s layout.
    pub fn new(
        dtype: StorageDtype,
        elements: u64,
        byte_len: u64,
        generation: u64,
    ) -> Result<Self, VkError> {
        if byte_len == 0 {
            return Err(refuse("tensorMetaBytes", 1, 0));
        }
        if let Some(required) = dtype.byte_len(elements)
            && required > byte_len
        {
            return Err(refuse("tensorMetaBytes", required, byte_len));
        }
        Ok(Self {
            dtype,
            elements,
            byte_len,
            generation,
        })
    }

    /// Storage type of the region.
    pub const fn dtype(&self) -> StorageDtype {
        self.dtype
    }

    /// Number of logical elements.
    pub const fn elements(&self) -> u64 {
        self.elements
    }

    /// Payload bytes (the unaligned size the region was allocated for).
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Store generation these bytes were written at.
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// Identity of one resident tensor at one generation.
///
/// A lookup with the same name but an older generation misses, so a bumped
/// (mutated) weight is never served from stale device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorIdentity {
    name: &'static str,
    generation: u64,
}

impl TensorIdentity {
    /// Identity of the tensor called `name` as written at `generation`.
    pub const fn new(name: &'static str, generation: u64) -> Self {
        Self { name, generation }
    }

    /// Diagnostic tensor name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Generation the caller expects the bytes to be from.
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// First-fit, alignment-aware sub-allocator over one fixed-capacity region.
///
/// Free spans are kept sorted and coalesced; double frees and unknown spans
/// are rejected rather than corrupting the free list.
#[derive(Debug)]
pub struct SubAllocator {
    capacity: u64,
    alignment: u64,
    free: Vec<Region>,
    allocated: Vec<Region>,
}

impl SubAllocator {
    /// A pool of `capacity` bytes split on `alignment` boundaries.
    pub fn new(capacity: u64, alignment: u64) -> Result<Self, VkError> {
        if capacity == 0 {
            return Err(refuse("tensorPoolBytes", 1, 0));
        }
        if !alignment.is_power_of_two() {
            return Err(refuse("tensorAlignment", alignment, 1));
        }
        Ok(Self {
            capacity,
            alignment,
            free: vec![Region {
                offset: 0,
                size: capacity,
            }],
            allocated: Vec::new(),
        })
    }

    /// The pool capacity this allocator manages.
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// The alignment every returned region starts on.
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Reserve the first free span that fits `size`, aligned up.
    pub fn allocate(&mut self, size: u64) -> Result<Region, VkError> {
        if size == 0 {
            return Err(refuse("tensorRegionBytes", 1, 0));
        }
        let size = align_up(size, self.alignment)
            .ok_or_else(|| refuse("tensorRegionBytes", size, u64::MAX))?;
        for index in 0..self.free.len() {
            let free = self.free[index];
            let Some(offset) = align_up(free.offset, self.alignment) else {
                continue;
            };
            let Some(end) = offset.checked_add(size) else {
                continue;
            };
            let Some(limit) = free.offset.checked_add(free.size) else {
                continue;
            };
            if end > limit {
                continue;
            }
            self.free.remove(index);
            if end < limit {
                self.free.insert(
                    index,
                    Region {
                        offset: end,
                        size: limit - end,
                    },
                );
            }
            if offset > free.offset {
                self.free.insert(
                    index,
                    Region {
                        offset: free.offset,
                        size: offset - free.offset,
                    },
                );
            }
            let region = Region { offset, size };
            let insert = match self
                .allocated
                .binary_search_by_key(&offset, |region| region.offset)
            {
                Ok(index) | Err(index) => index,
            };
            self.allocated.insert(insert, region);
            return Ok(region);
        }
        Err(refuse("tensorPoolFreeBytes", size, self.largest_free()))
    }

    /// Return a region previously handed out by [`Self::allocate`].
    pub fn free(&mut self, region: Region) -> Result<(), VkError> {
        let Ok(index) = self
            .allocated
            .binary_search_by_key(&region.offset, |allocated| allocated.offset)
        else {
            return Err(VkError::Device(
                "tensor region is not allocated (double free?)".into(),
            ));
        };
        if self.allocated[index] != region {
            return Err(VkError::Device("tensor region size mismatch".into()));
        }
        self.allocated.remove(index);
        let insert = match self
            .free
            .binary_search_by_key(&region.offset, |free| free.offset)
        {
            Ok(index) | Err(index) => index,
        };
        self.free.insert(insert, region);
        self.coalesce();
        Ok(())
    }

    /// Sum of live allocations in bytes.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
            .iter()
            .fold(0, |total, region| total.saturating_add(region.size))
    }

    /// Sum of free spans in bytes.
    pub fn free_bytes(&self) -> u64 {
        self.free
            .iter()
            .fold(0, |total, region| total.saturating_add(region.size))
    }

    /// Largest single free span (what one allocation can still take).
    pub fn largest_free(&self) -> u64 {
        self.free
            .iter()
            .map(|region| region.size)
            .max()
            .unwrap_or(0)
    }

    fn coalesce(&mut self) {
        let mut merged: Vec<Region> = Vec::with_capacity(self.free.len());
        for region in self.free.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.offset.checked_add(last.size) == Some(region.offset)
            {
                last.size = last.size.saturating_add(region.size);
            } else {
                merged.push(region);
            }
        }
        self.free = merged;
    }
}

/// One pool's geometry: device-local capacity, sub-allocation alignment and
/// host-visible staging bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorStoreConfig {
    capacity: u64,
    alignment: u64,
    staging: u64,
}

impl TensorStoreConfig {
    /// Validate a pool geometry. `capacity` and `staging` must be non-zero and
    /// `alignment` a power of two.
    pub fn new(capacity: u64, alignment: u64, staging: u64) -> Result<Self, VkError> {
        if capacity == 0 {
            return Err(refuse("tensorPoolBytes", 1, 0));
        }
        if !alignment.is_power_of_two() {
            return Err(refuse("tensorAlignment", alignment, 1));
        }
        if staging == 0 {
            return Err(refuse("tensorStagingBytes", 1, 0));
        }
        Ok(Self {
            capacity,
            alignment,
            staging,
        })
    }

    /// Device-local pool bytes.
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Sub-allocation alignment.
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Host-visible staging bytes (also the largest single transfer).
    pub const fn staging(&self) -> u64 {
        self.staging
    }

    /// The existing device admission request: the pool must fit the device's
    /// `maxStorageBufferRange`.
    pub fn capacity_requirements(&self) -> CapacityRequirements {
        CapacityRequirements {
            storage_range: self.capacity,
            ..CapacityRequirements::default()
        }
    }

    /// The existing residency demand: one GPU slot, pool bytes as VRAM and
    /// staging as RAM. No second ledger exists here.
    pub fn demand(&self) -> Demand {
        Demand {
            gpu_slots: 1,
            vram_bytes: self.capacity,
            ram_bytes: self.staging,
            cpu_threads: 0,
        }
    }

    /// Refuse before any allocation when the configured residency
    /// capacities can never hold this pool.
    pub fn admit(&self, capacities: &Capacities) -> Result<(), VkError> {
        let demand = self.demand();
        if capacities.admits(demand) {
            return Ok(());
        }
        let (capability, required, available) =
            if capacities.vram_bytes > 0 && demand.vram_bytes > capacities.vram_bytes {
                (
                    "residencyVramBytes",
                    demand.vram_bytes,
                    capacities.vram_bytes,
                )
            } else if capacities.ram_bytes > 0 && demand.ram_bytes > capacities.ram_bytes {
                ("residencyRamBytes", demand.ram_bytes, capacities.ram_bytes)
            } else {
                (
                    "residencyGpuSlots",
                    u64::from(demand.gpu_slots),
                    u64::from(capacities.gpu_slots),
                )
            };
        Err(refuse(capability, required, available))
    }
}

/// Observability for one store: current bytes plus cumulative transfer counts.
///
/// Timings are the transfer phase only; no throughput is derived from them
/// (a throughput claim needs an interleaved measurement against the
/// host-visible path).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TensorStats {
    /// Live device-local region bytes.
    pub device_bytes: u64,
    /// Configured host staging bytes while the store is live.
    pub host_bytes: u64,
    /// Successful uploads.
    pub uploads: u64,
    /// Successful readbacks.
    pub readbacks: u64,
    /// Cumulative uploaded bytes.
    pub upload_bytes: u64,
    /// Cumulative readback bytes.
    pub readback_bytes: u64,
    /// Largest single transfer in bytes.
    pub peak_transfer_bytes: u64,
    /// Regions handed out.
    pub allocations: u64,
    /// Regions returned.
    pub frees: u64,
    /// Time spent inside backend uploads.
    pub upload_time: Duration,
    /// Time spent inside backend readbacks.
    pub readback_time: Duration,
    /// Cumulative allocations (monotonic).
    pub alloc_count: u64,
    /// Cumulative frees (monotonic).
    pub free_count: u64,
    /// Allocations that reused a freed slot.
    pub reuse_count: u64,
    /// Cumulative evictions (monotonic).
    pub evict_count: u64,
    /// Resident reuse hits (zeroed until a spill/cache tier exists).
    pub hit_count: u64,
    /// Residency misses (zeroed until a spill/cache tier exists).
    pub miss_count: u64,
    /// Live resident bytes (mirrors `device_bytes`).
    pub bytes_resident: u64,
    /// Peak live resident bytes.
    pub bytes_high_water: u64,
    /// Cumulative bytes freed or evicted.
    pub bytes_freed: u64,
    /// Cumulative transfer bytes (uploads + readbacks).
    pub transfer_bytes: u64,
    /// Spill bytes (zeroed until a spill tier exists).
    pub spill_bytes: u64,
}

/// A live tensor region. Handles are generation-checked and request-scoped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorHandle {
    slot: u32,
    generation: u64,
    request: u64,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    name: &'static str,
    region: Region,
    generation: u64,
    alive: bool,
    meta: Option<TensorMeta>,
}

/// The transfer backend a [`TensorStore`] drives.
///
/// The store owns region and lifetime bookkeeping; the backend only moves
/// bytes at a resolved offset. Implementations are the Vulkan arena and test
/// recorders.
pub trait TensorBackend {
    /// Copy `bytes` to the pool at `offset`.
    fn upload(&mut self, offset: u64, bytes: &[u8]) -> Result<(), VkError>;
    /// Copy `len` bytes from the pool at `offset`.
    fn readback(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, VkError>;
    /// Release every backing object. Called once by the store.
    fn release(&mut self);
}

static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);

/// One request's device-local tensor pool with checked lifetime.
///
/// Dropping the store releases every live region and the backend exactly
/// once (see [`Self::release`]).
pub struct TensorStore<B: TensorBackend> {
    config: TensorStoreConfig,
    allocator: SubAllocator,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    backend: B,
    request: u64,
    generation: u64,
    stats: TensorStats,
    released: bool,
}

impl<B: TensorBackend> TensorStore<B> {
    /// Build a store over an already-created backend.
    pub fn new(config: TensorStoreConfig, backend: B) -> Result<Self, VkError> {
        let allocator = SubAllocator::new(config.capacity(), config.alignment())?;
        Ok(Self {
            config,
            allocator,
            slots: Vec::new(),
            free_slots: Vec::new(),
            backend,
            request: NEXT_REQUEST.fetch_add(1, Ordering::Relaxed),
            generation: 1,
            stats: TensorStats {
                host_bytes: config.staging(),
                ..TensorStats::default()
            },
            released: false,
        })
    }

    /// Reserve an aligned region, refusing before any backend work when the
    /// pool cannot hold it.
    pub fn allocate(&mut self, spec: TensorSpec) -> Result<TensorHandle, VkError> {
        self.allocate_with_meta(spec, None)
    }

    /// Reserve an aligned region and record typed metadata for it.
    ///
    /// # Errors
    ///
    /// Metadata validation errors, plus everything [`Self::allocate`] refuses.
    pub fn allocate_typed(
        &mut self,
        spec: TensorSpec,
        dtype: StorageDtype,
        elements: u64,
    ) -> Result<TensorHandle, VkError> {
        let meta = TensorMeta::new(dtype, elements, spec.bytes, self.generation)?;
        self.allocate_with_meta(spec, Some(meta))
    }

    fn allocate_with_meta(
        &mut self,
        spec: TensorSpec,
        meta: Option<TensorMeta>,
    ) -> Result<TensorHandle, VkError> {
        if self.released {
            return Err(VkError::Device("tensor store already released".into()));
        }
        if spec.bytes == 0 {
            return Err(VkError::Device(format!(
                "tensor {} has zero size",
                spec.name
            )));
        }
        let size = align_up(spec.bytes, self.config.alignment())
            .ok_or_else(|| refuse("tensorBytes", spec.bytes, u64::MAX))?;
        let region = self.allocator.allocate(size)?;
        let generation = self.generation;
        self.generation = self.generation.wrapping_add(1);
        let (slot, reused_slot) = if let Some(index) = self.free_slots.pop() {
            let slot = &mut self.slots[usize::try_from(index).expect("slot index fits usize")];
            *slot = Slot {
                name: spec.name,
                region,
                generation,
                alive: true,
                meta,
            };
            (index, true)
        } else {
            let index = u32::try_from(self.slots.len())
                .map_err(|_| VkError::Device("tensor slot count overflow".into()))?;
            self.slots.push(Slot {
                name: spec.name,
                region,
                generation,
                alive: true,
                meta,
            });
            (index, false)
        };
        self.stats.allocations = self.stats.allocations.saturating_add(1);
        self.stats.alloc_count = self.stats.alloc_count.saturating_add(1);
        if reused_slot {
            self.stats.reuse_count = self.stats.reuse_count.saturating_add(1);
        }
        self.stats.device_bytes = self.stats.device_bytes.saturating_add(region.size);
        self.stats.bytes_resident = self.stats.device_bytes;
        self.stats.bytes_high_water = self.stats.bytes_high_water.max(self.stats.bytes_resident);
        Ok(TensorHandle {
            slot,
            generation,
            request: self.request,
        })
    }

    /// Upload `bytes` into the handle's region through the backend.
    pub fn upload(&mut self, handle: TensorHandle, bytes: &[u8]) -> Result<(), VkError> {
        let region = self.resolve(handle)?;
        let len = u64::try_from(bytes.len())
            .map_err(|_| VkError::Device("tensor upload too large".into()))?;
        self.check_transfer(region, len)?;
        let started = Instant::now();
        self.backend.upload(region.offset, bytes)?;
        self.stats.upload_time += started.elapsed();
        self.stats.uploads = self.stats.uploads.saturating_add(1);
        self.stats.upload_bytes = self.stats.upload_bytes.saturating_add(len);
        self.stats.transfer_bytes = self.stats.transfer_bytes.saturating_add(len);
        self.stats.peak_transfer_bytes = self.stats.peak_transfer_bytes.max(len);
        Ok(())
    }

    /// Read `len` bytes back from the handle's region through the backend.
    pub fn readback(&mut self, handle: TensorHandle, len: usize) -> Result<Vec<u8>, VkError> {
        let region = self.resolve(handle)?;
        let len =
            u64::try_from(len).map_err(|_| VkError::Device("tensor readback too large".into()))?;
        self.check_transfer(region, len)?;
        let started = Instant::now();
        let bytes = self.backend.readback(
            region.offset,
            usize::try_from(len).expect("u64 len fits usize"),
        )?;
        self.stats.readback_time += started.elapsed();
        self.stats.readbacks = self.stats.readbacks.saturating_add(1);
        self.stats.readback_bytes = self.stats.readback_bytes.saturating_add(len);
        self.stats.transfer_bytes = self.stats.transfer_bytes.saturating_add(len);
        self.stats.peak_transfer_bytes = self.stats.peak_transfer_bytes.max(len);
        Ok(bytes)
    }

    /// Upload `bytes` in binding ranges of at most the staging limit.
    ///
    /// [`Self::upload`] refuses a transfer larger than one binding; this
    /// splits it into explicit chunks instead, each a separate backend
    /// transfer counted in [`TensorStats`].
    ///
    /// # Errors
    ///
    /// A range past the region or an empty transfer, plus backend failures.
    pub fn upload_chunked(&mut self, handle: TensorHandle, bytes: &[u8]) -> Result<(), VkError> {
        let region = self.resolve(handle)?;
        let len = u64::try_from(bytes.len())
            .map_err(|_| VkError::Device("tensor upload too large".into()))?;
        if len > region.size {
            return Err(refuse("tensorRegionBytes", len, region.size));
        }
        let started = Instant::now();
        let mut done = 0_usize;
        for range in binding_ranges(region.offset, len, self.config.staging())? {
            let chunk = usize::try_from(range.size).expect("binding range fits usize");
            self.backend
                .upload(range.offset, &bytes[done..done + chunk])?;
            done += chunk;
            self.stats.uploads = self.stats.uploads.saturating_add(1);
            self.stats.upload_bytes = self.stats.upload_bytes.saturating_add(range.size);
            self.stats.transfer_bytes = self.stats.transfer_bytes.saturating_add(range.size);
            self.stats.peak_transfer_bytes = self.stats.peak_transfer_bytes.max(range.size);
        }
        self.stats.upload_time += started.elapsed();
        Ok(())
    }

    /// Read `len` bytes back in binding ranges of at most the staging limit.
    ///
    /// # Errors
    ///
    /// A range past the region, plus backend failures.
    pub fn readback_chunked(
        &mut self,
        handle: TensorHandle,
        len: usize,
    ) -> Result<Vec<u8>, VkError> {
        let region = self.resolve(handle)?;
        let len =
            u64::try_from(len).map_err(|_| VkError::Device("tensor readback too large".into()))?;
        if len > region.size {
            return Err(refuse("tensorRegionBytes", len, region.size));
        }
        let capacity = usize::try_from(len).expect("u64 len fits usize");
        let mut bytes = Vec::with_capacity(capacity);
        let started = Instant::now();
        for range in binding_ranges(region.offset, len, self.config.staging())? {
            let chunk = usize::try_from(range.size).expect("binding range fits usize");
            bytes.extend_from_slice(&self.backend.readback(range.offset, chunk)?);
            self.stats.readbacks = self.stats.readbacks.saturating_add(1);
            self.stats.readback_bytes = self.stats.readback_bytes.saturating_add(range.size);
            self.stats.transfer_bytes = self.stats.transfer_bytes.saturating_add(range.size);
            self.stats.peak_transfer_bytes = self.stats.peak_transfer_bytes.max(range.size);
        }
        self.stats.readback_time += started.elapsed();
        Ok(bytes)
    }

    /// Return a region. The handle is dead afterwards; a later allocation may
    /// reuse the slot with a new generation.
    pub fn free(&mut self, handle: TensorHandle) -> Result<(), VkError> {
        let region = self.resolve(handle)?;
        self.allocator.free(region)?;
        let index = usize::try_from(handle.slot).expect("slot index fits usize");
        self.slots[index].alive = false;
        self.stats.device_bytes = self.stats.device_bytes.saturating_sub(region.size);
        self.stats.bytes_resident = self.stats.device_bytes;
        self.stats.bytes_freed = self.stats.bytes_freed.saturating_add(region.size);
        self.stats.frees = self.stats.frees.saturating_add(1);
        self.stats.free_count = self.stats.free_count.saturating_add(1);
        self.free_slots.push(handle.slot);
        Ok(())
    }

    /// Evict a live region. Like [`Self::free`], but counted as an eviction.
    pub fn evict(&mut self, handle: TensorHandle) -> Result<(), VkError> {
        let region = self.resolve(handle)?;
        self.allocator.free(region)?;
        let index = usize::try_from(handle.slot).expect("slot index fits usize");
        self.slots[index].alive = false;
        self.stats.device_bytes = self.stats.device_bytes.saturating_sub(region.size);
        self.stats.bytes_resident = self.stats.device_bytes;
        self.stats.bytes_freed = self.stats.bytes_freed.saturating_add(region.size);
        self.stats.evict_count = self.stats.evict_count.saturating_add(1);
        self.free_slots.push(handle.slot);
        Ok(())
    }

    /// The region behind a live handle (a stale or foreign handle fails by
    /// name).
    pub fn resolve(&self, handle: TensorHandle) -> Result<Region, VkError> {
        if handle.request != self.request {
            return Err(VkError::Device(
                "tensor handle belongs to another request".into(),
            ));
        }
        let index = usize::try_from(handle.slot)
            .map_err(|_| VkError::Device("tensor handle out of range".into()))?;
        let slot = self
            .slots
            .get(index)
            .ok_or_else(|| VkError::Device("tensor handle out of range".into()))?;
        if !slot.alive {
            return Err(VkError::Device(format!(
                "tensor {} already freed",
                slot.name
            )));
        }
        if slot.generation != handle.generation {
            return Err(VkError::Device(format!(
                "stale tensor handle: {}",
                slot.name
            )));
        }
        Ok(slot.region)
    }

    /// Typed metadata behind a live handle, when it was allocated typed.
    ///
    /// # Errors
    ///
    /// The same stale/foreign-handle errors as [`Self::resolve`].
    pub fn meta(&self, handle: TensorHandle) -> Result<Option<TensorMeta>, VkError> {
        self.resolve(handle)?;
        let index = usize::try_from(handle.slot).expect("slot index fits usize");
        Ok(self.slots[index].meta)
    }

    /// The live handle matching `identity` exactly (name and generation).
    ///
    /// A stale generation never matches, so a mutated tensor is not found.
    pub fn find(&self, identity: TensorIdentity) -> Option<TensorHandle> {
        self.slots
            .iter()
            .enumerate()
            .find(|(_, slot)| {
                slot.alive && slot.name == identity.name && slot.generation == identity.generation
            })
            .map(|(index, slot)| TensorHandle {
                slot: u32::try_from(index).expect("slot index fits u32"),
                generation: slot.generation,
                request: self.request,
            })
    }

    /// Record an in-place mutation of the handle's region.
    ///
    /// The slot generation is bumped, so every outstanding handle for it
    /// (including `handle`) becomes stale and the returned handle is the only
    /// live one. Recorded metadata follows the bump, so identity-plus-
    /// generation lookups can never alias the pre-mutation bytes.
    ///
    /// # Errors
    ///
    /// The same stale/foreign-handle errors as [`Self::resolve`].
    pub fn invalidate(&mut self, handle: TensorHandle) -> Result<TensorHandle, VkError> {
        self.resolve(handle)?;
        let generation = self.generation;
        self.generation = self.generation.wrapping_add(1);
        let index = usize::try_from(handle.slot).expect("slot index fits usize");
        let slot = &mut self.slots[index];
        slot.generation = generation;
        if let Some(meta) = &mut slot.meta {
            meta.generation = generation;
        }
        Ok(TensorHandle {
            slot: handle.slot,
            generation,
            request: self.request,
        })
    }

    /// Current counters.
    pub const fn stats(&self) -> TensorStats {
        self.stats
    }

    /// The configured geometry.
    pub const fn config(&self) -> TensorStoreConfig {
        self.config
    }

    /// Free every live region and release the backend once. Idempotent.
    pub fn release(&mut self) {
        if self.released {
            return;
        }
        for index in 0..self.slots.len() {
            let slot = self.slots[index];
            if slot.alive {
                if self.allocator.free(slot.region).is_ok() {
                    self.stats.device_bytes =
                        self.stats.device_bytes.saturating_sub(slot.region.size);
                    self.stats.bytes_resident = self.stats.device_bytes;
                }
                self.slots[index].alive = false;
            }
        }
        self.free_slots.clear();
        self.backend.release();
        self.stats.host_bytes = 0;
        self.released = true;
    }

    fn check_transfer(&self, region: Region, len: u64) -> Result<(), VkError> {
        if len > region.size {
            return Err(refuse("tensorRegionBytes", len, region.size));
        }
        if len > self.config.staging() {
            return Err(refuse("tensorStagingBytes", len, self.config.staging()));
        }
        Ok(())
    }
}

impl<B: TensorBackend> Drop for TensorStore<B> {
    fn drop(&mut self) {
        self.release();
    }
}

/// One device-local pool plus host staging and the copy command resources.
///
/// The pool buffer is bound to `DEVICE_LOCAL` memory; staging is
/// host-visible and host-coherent. Uploads and readbacks are named transfer
/// points, each a staging write/read around one buffer copy.
pub struct VulkanTensorArena<'a> {
    device: &'a crate::device::VulkanDevice,
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
    staging: ash::vk::Buffer,
    staging_memory: ash::vk::DeviceMemory,
    command_pool: ash::vk::CommandPool,
    command: ash::vk::CommandBuffer,
    capacity: u64,
    staging_size: u64,
    released: bool,
}

impl<'a> VulkanTensorArena<'a> {
    /// Allocate the device-local pool and host staging on `device`.
    pub fn new(
        device: &'a crate::device::VulkanDevice,
        capacity: u64,
        staging: u64,
    ) -> Result<Self, VkError> {
        use ash::vk;
        if capacity == 0 {
            return Err(refuse("tensorPoolBytes", 1, 0));
        }
        if staging == 0 {
            return Err(refuse("tensorStagingBytes", 1, 0));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let (buffer, memory) = allocate_buffer(
            device,
            capacity,
            usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            "deviceLocalMemory",
        )?;
        let (staging_buffer, staging_memory) = match allocate_buffer(
            device,
            staging,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            "hostVisibleCoherentMemory",
        ) {
            Ok(pair) => pair,
            Err(error) => {
                raw_destroy(device, buffer, memory);
                return Err(error);
            }
        };
        let command_pool = match crate::raw::create_command_pool(
            device.logical(),
            device.compute_queue_family(),
        ) {
            Ok(pool) => pool,
            Err(error) => {
                raw_destroy(device, staging_buffer, staging_memory);
                raw_destroy(device, buffer, memory);
                return Err(error);
            }
        };
        let command = match crate::raw::allocate_command_buffer(device.logical(), command_pool) {
            Ok(command) => command,
            Err(error) => {
                crate::raw::destroy_command_pool(device.logical(), command_pool);
                raw_destroy(device, staging_buffer, staging_memory);
                raw_destroy(device, buffer, memory);
                return Err(error);
            }
        };
        Ok(Self {
            device,
            buffer,
            memory,
            staging: staging_buffer,
            staging_memory,
            command_pool,
            command,
            capacity,
            staging_size: staging,
            released: false,
        })
    }

    /// The device-local pool capacity.
    pub const fn capacity(&self) -> u64 {
        self.capacity
    }

    /// The host staging capacity (largest single transfer).
    pub const fn staging(&self) -> u64 {
        self.staging_size
    }

    fn copy(
        &self,
        src: ash::vk::Buffer,
        dst: ash::vk::Buffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), VkError> {
        let device = self.device.logical();
        crate::raw::reset_command_buffer(device, self.command)?;
        crate::raw::record_copy_buffer(
            device,
            self.command,
            src,
            dst,
            src_offset,
            dst_offset,
            size,
        )?;
        let fence = crate::raw::create_fence(device)?;
        let submitted =
            crate::raw::submit_and_wait(device, self.device.compute_queue(), self.command, fence);
        crate::raw::destroy_fence(device, fence);
        submitted
    }

    fn checked_offset(&self, offset: u64, len: u64) -> Result<(), VkError> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| refuse("tensorRegionBytes", offset, u64::MAX))?;
        if end > self.capacity {
            return Err(refuse("tensorPoolBytes", end, self.capacity));
        }
        if len > self.staging_size {
            return Err(refuse("tensorStagingBytes", len, self.staging_size));
        }
        Ok(())
    }
}

impl TensorBackend for VulkanTensorArena<'_> {
    fn upload(&mut self, offset: u64, bytes: &[u8]) -> Result<(), VkError> {
        let len = u64::try_from(bytes.len())
            .map_err(|_| VkError::Device("tensor upload too large".into()))?;
        self.checked_offset(offset, len)?;
        let device = self.device.logical();
        crate::raw::write_host_memory(device, self.staging_memory, bytes)?;
        self.copy(self.staging, self.buffer, 0, offset, len)
    }

    fn readback(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, VkError> {
        let len =
            u64::try_from(len).map_err(|_| VkError::Device("tensor readback too large".into()))?;
        self.checked_offset(offset, len)?;
        self.copy(self.buffer, self.staging, offset, 0, len)?;
        crate::raw::read_host_memory(
            self.device.logical(),
            self.staging_memory,
            usize::try_from(len).expect("u64 len fits usize"),
        )
    }

    fn release(&mut self) {
        if self.released {
            return;
        }
        let device = self.device.logical();
        crate::raw::destroy_command_pool(device, self.command_pool);
        crate::raw::destroy_buffer(device, self.staging);
        crate::raw::free_memory(device, self.staging_memory);
        crate::raw::destroy_buffer(device, self.buffer);
        crate::raw::free_memory(device, self.memory);
        self.released = true;
    }
}

impl Drop for VulkanTensorArena<'_> {
    fn drop(&mut self) {
        TensorBackend::release(self);
    }
}

impl<'a> TensorStore<VulkanTensorArena<'a>> {
    /// Admit the pool against the selected device's storage range, then
    /// allocate the device-local arena.
    pub fn with_vulkan(
        device: &'a crate::device::VulkanDevice,
        config: TensorStoreConfig,
    ) -> Result<Self, VkError> {
        device.info.admit(&config.capacity_requirements())?;
        let arena = VulkanTensorArena::new(device, config.capacity(), config.staging())?;
        Self::new(config, arena)
    }
}

fn allocate_buffer(
    device: &crate::device::VulkanDevice,
    size: u64,
    usage: ash::vk::BufferUsageFlags,
    flags: ash::vk::MemoryPropertyFlags,
    capability: &'static str,
) -> Result<(ash::vk::Buffer, ash::vk::DeviceMemory), VkError> {
    let logical = device.logical();
    let buffer = crate::raw::create_buffer(logical, size, usage)?;
    let requirements = crate::raw::buffer_memory_requirements(logical, buffer);
    let Some(type_index) = memory_type_index(device, requirements, flags) else {
        crate::raw::destroy_buffer(logical, buffer);
        return Err(refuse(capability, size, 0));
    };
    let memory = match crate::raw::allocate_memory(logical, requirements.size, type_index) {
        Ok(memory) => memory,
        Err(error) => {
            crate::raw::destroy_buffer(logical, buffer);
            return Err(error);
        }
    };
    if let Err(error) = crate::raw::bind_buffer_memory(logical, buffer, memory, 0) {
        crate::raw::free_memory(logical, memory);
        crate::raw::destroy_buffer(logical, buffer);
        return Err(error);
    }
    Ok((buffer, memory))
}

fn raw_destroy(
    device: &crate::device::VulkanDevice,
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
) {
    crate::raw::destroy_buffer(device.logical(), buffer);
    crate::raw::free_memory(device.logical(), memory);
}

fn memory_type_index(
    device: &crate::device::VulkanDevice,
    requirements: ash::vk::MemoryRequirements,
    flags: ash::vk::MemoryPropertyFlags,
) -> Option<u32> {
    let properties =
        crate::raw::physical_device_memory_properties(device.instance(), device.physical());
    (0..properties.memory_type_count).find(|&index| {
        let slot = usize::try_from(index).expect("memory type index fits usize");
        let kind = properties.memory_types[slot];
        requirements.memory_type_bits & (1u32 << index) != 0 && kind.property_flags.contains(flags)
    })
}

#[cfg(test)]
#[path = "tensor_residency/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tensor_residency/device_tests.rs"]
mod device_tests;
