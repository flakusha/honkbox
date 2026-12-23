use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// Bytes and calls a recording backend observed, kept alive past the store.
#[derive(Default)]
struct Recorded {
    memory: BTreeMap<u64, u8>,
    uploads: Vec<(u64, usize)>,
    readbacks: Vec<(u64, usize)>,
    releases: usize,
}

#[derive(Clone, Default)]
struct Recorder(Rc<RefCell<Recorded>>);

struct RecordingBackend {
    recorder: Recorder,
}

impl RecordingBackend {
    fn new() -> (Self, Recorder) {
        let recorder = Recorder::default();
        (
            Self {
                recorder: recorder.clone(),
            },
            recorder,
        )
    }
}

impl TensorBackend for RecordingBackend {
    fn upload(&mut self, offset: u64, bytes: &[u8]) -> Result<(), VkError> {
        let mut recorded = self.recorder.0.borrow_mut();
        for (index, byte) in bytes.iter().enumerate() {
            let position = offset + u64::try_from(index).expect("index fits u64");
            recorded.memory.insert(position, *byte);
        }
        recorded.uploads.push((offset, bytes.len()));
        Ok(())
    }

    fn readback(&mut self, offset: u64, len: usize) -> Result<Vec<u8>, VkError> {
        let mut recorded = self.recorder.0.borrow_mut();
        recorded.readbacks.push((offset, len));
        Ok((0..len)
            .map(|index| {
                let position = offset + u64::try_from(index).expect("index fits u64");
                recorded.memory.get(&position).copied().unwrap_or(0)
            })
            .collect())
    }

    fn release(&mut self) {
        self.recorder.0.borrow_mut().releases += 1;
    }
}

fn config() -> TensorStoreConfig {
    TensorStoreConfig::new(4096, 256, 1024).expect("valid config")
}

fn store() -> (TensorStore<RecordingBackend>, Recorder) {
    let (backend, recorder) = RecordingBackend::new();
    (
        TensorStore::new(config(), backend).expect("store"),
        recorder,
    )
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn alignment_rounds_up_and_rejects_non_power_of_two() {
    assert_eq!(align_up(0, 256), Some(0));
    assert_eq!(align_up(1, 256), Some(256));
    assert_eq!(align_up(256, 256), Some(256));
    assert_eq!(align_up(257, 256), Some(512));
    assert_eq!(align_up(1, 3), None);
    assert_eq!(align_up(u64::MAX, 256), None);
}

#[test]
fn suballocator_bounds_reuses_and_coalesces() {
    let mut allocator = SubAllocator::new(1024, 128).expect("pool");
    let first = allocator.allocate(100).expect("first");
    assert_eq!(
        first,
        Region {
            offset: 0,
            size: 128
        }
    );
    let middle = allocator.allocate(256).expect("middle");
    assert_eq!(
        middle,
        Region {
            offset: 128,
            size: 256
        }
    );
    let tail = allocator.allocate(512).expect("tail");
    assert_eq!(
        tail,
        Region {
            offset: 384,
            size: 512
        }
    );
    assert!(allocator.allocate(256).is_err(), "only 128 bytes remain");
    allocator.free(middle).expect("free middle");
    assert_eq!(allocator.allocated_bytes(), 640);
    let reused = allocator.allocate(256).expect("reuse middle");
    assert_eq!(reused, middle);
    allocator.free(first).expect("free first");
    allocator.free(tail).expect("free tail");
    allocator.free(reused).expect("free reused");
    assert_eq!(allocator.allocated_bytes(), 0);
    assert_eq!(allocator.free_bytes(), 1024);
    assert_eq!(allocator.largest_free(), 1024);
}

#[test]
fn suballocator_rejects_double_free_and_unknown_region() {
    let mut allocator = SubAllocator::new(256, 64).expect("pool");
    let region = allocator.allocate(64).expect("region");
    allocator.free(region).expect("first free");
    assert!(matches!(allocator.free(region), Err(VkError::Device(_))));
    assert!(matches!(
        allocator.free(Region {
            offset: 0,
            size: 128
        }),
        Err(VkError::Device(_))
    ));
}

#[test]
fn config_rejects_invalid_geometry() {
    assert!(TensorStoreConfig::new(0, 64, 64).is_err());
    assert!(TensorStoreConfig::new(1024, 3, 64).is_err());
    assert!(TensorStoreConfig::new(1024, 64, 0).is_err());
}

#[test]
fn config_reports_device_and_residency_demand() {
    let config = TensorStoreConfig::new(4096, 256, 512).expect("config");
    assert_eq!(config.capacity_requirements().storage_range, 4096);
    let demand = config.demand();
    assert_eq!(demand.gpu_slots, 1);
    assert_eq!(demand.vram_bytes, 4096);
    assert_eq!(demand.ram_bytes, 512);
    assert_eq!(demand.cpu_threads, 0);
}

#[test]
fn config_refuses_before_any_backend_when_budget_is_tight() {
    let config = TensorStoreConfig::new(4096, 256, 512).expect("config");
    let tight_vram = Capacities {
        vram_bytes: 1024,
        ..Capacities::default()
    };
    assert!(matches!(
        config.admit(&tight_vram),
        Err(VkError::InsufficientCapacity {
            capability: "residencyVramBytes",
            ..
        })
    ));
    let host_tight = Capacities {
        ram_bytes: 128,
        ..Capacities::default()
    };
    assert!(matches!(
        config.admit(&host_tight),
        Err(VkError::InsufficientCapacity {
            capability: "residencyRamBytes",
            ..
        })
    ));
    assert_eq!(config.admit(&Capacities::default()), Ok(()));
}

#[test]
fn store_refuses_oversized_allocation_before_backend() {
    let (mut store, recorder) = store();
    let error = store
        .allocate(TensorSpec::new("huge", 8192))
        .expect_err("pool is 4096");
    assert!(matches!(
        error,
        VkError::InsufficientCapacity {
            capability: "tensorPoolFreeBytes",
            ..
        }
    ));
    assert_eq!(store.stats().allocations, 0);
    assert_eq!(store.stats().device_bytes, 0);
    assert_eq!(recorder.0.borrow().uploads.len(), 0);
}

#[test]
fn zero_sized_tensor_is_refused() {
    let (mut store, _) = store();
    assert!(matches!(
        store.allocate(TensorSpec::new("empty", 0)),
        Err(VkError::Device(_))
    ));
}

#[test]
fn stale_handle_is_rejected_after_free_and_reuse() {
    let (mut store, _) = store();
    let first = store
        .allocate(TensorSpec::new("first", 128))
        .expect("first");
    store.free(first).expect("free");
    assert!(matches!(store.upload(first, &[1]), Err(VkError::Device(_))));
    let second = store
        .allocate(TensorSpec::new("second", 128))
        .expect("second");
    assert!(matches!(
        store.upload(first, &[1]),
        Err(VkError::Device(message)) if message.contains("stale")
    ));
    store.upload(second, &[2]).expect("fresh handle");
}

#[test]
fn cross_request_handle_is_rejected() {
    let (mut first, _) = store();
    let (mut second, _) = store();
    let handle = first
        .allocate(TensorSpec::new("first-request", 64))
        .expect("region");
    assert!(matches!(
        second.upload(handle, &[0]),
        Err(VkError::Device(message)) if message.contains("another request")
    ));
}

#[test]
fn upload_larger_than_staging_is_refused_before_backend() {
    let (mut store, recorder) = store();
    let handle = store
        .allocate(TensorSpec::new("wide", 4096))
        .expect("region");
    let bytes = vec![0_u8; 2048];
    assert!(matches!(
        store.upload(handle, &bytes),
        Err(VkError::InsufficientCapacity {
            capability: "tensorStagingBytes",
            ..
        })
    ));
    assert_eq!(recorder.0.borrow().uploads.len(), 0);
}

#[test]
fn exact_fraction_round_trip_matches_host_reference() {
    let (mut store, recorder) = store();
    let values = [0.125_f32, 0.1875, -0.0625, 0.3125];
    let bytes = f32_bytes(&values);
    let handle = store
        .allocate(TensorSpec::new(
            "fixture",
            u64::try_from(bytes.len()).expect("fits"),
        ))
        .expect("region");
    store.upload(handle, &bytes).expect("upload");
    let readback = store.readback(handle, bytes.len()).expect("readback");
    let host_reference = values.to_vec();
    assert_eq!(f32_from_bytes(&readback), host_reference);
    let stats = store.stats();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.readbacks, 1);
    assert_eq!(
        stats.upload_bytes,
        u64::try_from(bytes.len()).expect("fits")
    );
    assert_eq!(stats.readback_bytes, stats.upload_bytes);
    assert_eq!(stats.peak_transfer_bytes, stats.upload_bytes);
    assert_eq!(stats.host_bytes, 1024);
    assert!(stats.device_bytes >= stats.upload_bytes);
    assert_eq!(recorder.0.borrow().uploads.len(), 1);
    assert_eq!(recorder.0.borrow().readbacks.len(), 1);
}

#[test]
fn qwen_decode_reuses_persistent_weights_without_per_op_upload() {
    let (mut store, recorder) = store();
    let weights: Vec<TensorHandle> = (0..6)
        .map(|layer| {
            store
                .allocate(TensorSpec::new("qwen.layer.weight", 256))
                .unwrap_or_else(|error| panic!("layer {layer}: {error:?}"))
        })
        .collect();
    for (index, handle) in weights.iter().enumerate() {
        let bytes = vec![u8::try_from(index).expect("fits"); 256];
        store.upload(*handle, &bytes).expect("weight upload");
    }
    let uploads_after_load = store.stats().uploads;
    assert_eq!(
        uploads_after_load,
        u64::try_from(weights.len()).expect("fits")
    );
    for _step in 0..8 {
        let state = store
            .allocate(TensorSpec::new("qwen.kv", 128))
            .expect("state");
        for handle in &weights {
            let region = store.resolve(*handle).expect("weight stays live");
            assert_eq!(region.size, 256);
        }
        store.readback(state, 16).expect("state readback");
        store.free(state).expect("state free");
    }
    assert_eq!(store.stats().uploads, uploads_after_load);
    assert_eq!(recorder.0.borrow().uploads.len(), weights.len());
}

#[test]
fn dit_block_uploads_weights_once_and_state_per_timestep() {
    let (mut store, recorder) = store();
    let projection = store
        .allocate(TensorSpec::new("dit.projection", 512))
        .expect("projection");
    store
        .upload(projection, &vec![7_u8; 512])
        .expect("projection upload");
    let modulation = store
        .allocate(TensorSpec::new("dit.modulation", 64))
        .expect("modulation");
    store
        .upload(modulation, &[9_u8; 64])
        .expect("modulation upload");
    let projection_offset = store.resolve(projection).expect("projection").offset;
    let uploads_before_steps = recorder.0.borrow().uploads.len();
    for timestep in 0..4 {
        let bytes = vec![u8::try_from(timestep).expect("fits"); 64];
        store.upload(modulation, &bytes).expect("modulation update");
        store.resolve(projection).expect("projection stays live");
    }
    let uploads = recorder.0.borrow();
    assert_eq!(uploads.uploads.len(), uploads_before_steps + 4);
    let projection_uploads = uploads
        .uploads
        .iter()
        .filter(|(offset, _)| *offset == projection_offset)
        .count();
    assert_eq!(projection_uploads, 1, "weights never re-uploaded per op");
}

#[test]
fn release_frees_every_region_once_and_is_idempotent() {
    let (mut store, recorder) = store();
    let first = store.allocate(TensorSpec::new("a", 128)).expect("a");
    let _second = store.allocate(TensorSpec::new("b", 256)).expect("b");
    store.upload(first, &[1]).expect("upload");
    assert!(store.stats().device_bytes > 0);
    store.release();
    assert_eq!(store.stats().device_bytes, 0);
    assert_eq!(store.stats().host_bytes, 0);
    assert_eq!(recorder.0.borrow().releases, 1);
    store.release();
    assert_eq!(recorder.0.borrow().releases, 1);
    assert!(store.allocate(TensorSpec::new("late", 64)).is_err());
}

#[test]
fn drop_releases_the_backend_without_an_explicit_release() {
    let recorder;
    {
        let (mut store, observed) = store();
        recorder = observed;
        let _handle = store
            .allocate(TensorSpec::new("scratch", 64))
            .expect("region");
        assert_eq!(recorder.0.borrow().releases, 0);
    }
    assert_eq!(recorder.0.borrow().releases, 1);
}

#[test]
fn typed_meta_validates_dtype_layout() {
    assert!(TensorMeta::new(StorageDtype::F32, 4, 16, 1).is_ok());
    assert!(matches!(
        TensorMeta::new(StorageDtype::F32, 4, 15, 1),
        Err(VkError::InsufficientCapacity {
            capability: "tensorMetaBytes",
            required: 16,
            available: 15
        })
    ));
    assert!(matches!(
        TensorMeta::new(StorageDtype::Bytes, 1, 0, 1),
        Err(VkError::InsufficientCapacity { .. })
    ));
    assert_eq!(StorageDtype::Q8_0.byte_len(1), Some(34));
    assert_eq!(StorageDtype::Q8_0.byte_len(32), Some(34));
    assert_eq!(StorageDtype::Q8_0.byte_len(33), Some(68));
    assert_eq!(StorageDtype::F16.byte_len(3), Some(6));
    assert_eq!(StorageDtype::Bytes.byte_len(1), None);
}

#[test]
fn generation_bump_invalidates_typed_residency_lookup() {
    let (mut store, _) = store();
    let handle = store
        .allocate_typed(TensorSpec::new("weight", 64), StorageDtype::F32, 16)
        .expect("typed region");
    let meta = store.meta(handle).expect("meta").expect("typed");
    assert_eq!(meta.dtype(), StorageDtype::F32);
    assert_eq!(meta.elements(), 16);
    assert_eq!(meta.generation(), handle.generation);
    let identity = TensorIdentity::new("weight", meta.generation());
    assert_eq!(store.find(identity), Some(handle));

    let bumped = store.invalidate(handle).expect("invalidate");
    assert!(store.meta(handle).is_err(), "old handle is stale");
    assert_eq!(store.find(identity), None, "old generation misses");
    let fresh = store.meta(bumped).expect("meta").expect("typed");
    assert_eq!(fresh.generation(), bumped.generation);
    assert!(fresh.generation() > meta.generation());
    assert_eq!(
        store.find(TensorIdentity::new("weight", fresh.generation())),
        Some(bumped)
    );
}

#[test]
fn chunked_transfer_splits_at_the_staging_limit() {
    let (mut store, recorder) = store();
    let handle = store
        .allocate(TensorSpec::new("wide", 4096))
        .expect("region");
    let bytes: Vec<u8> = (0..3072)
        .map(|index| u8::try_from(index % 251).expect("fits"))
        .collect();
    store
        .upload_chunked(handle, &bytes)
        .expect("chunked upload");
    assert_eq!(
        recorder.0.borrow().uploads,
        vec![(0, 1024), (1024, 1024), (2048, 1024)]
    );
    let stats = store.stats();
    assert_eq!(stats.peak_transfer_bytes, 1024, "no chunk exceeds staging");
    assert_eq!(stats.upload_bytes, 3072);
    let readback = store
        .readback_chunked(handle, bytes.len())
        .expect("chunked readback");
    assert_eq!(readback, bytes);
    assert_eq!(
        recorder.0.borrow().readbacks,
        vec![(0, 1024), (1024, 1024), (2048, 1024)]
    );
}

#[test]
fn binding_ranges_chunk_exactly_or_refuse_the_limit() {
    let ranges: Vec<Region> = binding_ranges(256, 2500, 1024).expect("chunked").collect();
    assert_eq!(
        ranges,
        vec![
            Region {
                offset: 256,
                size: 1024
            },
            Region {
                offset: 1280,
                size: 1024
            },
            Region {
                offset: 2304,
                size: 452
            },
        ]
    );
    assert!(matches!(
        binding_ranges(0, 16, 0),
        Err(VkError::InsufficientCapacity {
            capability: "tensorBindingLimit",
            ..
        })
    ));
    assert!(matches!(
        binding_ranges(0, 0, 16),
        Err(VkError::InsufficientCapacity {
            capability: "tensorBindingBytes",
            ..
        })
    ));
}

#[test]
fn counters_track_alloc_reuse_free_evict_and_transfers() {
    let (mut store, _) = store();
    let first = store
        .allocate(TensorSpec::new("first", 128))
        .expect("first");
    let stats = store.stats();
    assert_eq!(stats.alloc_count, 1);
    assert_eq!(stats.allocations, 1);
    assert_eq!(stats.reuse_count, 0);
    assert_eq!(stats.free_count, 0);
    assert_eq!(stats.evict_count, 0);
    assert_eq!(stats.hit_count, 0);
    assert_eq!(stats.miss_count, 0);
    assert_eq!(stats.spill_bytes, 0);
    assert_eq!(stats.bytes_resident, 256);
    assert_eq!(stats.device_bytes, stats.bytes_resident);
    assert_eq!(stats.bytes_high_water, 256);

    let second = store
        .allocate(TensorSpec::new("second", 128))
        .expect("second");
    assert_eq!(store.stats().alloc_count, 2);
    assert_eq!(store.stats().bytes_resident, 512);
    assert_eq!(store.stats().bytes_high_water, 512);

    store.free(first).expect("free first");
    let stats = store.stats();
    assert_eq!(stats.free_count, 1);
    assert_eq!(stats.frees, 1);
    assert_eq!(stats.bytes_freed, 256);
    assert_eq!(stats.bytes_resident, 256);
    assert_eq!(stats.bytes_high_water, 512);

    let reused = store
        .allocate(TensorSpec::new("reused", 128))
        .expect("reused");
    let stats = store.stats();
    assert_eq!(stats.alloc_count, 3);
    assert_eq!(stats.reuse_count, 1);
    assert_eq!(stats.bytes_resident, 512);
    assert_eq!(stats.bytes_high_water, 512);

    store.upload(reused, &[9_u8; 64]).expect("upload");
    let _ = store.readback(reused, 64).expect("readback");
    let stats = store.stats();
    assert_eq!(stats.transfer_bytes, 128);
    assert_eq!(
        stats.upload_bytes + stats.readback_bytes,
        stats.transfer_bytes
    );

    store.evict(reused).expect("evict reused");
    let stats = store.stats();
    assert_eq!(stats.evict_count, 1);
    assert_eq!(stats.bytes_freed, 512);
    assert_eq!(stats.bytes_resident, 256);
    assert!(matches!(
        store.upload(reused, &[1]),
        Err(VkError::Device(message)) if message.contains("already freed")
    ));

    store.free(second).expect("free second");
    let stats = store.stats();
    assert_eq!(stats.free_count, 2);
    assert_eq!(stats.evict_count, 1);
    assert_eq!(stats.bytes_freed, 768);
    assert_eq!(stats.bytes_resident, 0);
    assert_eq!(stats.bytes_high_water, 512);
}

#[test]
fn bytes_high_water_tracks_peak_resident_bytes() {
    let (mut store, _) = store();
    let a = store.allocate(TensorSpec::new("a", 256)).expect("a");
    let b = store.allocate(TensorSpec::new("b", 256)).expect("b");
    let c = store.allocate(TensorSpec::new("c", 256)).expect("c");
    assert_eq!(store.stats().bytes_resident, 768);
    assert_eq!(store.stats().bytes_high_water, 768);

    store.free(b).expect("free b");
    assert_eq!(store.stats().bytes_resident, 512);
    assert_eq!(store.stats().bytes_high_water, 768);

    let d = store.allocate(TensorSpec::new("d", 256)).expect("d");
    assert_eq!(store.stats().bytes_resident, 768);
    assert_eq!(store.stats().bytes_high_water, 768);

    store.free(a).expect("free a");
    store.free(c).expect("free c");
    store.free(d).expect("free d");
    assert_eq!(store.stats().bytes_resident, 0);
    assert_eq!(store.stats().bytes_high_water, 768);
}

#[test]
fn over_budget_alloc_refuses_with_named_capability_and_bytes() {
    let (mut store, recorder) = store();
    let error = store
        .allocate(TensorSpec::new("too-big", 8192))
        .expect_err("over budget");
    assert!(matches!(
        error,
        VkError::InsufficientCapacity {
            capability: "tensorPoolFreeBytes",
            required: 8192,
            available: 4096
        }
    ));
    let stats = store.stats();
    assert_eq!(stats.alloc_count, 0);
    assert_eq!(stats.bytes_resident, 0);
    assert_eq!(stats.bytes_high_water, 0);
    assert_eq!(recorder.0.borrow().uploads.len(), 0);
}

#[test]
fn generation_invalidation_still_rejects_stale_handle_after_counter_changes() {
    let (mut store, _) = store();
    let handle = store
        .allocate_typed(TensorSpec::new("weight", 64), StorageDtype::F32, 16)
        .expect("typed region");
    let meta = store.meta(handle).expect("meta").expect("typed");
    let identity = TensorIdentity::new("weight", meta.generation());
    assert_eq!(store.find(identity), Some(handle));

    let bumped = store.invalidate(handle).expect("invalidate");
    assert!(store.meta(handle).is_err(), "old handle is stale");
    assert_eq!(store.find(identity), None, "old generation misses");
    let fresh = store.meta(bumped).expect("meta").expect("typed");
    assert_eq!(
        store.find(TensorIdentity::new("weight", fresh.generation())),
        Some(bumped)
    );
    assert_eq!(store.stats().alloc_count, 1);
    assert_eq!(store.stats().bytes_resident, 256);
}
