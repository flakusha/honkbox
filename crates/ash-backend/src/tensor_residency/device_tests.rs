use super::*;
use crate::device::VulkanDevice;

fn device() -> Option<VulkanDevice> {
    match VulkanDevice::headless() {
        Ok(device) => Some(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => None,
        Err(error) => panic!("vulkan api failed: {error:?}"),
    }
}

#[test]
#[ignore = "requires a Vulkan device; GPU testing is disabled in this turn"]
fn device_local_pool_round_trips_exact_fractions() {
    let Some(device) = device() else { return };
    let config = TensorStoreConfig::new(4096, 256, 1024).expect("config");
    let mut store = TensorStore::with_vulkan(&device, config).expect("arena");
    let values = [0.125_f32, -0.0625, 0.1875];
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let handle = store
        .allocate(TensorSpec::new(
            "fixture",
            u64::try_from(bytes.len()).expect("fits"),
        ))
        .expect("region");
    store.upload(handle, &bytes).expect("upload");
    let readback = store.readback(handle, bytes.len()).expect("readback");
    let decoded: Vec<f32> = readback
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(decoded, values);
    assert_eq!(store.stats().uploads, 1);
    assert_eq!(store.stats().readbacks, 1);
    store.release();
}

#[test]
#[ignore = "requires a Vulkan device; GPU testing is disabled in this turn"]
fn device_local_weights_survive_one_synthetic_decode() {
    let Some(device) = device() else { return };
    let config = TensorStoreConfig::new(8192, 256, 1024).expect("config");
    let mut store = TensorStore::with_vulkan(&device, config).expect("arena");
    let weights: Vec<TensorHandle> = (0..4)
        .map(|_| {
            store
                .allocate(TensorSpec::new("weight", 512))
                .expect("weight")
        })
        .collect();
    for handle in &weights {
        store.upload(*handle, &vec![3_u8; 512]).expect("upload");
    }
    let uploads = store.stats().uploads;
    for _step in 0..4 {
        let state = store.allocate(TensorSpec::new("kv", 256)).expect("state");
        for handle in &weights {
            store.resolve(*handle).expect("persistent weight");
        }
        store.readback(state, 32).expect("state readback");
        store.free(state).expect("state free");
    }
    assert_eq!(store.stats().uploads, uploads, "no per-op weight upload");
    store.release();
}
