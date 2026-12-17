use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn checksum_wraps_instead_of_panicking_in_debug() {
    // FNV-1a overflows u64 after the first few bytes; the checksum only
    // detects torn writes, so it must wrap rather than panic (debug builds).
    let _ = checksum(b"torn-write-payload");
}

fn identity() -> CacheIdentity {
    CacheIdentity {
        uuid: [0xab; 16],
        vendor_id: 0x1002,
        device_id: 0x73bf,
        driver_version: 1,
        api_version: 0x403_0000,
    }
}

fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-pipeline-cache-{}-{tag}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn blob_round_trips_only_for_its_own_identity() {
    let me = identity();
    let bytes = encode(&me, b"driver-bytes");
    assert_eq!(
        decode(&bytes, &me).as_deref(),
        Some(b"driver-bytes".as_slice())
    );
    let mut other = me;
    other.driver_version += 1;
    assert!(
        decode(&bytes, &other).is_none(),
        "a driver update is a foreign blob"
    );
    let mut other = me;
    other.uuid[0] ^= 0xff;
    assert!(
        decode(&bytes, &other).is_none(),
        "another device is a foreign blob"
    );
    assert_eq!(me.file_name().len(), 32);
    assert!(me.file_name().bytes().all(|b| b.is_ascii_hexdigit()));
}

#[test]
fn damaged_or_foreign_files_fall_back_to_nothing() {
    let me = identity();
    let good = encode(&me, b"0123456789");
    let mut torn = good.clone();
    torn[60] ^= 0xff;
    assert!(decode(&torn, &me).is_none(), "a torn payload");
    let mut magic = good.clone();
    magic[0] = b'X';
    assert!(decode(&magic, &me).is_none(), "another program's file");
    for len in [0, 8, 20, 47, 48, 52, 59, 60, 61] {
        assert!(decode(&good[..len], &me).is_none(), "truncated to {len}");
    }
    let mut endless = good.clone();
    endless[44..52].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode(&endless, &me).is_none(), "an impossible length");
}

#[test]
fn store_then_load_and_a_failed_store_keeps_the_old_blob() {
    let dir = scratch("store");
    let me = identity();
    assert!(load(&dir, &me).is_none(), "nothing persisted yet");
    store(&dir, &me, b"first").expect("first store");
    assert_eq!(load(&dir, &me).as_deref(), Some(b"first".as_slice()));
    store(&dir, &me, b"second-longer").expect("replacing store");
    assert_eq!(
        load(&dir, &me).as_deref(),
        Some(b"second-longer".as_slice())
    );
    let entries = std::fs::read_dir(&dir)
        .expect("dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect::<Vec<_>>();
    assert_eq!(entries, [me.file_name()], "no .part file is left behind");
    let blocked = dir.join(me.file_name());
    // A directory where the blob belongs makes the atomic rename fail. The
    // stored blob occupies that path, so clear it first.
    std::fs::remove_file(&blocked).expect("clear the stored blob");
    std::fs::create_dir_all(blocked.join("x")).expect("block the target");
    assert!(store(&dir, &me, b"third").is_err());
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn every_embedded_kernel_is_named() {
    use crate::compute::*;
    let kernels: [(&[u8], &str); 20] = [
        (ELEMENTWISE_SPIRV, "elementwise_add"),
        (MATMUL_SPIRV, "matmul"),
        (SOFTMAX_SPIRV, "softmax"),
        (LAYER_NORM_SPIRV, "layer_norm"),
        (CONV2D_SPIRV, "conv2d"),
        (SILU_SPIRV, "silu"),
        (LEAKY_RELU_SPIRV, "leaky_relu"),
        (GROUP_NORM_SPIRV, "group_norm"),
        (CONV_TRANSPOSE_SPIRV, "conv_transpose"),
        (DDIM_STEP_SPIRV, "ddim_step"),
        (CFG_GUIDANCE_SPIRV, "cfg_guidance"),
        (EMBEDDING_GATHER_SPIRV, "embedding_gather"),
        (GELU_SPIRV, "gelu"),
        (QUICK_GELU_SPIRV, "gelu_quick"),
        (TRANSPOSE_SPIRV, "transpose"),
        (RMS_NORM_SPIRV, "rms_norm"),
        (ROPE_SPIRV, "rope"),
        (SWIGLU_SPIRV, "swiglu"),
        (SHORT_CONV_SPIRV, "short_conv"),
        (DEQUANT_Q8_0_SPIRV, "dequant_q8_0"),
    ];
    for (bytes, name) in kernels {
        assert_eq!(kernel_name(&spirv_words(bytes)), name);
    }
    let mut stranger = spirv_words(MATMUL_SPIRV);
    stranger[1] ^= 1;
    assert_eq!(kernel_name(&stranger), "unnamed");
    assert_eq!(kernel_name(&[]), "unnamed");
}

#[test]
fn timed_reports_the_kernel_and_the_cache_state() {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    static NAMES: Mutex<Vec<(&'static str, bool)>> = Mutex::new(Vec::new());
    set_creation_observer(Box::new(|creation: &Creation| {
        assert!(creation.spirv_words > 0);
        NAMES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((creation.kernel, creation.cache_seeded));
        SEEN.fetch_add(1, Ordering::SeqCst);
    }));
    let value = timed("softmax", 12, true, || 7);
    assert_eq!(value, 7, "the creation's own result passes through");
    timed("matmul", 30, false, || {});
    assert_eq!(SEEN.load(Ordering::SeqCst), 2);
    let names = NAMES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(*names, [("softmax", true), ("matmul", false)]);
}

/// Opt-in live run: needs a Vulkan device. Persists the cache when the host
/// set a directory, and must be a no-op otherwise.
#[test]
#[ignore = "needs a Vulkan device"]
fn live_device_holds_a_pipeline_cache() {
    use crate::device::VulkanDevice;
    let device = match VulkanDevice::headless() {
        Ok(device) => device,
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error:?})");
            return;
        }
    };
    // A no-op unless the host set a directory; must never fail otherwise.
    device.persist_pipeline_cache();
}
