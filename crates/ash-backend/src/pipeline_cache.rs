//! Vulkan pipeline-cache persistence and per-kernel creation timing
//! (`TASK-ash-shader-pipeline-cache`).
//!
//! Every compute pipeline is created through [`timed`], which reports the
//! creation time with the kernel's name. The device owns one
//! `VkPipelineCache`; when a directory is set ([`set_directory`]) and the
//! driver reports a device UUID, the cache is seeded from
//! `<dir>/<uuid>.hex` on start and written back after each pipeline. A
//! missing, foreign or damaged file, an unknown driver, a refused cache or
//! an unwritable directory all leave the runtime compile in place: nothing
//! here can fail a pipeline.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Magic and layout version of a persisted blob.
const MAGIC: &[u8; 8] = b"HASHPCC1";
const VERSION: u32 = 1;
/// Largest blob read back (bytes): a driver cache larger than this is
/// treated as absent rather than trusted into memory.
const MAX_BLOB_BYTES: usize = 256 * 1024 * 1024;

/// What a persisted blob belongs to: the driver's device UUID plus the
/// vendor, device, driver and API versions its bytes were produced under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheIdentity {
    /// `VkPhysicalDeviceIDProperties::deviceUUID`.
    pub uuid: [u8; 16],
    /// `VkPhysicalDeviceProperties::vendorID`.
    pub vendor_id: u32,
    /// `VkPhysicalDeviceProperties::deviceID`.
    pub device_id: u32,
    /// `VkPhysicalDeviceProperties::driverVersion`.
    pub driver_version: u32,
    /// `VkPhysicalDeviceProperties::apiVersion`.
    pub api_version: u32,
}

impl CacheIdentity {
    /// File name of this identity's blob: the device UUID in hex.
    #[must_use]
    pub fn file_name(&self) -> String {
        use std::fmt::Write as _;
        self.uuid
            .iter()
            .fold(String::with_capacity(32), |mut name, byte| {
                let _ = write!(name, "{byte:02x}");
                name
            })
    }

    fn key(&self) -> [u8; 32] {
        let mut key = [0u8; 32];
        key[..16].copy_from_slice(&self.uuid);
        key[16..20].copy_from_slice(&self.vendor_id.to_le_bytes());
        key[20..24].copy_from_slice(&self.device_id.to_le_bytes());
        key[24..28].copy_from_slice(&self.driver_version.to_le_bytes());
        key[28..32].copy_from_slice(&self.api_version.to_le_bytes());
        key
    }
}

/// FNV-1a over the payload: detects a torn write, nothing stronger.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Wrap `blob` in the file layout: magic, version, identity, length,
/// checksum, payload.
#[must_use]
pub fn encode(identity: &CacheIdentity, blob: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(48 + blob.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&identity.key());
    bytes.extend_from_slice(&u64::try_from(blob.len()).unwrap_or(u64::MAX).to_le_bytes());
    bytes.extend_from_slice(&checksum(blob).to_le_bytes());
    bytes.extend_from_slice(blob);
    bytes
}

/// The payload of a persisted blob written for exactly this `identity`;
/// `None` for anything else.
pub fn decode(bytes: &[u8], identity: &CacheIdentity) -> Option<Vec<u8>> {
    if bytes.len() < 60 || bytes[..8] != *MAGIC || bytes[8..12] != VERSION.to_le_bytes() {
        return None;
    }
    if bytes[12..44] != identity.key() {
        return None;
    }
    let mut length = [0u8; 8];
    length.copy_from_slice(bytes.get(44..52)?);
    let mut recorded = [0u8; 8];
    recorded.copy_from_slice(bytes.get(52..60)?);
    let length = usize::try_from(u64::from_le_bytes(length)).ok()?;
    let blob = bytes.get(60..)?.get(..length)?;
    if u64::from_le_bytes(recorded) != checksum(blob) {
        return None;
    }
    Some(blob.to_vec())
}

/// Read the persisted blob for `identity` from `dir`.
#[must_use]
pub fn load(dir: &Path, identity: &CacheIdentity) -> Option<Vec<u8>> {
    let path = dir.join(identity.file_name());
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() || usize::try_from(meta.len()).is_ok_and(|len| len > MAX_BLOB_BYTES) {
        return None;
    }
    decode(&std::fs::read(path).ok()?, identity)
}

/// Write the blob for `identity` under `dir`, replacing any earlier one
/// atomically. A failed write leaves the previous file in place.
pub fn store(dir: &Path, identity: &CacheIdentity, blob: &[u8]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("pipeline cache dir: {error}"))?;
    let name = identity.file_name();
    let part = dir.join(format!("{name}.part"));
    std::fs::write(&part, encode(identity, blob))
        .map_err(|error| format!("pipeline cache write: {error}"))?;
    std::fs::rename(&part, dir.join(name))
        .map_err(|error| format!("pipeline cache rename: {error}"))
}

static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();

/// Where pipeline caches persist; set once by the host from its data dir.
pub fn set_directory(dir: PathBuf) {
    let _ = DIRECTORY.set(dir);
}

/// The persistence directory, when the host set one.
#[must_use]
pub fn directory() -> Option<&'static Path> {
    DIRECTORY.get().map(PathBuf::as_path)
}

/// One pipeline creation, as reported by [`timed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Creation {
    /// The kernel's shader name, or `"unnamed"` for SPIR-V not in the table.
    pub kernel: &'static str,
    /// Size of the kernel's SPIR-V in words.
    pub spirv_words: usize,
    /// Wall-clock creation time.
    pub elapsed: std::time::Duration,
    /// Whether the device cache was seeded from a persisted blob.
    pub cache_seeded: bool,
}

type Observer = Box<dyn Fn(&Creation) + Send + Sync>;

static OBSERVER: Mutex<Option<Observer>> = Mutex::new(None);

/// Install the sink for creation records. Without one, each record is
/// written to stderr as one line.
pub fn set_creation_observer(observer: Observer) {
    *OBSERVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(observer);
}

/// The kernel name of `words`: the embedded shader whose bytes it is.
#[cfg(feature = "ash-compute")]
#[must_use]
pub(crate) fn kernel_name(words: &[u32]) -> &'static str {
    use crate::compute::{
        CFG_GUIDANCE_SPIRV, CONV_TRANSPOSE_SPIRV, CONV2D_SPIRV, DDIM_STEP_SPIRV,
        DEQUANT_Q8_0_SPIRV, ELEMENTWISE_SPIRV, EMBEDDING_GATHER_SPIRV, GELU_SPIRV,
        GROUP_NORM_SPIRV, LAYER_NORM_SPIRV, LEAKY_RELU_SPIRV, MATMUL_SPIRV, QUICK_GELU_SPIRV,
        RMS_NORM_SPIRV, ROPE_SPIRV, SHORT_CONV_SPIRV, SILU_SPIRV, SOFTMAX_SPIRV, SWIGLU_SPIRV,
        TRANSPOSE_SPIRV,
    };
    let table: &[(&'static str, &[u8])] = &[
        ("elementwise_add", ELEMENTWISE_SPIRV),
        ("matmul", MATMUL_SPIRV),
        ("softmax", SOFTMAX_SPIRV),
        ("layer_norm", LAYER_NORM_SPIRV),
        ("conv2d", CONV2D_SPIRV),
        ("silu", SILU_SPIRV),
        ("leaky_relu", LEAKY_RELU_SPIRV),
        ("group_norm", GROUP_NORM_SPIRV),
        ("conv_transpose", CONV_TRANSPOSE_SPIRV),
        ("ddim_step", DDIM_STEP_SPIRV),
        ("cfg_guidance", CFG_GUIDANCE_SPIRV),
        ("embedding_gather", EMBEDDING_GATHER_SPIRV),
        ("gelu", GELU_SPIRV),
        ("gelu_quick", QUICK_GELU_SPIRV),
        ("transpose", TRANSPOSE_SPIRV),
        ("rms_norm", RMS_NORM_SPIRV),
        ("rope", ROPE_SPIRV),
        ("swiglu", SWIGLU_SPIRV),
        ("short_conv", SHORT_CONV_SPIRV),
        ("dequant_q8_0", DEQUANT_Q8_0_SPIRV),
    ];
    table
        .iter()
        .find(|(_, bytes)| {
            bytes.len() == words.len() * 4
                && bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(words)
                    .all(|(c, w)| u32::from_le_bytes(*c) == *w)
        })
        .map_or("unnamed", |(name, _)| *name)
}

/// Run a pipeline creation and report how long it took.
pub(crate) fn timed<T>(
    kernel: &'static str,
    spirv_words: usize,
    cache_seeded: bool,
    create: impl FnOnce() -> T,
) -> T {
    let started = Instant::now();
    let created = create();
    report(&Creation {
        kernel,
        spirv_words,
        elapsed: started.elapsed(),
        cache_seeded,
    });
    created
}

fn report(creation: &Creation) {
    let observer = OBSERVER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(observer) = observer.as_ref() {
        observer(creation);
    } else {
        eprintln!(
            "ash pipeline: kernel={} spirv_words={} create_us={} cache={}",
            creation.kernel,
            creation.spirv_words,
            creation.elapsed.as_micros(),
            if creation.cache_seeded {
                "seeded"
            } else {
                "cold"
            }
        );
    }
}

#[cfg(test)]
#[path = "pipeline_cache/tests.rs"]
mod tests;
