//! Configuration, budget, outcome, and typed OOM error types for VAE tiling retry.

use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;

/// Default square tile edge in output pixels (`512px`).
pub const DEFAULT_VAE_TILE_PX: usize = 512;
/// Default blend overlap in output pixels between adjacent tiles (`64px`).
pub const DEFAULT_VAE_OVERLAP_PX: usize = 64;
/// Default SD1.5 / SDXL latent-to-pixel upsample factor.
pub const DEFAULT_VAE_SCALE: usize = 8;
/// Conservative working-set estimate per output pixel for the reduced SD1.5 VAE.
pub const DEFAULT_SD15_VAE_BYTES_PER_PIXEL: u64 = 4096;
/// Machine-readable error code emitted on exhausted VAE tiling retry.
pub const VAE_OOM_ERROR_CODE: &str = "vae_oom_tiled_retry";

/// Retry policy for host-side VAE decode tiling.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VaeTileRetryMode {
    /// Full-frame decode first; retry as spatial tiles on OOM or budget overrun.
    #[default]
    Auto,
    /// Tile any frame larger than the configured tile edge (fitting single-tile
    /// frames still decode in one pass, byte-identical to `Off`).
    On,
    /// Never tile; full-frame OOM returns a typed error with `retry_ok: false`.
    Off,
}

/// Square tile edge and overlap width in output pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeTileSpec {
    /// Tile edge in output pixels.
    pub size: usize,
    /// Linear-ramp blend overlap in output pixels.
    pub overlap: usize,
}

impl Default for VaeTileSpec {
    fn default() -> Self {
        Self {
            size: DEFAULT_VAE_TILE_PX,
            overlap: DEFAULT_VAE_OVERLAP_PX,
        }
    }
}

/// Host-side VAE decode tiling configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeTileConfig {
    /// Tile edge and overlap in output pixels.
    pub tile: VaeTileSpec,
    /// Retry mode (`auto`, `on`, `off`).
    pub mode: VaeTileRetryMode,
    /// Latent-to-image spatial scale factor (`8` for SD1.5/SDXL).
    pub spatial_scale: usize,
}

impl Default for VaeTileConfig {
    fn default() -> Self {
        Self {
            tile: VaeTileSpec::default(),
            mode: VaeTileRetryMode::Auto,
            spatial_scale: DEFAULT_VAE_SCALE,
        }
    }
}

/// NCHW geometry of one latent tensor (`batch = 1`) to decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaeLatentLayout {
    /// Latent channel count (e.g. `4`).
    pub latent_channels: usize,
    /// Latent spatial height.
    pub latent_h: usize,
    /// Latent spatial width.
    pub latent_w: usize,
    /// Decoded image channel count (e.g. `3` for RGB).
    pub out_channels: usize,
}

/// Optional pre-decode memory budget (80% free-memory headroom trigger).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaeDecodeBudget {
    /// Reported free bytes before decode (`None` disables pre-estimate skip).
    pub free_bytes: Option<u64>,
    /// Working-set bytes per output pixel used for pre-decode estimation.
    pub bytes_per_pixel: u64,
}

impl Default for VaeDecodeBudget {
    fn default() -> Self {
        Self::sd15(None)
    }
}

impl VaeDecodeBudget {
    /// Build a budget with the SD1.5 working-set bytes-per-pixel constant.
    pub fn sd15(free_bytes: Option<u64>) -> Self {
        Self {
            free_bytes,
            bytes_per_pixel: DEFAULT_SD15_VAE_BYTES_PER_PIXEL,
        }
    }

    /// Whether `needed_bytes` exceeds 80% (`4/5`) of `free_bytes`.
    pub fn exceeds_budget(&self, needed_bytes: u64) -> bool {
        let Some(free) = self.free_bytes else {
            return false;
        };
        let ceiling = (free / 5) * 4 + (free % 5) * 4 / 5;
        needed_bytes > ceiling
    }
}

/// Estimate decode working bytes for an `image_h × image_w` output frame.
pub fn estimate_decode_bytes(image_h: usize, image_w: usize, bytes_per_pixel: u64) -> Option<u64> {
    let pixels = u64::try_from(image_h.checked_mul(image_w)?).ok()?;
    pixels.checked_mul(bytes_per_pixel)
}

/// Typed OOM refusal payload emitted when full-frame and tiled retry fail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeOomError {
    /// Stable error code (`"vae_oom_tiled_retry"`).
    pub error: String,
    /// Estimated or requested bytes that could not be allocated.
    pub needed_bytes: u64,
    /// Reported free bytes (`0` when unavailable).
    pub free_bytes: u64,
    /// Tile size and overlap attempted (or configured when retry is off).
    pub tile: VaeTileSpec,
    /// Retry strategy attempted (`"tiled"` or `"none"`).
    pub retry: String,
    /// Always `false` on refusal; partial images are never returned.
    pub retry_ok: bool,
}

/// Completed VAE decode output.
#[derive(Debug, Clone, PartialEq)]
pub struct VaeDecodeOutcome {
    /// Decoded NCHW `[1, channels, height, width]` image tensor.
    pub pixels: Vec<f32>,
    /// Output channel count.
    pub channels: usize,
    /// Output height in pixels.
    pub height: usize,
    /// Output width in pixels.
    pub width: usize,
    /// `true` when decoded via spatial tiles, `false` on single-pass full frame.
    pub tiled: bool,
    /// Number of tiles decoded (`1` for full-frame).
    pub tiles_decoded: usize,
    /// Always `true` on `Ok` (complete assembled image, never partial).
    pub retry_ok: bool,
}

/// Failure reported by one full-frame or per-tile decode invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileDecodeFailure {
    /// Allocation failure eligible for tiled retry.
    OutOfMemory {
        /// Optional exact allocation size that failed.
        needed_bytes: Option<u64>,
    },
    /// Non-OOM failure (propagated immediately without retry).
    Other(String),
}

/// Error from [`super::decode_with_tiling_retry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaeTilingError {
    /// Invalid layout, latent length, or tile configuration.
    InvalidConfig(String),
    /// Memory exhausted; carries the typed [`VaeOomError`] payload.
    Oom(VaeOomError),
    /// Underlying non-OOM decoder error.
    Decode(String),
}

impl fmt::Display for VaeTilingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "vae tiling config: {msg}"),
            Self::Oom(oom) => write!(
                f,
                "{}: needed {} bytes, free {} bytes (tile={}px overlap={}px retry={} retry_ok={})",
                oom.error,
                oom.needed_bytes,
                oom.free_bytes,
                oom.tile.size,
                oom.tile.overlap,
                oom.retry,
                oom.retry_ok
            ),
            Self::Decode(msg) => write!(f, "vae decode: {msg}"),
        }
    }
}

impl Error for VaeTilingError {}
