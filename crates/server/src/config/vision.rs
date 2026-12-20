#![allow(clippy::derivable_impls)]
//! Opt-in remote image URLs for vision chat (`[vision]`).
//!
//! Default off: without `[vision] remote_image_urls = true` the chat routes
//! keep rejecting non-`data:` image URLs (the SSRF surface stays closed).
//! When on, `http(s)` image URLs whose host matches
//! `remote_image_allowlist` (exact hostnames or IP/CIDR entries) are
//! fetched with a pinned address, a 10 MiB body cap, a 10 s per-hop
//! timeout, and `image/png|jpeg|webp`-only MIME — then re-wrapped as
//! `data:` URIs through the existing decoder. Structured table: file-only,
//! no env stage (the house pattern for non-scalar config).

use std::sync::OnceLock;

use super::file::FileVision;

/// Cap one fetched image body at 10 MiB (ticket cap).
pub const REMOTE_IMAGE_MAX_BYTES: u64 = 10 * 1024 * 1024;
/// Cap the remote images one chat request may fetch at 8 (module
/// constant, deliberately not a config knob).
pub const VISION_MAX_REMOTE_IMAGES_PER_MESSAGE: usize = 8;

/// Cap the aggregate remote bytes one chat request may fetch at 40 MiB
/// (4× the per-image cap; module constant, deliberately not a config
/// knob).
pub const VISION_MAX_REMOTE_BYTES_PER_REQUEST: u64 = 4 * REMOTE_IMAGE_MAX_BYTES;

/// Per-hop fetch timeout: connect + headers + body (ticket cap).
pub const REMOTE_IMAGE_TIMEOUT_SECS: u64 = 10;

/// Redirect hops followed per image; **every hop re-authorizes** against
/// the allowlist with a fresh pin (the DNS-rebinding guard).
pub const REMOTE_IMAGE_MAX_REDIRECTS: u8 = 3;

/// Accepted image containers on the fetch path (ticket set).
pub const REMOTE_IMAGE_MIME_TYPES: [&str; 3] = ["image/png", "image/jpeg", "image/webp"];

/// Resolved `[vision]` settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionConfig {
    /// Fetch allowlisted `http(s)` image URLs (`false` = `data:`-only).
    pub remote_image_urls: bool,
    /// Exact hostnames or IP/CIDR entries authorizing a fetch.
    pub remote_image_allowlist: Vec<String>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            remote_image_urls: false,
            remote_image_allowlist: Vec::new(),
        }
    }
}

/// Resolve `[vision]` from the file stage. Pure: trims and drops empty
/// entries; matching lowercases hostnames at check time.
pub(super) fn resolve_vision(file: &FileVision) -> VisionConfig {
    VisionConfig {
        remote_image_urls: file.remote_image_urls.unwrap_or(false),
        remote_image_allowlist: file
            .remote_image_allowlist
            .iter()
            .flatten()
            .map(|entry| entry.trim().to_owned())
            .filter(|entry| !entry.is_empty())
            .collect(),
    }
}

static VISION_CONFIG: OnceLock<VisionConfig> = OnceLock::new();

/// Effective knobs for request-time remote-image gates. Default-off until
/// [`install_vision`] publishes the resolved config at startup.
pub(crate) fn vision() -> &'static VisionConfig {
    VISION_CONFIG.get_or_init(VisionConfig::default)
}

/// Publish the resolved `[vision]` knobs (first call wins, like
/// `runtime_config::configure`).
pub(crate) fn install_vision(config: VisionConfig) {
    let _ = VISION_CONFIG.set(config);
}
