//! Krea 2 component-admission preflight: pure operator-declared data only.
//!
//! This is not a second license gate: the existing server
//! `license_gate::check/gate` still runs first over the curated catalog row.
//! Here the Krea-specific terms the existing `commercial: bool` cannot express
//! are checked, together with every component digest, before any device is
//! leased or any checkpoint header/payload is read. No file, registry, HTTP,
//! route or DTO is touched.

use crate::VkError;

fn invalid(field: &str, detail: &str) -> VkError {
    VkError::Device(format!("krea2 admission: {field} {detail}"))
}

/// Operator's recorded revenue posture under the Krea 2 Community License.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevenueDecision {
    /// Community terms apply: below USD 1M trailing-twelve-month revenue.
    CommunityUnder1M,
    /// A separate enterprise license was obtained.
    Enterprise,
}

/// Operator-supplied SHA-256 digests for every required component.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentDigests {
    /// Krea `DiT` weights.
    pub dit: String,
    /// Qwen3-VL conditioning weights.
    pub qwen: String,
    /// Qwen-Image VAE weights.
    pub vae: String,
    /// Qwen tokenizer asset.
    pub tokenizer: String,
}

/// Declaration checked before any Krea 2 device or checkpoint work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Krea2Admission {
    /// Required revenue decision; `None` refuses.
    pub revenue: Option<RevenueDecision>,
    /// Mandatory content filters are configured.
    pub filters_configured: bool,
    /// Notice attribution and agreement copy were acknowledged.
    pub notice_acknowledged: bool,
    /// Component digests, all independently recorded.
    pub digests: ComponentDigests,
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl Krea2Admission {
    /// Fail closed with the first missing term or digest by name.
    pub fn admit(&self) -> Result<(), VkError> {
        if self.revenue.is_none() {
            return Err(invalid("revenue_decision", "missing"));
        }
        if !self.filters_configured {
            return Err(invalid("filters", "must be configured"));
        }
        if !self.notice_acknowledged {
            return Err(invalid("notice", "must be acknowledged"));
        }
        for (field, digest) in [
            ("dit_hash", &self.digests.dit),
            ("qwen_hash", &self.digests.qwen),
            ("vae_hash", &self.digests.vae),
            ("tokenizer_hash", &self.digests.tokenizer),
        ] {
            if !is_sha256_hex(digest) {
                return Err(invalid(field, "missing or invalid SHA-256"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "admission/tests.rs"]
mod tests;
