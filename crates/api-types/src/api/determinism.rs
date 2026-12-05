//! Determinism profile DTOs (`TASK-determinism-profile-surface`):
//! additive `Capabilities::determinism` and `GenerationRecord::determinism_profile`.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Reproducibility level a backend or bundle claims. Closed four-value
/// vocabulary (`contract` | `seeded` | `bitexact` | `nondeterministic`).
/// `BitExact` is never default and never claimed without pinned engine +
/// driver version evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum DeterminismProfile {
    /// L0: same logical input produces the same canonical record/hash;
    /// applies to seedless operations (for example `POST /v1/image-ops`).
    Contract,
    /// L1-target: same seed, shape, and settings reproduce the stream on
    /// the same backend (certified on the stub; best-effort on GPU).
    Seeded,
    /// L2 opt-in: bit-exact replay requiring pinned engine and driver
    /// versions on the same hardware class; never default.
    #[serde(rename = "bitexact")]
    BitExact,
    /// Timing- or arrival-dependent output excluded from equality claims.
    #[serde(rename = "nondeterministic")]
    NonDeterministic,
}

impl DeterminismProfile {
    /// Wire label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Contract => "contract",
            Self::Seeded => "seeded",
            Self::BitExact => "bitexact",
            Self::NonDeterministic => "nondeterministic",
        }
    }
}

/// Versions that must be pinned before `bitexact` can ever be claimed.
/// Either field absent means `bitexact` is unreachable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct BitExactVersionPin {
    /// Pinned engine version string, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// Pinned GPU/runtime driver version string, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
}

/// Determinism surface for one configured backend (`Capabilities::determinism`).
// ponytail: four bools are the published wire contract; enum refactoring would change TS clients.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct BackendDeterminismEntry {
    /// Subsystem name (`sd`, `llm`, `image_ops`).
    pub subsystem: String,
    /// Active backend id (`stub`, `sd-cpp`, `ash-sd`, `llama-cpp`, `image-rs`, ...).
    pub backend_id: String,
    /// Active reproducibility profile for this backend.
    pub determinism_profile: DeterminismProfile,
    /// Whether this backend is certified at its advertised profile (`true`
    /// for the in-process stub and canonical CPU ops; `false` for best-effort
    /// GPU paths).
    pub certified: bool,
    /// Whether deterministic kernels are available to opt into on this backend.
    pub deterministic_kernels_available: bool,
    /// Honest cost note: deterministic GPU kernels are measurably slower
    /// than default kernels when available.
    pub deterministic_kernels_slower: bool,
    /// Whether `bitexact` can be reached on this backend today (requires
    /// pinned engine + driver versions and deterministic kernels).
    pub bitexact_reachable: bool,
    /// Pinned versions required before `bitexact` is reachable; `None`
    /// fields indicate unpinned components.
    pub pinned_versions_required_for_bitexact: BitExactVersionPin,
}

/// Determinism capability block (`Capabilities::determinism`): one entry
/// per active backend, plus the closed rule that `bitexact` is never default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DeterminismCapability {
    /// Active backend determinism profiles.
    pub backends: Vec<BackendDeterminismEntry>,
}
