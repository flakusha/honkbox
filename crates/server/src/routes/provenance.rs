//! Honest offline model provenance projection (`TASK-model-provenance-contract`).
//!
//! Derives the additive `ModelProvenance` block on `/v1/models` entries from
//! the registry's offline verdict (`honkbox_registry::provenance::evaluate`),
//! the curated license registry (`crate::catalog::licenses`) and the
//! operator's structured declaration. No network calls, no weight or
//! license fetches: every discovered local file defaults to `user_supplied`,
//! digests are only recorded when verified, and verdicts persist in the
//! registry `Db` (stale when served offline for an absent file).

use std::collections::HashMap;

use honkbox_api_types::{
    ModelCatalogEntry, ModelConfidence, ModelIdentityStatus, ModelProvenance,
    ModelProvenancePolicyResult,
};
use honkbox_registry::provenance::{Confidence, IdentityStatus, ProvenanceRecord};

/// Component/base edges (`components_for`) and the adapter-kind helper.
#[path = "provenance/components.rs"]
mod components;
/// The structured policy evaluation (`policy_verdict`, revenue/authorization
/// ladder, gate/registry versions).
#[path = "provenance/policy.rs"]
mod policy;

pub(crate) use self::components::components_for;
use self::components::is_adapter;
pub(crate) use self::policy::policy_verdict;

/// Named refusal raised before a curated/policy-sensitive admission or
/// bundle write: identity unknown, identity ambiguous, or policy refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProvenanceRefusal {
    /// Unknown identity on a path that requires verified provenance.
    Unknown {
        /// Refused registry slug.
        slug: String,
    },
    /// Ambiguous identity (e.g. an adapter whose base is unknown).
    Ambiguous {
        /// Refused registry slug.
        slug: String,
    },
    /// The persisted policy verdict is `refused`.
    PolicyRefused {
        /// Refused registry slug.
        slug: String,
        /// Stable policy reason code.
        code: String,
        /// Human-readable policy reason.
        message: String,
    },
    /// The model's checksum sidecar is marked `mismatch` (bytes disagree
    /// with the recorded digest); bytes are kept, repair is never automatic.
    ChecksumMismatch {
        /// Refused registry slug.
        slug: String,
    },
}

impl ProvenanceRefusal {
    /// Wire code for the `OpenAI`-style error envelope.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::Unknown { .. } => "model_provenance_unknown",
            Self::Ambiguous { .. } => "model_provenance_ambiguous",
            Self::PolicyRefused { .. } => "model_provenance_policy_refused",
            Self::ChecksumMismatch { .. } => {
                honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH
            }
        }
    }

    /// HTTP status for the refusal: `409 Conflict` for a checksum mismatch
    /// (matching the inference routes), otherwise `412 Precondition Failed`
    /// — the serving/bundling precondition (verified provenance) is not met.
    // Only the `model_provenance` harness asserts it today; production maps
    // the refusal to its status inline.
    #[allow(dead_code)]
    pub(crate) fn status(&self) -> salvo::http::StatusCode {
        match self {
            Self::ChecksumMismatch { .. } => salvo::http::StatusCode::CONFLICT,
            Self::Unknown { .. } | Self::Ambiguous { .. } | Self::PolicyRefused { .. } => {
                salvo::http::StatusCode::PRECONDITION_FAILED
            }
        }
    }

    /// Human message naming the slug and the missing/failed evidence.
    pub(crate) fn message(&self) -> String {
        match self {
            Self::Unknown { slug } => {
                format!(
                    "model {slug:?}: provenance unknown; verified identity required before serving or bundling"
                )
            }
            Self::Ambiguous { slug } => {
                format!(
                    "model {slug:?}: provenance ambiguous; conflicting or incomplete identity evidence"
                )
            }
            Self::PolicyRefused { slug, message, .. } => {
                format!("model {slug:?}: provenance policy refused ({message})")
            }
            Self::ChecksumMismatch { slug } => format!(
                "model checksum mismatch for {slug:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept (code: {})",
                honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH,
            ),
        }
    }
}

/// Gate admission/bundling on a verified provenance verdict. A checksum
/// sidecar marked `mismatch` refuses first with the existing named code;
/// local-only `user_supplied` files (no record at all) stay visible with
/// `unknown` provenance; curated entries with unknown/ambiguous identity or
/// a refused policy are refused with a named error before GPU admission or
/// bundle writes.
pub(crate) fn require_verified_provenance(
    entry: &ModelCatalogEntry,
) -> Result<(), ProvenanceRefusal> {
    if honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
        == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return Err(ProvenanceRefusal::ChecksumMismatch {
            slug: entry.slug.clone(),
        });
    }
    let Some(provenance) = entry.provenance.as_ref() else {
        return Ok(());
    };
    match provenance.identity_status {
        ModelIdentityStatus::Unknown => Err(ProvenanceRefusal::Unknown {
            slug: entry.slug.clone(),
        }),
        ModelIdentityStatus::Ambiguous => Err(ProvenanceRefusal::Ambiguous {
            slug: entry.slug.clone(),
        }),
        ModelIdentityStatus::Identified => match &provenance.policy {
            Some(policy) if policy.result == ModelProvenancePolicyResult::Refused => {
                Err(ProvenanceRefusal::PolicyRefused {
                    slug: entry.slug.clone(),
                    code: policy
                        .reason
                        .clone()
                        .unwrap_or_else(|| "model_provenance_policy_refused".to_owned()),
                    message: policy
                        .reason
                        .clone()
                        .unwrap_or_else(|| "policy refused".to_owned()),
                })
            }
            _ => Ok(()),
        },
    }
}

/// Strip userinfo (`user:pass@`) and query/fragment credentials from a
/// source `URL`; a `URL` without a scheme host redacts to nothing. The
/// userinfo strip is scoped to the authority segment, so an `@` inside the
/// path (e.g. a revision pin) survives untouched.
pub(crate) fn redact_source_url(url: Option<&str>) -> Option<String> {
    let url = url.map(str::trim).filter(|url| !url.is_empty())?;
    let (scheme, rest) = url.split_once("://")?;
    let authority_path = rest.split(['?', '#']).next()?;
    let (authority, path) = match authority_path.split_once('/') {
        Some((authority, path)) => (authority, Some(path)),
        None => (authority_path, None),
    };
    let authority = match authority.rsplit_once('@') {
        // Keep only the host portion; the userinfo never re-emerges.
        Some((_credentials, host)) => host,
        None => authority,
    };
    let authority_path = match path {
        Some(path) => format!("{authority}/{path}"),
        None => authority.to_owned(),
    };
    Some(format!("{scheme}://{authority_path}"))
}

/// One verdict for one entry, probed at the current wall clock; the clock
/// never enters the canonical projection.
pub(crate) fn record_for(entry: &honkbox_registry::CatalogEntry) -> ProvenanceRecord {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    honkbox_registry::provenance::evaluate(entry, &[], None, now)
}

/// Offline registry verdicts for a fresh scan: no digest verification and no
/// curated identity rows, so every discovered file stays `user_supplied`.
pub(crate) fn records_for(
    entries: &[honkbox_registry::CatalogEntry],
    now: u64,
) -> Vec<ProvenanceRecord> {
    entries
        .iter()
        .map(|entry| honkbox_registry::provenance::evaluate(entry, &[], None, now))
        .collect()
}

/// Registry verdicts keyed by slug for catalog assembly.
pub(crate) fn records_by_slug(records: &[ProvenanceRecord]) -> HashMap<String, ProvenanceRecord> {
    records
        .iter()
        .cloned()
        .map(|r| (r.slug.clone(), r))
        .collect()
}

/// Canonical projection hash over the verdict: everything except the
/// volatile `probed_at` and `download_id` (and the hash field itself).
pub(crate) fn canonical_hash(provenance: &ModelProvenance) -> String {
    let mut value = serde_json::to_value(provenance).expect("provenance is serializable");
    if let Some(map) = value.as_object_mut() {
        map.remove("probed_at");
        map.remove("download_id");
        map.remove("canonical_hash");
    }
    crate::jobs::determinism::canonical_hash(&value)
}

/// Canonical provenance projection folded into generation bundle records
/// (`TASK-model-provenance-contract`): the identity/policy evidence the
/// `inputs_sha256` key must cover, WITHOUT the volatile `probed_at` and
/// `download_id` (and without the `canonical_hash` itself, which is
/// derived). Stable shape: changing `probed_at`/`download_id` leaves the
/// bundle `inputs_sha256` byte-identical; changing identity status, file
/// digest, a component digest or the policy verdict moves it.
#[must_use]
pub(crate) fn canonical_projection(provenance: &ModelProvenance) -> serde_json::Value {
    serde_json::json!({
        "schema_version": provenance.schema_version,
        "probe_version": provenance.probe_version,
        "gate_version": provenance.policy.as_ref().map(|p| p.gate_version.as_str()),
        "identity_status": provenance.identity_status,
        "confidence": provenance.confidence,
        "reason_code": provenance.reason_code,
        "file_sha256": provenance.file_sha256,
        "provider": provenance.provider,
        "repo_id": provenance.repo_id,
        "revision": provenance.revision,
        "source_path": provenance.source_path,
        "components": provenance.components,
        "policy": provenance.policy.as_ref().map(|p| serde_json::json!({
            "result": p.result,
            "reason": p.reason,
            "evaluated_hash": p.evaluated_hash,
            "license": p.license,
        })),
    })
}

/// Assemble the additive DTO from a registry verdict plus the curated
/// license record. `stale` marks offline cache hits for absent files.
#[must_use]
pub(crate) fn build_provenance(
    entry: &honkbox_registry::CatalogEntry,
    record: &ProvenanceRecord,
    stale: bool,
    download_id: Option<&str>,
) -> ModelProvenance {
    // Restrictive-parent propagation: an adapter with no base evidence is
    // ambiguous even when its header looks exact.
    let (mut identity_status, mut reason_code) = (
        match record.identity_status {
            IdentityStatus::Identified => ModelIdentityStatus::Identified,
            IdentityStatus::Ambiguous => ModelIdentityStatus::Ambiguous,
            IdentityStatus::Unknown => ModelIdentityStatus::Unknown,
        },
        record.reason_code.clone(),
    );
    if identity_status == ModelIdentityStatus::Identified
        && is_adapter(entry.kind)
        && record.base_model.is_none()
    {
        identity_status = ModelIdentityStatus::Ambiguous;
        "adapter_base_unknown".clone_into(&mut reason_code);
    }
    let file_name = entry
        .path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    let license_record = crate::catalog::licenses::record_for_entry(
        crate::catalog::licenses::kind_name(api_kind(entry.kind)),
        file_name,
    );
    let declaration = crate::config::licenses().clone();
    let revenue_band = std::env::var("HONKBOX_REVENUE_BAND").ok();
    let authorization = std::env::var("HONKBOX_LICENSE_AUTHORIZATION").ok();
    let policy = policy_verdict(
        &entry.slug,
        license_record.as_ref(),
        &declaration,
        revenue_band.as_deref(),
        authorization.as_deref(),
    );
    let provenance = ModelProvenance {
        schema_version: record.schema_version,
        probe_version: record.probe_version,
        probed_at: record.probed_at,
        stale,
        file_size: record.file_size,
        file_sha256: record.file_sha256.clone(),
        provider: record.provider.clone(),
        source_url: redact_source_url(
            license_record
                .as_ref()
                .and_then(|r| r.source_url.as_deref()),
        ),
        repo_id: record.repo_id.clone(),
        revision: record.revision.clone(),
        source_path: record.source_path.clone(),
        download_id: download_id.map(str::to_owned),
        declared_name: record.declared_name.clone(),
        architecture: record.architecture.clone(),
        base_model: record.base_model.clone(),
        identity_status,
        confidence: match record.confidence {
            Confidence::High => ModelConfidence::High,
            Confidence::Medium => ModelConfidence::Medium,
            Confidence::Low => ModelConfidence::Low,
            Confidence::Unknown => ModelConfidence::Unknown,
        },
        reason_code,
        evidence_sources: record.evidence.clone(),
        components: components_for(entry, record),
        policy,
        canonical_hash: String::new(),
    };
    ModelProvenance {
        canonical_hash: canonical_hash(&provenance),
        ..provenance
    }
}

/// Registry `ModelKind` → wire `ModelKind` (the same closed mapping the
/// catalog route applies; the provenance projection needs the wire name for
/// the curated license lookup).
fn api_kind(kind: honkbox_registry::ModelKind) -> honkbox_api_types::ModelKind {
    match kind {
        honkbox_registry::ModelKind::Llm => honkbox_api_types::ModelKind::Llm,
        honkbox_registry::ModelKind::Sd => honkbox_api_types::ModelKind::Sd,
        honkbox_registry::ModelKind::ControlNet => honkbox_api_types::ModelKind::ControlNet,
        honkbox_registry::ModelKind::Lora => honkbox_api_types::ModelKind::Lora,
        honkbox_registry::ModelKind::Embedding => honkbox_api_types::ModelKind::Embedding,
        honkbox_registry::ModelKind::Vae => honkbox_api_types::ModelKind::Vae,
        honkbox_registry::ModelKind::Stt => honkbox_api_types::ModelKind::Stt,
        honkbox_registry::ModelKind::Tts => honkbox_api_types::ModelKind::Tts,
        honkbox_registry::ModelKind::Ocr => honkbox_api_types::ModelKind::Ocr,
        honkbox_registry::ModelKind::TextEncoder => honkbox_api_types::ModelKind::TextEncoder,
        honkbox_registry::ModelKind::Tae => honkbox_api_types::ModelKind::Tae,
        honkbox_registry::ModelKind::VisionProjector => {
            honkbox_api_types::ModelKind::VisionProjector
        }
        honkbox_registry::ModelKind::SpeculativeDecoder => {
            honkbox_api_types::ModelKind::SpeculativeDecoder
        }
        honkbox_registry::ModelKind::Upscaler => honkbox_api_types::ModelKind::Upscaler,
        honkbox_registry::ModelKind::ControlLora => honkbox_api_types::ModelKind::ControlLora,
        honkbox_registry::ModelKind::IpAdapter => honkbox_api_types::ModelKind::IpAdapter,
        honkbox_registry::ModelKind::Unknown => honkbox_api_types::ModelKind::Unknown,
    }
}
