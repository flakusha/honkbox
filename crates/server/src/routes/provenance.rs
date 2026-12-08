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
    ModelProvenanceComponent, ModelProvenancePolicy, ModelProvenancePolicyResult,
    ModelProvenanceRelation,
};
use honkbox_registry::provenance::{Confidence, IdentityStatus, ProvenanceRecord};

use crate::catalog::licenses::LicenseRecord;

/// Version of the structured policy evaluation persisted in the verdict.
pub(crate) const GATE_VERSION: &str = "license-gate-v1";
/// Version of the curated license registry the record was evaluated against.
pub(crate) const REGISTRY_VERSION: u32 = 1;
/// Revenue bands an operator may declare (`HONKBOX_REVENUE_BAND`).
pub(crate) const REVENUE_BANDS: &[&str] = &["under_10m", "at_least_10m", "over_20m"];
/// Commercial authorizations an operator may declare
/// (`HONKBOX_LICENSE_AUTHORIZATION`).
pub(crate) const AUTHORIZATIONS: &[&str] = &["paid", "non_commercial"];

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
}

impl ProvenanceRefusal {
    /// Wire code for the `OpenAI`-style error envelope.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::Unknown { .. } => "model_provenance_unknown",
            Self::Ambiguous { .. } => "model_provenance_ambiguous",
            Self::PolicyRefused { .. } => "model_provenance_policy_refused",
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
        }
    }
}

/// Gate admission/bundling on a verified provenance verdict. Local-only
/// `user_supplied` files (no record at all) stay visible with `unknown`
/// provenance; curated entries with unknown/ambiguous identity or a refused
/// policy are refused with a named error before GPU admission or bundle
/// writes.
pub(crate) fn require_verified_provenance(
    entry: &ModelCatalogEntry,
) -> Result<(), ProvenanceRefusal> {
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

/// Component/base edges from the local evidence: split-GGUF parts are
/// `component_of` (required), a raw base-model tag is `derived_from`, and
/// adapter kinds are `adapter_for`. A component's own (permissive) license
/// never relabels the composite: the composite's curated record stays
/// authoritative, so components carry no license override of their parent.
pub(crate) fn components_for(
    entry: &honkbox_registry::CatalogEntry,
    record: &ProvenanceRecord,
) -> Vec<ModelProvenanceComponent> {
    let mut out = Vec::new();
    for part in &entry.components {
        out.push(ModelProvenanceComponent {
            slug: part.slug.clone(),
            role: "split_part".to_owned(),
            relation: ModelProvenanceRelation::ComponentOf,
            required: true,
            revision: None,
            sha256: None,
            license: None,
        });
    }
    if let Some(base) = &record.base_model {
        out.push(ModelProvenanceComponent {
            slug: base.clone(),
            role: "base_model".to_owned(),
            relation: ModelProvenanceRelation::DerivedFrom,
            required: false,
            revision: None,
            sha256: None,
            license: None,
        });
    }
    if is_adapter(entry.kind) {
        out.push(ModelProvenanceComponent {
            slug: entry.slug.clone(),
            role: "adapter".to_owned(),
            relation: ModelProvenanceRelation::AdapterFor,
            required: false,
            revision: record.revision.clone(),
            sha256: record.file_sha256.clone(),
            license: None,
        });
    }
    out
}

/// Declared territory is outside the recorded exclusion set. Mirrors the
/// gate's exact region-code matching; `unknown` never passes.
fn territory_allowed(restriction: &str, declared: &str) -> bool {
    let declared = declared.trim();
    if declared.is_empty() || declared.eq_ignore_ascii_case("unknown") {
        return false;
    }
    let Some(excluded) = restriction.trim().strip_prefix("excludes-") else {
        return false;
    };
    !excluded
        .split('-')
        .any(|code| code.eq_ignore_ascii_case(declared))
}

/// Adapter kinds: an adapter with an unknown base is ambiguous.
fn is_adapter(kind: honkbox_registry::ModelKind) -> bool {
    matches!(
        kind,
        honkbox_registry::ModelKind::Lora
            | honkbox_registry::ModelKind::IpAdapter
            | honkbox_registry::ModelKind::ControlLora
    )
}

/// Evaluate the structured policy for one curated record against the
/// operator's declaration. The existing gate (`crate::catalog::license_gate`)
/// stays the sole policy implementation: its `check` supplies the serving
/// refusal vocabulary and this evaluator only adds the structured
/// revenue-band and authorization declarations the primary terms name
/// (LTX-2.x paid authorization at least $10M annual revenue; MiniMax H3
/// over $20M yearly commercial revenue with EU/UK/KR/USA excluded).
/// Unknown revenue, authorization or territory fails closed as `unknown`.
#[allow(clippy::too_many_lines)] // closed policy ladder, kept linear
pub(crate) fn policy_verdict(
    slug: &str,
    record: Option<&LicenseRecord>,
    declaration: &crate::config::Config,
    revenue_band: Option<&str>,
    authorization: Option<&str>,
) -> Option<ModelProvenancePolicy> {
    let record = record?;
    let evaluated_hash = crate::jobs::determinism::canonical_hash(&serde_json::json!({
        "license": record.license,
        "commercial_terms": record.commercial_terms,
        "gated": record.gated,
        "territory": record.territory,
    }));
    let declared = declaration.territory.trim().to_owned();
    let license = record.license.to_ascii_lowercase();
    let territory_restriction = record.territory.clone().unwrap_or_default();
    // The opt-in gate first: its refusal codes are the wire vocabulary.
    let (result, reason) =
        match crate::catalog::license_gate::check(slug, Some(record.clone()), declaration) {
            Err(refusal) => (
                ModelProvenancePolicyResult::Refused,
                Some(refusal.code().to_owned()),
            ),
            Ok(_) if license.starts_with("ltx-2") || license.contains("minimax-h3") => {
                revenue_band_check(
                    &license,
                    revenue_band,
                    authorization,
                    &territory_restriction,
                    &declared,
                )
            }
            Ok(_) => (ModelProvenancePolicyResult::Allowed, None),
        };
    Some(ModelProvenancePolicy {
        gate_version: GATE_VERSION.to_owned(),
        registry_version: REGISTRY_VERSION,
        evaluated_hash,
        territory: (!declared.is_empty() && !declared.eq_ignore_ascii_case("unknown"))
            .then_some(declared),
        commercial_posture: if declaration.commercial {
            "commercial".to_owned()
        } else {
            "non_commercial".to_owned()
        },
        revenue_band: revenue_band.map(str::to_owned),
        authorization: authorization.map(str::to_owned),
        result,
        reason,
        license: Some(record.license.clone()),
        license_url: record.license_url.clone(),
        // License-document bytes are never fetched; the hash stays null
        // unless those exact bytes are locally curated (none are today).
        license_sha256: None,
    })
}

/// Structured revenue-band/authorization ladder for the two policy-sensitive
/// families. LTX-2.x: paid authorization at least $10M annual revenue
/// (qualifying non-commercial use excepted). MiniMax H3: over $20M yearly
/// commercial revenue and a declared territory outside the exclusion set.
fn revenue_band_check(
    license: &str,
    revenue_band: Option<&str>,
    authorization: Option<&str>,
    territory_restriction: &str,
    declared: &str,
) -> (ModelProvenancePolicyResult, Option<String>) {
    let band = revenue_band.map(str::trim).unwrap_or("unknown");
    let band_ok = match band {
        "at_least_10m" | "over_20m" if license.starts_with("ltx-2") => true,
        "over_20m" => true,
        _ => false,
    };
    if !REVENUE_BANDS.contains(&band) || (band == "unknown") {
        return (
            ModelProvenancePolicyResult::Unknown,
            Some("revenue_band_unknown".to_owned()),
        );
    }
    if !band_ok {
        return (
            ModelProvenancePolicyResult::Refused,
            Some("revenue_below_threshold".to_owned()),
        );
    }
    if !AUTHORIZATIONS.contains(&authorization.unwrap_or("unknown")) {
        return (
            ModelProvenancePolicyResult::Unknown,
            Some("authorization_unknown".to_owned()),
        );
    }
    if license.contains("minimax-h3") && !territory_allowed(territory_restriction, declared) {
        return if declared.is_empty() || declared.eq_ignore_ascii_case("unknown") {
            (
                ModelProvenancePolicyResult::Unknown,
                Some("territory_unknown".to_owned()),
            )
        } else {
            (
                ModelProvenancePolicyResult::Refused,
                Some("territory_excluded".to_owned()),
            )
        };
    }
    (ModelProvenancePolicyResult::Allowed, None)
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
        reason_code = "adapter_base_unknown".to_owned();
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
