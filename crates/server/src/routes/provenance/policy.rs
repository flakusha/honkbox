//! Structured policy evaluation for the provenance projection
//! (`TASK-model-provenance-contract`): the gate stays the sole serving
//! policy implementation and this module only adds the structured
//! revenue-band/authorization/territory ladder the primary terms name.

use honkbox_api_types::{ModelProvenancePolicy, ModelProvenancePolicyResult};

use crate::catalog::licenses::LicenseRecord;

/// Version of the structured policy evaluation persisted in the verdict.
const GATE_VERSION: &str = "license-gate-v1";
/// Version of the curated license registry the record was evaluated against.
const REGISTRY_VERSION: u32 = 1;
/// Revenue bands an operator may declare (`HONKBOX_REVENUE_BAND`).
const REVENUE_BANDS: &[&str] = &["under_10m", "at_least_10m", "over_20m"];
/// Commercial authorizations an operator may declare
/// (`HONKBOX_LICENSE_AUTHORIZATION`).
const AUTHORIZATIONS: &[&str] = &["paid", "non_commercial"];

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

/// Evaluate the structured policy for one curated record against the
/// operator's declaration. The existing gate (`crate::catalog::license_gate`)
/// stays the sole policy implementation: its `check` supplies the serving
/// refusal vocabulary and this evaluator only adds the structured
/// revenue-band and authorization declarations the primary terms name
/// (LTX-2.x paid authorization at least $10M annual revenue; MiniMax H3
/// over $20M yearly commercial revenue with EU/UK/KR/USA excluded).
/// Unknown revenue, authorization or territory fails closed as `unknown`.
#[allow(clippy::too_many_lines)] // closed policy ladder, kept linear
pub(super) fn policy_verdict(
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
