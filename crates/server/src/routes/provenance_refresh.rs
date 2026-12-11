//! Operator-triggered provenance refresh (`TASK-remote-model-hash-lookup-refresh`).
//!
//! `POST /v1/catalog/provenance/refresh`: a manual, bounded metadata refresh
//! that resolves remote model identity by verified local hash and writes
//! normalized candidates through the existing provenance record flow. The
//! provider adapter (Hugging Face) uses only documented endpoints: the
//! repository tree API enumerates files with their LFS `sha256`, and the
//! verified local digest is matched against those. No undocumented search,
//! no license-text fetch, no background crawl. Ambiguous, non-found,
//! rate-limited and unavailable answers are explicit and never overwrite
//! established metadata.

use std::time::Duration;

use honkbox_api_types::{
    ProvenanceRefreshOutcome, ProvenanceRefreshReport, ProvenanceRefreshRequest,
    ProvenanceRefreshSlugResult,
};
use honkbox_registry::{
    HashLookup, IdentifiedSource, LookupOutcome, ProvenanceRecord, RefreshOptions, RefreshOutcome,
    refresh_provenance,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::json_response;

/// Plain-text error body, identical in shape to the other route modules' helper.
fn text_response(status: StatusCode, body: String) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(body);
    response
}

/// Hugging Face adapter over the documented repository-tree API. The lookup
/// needs a repository hint (the local evidence's `repo_id`); HF documents no
/// global reverse-hash search, so a hintless digest answers `Unavailable`
/// rather than crawling.
#[derive(Debug)]
pub(crate) struct HfHashLookup {
    /// Blocking client: the whole refresh batch runs on `spawn_blocking`.
    client: reqwest::blocking::Client,
    /// Documented API base (`https://huggingface.co` in production).
    api_base: String,
    /// Optional bearer token for authenticated/rate-limited contexts.
    token: Option<String>,
}

impl HfHashLookup {
    /// Build the adapter; `api_base` is overridable so tests point it at a
    /// loopback fixture.
    pub(crate) fn new(api_base: String, token: Option<String>) -> Self {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap_or_else(|_| reqwest::blocking::Client::new());
        Self {
            client,
            api_base,
            token,
        }
    }
}

impl HashLookup for HfHashLookup {
    fn lookup(&self, sha256: &str, repo_hint: Option<&str>) -> LookupOutcome {
        let Some(repo) = repo_hint.filter(|repo| !repo.is_empty()) else {
            return LookupOutcome::Unavailable(
                "hf lookup needs a repository hint; no documented reverse hash search exists"
                    .to_owned(),
            );
        };
        let url = format!("{}/api/models/{repo}/tree/main", self.api_base);
        let mut request = self.client.get(&url);
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = match request.send() {
            Ok(response) => response,
            // Provider text is transport detail; it never carries identity.
            Err(err) => return LookupOutcome::Unavailable(err.to_string()),
        };
        match response.status() {
            reqwest::StatusCode::OK => {}
            reqwest::StatusCode::NOT_FOUND => return LookupOutcome::NotFound,
            reqwest::StatusCode::TOO_MANY_REQUESTS => return LookupOutcome::RateLimited,
            status => return LookupOutcome::Unavailable(status.to_string()),
        }
        let body: serde_json::Value = match response.json() {
            Ok(body) => body,
            Err(err) => return LookupOutcome::Unavailable(err.to_string()),
        };
        let Some(entries) = body.as_array() else {
            return LookupOutcome::Unavailable("tree response was not a JSON array".to_owned());
        };
        let mut matches = Vec::new();
        for entry in entries {
            let is_file = entry.get("type").and_then(|t| t.as_str()) == Some("file");
            let oid = entry
                .pointer("/lfs/oid")
                .and_then(|oid| oid.as_str())
                .map(str::to_ascii_lowercase);
            if is_file && oid.as_deref() == Some(sha256) {
                matches.push(IdentifiedSource {
                    provider: "hf".to_owned(),
                    repo_id: repo.to_owned(),
                    // The requested branch is mutable; no revision is invented.
                    revision: None,
                    source_path: entry
                        .get("path")
                        .and_then(|p| p.as_str())
                        .map(str::to_owned),
                    license: None,
                });
            }
        }
        match matches.len() {
            1 => LookupOutcome::Found(matches.remove(0)),
            0 => LookupOutcome::NotFound,
            _ => LookupOutcome::Ambiguous(matches),
        }
    }
}

/// Wire outcome for one registry refresh outcome.
fn wire_outcome(outcome: RefreshOutcome) -> ProvenanceRefreshOutcome {
    match outcome {
        RefreshOutcome::Updated => ProvenanceRefreshOutcome::Updated,
        RefreshOutcome::SameKnownArtifact => ProvenanceRefreshOutcome::SameKnownArtifact,
        RefreshOutcome::LocalConflictKept => ProvenanceRefreshOutcome::LocalConflictKept,
        RefreshOutcome::NoMatch => ProvenanceRefreshOutcome::NoMatch,
        RefreshOutcome::RateLimited => ProvenanceRefreshOutcome::RateLimited,
        RefreshOutcome::Unavailable => ProvenanceRefreshOutcome::Unavailable,
        RefreshOutcome::Ambiguous => ProvenanceRefreshOutcome::Ambiguous,
        RefreshOutcome::SkippedNoDigest => ProvenanceRefreshOutcome::SkippedNoDigest,
        RefreshOutcome::SkippedInvalidDigest => ProvenanceRefreshOutcome::SkippedInvalidDigest,
        RefreshOutcome::SkippedIdentified => ProvenanceRefreshOutcome::SkippedIdentified,
        RefreshOutcome::SkippedKnown => ProvenanceRefreshOutcome::SkippedKnown,
        RefreshOutcome::UnknownSlug => ProvenanceRefreshOutcome::UnknownSlug,
    }
}

/// Body of `POST /v1/catalog/provenance/refresh` (blocking: runs on
/// `spawn_blocking`). Loads persisted provenance, scopes it to the request's
/// slugs, runs the bounded planner and persists the updated records. Any
/// persistence failure is a loud 500 — a silent no-op refresh would lie to
/// the operator.
fn run_refresh(config: &AppConfig, request: &ProvenanceRefreshRequest) -> Response {
    let db_default = config
        .data_dir
        .as_deref()
        .map(|base| base.join("registry.sqlite3"));
    let Some(db) = honkbox_registry::Db::open_from_env(db_default.as_deref())
        .ok()
        .flatten()
    else {
        return text_response(
            StatusCode::NOT_IMPLEMENTED,
            "provenance refresh needs the registry cache (HONKBOX_REGISTRY_DB or data_dir)"
                .to_owned(),
        );
    };
    let records = match db.load_provenance() {
        Ok(records) => records,
        Err(err) => return text_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    };
    // Scope: the requested slugs in registry order; names the registry cache
    // does not know are reported as explicit `unknown_slug` rows.
    let mut unknown_slugs: Vec<String> = Vec::new();
    let selected: Vec<ProvenanceRecord> = match &request.slugs {
        None => records.clone(),
        Some(slugs) => {
            let mut selected = Vec::new();
            for slug in slugs {
                match records.iter().find(|record| record.slug == *slug) {
                    Some(record) => selected.push(record.clone()),
                    None => unknown_slugs.push(slug.clone()),
                }
            }
            selected
        }
    };
    let opts = RefreshOptions {
        missing_only: request.missing_only,
        ..RefreshOptions::default()
    };
    let adapter = HfHashLookup::new(hf_api_base(), hf_token());
    let (updated, report) = refresh_provenance(&selected, &adapter, &opts);
    // Merge updates back into the full record set and persist everything.
    let mut by_slug: std::collections::HashMap<String, ProvenanceRecord> = updated
        .into_iter()
        .map(|record| (record.slug.clone(), record))
        .collect();
    let mut full: Vec<ProvenanceRecord> = records
        .iter()
        .map(|record| {
            by_slug
                .remove(&record.slug)
                .unwrap_or_else(|| record.clone())
        })
        .collect();
    full.extend(by_slug.into_values());
    if let Err(err) = db.upsert_provenance(&full) {
        return text_response(StatusCode::INTERNAL_SERVER_ERROR, err.to_string());
    }
    let mut results: Vec<ProvenanceRefreshSlugResult> = report
        .slugs
        .iter()
        .map(|row| ProvenanceRefreshSlugResult {
            slug: row.slug.clone(),
            outcome: wire_outcome(row.outcome),
        })
        .collect();
    results.extend(
        unknown_slugs
            .into_iter()
            .map(|slug| ProvenanceRefreshSlugResult {
                slug,
                outcome: ProvenanceRefreshOutcome::UnknownSlug,
            }),
    );
    json_response(
        StatusCode::OK,
        &ProvenanceRefreshReport {
            results,
            looked_up: u32::try_from(report.looked_up).unwrap_or(u32::MAX),
            aborted_after_consecutive_failures: report.aborted_after_consecutive_failures,
        },
    )
}

/// Configured HF API base; overridable so tests use a loopback fixture.
pub(crate) fn hf_api_base() -> String {
    std::env::var("HONKBOX_HF_API_BASE")
        .ok()
        .filter(|base| !base.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_owned())
}

/// Optional bearer token for authenticated lookup contexts.
pub(crate) fn hf_token() -> Option<String> {
    std::env::var("HONKBOX_HF_TOKEN")
        .ok()
        .filter(|token| !token.is_empty())
}

/// `POST /v1/catalog/provenance/refresh`: admin-gated, manual, bounded.
#[utoipa::path(
    post,
    path = "/v1/catalog/provenance/refresh",
    request_body = ProvenanceRefreshRequest,
    responses(
        (status = 200, description = "Bounded refresh report", body = ProvenanceRefreshReport),
        (status = 403, description = "Admin scope required"),
        (status = 400, description = "Malformed request body"),
    )
)]
pub(crate) async fn refresh_provenance_route(
    config: AppConfig,
    req: &mut salvo::Request,
) -> Response {
    if let Some(forbidden) = super::apps::require_admin(req.headers()) {
        return forbidden;
    }
    let request = match req.parse_json::<ProvenanceRefreshRequest>().await {
        Ok(request) => request,
        Err(err) => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!("malformed refresh request: {err}"),
            );
        }
    };
    // The adapter is a blocking HTTP client; keep it off the async core.
    match tokio::task::spawn_blocking(move || run_refresh(&config, &request)).await {
        Ok(response) => response,
        Err(err) => text_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("refresh task failed: {err}"),
        ),
    }
}

#[cfg(test)]
#[path = "provenance_refresh/tests.rs"]
mod tests;
