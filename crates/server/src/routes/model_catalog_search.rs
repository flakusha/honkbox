//! Read-only remote model catalog search routes
//! (`FEAT-remote-model-catalog-search`).
//!
//! `GET /v1/model-catalog/search` and `GET /v1/model-catalog/{source}/{id}`
//! normalize one provider page (v1: Hugging Face Hub) into the shared DTOs.
//! Search is user-triggered only — no background crawl, no startup sync.
//! Successful responses are kept in a bounded in-process TTL cache
//! (TTL `CATALOG_METADATA_TTL` = 300s, capacity
//! `CATALOG_METADATA_MAX_ENTRIES` = 128); errors,
//! rate limits, and timeouts are never cached. Cache keys carry the
//! scheme-pinned base, the normalized query/id, and the limit — never a
//! token or credential, which never enter this module. A selected artifact
//! hands off to the existing
//! `POST /v1/downloads` contract via `handoff_request`; this module never
//! downloads bytes itself.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use salvo::http::StatusCode;
use serde::Deserialize;

use super::openai_constraints::json_response;
use honkbox_api_types::{
    CatalogSource, DownloadKind, DownloadRequest, ModelCatalogSearchCapability,
    ModelCatalogSearchResponse, RemoteCatalogDownloadRef, RemoteCatalogFile, RemoteCatalogModel,
};

/// Documented HF Hub API root (scheme-pinned `https`); never a scraped
/// HTML page. Test fixtures inject a loopback base instead.
pub(crate) const HF_API_BASE: &str = "https://huggingface.co";
/// Per-request outbound timeout (connect + total), matching the remote
/// image fetch budget.
const SEARCH_TIMEOUT_SECS: u64 = 10;
/// Default and maximum page size; the provider is asked for one extra row
/// so `truncated` is honest instead of guessed.
pub(crate) const DEFAULT_LIMIT: u32 = 20;
pub(crate) const MAX_LIMIT: u32 = 50;

/// Provider/search failure taxonomy: every route rejection names its class,
/// so clients can distinguish “provider rate-limited us” from “bad input”.
#[derive(Debug)]
pub(crate) enum CatalogSearchError {
    /// Unusable request (empty query, bad limit, unknown source, malformed id).
    BadRequest(String),
    /// The provider answered 404 for the model id.
    NotFound(String),
    /// The provider answered 429.
    RateLimited(String),
    /// The provider answered another non-success status or an unusable body.
    Unavailable(String),
    /// The outbound call exceeded the timeout budget.
    Timeout,
}

impl fmt::Display for CatalogSearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadRequest(message) => write!(f, "model_catalog_bad_request: {message}"),
            Self::NotFound(message) => write!(f, "model_catalog_not_found: {message}"),
            Self::RateLimited(message) => write!(f, "model_catalog_rate_limited: {message}"),
            Self::Unavailable(message) => write!(f, "model_catalog_unavailable: {message}"),
            Self::Timeout => {
                write!(
                    f,
                    "model_catalog_timeout: provider exceeded {SEARCH_TIMEOUT_SECS}s"
                )
            }
        }
    }
}

impl std::error::Error for CatalogSearchError {}

/// How long one successful provider response stays servable. Explicit and
/// bounded per `FEAT-remote-model-catalog-search`: user-triggered lookups
/// only, no startup crawl, no background sync.
const CATALOG_METADATA_TTL: Duration = Duration::from_secs(300);
/// Maximum distinct cached responses; beyond this the least-recently-used
/// entry is evicted, so the cache can never grow with traffic.
const CATALOG_METADATA_MAX_ENTRIES: usize = 128;

/// One cached provider answer. Values are shared via `Arc`, so a hit is a
/// reference-count bump, not a deep copy.
enum CachedCatalog {
    Page(Arc<ModelCatalogSearchResponse>),
    Detail(Arc<RemoteCatalogModel>),
}

struct CatalogCacheEntry {
    value: CachedCatalog,
    inserted_at: Instant,
    last_used: Instant,
    /// Monotonic use stamp; breaks `last_used` ties deterministically.
    stamp: u64,
}

/// Bounded TTL + LRU map of successful provider responses. Deliberately
/// private to this module: the values are this route's DTOs and the policy
/// (success-only, no secret ever in key or value) is module-local.
#[derive(Default)]
struct CatalogCache {
    map: HashMap<String, CatalogCacheEntry>,
    stamp_clock: u64,
}

impl CatalogCache {
    /// Fresh entry: touch recency and share the value. A stale entry is
    /// removed and reported as a miss.
    fn get(&mut self, key: &str, now: Instant) -> Option<CachedCatalog> {
        let fresh = match self.map.get(key) {
            Some(entry) => now.duration_since(entry.inserted_at) < CATALOG_METADATA_TTL,
            None => return None,
        };
        if !fresh {
            self.map.remove(key);
            return None;
        }
        let Some(entry) = self.map.get_mut(key) else {
            return None;
        };
        entry.last_used = now;
        self.stamp_clock += 1;
        entry.stamp = self.stamp_clock;
        Some(match &entry.value {
            CachedCatalog::Page(page) => CachedCatalog::Page(Arc::clone(page)),
            CachedCatalog::Detail(detail) => CachedCatalog::Detail(Arc::clone(detail)),
        })
    }

    /// Sweep expired entries, then make room for the new one by evicting
    /// the least-recently-used survivor when at capacity.
    fn insert(&mut self, key: String, value: CachedCatalog, now: Instant) {
        self.map
            .retain(|_, entry| now.duration_since(entry.inserted_at) < CATALOG_METADATA_TTL);
        while self.map.len() >= CATALOG_METADATA_MAX_ENTRIES {
            let victim = self
                .map
                .iter()
                .min_by_key(|(_, entry)| (entry.stamp, entry.last_used))
                .map(|(key, _)| key.clone());
            let Some(victim) = victim else {
                break;
            };
            self.map.remove(&victim);
        }
        self.stamp_clock += 1;
        self.map.insert(
            key,
            CatalogCacheEntry {
                value,
                inserted_at: now,
                last_used: now,
                stamp: self.stamp_clock,
            },
        );
    }
}

/// Process-global metadata cache. `Mutex` (not tokio) because every critical
/// section is a few map operations with no awaits.
static CATALOG_METADATA_CACHE: LazyLock<std::sync::Mutex<CatalogCache>> =
    LazyLock::new(std::sync::Mutex::default);

fn cache_lookup(key: &str) -> Option<CachedCatalog> {
    let mut cache = CATALOG_METADATA_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.get(key, Instant::now())
}

fn cache_store(key: String, value: CachedCatalog) {
    let mut cache = CATALOG_METADATA_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.insert(key, value, Instant::now());
}

impl CatalogSearchError {
    /// HTTP status for the named class.
    fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::RateLimited(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::Unavailable(_) => StatusCode::BAD_GATEWAY,
            Self::Timeout => StatusCode::GATEWAY_TIMEOUT,
        }
    }
}

// HF Hub wire shapes (documented `GET /api/models` + `GET /api/models/{id}`
// JSON): only the fields this route normalizes. Absent fields stay absent.
#[derive(Deserialize)]
struct HfModel {
    id: String,
    #[serde(default)]
    pipeline_tag: Option<String>,
    #[serde(default)]
    likes: Option<u64>,
    #[serde(default)]
    downloads: Option<u64>,
    #[serde(default)]
    last_modified: Option<String>,
    #[serde(default)]
    gated: Option<HfGated>,
    #[serde(default)]
    card_data: Option<HfCardData>,
    #[serde(default)]
    sha: Option<String>,
    #[serde(default)]
    siblings: Option<Vec<HfSibling>>,
}

/// HF `gated` is a bool or a policy tag (`"auto"`/`"manual"`); only a plain
/// bool is a definite answer — tags normalize to “unknown”.
#[derive(Deserialize)]
#[serde(untagged)]
enum HfGated {
    Bool(bool),
    /// The policy tag text is consumed by deserialization but never read;
    /// a tag is deliberately not a definite gating answer.
    Tag(#[allow(dead_code)] String),
}

#[derive(Deserialize)]
struct HfCardData {
    #[serde(default)]
    license: Option<String>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<HfLfs>,
}

#[derive(Deserialize)]
struct HfLfs {
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

/// List page: `GET {base}/api/models?search={q}&limit={n}&sort=downloads
/// &direction=-1` — the documented Hub search endpoint. One extra row is
/// requested so `truncated` reflects a real provider answer.
pub(crate) async fn search_models(
    base: &str,
    query: &str,
    limit: u32,
) -> Result<ModelCatalogSearchResponse, CatalogSearchError> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err(CatalogSearchError::BadRequest(
            "query must not be empty".to_owned(),
        ));
    }
    let limit = limit.clamp(1, MAX_LIMIT);
    let page_cap = usize::try_from(limit).unwrap_or(usize::MAX);
    // Bounded TTL success-cache: a fresh hit answers without touching the
    // provider. Keys carry the scheme-pinned base (a test-injection seam and
    // a public API root) — never a token or credential, which never enter
    // this module at all.
    let cache_key = format!("search|{base}|{trimmed}|{limit}");
    if let Some(CachedCatalog::Page(page)) = cache_lookup(&cache_key) {
        return Ok((*page).clone());
    }
    let url = format!(
        "{base}/api/models?search={}&limit={}&sort=downloads&direction=-1",
        urlencode(trimmed),
        limit + 1,
    );
    let models: Vec<HfModel> = fetch_json(&url).await?;
    let truncated = models.len() > page_cap;
    let results: Vec<RemoteCatalogModel> = models
        .into_iter()
        .take(page_cap)
        .map(|model| normalize_model(model, None))
        .collect();
    let page = ModelCatalogSearchResponse {
        source: CatalogSource::Hf,
        query: trimmed.to_owned(),
        results,
        limit,
        truncated,
    };
    // Only successful responses are cached; every `?` above returned first.
    cache_store(cache_key, CachedCatalog::Page(Arc::new(page.clone())));
    Ok(page)
}

/// Detail view: `GET {base}/api/models/{repo_id}?blobs=true` — the
/// documented Hub model detail endpoint; `blobs=true` is what adds per-file
/// `size` + LFS `sha256` to the `siblings` entries.
pub(crate) async fn get_model_detail(
    base: &str,
    source: CatalogSource,
    model_id: &str,
) -> Result<RemoteCatalogModel, CatalogSearchError> {
    if source != CatalogSource::Hf {
        return Err(CatalogSearchError::BadRequest(format!(
            "source {source:?} is not implemented (v1 serves hf only)"
        )));
    }
    let id = model_id.trim();
    if id.is_empty() || !id.contains('/') || id.split('/').any(str::is_empty) {
        return Err(CatalogSearchError::BadRequest(format!(
            "model id {id:?} is not an owner/name pair"
        )));
    }
    let cache_key = format!("detail|{base}|{source:?}|{id}");
    if let Some(CachedCatalog::Detail(model)) = cache_lookup(&cache_key) {
        return Ok((*model).clone());
    }
    let url = format!("{base}/api/models/{}?blobs=true", urlencode(id));
    let model: HfModel = fetch_json(&url).await?;
    // The handoff revision is the commit the metadata was observed at:
    // the provider-reported SHA, falling back to the requested id.
    let revision = model.sha.clone().or_else(|| Some(id.to_owned()));
    let normalized = normalize_model(model, revision.as_deref());
    // Only a successful fetch reaches here; failures returned earlier and
    // are never cached.
    cache_store(
        cache_key,
        CachedCatalog::Detail(Arc::new(normalized.clone())),
    );
    Ok(normalized)
}

/// Map one provider response onto the route contract: 429 is the named
/// rate-limit class, 404 the named miss, timeouts their own class, every
/// other non-success an upstream failure. No provider body text is ever
/// echoed verbatim into the error (it may embed request internals).
async fn fetch_json<T: serde::de::DeserializeOwned>(url: &str) -> Result<T, CatalogSearchError> {
    let timeout = Duration::from_secs(SEARCH_TIMEOUT_SECS);
    let client = reqwest::Client::builder()
        .connect_timeout(timeout)
        .timeout(timeout)
        .build()
        .map_err(|err| CatalogSearchError::Unavailable(format!("client build failed: {err}")))?;
    let url = reqwest::Url::parse(url)
        .map_err(|err| CatalogSearchError::BadRequest(format!("provider URL invalid: {err}")))?;
    let response = client.get(url).send().await.map_err(|err| {
        if err.is_timeout() {
            CatalogSearchError::Timeout
        } else {
            CatalogSearchError::Unavailable(format!("provider request failed: {err}"))
        }
    })?;
    let status = response.status();
    let context = format!("provider answered {status}");
    match status {
        reqwest::StatusCode::TOO_MANY_REQUESTS => Err(CatalogSearchError::RateLimited(context)),
        reqwest::StatusCode::NOT_FOUND => Err(CatalogSearchError::NotFound(context)),
        s if !s.is_success() => Err(CatalogSearchError::Unavailable(context)),
        _ => response.json::<T>().await.map_err(|err| {
            CatalogSearchError::Unavailable(format!("unusable provider body: {err}"))
        }),
    }
}

/// Normalize one HF wire model into the shared DTO. `revision` is the
/// detail endpoint's commit observation (absent on list pages).
fn normalize_model(model: HfModel, revision: Option<&str>) -> RemoteCatalogModel {
    let gated = model.gated.map(|gated| match gated {
        HfGated::Bool(value) => Some(value),
        HfGated::Tag(_) => None,
    });
    let files = model
        .siblings
        .unwrap_or_default()
        .into_iter()
        .map(|sibling| {
            let size = sibling
                .size
                .or(sibling.lfs.as_ref().and_then(|lfs| lfs.size));
            let sha256 = sibling.lfs.and_then(|lfs| lfs.sha256);
            RemoteCatalogFile {
                quant: quant_tag(&sibling.rfilename),
                download_ref: RemoteCatalogDownloadRef {
                    source: CatalogSource::Hf,
                    repo: model.id.clone(),
                    file: sibling.rfilename.clone(),
                    revision: revision.map(str::to_owned),
                },
                path: sibling.rfilename,
                size_bytes: size,
                sha256,
            }
        })
        .collect();
    let mut extras = std::collections::BTreeMap::new();
    if let Some(sha) = &model.sha {
        extras.insert("hf_commit".to_owned(), sha.clone());
    }
    RemoteCatalogModel {
        source: CatalogSource::Hf,
        model_id: model.id,
        name: None,
        kind: model.pipeline_tag,
        license: model.card_data.and_then(|card| card.license),
        gated: gated.flatten(),
        downloads: model.downloads,
        likes: model.likes,
        last_modified: model.last_modified,
        files,
        provider_extras: extras,
    }
}

/// Quantization tag parsed from a GGUF file name (`model-Q4_K_M.gguf` →
/// `Q4_K_M`); `None` when no quant-looking token is present. Purely a
/// naming heuristic — never a verified format claim.
fn quant_tag(path: &str) -> Option<String> {
    let stem = path.rsplit('/').next().unwrap_or(path);
    stem.rsplit_once('.')
        .map_or(stem, |(before, _)| before)
        .split('-')
        .rev()
        .find_map(|token| {
            let upper = token.to_ascii_uppercase();
            let mut chars = upper.chars();
            if chars.next() == Some('Q')
                && chars
                    .as_str()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit())
                && upper.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                Some(upper)
            } else {
                None
            }
        })
}

/// Percent-encode one path/query component for the provider URL
/// (`/` kept for repo ids). Minimal, allocation-honest encoder — the
/// provider URLs are scheme-pinned constants plus caller text.
fn urlencode(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(byte as char);
            }
            other => {
                out.push('%');
                out.push(HEX[(other >> 4) as usize] as char);
                out.push(HEX[(other & 0xF) as usize] as char);
            }
        }
    }
    out
}

/// Decode one query-string component (`%XX` hex escapes; `+` as space).
fn urldecode(value: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(value.len());
    let mut chars = value.bytes();
    while let Some(byte) = chars.next() {
        match byte {
            b'+' => bytes.push(b' '),
            b'%' => {
                let hi = chars.next()?;
                let lo = chars.next()?;
                let digit = |b: u8| -> Option<u8> {
                    let value = (b as char).to_digit(16)?;
                    u8::try_from(value).ok()
                };
                bytes.push(digit(hi)? * 16 + digit(lo)?);
            }
            other => bytes.push(other),
        }
    }
    String::from_utf8(bytes).ok()
}

/// Parse `?q=&source=&limit=` (aliased `?query=`) from a raw query string.
/// Unknown keys are ignored; the first occurrence of a known key wins.
pub(crate) fn parse_search_params(
    query: Option<&str>,
) -> Result<(String, Option<CatalogSource>, Option<u32>), CatalogSearchError> {
    let mut q = None;
    let mut source = None;
    let mut limit = None;
    for pair in query.unwrap_or("").split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let value = urldecode(value).ok_or_else(|| {
            CatalogSearchError::BadRequest(format!("query parameter {key:?} is not valid UTF-8"))
        })?;
        match key {
            "q" | "query" if q.is_none() => q = Some(value),
            "source" if source.is_none() => {
                source = Some(match value.as_str() {
                    "hf" => CatalogSource::Hf,
                    other => {
                        return Err(CatalogSearchError::BadRequest(format!(
                            "source {other:?} is not implemented (v1 serves hf only)"
                        )));
                    }
                });
            }
            "limit" if limit.is_none() => {
                limit = Some(value.parse::<u32>().map_err(|_| {
                    CatalogSearchError::BadRequest(format!("limit {value:?} is not a number"))
                })?);
            }
            _ => {}
        }
    }
    let q = q.ok_or_else(|| {
        CatalogSearchError::BadRequest("missing required query parameter `q`".to_owned())
    })?;
    Ok((q, source, limit))
}

/// Handoff: map a selected artifact onto the existing `POST /v1/downloads`
/// request shape. The revision rides along only when it is a full 40-hex
/// commit SHA (the contract rejects anything else); mutable ref names are
/// dropped, never invented into a SHA. The routes themselves never call
/// this: the client builds the `POST /v1/downloads` body from the
/// `download_ref`, so the mapping ships as the tested reference.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn handoff_request(
    reference: &RemoteCatalogDownloadRef,
    kind: DownloadKind,
) -> DownloadRequest {
    let revision = reference.revision.as_deref().filter(|rev| {
        rev.len() == 40
            && rev
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    });
    DownloadRequest {
        repo: Some(reference.repo.clone()),
        file: Some(reference.file.clone()),
        url: None,
        kind,
        provider: Some(honkbox_api_types::DownloadProvider::Hf),
        revision: revision.map(str::to_owned),
        path: None,
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
    }
}

/// Capability block: v1 advertises exactly the implemented source.
pub(crate) fn search_capability() -> ModelCatalogSearchCapability {
    ModelCatalogSearchCapability {
        sources: vec![CatalogSource::Hf],
    }
}

/// `GET /v1/model-catalog/search` handler body (the Salvo wrapper extracts
/// the query string and renders the response).
#[utoipa::path(
    get,
    path = "/v1/model-catalog/search",
    params(
        ("q" = String, Query, description = "Free-text search term"),
        ("source" = String, Query, description = "Provider; omitted or `hf` (the only implemented source)"),
        ("limit" = u32, Query, description = "Maximum models (clamped to 50, default 20)")
    ),
    responses(
        (status = 200, description = "Normalized provider page", body = ModelCatalogSearchResponse),
        (status = 400, description = "Empty query, bad limit, or unimplemented source"),
        (status = 429, description = "Provider rate-limited the server"),
        (status = 502, description = "Provider unavailable or unusable body"),
        (status = 504, description = "Provider exceeded the outbound timeout")
    )
)]
pub(crate) async fn get_model_catalog_search(raw_query: Option<&str>) -> salvo::Response {
    let outcome = parse_search_params(raw_query)
        .map(|(q, _source, limit)| (q, limit.unwrap_or(DEFAULT_LIMIT)));
    match outcome {
        Err(err) => text_response(err.status(), err.to_string()),
        Ok((q, limit)) => match search_models(HF_API_BASE, &q, limit).await {
            Ok(page) => json_response(StatusCode::OK, page),
            Err(err) => text_response(err.status(), err.to_string()),
        },
    }
}

/// Salvo mount path: `{**id}` captures slashed HF `owner/name` ids.
pub(crate) const MODEL_CATALOG_DETAIL_PATH: &str = "/v1/model-catalog/{source}/{**id}";

/// `GET /v1/model-catalog/{source}/{id}` handler body.
#[utoipa::path(
    get,
    path = "/v1/model-catalog/{source}/{id}",
    params(
        ("source" = String, Path, description = "Provider (`hf`)"),
        ("id" = String, Path, description = "Provider-native model id (`owner/name`)"),
    ),
    responses(
        (status = 200, description = "Normalized model with files", body = RemoteCatalogModel),
        (status = 400, description = "Unimplemented source or malformed model id"),
        (status = 404, description = "Provider answered 404 for the id"),
        (status = 429, description = "Provider rate-limited the server"),
        (status = 502, description = "Provider unavailable or unusable body"),
        (status = 504, description = "Provider exceeded the outbound timeout")
    )
)]
pub(crate) async fn get_remote_catalog_model(source: &str, model_id: &str) -> salvo::Response {
    let source = match source {
        "hf" => CatalogSource::Hf,
        other => {
            return text_response(
                StatusCode::BAD_REQUEST,
                format!("model_catalog_bad_request: source {other:?} is not implemented"),
            );
        }
    };
    match get_model_detail(HF_API_BASE, source, model_id).await {
        Ok(model) => json_response(StatusCode::OK, model),
        Err(err) => text_response(err.status(), err.to_string()),
    }
}

/// Plain-text error body with the legacy status/message shape.
fn text_response(status: StatusCode, message: String) -> salvo::Response {
    let mut response = salvo::Response::new();
    response.status_code(status);
    response.render(salvo::prelude::Text::Plain(message));
    response
}

#[cfg(test)]
#[path = "model_catalog_search/tests.rs"]
mod tests;
