//! Gated dogfood auto-download helper for real-model e2e tests.
//!
//! Default behaviour downloads NOTHING: with `HONKBOX_E2E_AUTO_DOWNLOAD`
//! unset/empty/`0`, [`ensure_model`] only serves an already-present file and
//! otherwise returns [`EnsureError::AutoDownloadDisabled`] so the caller can
//! skip cleanly. With the flag `1`, the model is fetched through honkbox's
//! OWN download path (`POST /v1/downloads`) into the managed, re-discoverable
//! models folder, so `GET /v1/models` lists the slug after the asynchronous
//! rescan. CI never sets these flags.
//!
//! `HONKBOX_E2E_DOWNLOAD_MAX_BYTES` is REQUIRED when auto-download is on;
//! a missing or unparsable cap is a hard error, never a silent default. The
//! helper refuses any download whose dry-run size exceeds the cap and refuses
//! when the server reports no size at all.
//!
//! Included via `#[path]` next to a `listener` module (the helper addresses
//! the server as `super::listener::TestServer`), so it never touches product
//! code. The server must run with auth disabled (the `TestServer` harness
//! default) or with `/v1/downloads` reachable anonymously; admin-auth harnesses
//! must provision their own bearer at the router layer.

// Included via #[path] by multiple test binaries; each uses a different subset.
#![allow(dead_code)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use honkbox_api_types::{
    DownloadAccepted, DownloadDryRunPlan, DownloadKind, DownloadRequest, DownloadState,
    DownloadStatus,
};
use reqwest::StatusCode;
use sha2::{Digest, Sha256};

/// Opt-in flag for test-time model downloads (`1` = on; unset/empty/`0` = off).
pub const AUTO_DOWNLOAD_ENV: &str = "HONKBOX_E2E_AUTO_DOWNLOAD";
/// Required byte ceiling when auto-download is on.
pub const MAX_BYTES_ENV: &str = "HONKBOX_E2E_DOWNLOAD_MAX_BYTES";
/// Upper bound for one download to reach a terminal state.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// Upper bound for the asynchronous registry rescan to publish the slug.
const MODEL_TIMEOUT: Duration = Duration::from_secs(120);
const POLL_STEP: Duration = Duration::from_millis(200);

/// One tiny pinned candidate model per family. `revision`/`sha256` are
/// identity pins exactly as `POST /v1/downloads` accepts them.
pub struct FixtureModel<'a> {
    pub name: &'a str,
    /// Registry slug expected after the download (`llm:<rel>` / `comfy:<rel>`).
    pub slug: &'a str,
    pub kind: DownloadKind,
    /// HF `owner/name` repo.
    pub repo: &'a str,
    /// Full 40-hex revision pin (`None`: mutable default, never verified).
    pub revision: Option<&'a str>,
    /// Repo-relative file path (lands under the managed dir by basename).
    pub file: &'a str,
    /// Lowercase hex sha256 pin (`None`: identity checked by size only).
    pub sha256: Option<&'a str>,
    /// Sanity floor for the committed file size in bytes.
    pub min_bytes: u64,
}

/// Parsed opt-in download gate (`max_bytes` is mandatory).
pub struct AutoDownload {
    pub max_bytes: u64,
}

/// Pure flag/cap parser so tests can exercise every branch without touching
/// the process environment.
///
/// `flag` unset/empty/`0` = off; `1` = on and then `max_bytes` MUST parse to
/// a positive `u64` (missing/unparsable is a hard error, never a default).
pub fn parse_auto_download(
    flag: Option<&str>,
    max_bytes: Option<&str>,
) -> Result<Option<AutoDownload>, EnsureError> {
    let Some(flag) = flag else {
        return Ok(None);
    };
    if flag.is_empty() || flag == "0" {
        return Ok(None);
    }
    if flag != "1" {
        return Err(EnsureError::Misconfigured(format!(
            "{AUTO_DOWNLOAD_ENV} must be unset, empty, `0` or `1`, got {flag:?}"
        )));
    }
    let Some(raw) = max_bytes else {
        return Err(EnsureError::Misconfigured(format!(
            "{AUTO_DOWNLOAD_ENV}=1 requires {MAX_BYTES_ENV} (no silent default)"
        )));
    };
    let parsed = raw
        .trim()
        .parse::<u64>()
        .map_err(|err| EnsureError::Misconfigured(format!("{MAX_BYTES_ENV}={raw:?}: {err}")))?;
    if parsed == 0 {
        return Err(EnsureError::Misconfigured(format!(
            "{MAX_BYTES_ENV} must be positive, got {raw:?}"
        )));
    }
    Ok(Some(AutoDownload { max_bytes: parsed }))
}

/// Read [`AUTO_DOWNLOAD_ENV`] / [`MAX_BYTES_ENV`] from the process environment.
pub fn auto_download_from_env() -> Result<Option<AutoDownload>, EnsureError> {
    let flag =
        std::env::var_os(AUTO_DOWNLOAD_ENV).map(|value| value.to_string_lossy().into_owned());
    let max_bytes =
        std::env::var_os(MAX_BYTES_ENV).map(|value| value.to_string_lossy().into_owned());
    parse_auto_download(flag.as_deref(), max_bytes.as_deref())
}

/// Failure taxonomy of [`ensure_model`].
#[derive(Debug)]
pub enum EnsureError {
    /// Flag off and the file is absent: caller skips the test.
    AutoDownloadDisabled,
    /// Flag/cap env is set but unusable — a hard error, never a fallback.
    Misconfigured(String),
    /// Dry-run size exceeds the configured ceiling.
    TooLarge { bytes_total: u64, max_bytes: u64 },
    /// The server's dry-run plan reported no size for some file.
    NoSizeReported,
    /// The download endpoint failed, rejected or never finished in time.
    Download(String),
    /// The slug never appeared in `GET /v1/models` in time.
    SlugTimeout(String),
}

impl fmt::Display for EnsureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AutoDownloadDisabled => {
                write!(f, "model absent and {AUTO_DOWNLOAD_ENV} is off")
            }
            Self::Misconfigured(detail) => write!(f, "auto-download misconfigured: {detail}"),
            Self::TooLarge {
                bytes_total,
                max_bytes,
            } => write!(
                f,
                "download size {bytes_total} exceeds {MAX_BYTES_ENV}={max_bytes}"
            ),
            Self::NoSizeReported => {
                write!(f, "dry-run plan reported no size; refusing to guess")
            }
            Self::Download(detail) => write!(f, "download failed: {detail}"),
            Self::SlugTimeout(slug) => write!(f, "slug {slug:?} never appeared in /v1/models"),
        }
    }
}

impl std::error::Error for EnsureError {}

/// Managed per-kind target dir mirroring
/// `crates/server/src/downloads/manager.rs::target_dir` under `data_dir`.
#[must_use]
pub fn managed_target(data_dir: &Path, kind: DownloadKind, file: &str) -> PathBuf {
    let name = file.rsplit('/').next().unwrap_or(file);
    let models = data_dir.join("models");
    let dir = match kind {
        DownloadKind::Llm => models.join("llm"),
        DownloadKind::Sd => models.join("sd").join("checkpoints"),
        DownloadKind::Stt => models.join("stt"),
        DownloadKind::Tts => models.join("tts"),
        DownloadKind::Ocr => models.join("ocr"),
        DownloadKind::Upscaler => models.join("sd").join("upscale_models"),
        DownloadKind::Asset => models.join("asset"),
    };
    dir.join(name)
}

/// Read the flag/cap from the environment, then ensure the fixture model.
pub async fn ensure_model(
    server: &super::listener::TestServer,
    fx: &FixtureModel<'_>,
    data_dir: &Path,
) -> Result<PathBuf, EnsureError> {
    let gate = auto_download_from_env()?;
    ensure_model_with(gate.as_ref(), server, fx, data_dir).await
}

/// [`ensure_model`] with the gate injected (the outer fn reads env; this one
/// is testable without mutating the process environment).
///
/// Flow: serve an already-present, hash-matching file with zero requests;
/// otherwise require the gate, dry-run against the cap, enqueue the real
/// download, poll it to `done`, then poll `GET /v1/models` until the slug
/// appears (the registry rescan is asynchronous) and return the file path.
pub async fn ensure_model_with(
    gate: Option<&AutoDownload>,
    server: &super::listener::TestServer,
    fx: &FixtureModel<'_>,
    data_dir: &Path,
) -> Result<PathBuf, EnsureError> {
    let target = managed_target(data_dir, fx.kind, fx.file);
    if let Some(path) = usable_existing(&target, fx).await {
        return Ok(path);
    }
    let Some(gate) = gate else {
        return Err(EnsureError::AutoDownloadDisabled);
    };

    let mut dry = download_request(fx);
    dry.dry_run = Some(true);
    let plan = post_expect::<DownloadDryRunPlan>(server, &dry).await?;
    let mut bytes_total = 0u64;
    for file in &plan.files {
        bytes_total += file.bytes_total.ok_or(EnsureError::NoSizeReported)?;
    }
    if bytes_total > gate.max_bytes {
        return Err(EnsureError::TooLarge {
            bytes_total,
            max_bytes: gate.max_bytes,
        });
    }

    let accepted = post_expect::<DownloadAccepted>(server, &download_request(fx)).await?;
    if accepted.state != DownloadStatus::Done {
        wait_terminal(server, &accepted.id).await?;
    }
    wait_slug(server, fx.slug).await?;
    Ok(target)
}

/// A committed, identity-matching file counts as present without any request.
/// With a sha pin the hash must match (streamed, never a full read); without
/// one the size floor is the only check.
async fn usable_existing(target: &Path, fx: &FixtureModel<'_>) -> Option<PathBuf> {
    if !target.is_file() {
        return None;
    }
    let size = std::fs::metadata(target).ok()?.len();
    if size < fx.min_bytes {
        return None;
    }
    let Some(want) = fx.sha256 else {
        return Some(target.to_path_buf());
    };
    let path = target.to_path_buf();
    let got = tokio::task::spawn_blocking(move || hash_file(&path))
        .await
        .ok()??;
    (got == want).then(|| target.to_path_buf())
}

/// Streaming sha256 of a file (`None` on IO failure).
fn hash_file(path: &Path) -> Option<String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buf).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Some(hex_lower(&hasher.finalize()))
}

/// Lowercase hex (mirrors the download sidecar checksum format).
fn hex_lower(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"));
            out
        })
}

/// `POST /v1/downloads` body for the fixture (no dry-run, no token).
fn download_request(fx: &FixtureModel) -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: Some(fx.repo.to_owned()),
        file: Some(fx.file.to_owned()),
        url: None,
        kind: fx.kind,
        provider: None,
        revision: fx.revision.map(str::to_owned),
        path: None,
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        token: None,
        expected_sha256: fx.sha256.map(str::to_owned),
        dry_run: None,
        resume: None,
        profile: None,
    }
}

/// JSON POST to `/v1/downloads` expecting a DTO body.
async fn post_expect<T: serde::de::DeserializeOwned>(
    server: &super::listener::TestServer,
    body: &DownloadRequest,
) -> Result<T, EnsureError> {
    let payload = serde_json::to_value(body)
        .map_err(|err| EnsureError::Download(format!("request encode: {err}")))?;
    let response = super::listener::TestServer::client()
        .post(server.url("/v1/downloads"))
        .json(&payload)
        .send()
        .await
        .map_err(|err| EnsureError::Download(format!("POST /v1/downloads: {err}")))?;
    let status = response.status();
    let bytes = response
        .bytes()
        .await
        .map_err(|err| EnsureError::Download(format!("body read: {err}")))?;
    if status != StatusCode::OK && status != StatusCode::ACCEPTED {
        return Err(EnsureError::Download(format!(
            "POST /v1/downloads answered HTTP {status}: {}",
            String::from_utf8_lossy(&bytes)
        )));
    }
    serde_json::from_slice(&bytes)
        .map_err(|err| EnsureError::Download(format!("response decode: {err}")))
}

/// Poll one download to a terminal state; failures surface the server's
/// error/failure class verbatim.
async fn wait_terminal(server: &super::listener::TestServer, id: &str) -> Result<(), EnsureError> {
    let deadline = tokio::time::Instant::now() + DOWNLOAD_TIMEOUT;
    loop {
        let state = get_expect::<DownloadState>(server, &format!("/v1/downloads/{id}")).await?;
        match state.state {
            DownloadStatus::Done => return Ok(()),
            DownloadStatus::Failed => {
                return Err(EnsureError::Download(format!(
                    "class {:?}: {}",
                    state.failure_class,
                    state.error.unwrap_or_else(|| "no detail".to_owned())
                )));
            }
            DownloadStatus::Cancelled => {
                return Err(EnsureError::Download("cancelled".to_owned()));
            }
            _ => {}
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(EnsureError::Download(format!(
                "{id} never finished in time"
            )));
        }
        tokio::time::sleep(POLL_STEP).await;
    }
}

/// Poll `GET /v1/models` until the slug (or an operator alias equal to it)
/// is listed; the post-commit registry rescan is asynchronous.
async fn wait_slug(server: &super::listener::TestServer, slug: &str) -> Result<(), EnsureError> {
    let deadline = tokio::time::Instant::now() + MODEL_TIMEOUT;
    loop {
        let catalog = get_expect::<serde_json::Value>(server, "/v1/models").await?;
        let listed = catalog["data"].as_array().is_some_and(|entries| {
            entries.iter().any(|entry| {
                entry["slug"].as_str() == Some(slug) || entry["id"].as_str() == Some(slug)
            })
        });
        if listed {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(EnsureError::SlugTimeout(slug.to_owned()));
        }
        tokio::time::sleep(POLL_STEP).await;
    }
}

/// JSON GET expecting a DTO body.
async fn get_expect<T: serde::de::DeserializeOwned>(
    server: &super::listener::TestServer,
    path: &str,
) -> Result<T, EnsureError> {
    let response = super::listener::TestServer::client()
        .get(server.url(path))
        .send()
        .await
        .map_err(|err| EnsureError::Download(format!("GET {path}: {err}")))?;
    let status = response.status();
    let bytes = response
        .bytes()
        .await
        .map_err(|err| EnsureError::Download(format!("GET {path} body: {err}")))?;
    if status != StatusCode::OK {
        return Err(EnsureError::Download(format!(
            "GET {path} answered HTTP {status}: {}",
            String::from_utf8_lossy(&bytes)
        )));
    }
    serde_json::from_slice(&bytes)
        .map_err(|err| EnsureError::Download(format!("GET {path} decode: {err}")))
}

/// Known tiny candidate models (lookup by name). Verified entry recorded
/// 2026-12-11 from the local HF cache snapshot (revision = cache ref, sha256
/// computed over the blob). Remaining families are deliberately absent: no
/// verifiable repo/revision/sha pin exists in-repo. Populate on first live
/// run: fetch the candidate through `POST /v1/downloads` with the flags set,
/// read the pinned 40-hex revision off the repo, `sha256sum` the committed
/// file under `<data_dir>/models/...`, then add an entry whose `slug` matches
/// `GET /v1/models`.
pub const KNOWN_MODELS: &[FixtureModel<'static>] = &[FixtureModel {
    name: "tiny-llm-stories260k",
    slug: "llm:stories260K.gguf",
    kind: DownloadKind::Llm,
    repo: "ggml-org/models",
    revision: Some("499bc8821c6b12b4e53c5bffcb21ec206f212d81"),
    file: "tinyllamas/stories260K.gguf",
    sha256: Some("270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"),
    min_bytes: 1_185_376,
}];

/// Table lookup by name.
#[must_use]
pub fn known_model(name: &str) -> Option<&'static FixtureModel<'static>> {
    KNOWN_MODELS.iter().find(|fx| fx.name == name)
}
