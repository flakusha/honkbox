use std::fmt::Write as _;
use std::path::Path;

use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::options::redact_error;
use super::sidecars::read_meta;
use super::state::{Job, Outcome, PART_OPEN_FAILED, PartMeta, resolve_token_env};
use honkbox_api_types::DownloadFailureClass;

/// Post-header negotiation result (what to write, from where, with which
/// validator and checksum expectation).
pub(super) struct Negotiated {
    /// 206-append mode (false: truncate + restart).
    pub(super) append: bool,
    /// Byte offset the write starts at.
    pub(super) start_done: u64,
    /// Total size when known.
    pub(super) total: Option<u64>,
    /// Fresh validator from THIS response (persisted for resume).
    pub(super) etag: Option<String>,
    /// Ranged resume possible for future pulls (strong `ETag` seen).
    pub(super) can_resume: bool,
    /// Expected sha256 (fresh repo lookup wins, else the persisted one).
    pub(super) expected_sha: Option<String>,
}

/// Resume inputs: the saved sidecar (only for the SAME source url) and
/// the size of the `.part` it describes (0 when there is nothing to
/// resume — a `.part` without a matching meta cannot be validated).
pub(super) async fn resume_state(
    part: &Path,
    meta_path: &Path,
    url: &str,
) -> (Option<PartMeta>, u64) {
    let saved = read_meta(meta_path).await.filter(|meta| meta.url == url);
    let size = match &saved {
        Some(_) => tokio::fs::metadata(part).await.map_or(0, |meta| meta.len()),
        None => 0,
    };
    (saved, size)
}

/// Weak validators cannot guarantee the `.part` prefix identity, so only a
/// strong `ETag` may gate a ranged resume.
pub(super) fn strong_etag(value: Option<&str>) -> Option<&str> {
    value.filter(|etag| !etag.starts_with("W/"))
}

/// What a resume attempt carries into the negotiation: the requested
/// offset and the sidecar values still trusted for this url.
pub(super) struct ResumeInputs {
    /// Was a resume attempted (matching meta, non-empty `.part`, strong `ETag`)?
    pub(super) resume: bool,
    /// Byte offset requested (`Range: bytes=<resumed_size>-`).
    pub(super) resumed_size: u64,
    /// Total the sidecar recorded (fallback when 206 lacks a total).
    pub(super) saved_total: Option<u64>,
    /// Strong `ETag` the saved prefix was fetched under; a 206 must echo it.
    pub(super) saved_etag: Option<String>,
    /// sha the sidecar recorded (fallback when the fresh lookup is none).
    pub(super) saved_sha: Option<String>,
    /// sha from the fresh repo lookup (wins over the persisted one).
    pub(super) fresh_sha: Option<String>,
}

/// Post-header negotiation: from the response status/validators decide
/// append-vs-restart, the byte offsets, and the checksum expectation.
/// `Err` is a terminal fetch outcome (unexpected status / offset mismatch).
pub(super) fn negotiate_response(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    content_length: Option<u64>,
    inputs: &ResumeInputs,
) -> Result<Negotiated, Outcome> {
    let etag = headers
        .get(reqwest::header::ETAG)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let accept_ranges = headers
        .get(reqwest::header::ACCEPT_RANGES)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value == "bytes");
    let can_resume = strong_etag(etag.as_deref()).is_some() && accept_ranges;
    // 416 means the saved prefix no longer describes this source: stop
    // asking for that Range — `fetch` drops the sidecars and retries cold.
    if inputs.resume && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        return Err(Outcome::RetryCold {
            saved_sha: inputs.saved_sha.clone(),
        });
    }
    // Resume negotiation: 206 appends; a 200 after a ranged request means
    // the range was ignored or the content changed → truncate + restart.
    let ranged_ok = inputs.resume && status == reqwest::StatusCode::PARTIAL_CONTENT;
    let restart = !ranged_ok && status == reqwest::StatusCode::OK;
    if !ranged_ok && !restart {
        // Transient (429/5xx) or permanent (404) — keep sidecars either
        // way; a retry re-decides freshness via `If-Range`.
        return Err(Outcome::failed(format!("unexpected HTTP status {status}")));
    }
    let content_range = headers
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_content_range);
    if ranged_ok {
        // Append only when the exact offset was honored AND the server
        // echoes the validator the prefix was fetched under; otherwise the
        // tail would be spliced onto bytes from a different version.
        let offset_ok = content_range.is_some_and(|(start, _, _)| start == inputs.resumed_size);
        let etag_ok = inputs
            .saved_etag
            .as_deref()
            .is_some_and(|saved| etag.as_deref() == Some(saved));
        if !offset_ok || !etag_ok {
            return Err(Outcome::RetryCold {
                saved_sha: inputs.saved_sha.clone(),
            });
        }
    }
    let total = if ranged_ok {
        content_range
            .and_then(|(_, _, total)| total)
            .or(inputs.saved_total)
    } else {
        content_length
    };
    Ok(Negotiated {
        append: ranged_ok,
        start_done: if ranged_ok { inputs.resumed_size } else { 0 },
        total,
        etag,
        can_resume,
        // The fresh repo lookup wins over the persisted sha.
        expected_sha: inputs.fresh_sha.clone().or(inputs.saved_sha.clone()),
    })
}

/// Send the GET (with `Range`/`If-Range` when resuming); `None` from the
/// cancel race maps to `Outcome::Cancelled`.
pub(super) async fn send_get(
    client: &reqwest::Client,
    job: &Job,
    token: &CancellationToken,
    saved: Option<&PartMeta>,
    resumed_size: u64,
    resume: bool,
) -> Result<reqwest::Response, Outcome> {
    let mut request = client.get(&job.url);
    if resume {
        request = request.header(reqwest::header::RANGE, format!("bytes={resumed_size}-"));
        if let Some(etag) = saved.and_then(|meta| meta.etag.as_deref()) {
            request = request.header(reqwest::header::IF_RANGE, etag);
        }
    }
    // The credential VALUE is resolved here (fetch time only) from the
    // `token_env` NAME; it is sent as a bearer header and never stored,
    // logged or echoed. An unset name is a fetch-time `invalid_request`.
    if let Some(name) = &job.token_env {
        match resolve_token_env(name) {
            Some(value) => {
                request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {value}"));
            }
            None => {
                return Err(Outcome::failed_as(
                    "token_env names a variable that is not set".to_owned(),
                    DownloadFailureClass::InvalidRequest,
                ));
            }
        }
    }
    match token.run_until_cancelled(request.send()).await {
        None => Err(Outcome::Cancelled),
        // Transport errors can embed the fetched URL; redact it (query and
        // fragment stripped) before the text reaches a DTO or the log.
        Some(Err(err)) => Err(Outcome::failed(redact_error(
            format!("request failed: {err}"),
            &job.url,
        ))),
        Some(Ok(response)) => Ok(response),
    }
}

/// Open the `.part` for the negotiated mode and seed the hasher: append
/// continues at the recorded offset (hashing the prefix once — a 206 under
/// `If-Range` guarantees prefix identity), a restart truncates from
/// scratch.
pub(super) async fn open_part(
    part: &Path,
    append: bool,
    resumed_size: u64,
    expected: Option<&String>,
) -> Result<(tokio::fs::File, Option<Sha256>), Outcome> {
    let opened = if append {
        tokio::fs::OpenOptions::new().append(true).open(part).await
    } else {
        // Cold start / stale resume: truncate whatever is there.
        tokio::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(part)
            .await
    };
    let file = match opened {
        Ok(file) => file,
        Err(err) => {
            tracing::warn!(path = %part.display(), %err, "part open failed");
            return Err(Outcome::failed(PART_OPEN_FAILED.to_owned()));
        }
    };
    let mut hasher = expected.map(|_| Sha256::new());
    if append
        && let Some(hash) = hasher.as_mut()
        && let Err(err) = hash_prefix(part, resumed_size, hash).await
    {
        return Err(Outcome::failed(format!(
            "cannot hash existing .part: {err}"
        )));
    }
    Ok((file, hasher))
}

/// Feed the first `len` bytes of `path` into `hash` (1 MiB steps).
async fn hash_prefix(path: &Path, len: u64, hash: &mut Sha256) -> std::io::Result<()> {
    use tokio::io::AsyncReadExt as _;
    let mut file = tokio::fs::File::open(path).await?;
    let mut remaining = len;
    let mut buf = vec![0u8; 1024 * 1024];
    while remaining > 0 {
        let want = usize::try_from(remaining.min(buf.len() as u64)).unwrap_or(buf.len());
        let read = file.read(&mut buf[..want]).await?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "part shorter than recorded resume offset",
            ));
        }
        hash.update(&buf[..read]);
        remaining -= u64::try_from(read).unwrap_or(u64::MAX);
    }
    Ok(())
}

/// `bytes 4-11/12` → `(4, 11, Some(12))`; a `*` total parses as `None`.
fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let rest = value.strip_prefix("bytes ")?;
    let (range, total) = rest.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let first = first.parse().ok()?;
    let last = last.parse().ok()?;
    // `*` means "total unknown": keep the valid range instead of dropping
    // the whole header, which would trap every later resume attempt.
    let total = if total == "*" {
        None
    } else {
        total.parse().ok()
    };
    Some((first, last, total))
}

/// sha256 digest → 64-char lowercase hex.
pub(super) fn hex_lower(digest: &[u8]) -> String {
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}
