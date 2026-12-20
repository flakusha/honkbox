use std::fmt::Write as _;
use std::path::Path;

use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::options::redact_error;
use super::sidecars::read_meta;
use super::state::{
    AttemptError, AttemptFailure, DownloadManager, Job, PART_OPEN_FAILED, PartMeta,
    parse_retry_after, resolve_token_env,
};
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
/// `Err` is an attempt-level error (`AttemptError`): a retryable or
/// permanent status failure, or the cold-retry signal for a poisoned
/// resume prefix.
pub(super) fn negotiate_response(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    content_length: Option<u64>,
    pinned_etag: Option<&str>,
    inputs: &ResumeInputs,
) -> Result<Negotiated, AttemptError> {
    // The pinned identity (X-Linked-ETag from the resolve hop) wins over the
    // CDN response's own ETag: the saved prefix was fetched under it.
    let etag = pinned_etag.map(str::to_owned).or_else(|| {
        headers
            .get(reqwest::header::ETAG)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    });
    let accept_ranges = headers
        .get(reqwest::header::ACCEPT_RANGES)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value == "bytes");
    let can_resume = strong_etag(etag.as_deref()).is_some() && accept_ranges;
    // 416 means the saved prefix no longer describes this source: stop
    // asking for that Range — `fetch` drops the sidecars and retries cold.
    if inputs.resume && status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        return Err(AttemptError::RetryCold {
            saved_sha: inputs.saved_sha.clone(),
        });
    }
    // Resume negotiation: 206 appends; a 200 after a ranged request means
    // the range was ignored or the content changed → truncate + restart.
    let ranged_ok = inputs.resume && status == reqwest::StatusCode::PARTIAL_CONTENT;
    let restart = !ranged_ok && status == reqwest::StatusCode::OK;
    if !ranged_ok && !restart {
        // Failure classes (TASK-job-retry-resumability-contract): 429 and
        // 5xx are retryable — the sidecars stay and `fetch_one` re-attempts
        // with backoff (a larger upstream `Retry-After` wins over the
        // computed delay). 404 is a PERMANENT class — the caller's URL
        // names a missing source, never `network_transient` — and every
        // other status is permanent too: re-asking cannot change the
        // answer. Sidecars are kept either way; a later resume re-decides
        // freshness via `If-Range`.
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error() {
            return Err(AttemptError::Failure(AttemptFailure {
                error: format!("retryable HTTP status {status}"),
                failure_class: DownloadFailureClass::NetworkTransient,
                keep_part: true,
                retryable: true,
                retry_after: parse_retry_after(
                    headers
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|value| value.to_str().ok()),
                ),
            }));
        }
        let (error, failure_class) = if status == reqwest::StatusCode::NOT_FOUND {
            (
                format!("source not found (HTTP {status})"),
                DownloadFailureClass::InvalidRequest,
            )
        } else if status.is_client_error() {
            (
                format!("unexpected HTTP status {status}"),
                DownloadFailureClass::InvalidRequest,
            )
        } else {
            (
                format!("unexpected HTTP status {status}"),
                DownloadFailureClass::Unknown,
            )
        };
        return Err(AttemptError::Failure(AttemptFailure::permanent(
            error,
            failure_class,
        )));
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
            return Err(AttemptError::RetryCold {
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

/// One-hop redirect resolution result: the response that serves bytes plus
/// the identity pinned from the resolve hop.
pub(super) struct Resolved {
    /// Final (non-redirect) response.
    pub(super) response: reqwest::Response,
    /// `X-Linked-ETag` published by the resolve hop (HF LFS identity).
    pub(super) pinned_etag: Option<String>,
    /// URL the bytes are actually fetched from.
    pub(super) url: String,
    /// Named reason the provider credential was dropped (cross-host
    /// redirect); never the value.
    pub(super) auth_dropped: Option<String>,
}

/// Named fetch-time cause: the resolve hop redirected without a `Location`.
const REDIRECT_WITHOUT_LOCATION: &str = "redirect_without_location";
/// Named fetch-time cause: the redirect target is not a public address.
const REDIRECT_TARGET_REFUSED: &str = "redirect_target_refused";
/// Named fetch-time cause: the resolved URL redirected again (one hop only).
const REDIRECT_LIMIT_EXCEEDED: &str = "redirect_limit_exceeded";
/// Named state reason: the bearer credential was dropped because the
/// resolved host is not the provider host.
const AUTH_DROPPED_CROSS_HOST: &str = "cross_host_redirect";

/// Lowercased host of `url`, for bearer scoping across a redirect.
fn host_of(url: &str) -> Option<String> {
    reqwest::Url::parse(url)
        .ok()?
        .host_str()
        .map(str::to_ascii_lowercase)
}

/// Send the GET (with `Range`/`If-Range` when resuming), resolving at most
/// ONE redirect explicitly under the SSRF guard: the target is re-validated
/// before any byte is fetched, the resolved URL serves the bytes, and the
/// hop's `X-Linked-ETag` is pinned as the download identity. A bearer
/// credential is only re-attached when the target host is the original one.
/// `None` from the cancel race maps to `AttemptError::Cancelled`.
#[allow(clippy::too_many_lines)]
pub(super) async fn send_get(
    client: &reqwest::Client,
    job: &Job,
    token: &CancellationToken,
    saved: Option<&PartMeta>,
    resumed_size: u64,
    resume: bool,
) -> Result<Resolved, AttemptError> {
    let origin_host = host_of(&job.url);
    let mut url = job.url.clone();
    let mut first = true;
    let mut pinned_etag = None;
    let mut auth_dropped = None;
    loop {
        let mut request = client.get(&url);
        if resume {
            request = request.header(reqwest::header::RANGE, format!("bytes={resumed_size}-"));
            if let Some(etag) = saved.and_then(|meta| meta.etag.as_deref()) {
                request = request.header(reqwest::header::IF_RANGE, etag);
            }
        }
        // The credential VALUE is resolved here (fetch time only), in
        // precedence order: the per-request `token` value carried
        // in-memory on the job, else the env value behind the `token_env`
        // NAME. It is sent as a bearer header and never stored, logged or
        // echoed. A cross-host redirect drops it (the CDN needs no
        // provider credential) and records the named reason.
        if job.token.is_some() || job.token_env.is_some() {
            if first || host_of(&url) == origin_host {
                let resolved = job
                    .token
                    .clone()
                    .or_else(|| job.token_env.as_deref().and_then(resolve_token_env));
                match resolved {
                    Some(value) => {
                        request = request
                            .header(reqwest::header::AUTHORIZATION, format!("Bearer {value}"));
                    }
                    None => {
                        return Err(AttemptError::Failure(AttemptFailure::permanent(
                            "token_env names a variable that is not set".to_owned(),
                            DownloadFailureClass::InvalidRequest,
                        )));
                    }
                }
            } else {
                auth_dropped.get_or_insert_with(|| AUTH_DROPPED_CROSS_HOST.to_owned());
                tracing::warn!(
                    reason = AUTH_DROPPED_CROSS_HOST,
                    "provider credential dropped on cross-host redirect"
                );
            }
        }
        let response = match token.run_until_cancelled(request.send()).await {
            None => return Err(AttemptError::Cancelled),
            // Transport errors can embed the fetched URL; redact it (query
            // and fragment stripped) before the text reaches a DTO or log.
            // After a redirect hop the error text carries the TARGET url,
            // which may bear credential-shaped query parameters that
            // `check_url_credentials` never screened (only the enqueue and
            // metadata URLs are screened), so the target is redacted too;
            // `redact_error` replaces exact full-URL occurrences, which is
            // the form reqwest renders.
            Some(Err(err)) => {
                let message = format!("request failed: {err}");
                let message = redact_error(message, &job.url);
                // Transport errors are the ticket's retryable network
                // class: `fetch_one` re-attempts with backoff. No
                // `Retry-After` exists for a failed transport.
                return Err(AttemptError::Failure(AttemptFailure {
                    error: redact_error(message, &url),
                    failure_class: DownloadFailureClass::NetworkTransient,
                    keep_part: true,
                    retryable: true,
                    retry_after: None,
                }));
            }
            Some(Ok(response)) => response,
        };
        if !response.status().is_redirection() {
            return Ok(Resolved {
                response,
                pinned_etag,
                url,
                auth_dropped,
            });
        }
        if !first {
            return Err(AttemptError::Failure(AttemptFailure::permanent(
                REDIRECT_LIMIT_EXCEEDED.to_owned(),
                DownloadFailureClass::InvalidRequest,
            )));
        }
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| {
                AttemptError::Failure(AttemptFailure::permanent(
                    REDIRECT_WITHOUT_LOCATION.to_owned(),
                    DownloadFailureClass::InvalidRequest,
                ))
            })?;
        let target = reqwest::Url::parse(&url)
            .ok()
            .and_then(|base| base.join(location).ok())
            .ok_or_else(|| {
                AttemptError::Failure(AttemptFailure::permanent(
                    REDIRECT_TARGET_REFUSED.to_owned(),
                    DownloadFailureClass::InvalidRequest,
                ))
            })?;
        // Re-validate BEFORE any byte is fetched: a private/loopback target
        // is refused with a named code and never followed.
        DownloadManager::validate_url(target.as_str(), job.allow_loopback_redirect)
            .await
            .map_err(|_| {
                AttemptError::Failure(AttemptFailure::permanent(
                    REDIRECT_TARGET_REFUSED.to_owned(),
                    DownloadFailureClass::InvalidRequest,
                ))
            })?;
        pinned_etag = response
            .headers()
            .get("x-linked-etag")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        url = target.to_string();
        first = false;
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
) -> Result<(tokio::fs::File, Option<Sha256>), AttemptError> {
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
            // Local IO, not the network: a permanent local-cause failure
            // (previously misreported as `network_transient`).
            return Err(AttemptError::Failure(AttemptFailure::permanent(
                PART_OPEN_FAILED.to_owned(),
                DownloadFailureClass::Unknown,
            )));
        }
    };
    let mut hasher = expected.map(|_| Sha256::new());
    if append
        && let Some(hash) = hasher.as_mut()
        && let Err(err) = hash_prefix(part, resumed_size, hash).await
    {
        return Err(AttemptError::Failure(AttemptFailure::permanent(
            format!("cannot hash existing .part: {err}"),
            DownloadFailureClass::Unknown,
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

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::{ACCEPT_RANGES, CONTENT_RANGE, ETAG, HeaderMap, HeaderValue};

    fn inputs(resume: bool) -> ResumeInputs {
        ResumeInputs {
            resume,
            resumed_size: 4,
            saved_total: None,
            saved_etag: Some("\"linked\"".to_owned()),
            saved_sha: None,
            fresh_sha: None,
        }
    }

    #[test]
    fn pinned_etag_wins_over_response_etag() {
        let mut headers = HeaderMap::new();
        headers.insert(ETAG, HeaderValue::from_static("\"cdn\""));
        headers.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        let negotiated = negotiate_response(
            reqwest::StatusCode::OK,
            &headers,
            Some(12),
            Some("\"linked\""),
            &inputs(false),
        )
        .expect("negotiated");
        assert_eq!(negotiated.etag.as_deref(), Some("\"linked\""));
        assert!(negotiated.can_resume);
    }

    #[test]
    fn resume_rejects_mismatched_pinned_etag() {
        let mut headers = HeaderMap::new();
        headers.insert(ETAG, HeaderValue::from_static("\"cdn\""));
        headers.insert(CONTENT_RANGE, HeaderValue::from_static("bytes 4-11/12"));
        let outcome = negotiate_response(
            reqwest::StatusCode::PARTIAL_CONTENT,
            &headers,
            None,
            None,
            &inputs(true),
        );
        assert!(matches!(outcome, Err(AttemptError::RetryCold { .. })));
    }
}
