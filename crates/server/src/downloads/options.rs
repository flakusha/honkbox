//! Provider-neutral download option vocabulary (TASK-download-options-contract).
//!
//! Pure validation: every check runs before enqueue, never falls open, and
//! none of these functions perform IO or touch credentials. The option
//! matrix is explicit per provider — an option a provider cannot honor is a
//! named rejection, not a silent ignore. Secret material is impossible
//! here by construction: `token_env` is validated as a NAME only, and
//! credential-bearing URLs are refused on the parameter NAME (the value is
//! never read, logged or echoed).

use std::io::ErrorKind;

use honkbox_api_types::{DownloadFailureClass, DownloadProvider, DownloadRequest};

use super::state::{EnqueueError, HfKind};

/// Case-insensitive query parameter NAMES that mark a URL as
/// credential-bearing. A URL carrying any of them is refused before fetch;
/// the value behind the name is never parsed.
pub(crate) const REJECTED_QUERY_PARAMS: [&str; 12] = [
    "token",
    "access_token",
    "api_key",
    "key",
    "signature",
    "sig",
    "credential",
    "password",
    "secret",
    "x-amz-signature",
    "x-amz-credential",
    "x-amz-security-token",
];

/// Is `option` supported by `provider`? Named rejection otherwise. The
/// matrix is deliberately narrow: `revision`/`path`/pattern options are
/// `HF` concepts; direct downloads support destination/credential/digest/
/// planning options only. Adapter providers fail closed on everything
/// outside their typed subset (`FEAT-download-provider-adapters`):
/// `llama_server` maps its parsed spec onto the `HF`/direct plan shapes
/// (so it honors exactly the direct subset), and `comfyui_node` resolves
/// a pre-staged manifest (so `path` names the manifest; no caller digest
/// — the manifest owns verification). `polyhaven` needs no credential
/// (anonymous unless `token`/`token_env` supplied); `path` names the
/// file to select.
pub(crate) fn provider_supports(
    provider: DownloadProvider,
    option: &'static str,
) -> Result<(), EnqueueError> {
    let supported = match provider {
        DownloadProvider::Hf => true,
        DownloadProvider::Direct | DownloadProvider::LlamaServer => matches!(
            option,
            "destination_root" | "token_env" | "token" | "expected_sha256" | "dry_run" | "resume"
        ),
        // Pre-staged manifest resolution: `path` IS the manifest location
        // and the manifest owns digests, so a caller digest is refused.
        DownloadProvider::ComfyuiNode => matches!(
            option,
            "path" | "destination_root" | "token_env" | "dry_run" | "resume"
        ),
        // Poly Haven public API needs no credential, but a per-request
        // `token` (or `token_env` name) is honored at fetch time exactly
        // like the HF/Civitai paths; absent both, fetching is anonymous.
        // `path` IS the file name to select from the asset listing; a
        // caller `expected_sha256` is still enforced.
        DownloadProvider::Polyhaven => matches!(
            option,
            "path"
                | "destination_root"
                | "token_env"
                | "token"
                | "expected_sha256"
                | "dry_run"
                | "resume"
        ),
        // Single release asset: `revision` is the release TAG (the HF
        // full-SHA rule does not apply); `path`/tree patterns name repo
        // files, which a release asset is not.
        DownloadProvider::GithubRelease => matches!(
            option,
            "revision"
                | "destination_root"
                | "token_env"
                | "token"
                | "expected_sha256"
                | "dry_run"
                | "resume"
        ),
        // Single repo file: `revision` is a branch/tag/commit name
        // (validated by `validate_modelscope_revision`, not the HF
        // full-SHA rule); `path`/tree patterns are not a ModelScope
        // concept (`file` IS the repo path).
        DownloadProvider::ModelScope => matches!(
            option,
            "revision"
                | "destination_root"
                | "token_env"
                | "token"
                | "expected_sha256"
                | "dry_run"
                | "resume"
        ),
        // Single record file: `repo` IS the numeric record id or DOI
        // (the version pin lives there; `revision` is refused rather
        // than guessed between concept/version semantics); `file` is
        // the flat file key. The published md5 checksum is below the
        // sha256 vocabulary (not enforced, like Poly Haven); a caller
        // `expected_sha256` is still enforced.
        DownloadProvider::Zenodo => matches!(
            option,
            "destination_root" | "token_env" | "token" | "expected_sha256" | "dry_run" | "resume"
        ),
        // Single asset ZIP, extracted on land: `repo` IS the asset id
        // and `file` the exact ZIP file name from the listing. The
        // public API is anonymous (no credential exists, so `token`/
        // `token_env` refuse by omission); the API publishes no
        // digest, so a caller `expected_sha256` over the ZIP bytes is
        // the only enforced digest (Zenodo/Poly Haven precedent).
        DownloadProvider::AmbientCg => matches!(
            option,
            "destination_root" | "expected_sha256" | "dry_run" | "resume"
        ),
    };
    if supported {
        Ok(())
    } else {
        Err(EnqueueError::UnsupportedOption { option, provider })
    }
}

/// Option-support matrix over a whole request (plus the `file`+`path`
/// ambiguity check, which is provider-independent).
///
/// # Errors
/// [`EnqueueError::ConflictingFiles`] when both single-file spellings are
/// present; [`EnqueueError::UnsupportedOption`] per unsupported option.
pub(crate) fn validate_options(
    request: &DownloadRequest,
    provider: DownloadProvider,
) -> Result<(), EnqueueError> {
    if request.file.is_some() && request.path.is_some() {
        return Err(EnqueueError::ConflictingFiles);
    }
    // Exactly one source shape: `repo`+`file` (HF) or `url` (direct). A
    // request carrying both is ambiguous — refuse instead of silently
    // preferring one over the other.
    let has_url = request.url.is_some();
    let has_hf = request.repo.is_some() || request.file.is_some();
    if has_url && has_hf {
        return Err(EnqueueError::InvalidSource);
    }
    let unsupported: &[(&'static str, bool)] = &[
        ("hf_kind", request.hf_kind.is_some()),
        ("token", request.token.is_some()),
        ("token_env", request.token_env.is_some()),
        ("revision", request.revision.is_some()),
        ("path", request.path.is_some()),
        ("allow_patterns", !request.allow_patterns.is_empty()),
        ("ignore_patterns", !request.ignore_patterns.is_empty()),
    ];
    for (option, present) in unsupported {
        if *present {
            provider_supports(provider, option)?;
        }
    }
    Ok(())
}

/// A non-default `HF` revision must be a full commit SHA: exactly 40
/// lowercase hex characters. Branches, tags, short hashes, whitespace and
/// mixed case are all rejections.
///
/// # Errors
/// [`EnqueueError::BadRevision`] for any non-conforming value.
/// Resolve the `hf_kind` discriminator: omitted or `"model"` is the
/// model namespace (legacy behavior, byte-for-byte); `"dataset"` selects
/// the dataset namespace. Any other value is a named, payload-free
/// rejection (`BadHfKind` never echoes the input).
///
/// # Errors
/// [`EnqueueError::BadHfKind`] for any non-conforming value.
pub(crate) fn validate_hf_kind(hf_kind: Option<&str>) -> Result<HfKind, EnqueueError> {
    match hf_kind {
        None | Some("model") => Ok(HfKind::Model),
        Some("dataset") => Ok(HfKind::Dataset),
        Some(_) => Err(EnqueueError::BadHfKind),
    }
}

pub(crate) fn validate_revision(revision: Option<&str>) -> Result<Option<String>, EnqueueError> {
    let Some(revision) = revision else {
        return Ok(None);
    };
    let is_sha = revision.len() == 40
        && revision
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
    if is_sha {
        Ok(Some(revision.to_owned()))
    } else {
        Err(EnqueueError::BadRevision(revision.to_owned()))
    }
}

/// A `GitHub` release tag (`github_release` revision): a plausible git
/// tag shaped for path interpolation — 1..=128 chars of `[A-Za-z0-9._+-]`,
/// never starting with `.`/`-`, never `.`/`..`. Finer git ref rules are
/// the server's to enforce; anything the metadata lookup cannot resolve
/// fails closed there.
///
/// # Errors
/// [`EnqueueError::BadRevision`] for any non-conforming value.
pub(crate) fn validate_release_tag(tag: Option<&str>) -> Result<Option<String>, EnqueueError> {
    let Some(tag) = tag else {
        return Ok(None);
    };
    let ok = !tag.is_empty()
        && tag.len() <= 128
        && tag != "."
        && tag != ".."
        && !tag.starts_with(['.', '-'])
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'));
    if ok {
        Ok(Some(tag.to_owned()))
    } else {
        Err(EnqueueError::BadRevision(tag.to_owned()))
    }
}
/// A `ModelScope` revision is a git branch/tag/commit NAME (the default
/// branch is `master`): bounded, path-segment safe (`/` allowed
/// between segments for branch names, but no leading/trailing slash,
/// no empty or `..` segments, no query/fragment characters).
///
/// # Errors
/// [`EnqueueError::BadRevision`] for any non-conforming value.
pub(crate) fn validate_modelscope_revision(
    revision: Option<&str>,
) -> Result<Option<String>, EnqueueError> {
    let Some(revision) = revision else {
        return Ok(None);
    };
    let ok = !revision.is_empty()
        && revision.len() <= 128
        && !revision.starts_with(['.', '-', '/'])
        && !revision.ends_with('/')
        && !revision.contains(['?', '#', '\\'])
        && revision
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+' | '/'))
        && revision
            .split('/')
            .all(|seg| !seg.is_empty() && seg != ".." && seg != ".");
    if ok {
        Ok(Some(revision.to_owned()))
    } else {
        Err(EnqueueError::BadRevision(revision.to_owned()))
    }
}
/// A `Zenodo` record selector (`zenodo` repo): a numeric record id,
/// or a Zenodo DOI (`10.5281/zenodo.<id>`, optionally as a `doi.org`
/// URL). The DOI suffix IS the numeric record id (version DOIs) or
/// concept record id (concept DOIs); either way it addresses the same
/// record GET. Ambiguous shapes (bare `zenodo.<id>` suffixes, other
/// DOI prefixes, query/fragment junk) refuse rather than guess.
///
/// # Errors
/// [`EnqueueError::InvalidSource`] for any non-conforming value (the
/// payload-free variant: the error never echoes the input).
pub(crate) fn validate_zenodo_record(repo: Option<&str>) -> Result<String, EnqueueError> {
    let Some(repo) = repo else {
        return Err(EnqueueError::InvalidSource);
    };
    let trimmed = repo.trim();
    let bare = trimmed
        .strip_prefix("https://doi.org/")
        .or_else(|| trimmed.strip_prefix("http://doi.org/"))
        .unwrap_or(trimmed);
    let digits = bare.strip_prefix("10.5281/zenodo.").unwrap_or(bare);
    let ok = !digits.is_empty() && digits.len() <= 20 && digits.bytes().all(|b| b.is_ascii_digit());
    if ok {
        Ok(digits.to_owned())
    } else {
        Err(EnqueueError::InvalidSource)
    }
}

/// An `ambientCG` asset id (`ambient_cg` repo): a single path-safe
/// token such as `Facade021A` (the id also names the landing
/// directory under `models/asset/`). Separators, dots and control
/// characters refuse rather than guess a mangled id.
///
/// # Errors
/// [`EnqueueError::InvalidSource`] for any non-conforming value (the
/// payload-free variant: the error never echoes the input).
pub(crate) fn validate_ambientcg_asset(repo: Option<&str>) -> Result<String, EnqueueError> {
    let Some(repo) = repo else {
        return Err(EnqueueError::InvalidSource);
    };
    let trimmed = repo.trim();
    let ok = !trimmed.is_empty()
        && trimmed.len() <= 64
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if ok {
        Ok(trimmed.to_owned())
    } else {
        Err(EnqueueError::InvalidSource)
    }
}
/// `expected_sha256` must be exactly 64 lowercase hex characters.
///
/// # Errors
/// [`EnqueueError::BadSha256`] for any non-conforming value.
pub(crate) fn validate_sha256(sha: Option<&str>) -> Result<Option<String>, EnqueueError> {
    let Some(sha) = sha else {
        return Ok(None);
    };
    let is_sha = sha.len() == 64
        && sha
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'));
    if is_sha {
        Ok(Some(sha.to_owned()))
    } else {
        Err(EnqueueError::BadSha256(sha.to_owned()))
    }
}

/// `token_env` is a NAME (`[A-Z_][A-Z0-9_]*`), never a credential. The
/// value behind the name is resolved only at fetch time and never stored.
///
/// # Errors
/// [`EnqueueError::BadTokenEnv`] for any non-conforming name.
pub(crate) fn validate_token_env(name: Option<&str>) -> Result<Option<String>, EnqueueError> {
    let Some(name) = name else {
        return Ok(None);
    };
    let mut bytes = name.bytes();
    let first_ok = bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_uppercase() || byte == b'_');
    let rest_ok =
        bytes.all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if first_ok && rest_ok {
        Ok(Some(name.to_owned()))
    } else {
        Err(EnqueueError::BadTokenEnv(name.to_owned()))
    }
}

/// A per-request `token` VALUE: non-empty, bounded, no whitespace or
/// control characters (it becomes one `Authorization` header value).
/// The error never carries the value.
///
/// # Errors
/// [`EnqueueError::BadToken`] for any non-conforming value.
pub(crate) fn validate_token(token: Option<&str>) -> Result<Option<String>, EnqueueError> {
    let Some(token) = token else { return Ok(None) };
    let ok = !token.is_empty()
        && token.len() <= 4096
        && !token.chars().any(|c| c.is_whitespace() || c.is_control());
    if ok {
        Ok(Some(token.to_owned()))
    } else {
        Err(EnqueueError::BadToken)
    }
}

/// Path confinement for `path`/`destination_root`: relative only, no `..`,
/// no `.` components, no backslashes, no control characters, bounded
/// length. Revalidated at staging/commit time without following symlinks.
///
/// # Errors
/// [`EnqueueError::PathEscape`] for any escaping shape.
pub(crate) fn validate_relative(sub: &str, what: &'static str) -> Result<(), EnqueueError> {
    let escaped = sub.is_empty()
        || sub.len() > 200
        || sub.starts_with('/')
        || sub.contains('\\')
        || sub.chars().any(char::is_control)
        || sub == "."
        || sub == ".."
        || sub
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..");
    if escaped {
        Err(EnqueueError::PathEscape(format!("{what}: confined")))
    } else {
        Ok(())
    }
}

/// Refuse URLs that carry credentials: userinfo, a fragment, or any
/// case-insensitive rejected query parameter NAME. The derived `HF` resolve
/// URL and direct caller URLs both run through this before any request.
///
/// # Errors
/// [`EnqueueError::CredentialUrl`] with the named cause; never the value.
pub(crate) fn check_url_credentials(url: &str) -> Result<(), EnqueueError> {
    let parsed = reqwest::Url::parse(url).map_err(|_| EnqueueError::UnsafeUrl)?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(EnqueueError::CredentialUrl("url_userinfo"));
    }
    if parsed.fragment().is_some() {
        return Err(EnqueueError::CredentialUrl("url_fragment"));
    }
    for (name, _) in parsed.query_pairs() {
        let lower = name.to_ascii_lowercase();
        if REJECTED_QUERY_PARAMS.contains(&lower.as_ref()) {
            return Err(EnqueueError::CredentialUrl("url_query_param"));
        }
    }
    Ok(())
}

/// The redacted source form: query and fragment stripped, everything else
/// intact. Ordinary legacy URLs without a query round-trip unchanged.
#[must_use]
pub(crate) fn strip_query(url: &str) -> String {
    url.split(['?', '#']).next().unwrap_or(url).to_owned()
}

/// Redact a transport error that may embed the fetched URL: every
/// occurrence of the full fetch URL (which can carry an ordinary query) is
/// replaced by its query/fragment-stripped form before the text reaches a
/// DTO or the log.
#[must_use]
pub(crate) fn redact_error(error: String, fetch_url: &str) -> String {
    let redacted = strip_query(fetch_url);
    if fetch_url == redacted {
        return error;
    }
    error.replace(fetch_url, &redacted)
}

/// Failure class for an IO error on the write path: `ENOSPC` (raw errno 28)
/// and [`ErrorKind::StorageFull`] are `DiskFull`; everything else is not
/// classified here.
#[must_use]
pub(crate) fn classify_io(err: &std::io::Error) -> DownloadFailureClass {
    if err.kind() == ErrorKind::StorageFull || err.raw_os_error() == Some(28) {
        DownloadFailureClass::DiskFull
    } else {
        DownloadFailureClass::Unknown
    }
}

/// Actionable operator message for a disk-full failure.
#[must_use]
pub(crate) fn disk_full_message() -> String {
    "disk full (ENOSPC): free space on the models root, then resume the download (kept .part bytes are reused)".to_owned()
}

#[cfg(test)]
#[path = "options/tests.rs"]
mod tests;
