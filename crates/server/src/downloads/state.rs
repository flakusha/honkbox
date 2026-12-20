use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    DownloadDigestSource, DownloadFailureClass, DownloadKind, DownloadProvider,
    DownloadRefreshOutcome, DownloadState, DownloadStatus, DownloadVerificationState,
};
use tokio::sync::{Notify, Semaphore};
use tokio_util::sync::CancellationToken;

/// Concurrent download cap: two parallel fetches are generous for one disk.
pub(super) const MAX_CONCURRENT: usize = 2;
/// Sibling temp extension of the in-progress file.
pub(super) const PART_SUFFIX: &str = ".part";
/// Sibling sidecar recording `{url, etag, bytes_total, sha256?}` for resume.
pub(super) const META_SUFFIX: &str = ".part.meta.json";
/// Sibling sidecar holding the VERIFIED digest of a completed download
/// (`<final>.sha256.json` `{"sha256": "…"}`). Written only when the source
/// published a checksum AND the streamed bytes matched it — the file never
/// records an unverified value. Survives completion (unlike
/// `.part.meta.json`) so generations can attribute provenance
/// (TASK-determinism-contract).
pub(super) const ARTIFACT_META_SUFFIX: &str = ".sha256.json";
/// `HuggingFace` repo-metadata endpoint (`siblings[].lfs.sha256`).
pub(super) const HF_API_BASE: &str = "https://huggingface.co/api/models";

/// Poly Haven public files API base (no credential; see manager).
pub(super) const POLYHAVEN_API_BASE: &str = "https://api.polyhaven.com";
/// `HuggingFace` raw-file resolve endpoint.
pub(super) const HF_RESOLVE_BASE: &str = "https://huggingface.co";
/// `HuggingFace` dataset-repo metadata endpoint (`hf_kind: "dataset"`).
pub(super) const HF_DATASETS_API_BASE: &str = "https://huggingface.co/api/datasets";
/// `HuggingFace` dataset raw-file resolve endpoint (`/datasets/{repo}/resolve/...`).
pub(super) const HF_DATASETS_RESOLVE_BASE: &str = "https://huggingface.co/datasets";

/// `GitHub` REST repos base (`{base}/{owner}/{repo}/releases/...`).
pub(super) const GITHUB_API_BASE: &str = "https://api.github.com/repos";
/// `ModelScope` host root: metadata lives at `{base}/api/v1/models/...`
/// and files resolve at `{base}/models/.../resolve/...` (one fixture
/// base serves both in tests, like the HF fixture base).
pub(super) const MODELSCOPE_BASE: &str = "https://www.modelscope.cn";
/// `Zenodo` REST base: record metadata lives at `{base}/api/records/{id}`
/// and file downloads ride the record's `links.self` URL (absolute).
/// One fixture base serves metadata in tests (like the other providers).
pub(super) const ZENODO_BASE: &str = "https://zenodo.org";

/// `ambientCG` API base: the ZIP listing lives at
/// `{base}/api/v2/full_json?include=downloadData&id={asset}` and file
/// downloads ride absolute `fullDownloadPath` URLs from the listing.
/// One fixture base serves the listing in tests.
pub(super) const AMBIENTCG_BASE: &str = "https://ambientcg.com";
/// Per-request timeout for the (small) HF metadata lookup only; body
/// transfers are unbounded — a 40 GiB pull must not die on a timer.
pub(super) const METADATA_TIMEOUT: Duration = Duration::from_secs(30);

/// Client-facing cause when the `.part` file cannot be opened. The detailed
/// host path stays in server-side tracing (it may disclose the models root).
pub(super) const PART_OPEN_FAILED: &str = "part_open_failed";
/// Client-facing cause when the `.part` file cannot be flushed.
pub(super) const PART_FLUSH_FAILED: &str = "part_flush_failed";

/// Why a `POST /v1/downloads` was not accepted. `NoModelsRoot`/`CreateDir`
/// map to 500 (server config/IO), the rest to 400 (caller's payload).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnqueueError {
    /// No managed models root: the data dir was unresolved at startup.
    NoModelsRoot,
    /// Neither or both of `repo`+`file` and `url` were supplied.
    InvalidSource,
    /// `repo` is not a plausible `owner/name` `HuggingFace` id.
    BadRepo(String),
    /// The derived local file name is unusable (empty, separators, `..`).
    BadFileName(String),
    /// The URL is not a safe public http(s) destination. Carries no URL:
    /// it may embed credentials.
    UnsafeUrl,
    /// The target directory under the managed root could not be created.
    CreateDir(String),
    /// A `llama_server`/`comfyui_node` source spec could not be parsed
    /// into a validated provider-neutral plan (unknown flag, unsupported
    /// source form, missing pre-staged weight). Never a secret.
    BadSpec(String),
    /// The named option is not supported by the selected provider.
    UnsupportedOption {
        /// Option name as it appears in the request payload.
        option: &'static str,
        /// Provider the request resolved to.
        provider: DownloadProvider,
    },
    /// `revision` is not a full 40-lowercase-hex commit SHA.
    BadRevision(String),
    /// `expected_sha256` is not 64 lowercase hex characters.
    BadSha256(String),
    /// `path`/`destination_root` escaped the managed subroot (absolute,
    /// `..`, backslash, control characters or empty components).
    PathEscape(String),
    /// `token_env` is not a `[A-Z_][A-Z0-9_]*` NAME.
    BadTokenEnv(String),
    /// The per-request `token` value is empty or carries whitespace /
    /// control characters. Unit variant on purpose: never echo the value.
    BadToken,
    /// `hf_kind` is not `"model"` or `"dataset"`. Unit variant on
    /// purpose: never echo the value.
    BadHfKind,
    /// The URL carries credentials (userinfo, fragment, or a known
    /// credential-bearing query parameter NAME). Never carries the value.
    CredentialUrl(&'static str),
    /// The caller-supplied digest disagrees with the source-published one.
    Sha256Mismatch,
    /// Both single-file spellings (`file` and `path`) were supplied.
    ConflictingFiles,
    /// A pre-existing target conflicts with the requested plan and was
    /// preserved (verified digest did not match).
    TargetConflict(String),
    /// Another live legacy download already owns this destination (same file
    /// name from a different source or revision); refused so two writers
    /// never share one `.part`.
    TargetBusy(String),
    /// Source metadata (repo tree listing) could not be fetched/decoded;
    /// a plan without digests cannot be verified, so it is refused.
    Metadata(String),
}

impl fmt::Display for EnqueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoModelsRoot => {
                write!(f, "no managed models root: data dir unresolved at startup")
            }
            Self::InvalidSource => {
                write!(f, "supply exactly one source: `repo`+`file`, or `url`")
            }
            Self::BadRepo(repo) => write!(f, "bad HuggingFace repo id {repo:?}: want owner/name"),
            Self::BadFileName(name) => write!(f, "unusable file name {name:?}"),
            Self::UnsafeUrl => write!(f, "download URL is not a safe public http(s) destination"),
            Self::CreateDir(err) => write!(f, "cannot create target dir: {err}"),
            Self::BadSpec(cause) => write!(f, "invalid provider source spec: {cause}"),
            Self::UnsupportedOption { option, provider } => write!(
                f,
                "option `{option}` is not supported by provider `{provider:?}`"
            ),
            Self::BadRevision(rev) => {
                write!(
                    f,
                    "revision must be 40 lowercase hex characters, got {rev:?}"
                )
            }
            // The value is echoed only when it is plain alphanumerics (a
            // malformed hex string); anything else stays unnamed.
            Self::BadSha256(sha) if sha.chars().all(|c| c.is_ascii_alphanumeric()) => {
                write!(
                    f,
                    "expected_sha256 must be 64 lowercase hex characters, got {sha:?}"
                )
            }
            Self::BadSha256(_) => {
                write!(f, "expected_sha256 must be 64 lowercase hex characters")
            }
            Self::PathEscape(what) => {
                write!(f, "{what}: path escapes the managed subroot")
            }
            Self::BadTokenEnv(name) => {
                write!(f, "token_env must match [A-Z_][A-Z0-9_]*, got {name:?}")
            }
            Self::BadToken => {
                write!(
                    f,
                    "per-request token must be non-empty without whitespace or control characters"
                )
            }
            Self::BadHfKind => {
                write!(f, "hf_kind must be \"model\" or \"dataset\"")
            }
            Self::CredentialUrl(cause) => write!(
                f,
                "download URL rejected ({cause}): credential-bearing URLs are refused"
            ),
            Self::Sha256Mismatch => {
                write!(
                    f,
                    "expected_sha256 disagrees with the source-published digest"
                )
            }
            Self::ConflictingFiles => {
                write!(f, "supply exactly one of `file` (legacy) and `path`")
            }
            Self::TargetConflict(name) => {
                write!(
                    f,
                    "existing target does not match the requested plan; preserved: {name}"
                )
            }
            Self::TargetBusy(target) => {
                write!(f, "target is already being downloaded: {target}")
            }
            Self::Metadata(err) => {
                write!(f, "source metadata unavailable (plan refused): {err}")
            }
        }
    }
}

impl Error for EnqueueError {}

/// Why `DELETE /v1/downloads/{id}` failed; `Unknown` maps to 404, `Terminal`
/// to 409.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CancelError {
    /// No download with this id (never started, or pre-restart entry).
    Unknown(String),
    /// The download already reached a terminal state.
    Terminal,
}

impl fmt::Display for CancelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "unknown download id {id:?}"),
            Self::Terminal => write!(f, "download already finished"),
        }
    }
}

impl Error for CancelError {}

/// Sidecar of an in-progress/aborted download (`<final>.part.meta.json`).
/// `sha256` extends the documented `{url, etag, bytes_total}` shape: the
/// checksum must survive restarts or resume would silently drop enforcement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct PartMeta {
    /// Source the `.part` bytes were fetched from (resume checks equality).
    pub(super) url: String,
    /// Strong validator for `If-Range` on the resumed request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) etag: Option<String>,
    /// Total size the server reported (drives the DTO before any response).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) bytes_total: Option<u64>,
    /// Expected sha256 when the source published one (HF LFS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) sha256: Option<String>,
    /// URL the fetch actually streamed from after one-hop redirect
    /// resolution (provenance only: signed CDN URLs rotate, so resume
    /// identity stays `url` + the pinned validator).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) resolved_url: Option<String>,
    /// Named reason the provider credential was dropped for this fetch
    /// (cross-host redirect); never the value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) auth_dropped: Option<String>,
}

/// Single-flight identity: only IDENTICAL plans join an in-flight
/// download. Keyed by provider, normalized (query-stripped) internal
/// source, revision, destination and expected digest — two plans with the
/// same target file but different revisions/digests never share progress
/// or bytes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct FlightKey {
    /// Resolved provider.
    pub(super) provider: DownloadProvider,
    /// Normalized (query/fragment-stripped) source URL.
    pub(super) source: String,
    /// Full revision pin (absent: mutable default).
    pub(super) revision: Option<String>,
    /// Destination path under the managed kind root (display form).
    pub(super) destination: String,
    /// Expected digest (absent: none enforced).
    pub(super) expected_sha: Option<String>,
}

/// Supervisor-side mutable record of one download (shared with its task via
/// `Arc<Mutex<_>>`; locks are held for field writes only, never across IO).
pub(super) struct Entry {
    /// Lifecycle state; the handler may only enter `cancelled`, the task
    /// owns every other write (its terminal outcome always wins).
    pub(super) state: DownloadStatus,
    /// Bytes committed to the `.part` so far.
    pub(super) bytes_done: u64,
    /// Expected total, once known.
    pub(super) bytes_total: Option<u64>,
    /// Source URL.
    pub(super) source: String,
    /// Final target path.
    pub(super) target: PathBuf,
    /// Failure reason (`failed` only).
    pub(super) error: Option<String>,
    /// Ranged resume possible (strong `ETag` + `Accept-Ranges: bytes` seen).
    pub(super) resumable: bool,
    /// `done` without fetching: the target file already existed.
    pub(super) already_present: bool,
    /// Why `already_present` is set (e.g. verified existing bytes).
    pub(super) already_present_reason: Option<String>,
    /// Resolved provider.
    pub(super) provider: Option<DownloadProvider>,
    /// Full revision pin (absent: mutable default).
    pub(super) revision: Option<String>,
    /// Failure taxonomy (populated for `failed` and fetch-time refusals).
    pub(super) failure_class: Option<DownloadFailureClass>,
    /// How far byte verification got.
    pub(super) verification_state: DownloadVerificationState,
    /// Where the enforced digest came from, when one is enforced.
    pub(super) digest_source: Option<DownloadDigestSource>,
    /// Digest being enforced, when known.
    pub(super) expected_sha256: Option<String>,
    /// Why the source is not resumable, when known.
    pub(super) resumable_reason: Option<String>,
    /// Named reason the provider credential was dropped (cross-host
    /// redirect); never the value.
    pub(super) auth_dropped: Option<String>,
    /// Post-completion registry refresh outcome.
    pub(super) refresh_outcome: DownloadRefreshOutcome,
    /// Refresh failure detail (never a secret).
    pub(super) refresh_error: Option<String>,
    /// Cooperative cancel handle; `DELETE` triggers it, the task observes it
    /// at the next chunk boundary.
    pub(super) token: CancellationToken,
}

impl Entry {
    /// Wire DTO projection.
    pub(super) fn dto(&self, id: &str, models_root: Option<&Path>) -> DownloadState {
        DownloadState {
            id: id.to_owned(),
            state: self.state,
            bytes_done: self.bytes_done,
            bytes_total: self.bytes_total,
            source: self.source.clone(),
            // Models-root-relative, never the host absolute path; a target
            // outside the root degrades to its file name.
            target_path: models_root
                .and_then(|root| self.target.strip_prefix(root).ok())
                .or_else(|| self.target.file_name().map(Path::new))
                .map(|path| path.display().to_string()),
            error: self.error.clone(),
            resumable: self.resumable,
            already_present: self.already_present,
            provider: self.provider,
            revision: self.revision.clone(),
            failure_class: self.failure_class,
            verification_state: match self.verification_state {
                DownloadVerificationState::NotRequested => None,
                state => Some(state),
            },
            digest_source: self.digest_source,
            expected_sha256: self.expected_sha256.clone(),
            resumable_reason: self.resumable_reason.clone(),
            auth_dropped: self.auth_dropped.clone(),
            refresh_outcome: match self.refresh_outcome {
                DownloadRefreshOutcome::NotApplicable => None,
                outcome => Some(outcome),
            },
            refresh_error: self.refresh_error.clone(),
            already_present_reason: self.already_present_reason.clone(),
        }
    }

    /// Terminal states never transition again (except the task overwriting
    /// a handler-set `cancelled` with its real outcome).
    pub(super) fn is_terminal(&self) -> bool {
        matches!(
            self.state,
            DownloadStatus::Done | DownloadStatus::Failed | DownloadStatus::Cancelled
        )
    }
}

/// `HF` repo namespace (request `hf_kind`): model repos (the default,
/// byte-for-byte legacy behavior) or dataset repos. Landing `kind` is
/// untouched by this axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum HfKind {
    #[default]
    Model,
    Dataset,
}

/// Everything a spawned task needs to fetch one file.
pub(super) struct Job {
    /// Download id (`dl_<ulid>`).
    pub(super) id: String,
    /// Metrics label + managed subdir owner.
    pub(super) kind: DownloadKind,
    /// Source URL (full wire form; queries kept for the fetch only).
    pub(super) url: String,
    /// Redacted source (query/fragment stripped) for DTOs/sidecars/errors.
    pub(super) state_source: String,
    /// Final file path (`.part` + meta are its siblings).
    pub(super) target: PathBuf,
    /// Expected sha256, when the source published one or the caller
    /// supplied one (both agree before enqueue).
    pub(super) expected_sha: Option<String>,
    /// Where the enforced digest came from.
    pub(super) digest_source: Option<DownloadDigestSource>,
    /// Resolved provider.
    pub(super) provider: DownloadProvider,
    /// `HF` repo namespace (dataset tree components rebuild their
    /// resolve URLs from this; `Model` for every non-`hf` provider).
    pub(super) hf_kind: HfKind,
    /// Full revision pin (absent: mutable default).
    pub(super) revision: Option<String>,
    /// NAME of the env var holding the fetch credential (value resolved
    /// only at request time, never stored anywhere else).
    pub(super) token_env: Option<String>,
    /// Per-request credential VALUE (fetch-time only, in-memory solely):
    /// never serialized to sidecars/meta, DTOs, logs, or URLs. Overrides
    /// the `token_env` resolution when present.
    pub(super) token: Option<String>,
    /// Single-flight identity (release on terminal states).
    pub(super) key: FlightKey,
    /// Per-component single-flight identities of a tree plan (release on
    /// terminal states; empty for legacy single-file flows). Shared
    /// components registered here let independent tree plans join one
    /// fetch instead of duplicating bytes.
    pub(super) component_keys: Vec<FlightKey>,
    /// Bytes earlier tree components already streamed (DTO progress
    /// accumulation across components; always 0 for single-file plans).
    pub(super) progress_offset: u64,
    /// Staging directory for staged plans (`None`: legacy `.part` flow).
    pub(super) staging: Option<PathBuf>,
    /// Fixture-only SSRF relaxation: loopback redirect targets are accepted
    /// (always false in the shipped binary).
    pub(super) allow_loopback_redirect: bool,
    /// Shared supervisor record.
    pub(super) entry: Arc<Mutex<Entry>>,
}

/// Download supervisor: registry of entries, single-flight map, the
/// concurrency semaphore, and the rescan signal fired on commit.
pub struct DownloadManager {
    /// All known downloads (terminal ones stay for `GET` history).
    pub(super) entries: Mutex<HashMap<String, Arc<Mutex<Entry>>>>,
    /// In-flight single-flight identity → id (only identical plans join).
    pub(super) in_flight: Mutex<HashMap<FlightKey, String>>,
    /// Destinations owned by a live legacy `.part` download. Keyed on the
    /// target alone so two plans that differ only in source/revision cannot
    /// interleave writes to one `.part`.
    pub(super) dest_claims: Mutex<HashSet<PathBuf>>,
    /// Global concurrency cap (2 permits).
    pub(super) sem: Arc<Semaphore>,
    /// Shared HTTP client (rustls; direct connections, no proxy).
    pub(super) client: reqwest::Client,
    /// Managed models root `<data_dir>/models` (`None`: starts are refused).
    pub(super) models_root: Option<PathBuf>,
    /// Notified once per committed file; drives the post-download rescan.
    pub(super) rescan: Arc<Notify>,
    /// Default env-var NAME for HF download auth (`[downloads] hf_token_env`).
    pub(super) default_hf_token_env: Option<String>,
    /// Default env-var NAME for Civitai download auth (`[downloads] civitai_token_env`).
    pub(super) default_civitai_token_env: Option<String>,

    /// Default env-var NAME for `GitHub` download auth (`[downloads] github_token_env`).
    pub(super) default_github_token_env: Option<String>,
    pub(super) default_modelscope_token_env: Option<String>,
    /// Default env-var NAME for `Zenodo` download auth (`[downloads] zenodo_token_env`).
    pub(super) default_zenodo_token_env: Option<String>,
    /// `cfg(test)` only: local HTTP fixtures use loopback, which production
    /// validation rejects. Set by `new_for_fixture`; absent from the binary.
    #[cfg(test)]
    pub(super) allow_non_public_hosts: bool,
    /// `cfg(test)` only: loopback override for the `HF` metadata/resolve
    /// bases so tree plans can run against a local fixture.
    #[cfg(test)]
    pub(super) hf_fixture_base: Option<String>,
    /// `cfg(test)` only: loopback override for the Poly Haven files API
    /// base (mirrors `hf_fixture_base`).
    #[cfg(test)]
    pub(super) polyhaven_fixture_base: Option<String>,
    /// `cfg(test)` only: loopback override for the `GitHub` REST base so
    /// release metadata can run against a local fixture.
    #[cfg(test)]
    pub(super) github_fixture_base: Option<String>,
    /// `cfg(test)` only: loopback override for the `ModelScope` host root
    /// (metadata + resolve) so provider flows run against a local fixture.
    #[cfg(test)]
    pub(super) modelscope_fixture_base: Option<String>,
    /// `cfg(test)` only: loopback override for the `Zenodo` REST base
    /// so record metadata can run against a local fixture.
    #[cfg(test)]
    pub(super) zenodo_fixture_base: Option<String>,
    /// `cfg(test)` only: loopback override for the `ambientCG` API base
    /// so the ZIP listing can run against a local fixture.
    #[cfg(test)]
    pub(super) ambientcg_fixture_base: Option<String>,
}

impl DownloadManager {
    /// `HF` metadata API base for `kind`; tests point it at a loopback
    /// fixture. Under a fixture the dataset namespace is the appended
    /// `/datasets` segment (one fixture base serves both namespaces,
    /// like the `ModelScope` host-root seam); model URLs are unchanged.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (hf_fixture_base)
    pub(super) fn hf_api_base_for(&self, kind: HfKind) -> String {
        #[cfg(test)]
        if let Some(base) = &self.hf_fixture_base {
            return match kind {
                HfKind::Model => base.clone(),
                HfKind::Dataset => format!("{base}/datasets"),
            };
        }
        match kind {
            HfKind::Model => HF_API_BASE.to_owned(),
            HfKind::Dataset => HF_DATASETS_API_BASE.to_owned(),
        }
    }

    /// `HF` resolve (file) base for `kind`; tests point it at a loopback
    /// fixture (dataset namespace = appended `/datasets` segment).
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (hf_fixture_base)
    pub(super) fn hf_resolve_base_for(&self, kind: HfKind) -> String {
        #[cfg(test)]
        if let Some(base) = &self.hf_fixture_base {
            return match kind {
                HfKind::Model => base.clone(),
                HfKind::Dataset => format!("{base}/datasets"),
            };
        }
        match kind {
            HfKind::Model => HF_RESOLVE_BASE.to_owned(),
            HfKind::Dataset => HF_DATASETS_RESOLVE_BASE.to_owned(),
        }
    }

    /// `PolyHaven` files API base; tests point it at a loopback fixture.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (polyhaven_fixture_base)
    pub(super) fn polyhaven_api_base(&self) -> String {
        #[cfg(test)]
        if let Some(base) = &self.polyhaven_fixture_base {
            return base.clone();
        }
        POLYHAVEN_API_BASE.to_owned()
    }

    /// `GitHub` REST base; tests point it at a loopback fixture.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (github_fixture_base)
    pub(super) fn github_api_base(&self) -> String {
        #[cfg(test)]
        if let Some(base) = &self.github_fixture_base {
            return base.clone();
        }
        GITHUB_API_BASE.to_owned()
    }

    /// `ModelScope` host root (metadata + resolve); tests point it at a
    /// loopback fixture.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (modelscope_fixture_base)
    pub(super) fn modelscope_base(&self) -> String {
        #[cfg(test)]
        if let Some(base) = &self.modelscope_fixture_base {
            return base.clone();
        }
        MODELSCOPE_BASE.to_owned()
    }

    /// `Zenodo` REST base; tests point it at a loopback fixture.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (zenodo_fixture_base)
    pub(super) fn zenodo_base(&self) -> String {
        #[cfg(test)]
        if let Some(base) = &self.zenodo_fixture_base {
            return base.clone();
        }
        ZENODO_BASE.to_owned()
    }

    /// `ambientCG` API base; tests point it at a loopback fixture.
    #[must_use]
    #[allow(clippy::unused_self)] // self read only under cfg(test) (ambientcg_fixture_base)
    pub(super) fn ambientcg_base(&self) -> String {
        #[cfg(test)]
        if let Some(base) = &self.ambientcg_fixture_base {
            return base.clone();
        }
        AMBIENTCG_BASE.to_owned()
    }

    /// Destinations owned by live legacy `.part` downloads (the key of the
    /// stale-part sweep: a partial for one of these is never removed).
    #[allow(dead_code)] // used by main.rs; path-included test harnesses have no startup
    #[must_use]
    pub fn live_destinations(&self) -> std::collections::HashSet<PathBuf> {
        self.dest_claims
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// `cfg(test)` only: replace the retry backoff sleep with an instant
    /// future, so retry fixtures exercise the policy without real time.
    /// Absent from the shipped binary.
    #[cfg(test)]
    #[allow(dead_code)] // integration retry fixtures only
    pub fn set_retry_sleep(sleep: RetrySleep) {
        *RETRY_SLEEP_OVERRIDE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sleep);
    }
}

/// Test-only override seam for the `token_env` lookup (integration tests
/// cannot mutate the process environment under `forbid(unsafe_code)`);
/// production reads `std::env` directly. Only ever populated by
/// `DownloadManager::set_token_env_override` (`cfg(test)`).
#[cfg(test)]
pub(crate) static TOKEN_ENV_OVERRIDES: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);

/// Injectable sleep for the downloads transfer-path retry backoff:
/// production falls through to real tokio time; fixtures replace it so the
/// backoff policy is exercised instantly (`retry_sleep` in `fetch`).
#[cfg(test)]
pub(crate) type RetrySleep = Arc<
    dyn Fn(Duration) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

/// Test-only override seam for the retry sleep (see `RetrySleep`); only
/// ever populated by `DownloadManager::set_retry_sleep` (`cfg(test)`).
#[cfg(test)]
pub(crate) static RETRY_SLEEP_OVERRIDE: Mutex<Option<RetrySleep>> = Mutex::new(None);

/// Resolve the credential VALUE behind a `token_env` NAME at fetch time
/// (the only place the value is ever read; it is never stored, logged or
/// echoed). Real process env wins; the XDG-state env file is the fallback.
/// Missing or empty/whitespace value → `None` → fetch-time `invalid_request`.
pub(crate) fn resolve_token_env(name: &str) -> Option<String> {
    #[cfg(test)]
    if let Some(map) = TOKEN_ENV_OVERRIDES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|map| map.get(name).cloned())
    {
        let v = map.trim();
        return if v.is_empty() {
            None
        } else {
            Some(v.to_owned())
        };
    }
    let v = crate::config::get(name)?;
    let v = v.trim();
    if v.is_empty() {
        None
    } else {
        Some(v.to_owned())
    }
}

/// Outcome of one fetch attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Outcome {
    /// Bytes committed to the final path.
    Done,
    /// Target file already existed at commit time; nothing overwritten.
    AlreadyPresent,
    /// Cancelled via the token (sidecars deleted by the finisher).
    Cancelled,
    /// Failed; `keep_part` false means the fetcher already deleted the
    /// sidecars (checksum mismatch).
    Failed {
        /// Human-readable cause for the DTO.
        error: String,
        /// False only after a checksum mismatch deleted the sidecars.
        keep_part: bool,
        /// Operator-visible failure taxonomy.
        failure_class: DownloadFailureClass,
    },
    /// Resume response unusable (416 / wrong offset / wrong `ETag`). The
    /// fetch primitives now signal this via `AttemptError::RetryCold`,
    /// resolved inside `fetch_one` (delete sidecars, retry cold once, carry
    /// the saved checksum over so the retry still enforces it). This
    /// variant remains only for the defensive terminal arms in
    /// `run_download` / the staged-tree runner.
    #[allow(dead_code)]
    RetryCold {
        /// sha256 recorded by the sidecar, if any.
        saved_sha: Option<String>,
    },
}

impl Outcome {
    /// Transient (network-side) failure: sidecars kept for the next resume.
    pub(super) fn failed(error: String) -> Self {
        Self::Failed {
            error,
            keep_part: true,
            failure_class: DownloadFailureClass::NetworkTransient,
        }
    }

    /// Failure with an explicit operator-visible class.
    pub(super) fn failed_as(error: String, failure_class: DownloadFailureClass) -> Self {
        Self::Failed {
            error,
            keep_part: true,
            failure_class,
        }
    }
}

/// Retry/backoff policy for the downloads seam, adopted verbatim from
/// TASK-job-retry-resumability-contract: jittered exponential, base 1 s
/// (matches the admission `RETRY_AFTER_HINT_SECS`), ×2, cap 30 s, at most
/// three synchronous retries; a larger upstream `Retry-After` wins.
pub(super) const RETRY_BASE: Duration = Duration::from_secs(1);
/// Backoff cap: one retry never waits longer than 30 s.
pub(super) const RETRY_CAP: Duration = Duration::from_secs(30);
/// Retry budget: retries AFTER the initial attempt (so at most four
/// attempts per resume pass).
pub(super) const RETRY_MAX: u32 = 3;
/// Sanity clamp on an upstream `Retry-After` hint: a hostile or
/// misconfigured source must not park one of the two semaphore slots for
/// hours. Larger hints are honored up to this bound.
pub(super) const RETRY_AFTER_MAX: Duration = Duration::from_secs(300);

/// Parse a `Retry-After` header value (seconds form only; the HTTP-date
/// form is deliberately ignored — a download source date-muxing its
/// answers is not a supported scenario) and clamp it to `RETRY_AFTER_MAX`.
pub(super) fn parse_retry_after(value: Option<&str>) -> Option<Duration> {
    let seconds = value?.trim().parse::<u64>().ok()?;
    Some(Duration::from_secs(seconds).min(RETRY_AFTER_MAX))
}

/// Pure backoff decision for a retryable failure: equal-jitter exponential
/// (`[step/2, step)` around `base × 2^attempt`, capped), then a larger
/// `Retry-After` hint wins. `attempt` counts retries ALREADY scheduled
/// (0 = the first retry is being planned); `None` = budget exhausted.
/// Unit-tested with an injected `jitter` so no test ever really sleeps.
pub(super) fn retry_delay(
    attempt: u32,
    retry_after: Option<Duration>,
    jitter: f64,
) -> Option<Duration> {
    if attempt >= RETRY_MAX {
        return None;
    }
    let step = RETRY_BASE.saturating_mul(1u32 << attempt).min(RETRY_CAP);
    let fraction = jitter.clamp(0.0, 1.0);
    let jittered = step.div_f64(2.0) + Duration::from_secs_f64(step.as_secs_f64() / 2.0 * fraction);
    Some(jittered.max(retry_after.unwrap_or_default()))
}

/// Cheap non-crypto jitter source for production (no `rand` dependency):
/// the wall-clock sub-second nanos through an integer mixer, reduced to
/// `[0, 1)`. Injected as a parameter into `retry_delay` in tests.
pub(super) fn clock_jitter() -> f64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |t| t.subsec_nanos());
    let mixed = nanos.wrapping_mul(0x9E37_79B9);
    f64::from(mixed >> 8) / f64::from(1u32 << 24)
}

/// Attempt-level failure with retry-policy inputs, produced by the fetch
/// primitives (`send_get` / `negotiate_response` / the streamed tail) and
/// resolved inside `fetch_one`'s retry loop. It never escapes the seam:
/// the terminal form is `Outcome::Failed` via `From`.
#[derive(Debug)]
pub(super) struct AttemptFailure {
    /// Human-readable cause for the DTO (already redacted).
    pub(super) error: String,
    /// Operator-visible failure taxonomy.
    pub(super) failure_class: DownloadFailureClass,
    /// False only after a checksum mismatch deleted the sidecars.
    pub(super) keep_part: bool,
    /// Retryable class per the ticket contract: 429 / 5xx upstream status
    /// or a transport error. Digest mismatch, disk-full and 404 are
    /// permanent and never set this.
    pub(super) retryable: bool,
    /// Clamped upstream `Retry-After` hint, when the failure carried one.
    pub(super) retry_after: Option<Duration>,
}

impl AttemptFailure {
    /// Permanent failure: never retried by the backoff loop.
    pub(super) fn permanent(error: String, failure_class: DownloadFailureClass) -> Self {
        Self {
            error,
            failure_class,
            keep_part: true,
            retryable: false,
            retry_after: None,
        }
    }
}

impl From<AttemptFailure> for Outcome {
    fn from(failure: AttemptFailure) -> Self {
        Self::Failed {
            error: failure.error,
            keep_part: failure.keep_part,
            failure_class: failure.failure_class,
        }
    }
}

/// Why one fetch attempt did not complete. `fetch_one` turns the retryable
/// arm into a warn-log + backoff sleep + reattempt; the other arms are
/// resolved locally (cold pass / terminal outcome).
#[derive(Debug)]
pub(super) enum AttemptError {
    /// The cancel token fired mid-attempt; terminal `Outcome::Cancelled`.
    Cancelled,
    /// The saved resume prefix is unusable (416 / wrong offset / wrong
    /// `ETag`): drop the sidecars and retry cold — outside the backoff
    /// budget, so a poisoned prefix never eats retry attempts.
    RetryCold {
        /// sha256 recorded by the sidecar, if any.
        saved_sha: Option<String>,
    },
    /// Failure with retry-policy classification.
    Failure(AttemptFailure),
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::{TOKEN_ENV_OVERRIDES, resolve_token_env};

    /// Keys this test owns. The override map is process-global and the
    /// integration tests in this binary set their own entries in parallel,
    /// so the guard removes only these keys and never replaces the map.
    const OWNED: [&str; 3] = ["EMPTY", "BLANK", "GOOD"];

    struct OverrideGuard;
    impl Drop for OverrideGuard {
        fn drop(&mut self) {
            let mut slot = TOKEN_ENV_OVERRIDES
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(map) = slot.as_mut() {
                for key in OWNED {
                    map.remove(key);
                }
            }
        }
    }

    #[test]
    fn resolve_token_env_rejects_empty_or_whitespace() {
        let _guard = OverrideGuard;
        TOKEN_ENV_OVERRIDES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_or_insert_with(HashMap::new)
            .extend(HashMap::from([
                ("EMPTY".to_owned(), String::new()),
                ("BLANK".to_owned(), "   \t  ".to_owned()),
                ("GOOD".to_owned(), "  token123  ".to_owned()),
            ]));
        assert_eq!(resolve_token_env("EMPTY"), None);
        assert_eq!(resolve_token_env("BLANK"), None);
        assert_eq!(resolve_token_env("MISSING"), None);
        assert_eq!(resolve_token_env("GOOD").as_deref(), Some("token123"));
    }

    // ------------------------------------------ retry policy (pure fn)

    use super::{RETRY_AFTER_MAX, parse_retry_after, retry_delay};
    use std::time::Duration;

    #[test]
    fn retry_budget_is_three_retries() {
        assert_eq!(retry_delay(0, None, 0.0), Some(Duration::from_millis(500)));
        assert_eq!(retry_delay(2, None, 0.0), Some(Duration::from_secs(2)));
        assert_eq!(retry_delay(3, None, 0.0), None, "budget exhausted");
        assert_eq!(retry_delay(10, None, 0.0), None);
    }

    #[test]
    fn backoff_doubles_from_the_base() {
        // With base 1 s and a budget of 3 retries the 30 s cap cannot bind
        // (largest step is 4 s); it guards the contract if RETRY_MAX or
        // RETRY_BASE ever grow.
        assert_eq!(retry_delay(0, None, 0.0), Some(Duration::from_millis(500)));
        assert_eq!(retry_delay(1, None, 0.0), Some(Duration::from_secs(1)));
        assert_eq!(retry_delay(2, None, 0.0), Some(Duration::from_secs(2)));
    }

    #[test]
    fn jitter_spreads_over_half_the_step() {
        let delay = retry_delay(0, None, 0.999).expect("within budget");
        assert!(delay >= Duration::from_millis(500));
        assert!(delay < Duration::from_secs(1), "upper edge is exclusive");
    }

    #[test]
    fn larger_retry_after_wins_smaller_does_not() {
        let hint = Duration::from_secs(45);
        assert_eq!(retry_delay(0, Some(hint), 0.0), Some(hint));
        let tiny = Duration::from_millis(50);
        assert_eq!(
            retry_delay(0, Some(tiny), 0.0),
            Some(Duration::from_millis(500)),
            "computed backoff outranks a smaller hint"
        );
    }

    #[test]
    fn retry_after_parses_seconds_and_clamps() {
        assert_eq!(parse_retry_after(None), None);
        assert_eq!(parse_retry_after(Some("not-a-number")), None);
        assert_eq!(parse_retry_after(Some(" 2 ")), Some(Duration::from_secs(2)));
        assert_eq!(
            parse_retry_after(Some("999999")),
            Some(RETRY_AFTER_MAX),
            "hostile hints are clamped"
        );
    }
}
