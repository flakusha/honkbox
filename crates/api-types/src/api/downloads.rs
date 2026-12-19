//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Download modality target (`POST /v1/downloads`): picks the managed
/// `<data_dir>/models` subdir the completed file lands in (and labels the
/// download metrics). The on-disk `ModelKind` set is wider (`lora`,
/// `embedding`, `vae` come from `ComfyUI` category dirs); downloads only
/// target the root modalities (`asset` is the non-model exception: Poly
/// Haven CC0 files the registry scan does not catalog).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum DownloadKind {
    /// Language-model weights (`<data_dir>/models/llm`).
    Llm,
    /// Stable-Diffusion weights (`<data_dir>/models/sd/checkpoints` - the
    /// registry classifies SD `.gguf` only under a checkpoints dir).
    Sd,
    /// Speech-to-text weights (`<data_dir>/models/stt`).
    Stt,
    /// Text-to-speech weights (`<data_dir>/models/tts`).
    Tts,
    /// OCR weights (`<data_dir>/models/ocr`).
    Ocr,
    /// ESRGAN-style upscaler weights (`<data_dir>/models/sd/upscale_models` —
    /// the scanned `ComfyUI` `upscale_models` category, so the rescan picks
    /// the file up; a `models/upscale_models` root is covered by no scan
    /// root and would stay invisible to the catalog).
    Upscaler,
    /// CC0 asset files fetched from Poly Haven
    /// (`<data_dir>/models/asset`). Assets are not model weights: the
    /// registry scan does not catalog them.
    Asset,
}

/// Download lifecycle state (`GET /v1/downloads` polling).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum DownloadStatus {
    /// Accepted, waiting for a concurrency slot (max 2).
    Queued,
    /// Fetching bytes from scratch.
    Running,
    /// Appending to an existing sibling `.part` via a ranged `GET`.
    Resuming,
    /// File committed to its final path; a catalog rescan was triggered.
    Done,
    /// Terminal failure; the `.part` + meta sidecar are kept for a later
    /// resume (except checksum mismatch, which deletes them).
    Failed,
    /// Cancelled via `DELETE /v1/downloads/{id}`; `.part` + meta deleted.
    Cancelled,
}

/// Download provider selected by a request (`POST /v1/downloads`). Legacy
/// requests omit it: `repo`+`file` infers `hf`, `url` infers `direct`.
/// `comfyui_node` and `llama_server` are adapter-validated
/// (`FEAT-download-provider-adapters`): a narrow, typed option subset is
/// honored, everything else is a named rejection — never a silent ignore
/// and never a client string forwarded to a process argv.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadProvider {
    /// `HuggingFace` repo download (`owner/name` + file or tree).
    Hf,
    /// Direct single-URL download.
    Direct,
    /// Reserved: `ComfyUI` node-pack adapter (not yet implemented).
    ComfyuiNode,
    /// Reserved: llama-server bundle adapter (not yet implemented).
    LlamaServer,
    /// Poly Haven CC0 asset download: the asset id rides `url`, the exact
    /// file name to select rides `path`. The public API needs no credential.
    Polyhaven,
    /// `GitHub` release-asset download (`owner/repo` + asset file name;
    /// `revision` optionally pins the release tag, omitted resolves the
    /// latest release). Single asset only - no tree plans.
    GithubRelease,
    /// `ModelScope` model download (`owner/name` + repo file path;
    /// `revision` pins a branch/tag/commit, omitted uses the default
    /// branch). Single file only - no tree plans. Public repos need no
    /// credential; a token is optional (private repos).
    ModelScope,
    /// `Zenodo` record download (numeric record id or DOI in `repo` +
    /// flat file key in `file`). Single file only - no tree plans, no
    /// `revision` (the record id/DOI is the version pin). Records
    /// publish md5 checksums only, below the sha256 vocabulary, so no
    /// source digest is enforced; a caller `expected_sha256` still
    /// applies. Public records need no credential; a token is optional.
    Zenodo,
    /// `ambientCG` CC0 asset download (asset id in `repo`, exact ZIP
    /// file name in `file`). Single ZIP per asset, verified then
    /// extracted on land under `models/asset/<asset-id>/`. The API
    /// publishes no digest, so no source digest is enforced; a caller
    /// `expected_sha256` (over the ZIP bytes) still applies. No
    /// credential exists: the public API is anonymous.
    AmbientCg,
}

/// Why a download reached `failed` (operator-visible taxonomy; additive).
/// Derived from the underlying cause, never guessed: validation refusals
/// never create a download, so `invalid_request` appears only when a fetch
/// option cannot be resolved at fetch time (e.g. an unset `token_env`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadFailureClass {
    /// Streamed bytes did not match the expected sha256.
    ChecksumMismatch,
    /// The host reported `ENOSPC` / `StorageFull` while writing.
    DiskFull,
    /// Connect/transfer/HTTP-status failure; sidecars kept for a resume.
    NetworkTransient,
    /// Cancelled via `DELETE /v1/downloads/{id}`.
    Cancelled,
    /// The saved resume state cannot be used for this source any more.
    ResumeNotPossible,
    /// A pre-existing target conflicts with the requested plan; preserved.
    TargetConflict,
    /// The target already existed (nothing fetched).
    AlreadyPresent,
    /// A caller option could not be resolved at fetch time.
    InvalidRequest,
    /// License/policy gate refused the fetch.
    PolicyRefused,
    /// Cause not otherwise classified.
    Unknown,
}

/// How far verification of the fetched bytes got. `pending` while a digest
/// is being enforced, `verified` only after a match, `failed` on mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadVerificationState {
    /// No digest was available or requested; nothing was checked.
    NotRequested,
    /// A digest is being enforced for this fetch.
    Pending,
    /// The bytes matched the expected digest.
    Verified,
    /// The bytes did not match the expected digest.
    Failed,
}

/// Where the enforced digest came from. `request`: the caller supplied
/// `expected_sha256`; `hf_lfs`: the `HuggingFace` repo API published one;
/// `both`: both were present and agreed (a disagreement refuses enqueue).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadDigestSource {
    /// The caller supplied the expected digest.
    Request,
    /// The source published the digest (`HF` LFS metadata).
    HfLfs,
    /// The source published the digest (`GitHub` release-asset `digest`
    /// field, present on assets uploaded since 2025-03-10).
    GithubRelease,
    /// The source published the digest (`ModelScope` per-file `Sha256`
    /// in the repo-files listing).
    ModelScope,
    /// Caller and source digests were present and identical.
    Both,
}

/// Post-completion registry refresh outcome (metadata only; the download
/// state machine itself never re-enters any state because of it).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadRefreshOutcome {
    /// No refresh applies (pre-existing target, failure, not yet done).
    NotApplicable,
    /// The commit fired the rescan signal; the loop has not reported yet.
    Queued,
    /// The post-download rescan completed successfully.
    Succeeded,
    /// The rescan failed; the committed file is untouched.
    Failed,
    /// The refresh was deliberately skipped (e.g. already-present target).
    Skipped,
}

/// One file inside a dry-run plan (`POST /v1/downloads` with
/// `dry_run: true`): resolved repo-relative path, size when known, and the
/// expected digest when one is known or was supplied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadDryRunFile {
    /// Repo-relative path (or the URL file name for direct sources).
    pub path: String,
    /// Expected size in bytes when the source reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    /// Expected sha256 when known or supplied (64 lowercase hex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
}

/// State of one artifact in a named-profile aggregate dry-run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadBootstrapItemState {
    /// Artifact is missing and would transfer.
    Transfer,
    /// Artifact is already present with verified bytes.
    AlreadyPresent,
    /// Duplicate of an earlier item's verified identity; collapsed.
    Duplicate,
}

/// One role in a named-profile aggregate dry-run report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadBootstrapPlanItem {
    /// Curated role label.
    pub role: String,
    /// Aggregate state for this role.
    pub state: DownloadBootstrapItemState,
    /// First role carrying the same verified identity, when duplicate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_of: Option<String>,
}

/// One artifact whose source reported no byte size in an aggregate plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadBootstrapUnknownSize {
    /// Role owning the file.
    pub role: String,
    /// File path as reported by the per-item dry-run.
    pub path: String,
}

/// Dry-run plan (`POST /v1/downloads` with `dry_run: true`): everything the
/// enqueue would do, without touching disk and without creating a download
/// id. Option problems ride `notes` as rejections; a plan with notes is
/// what WOULD have been attempted, not an acceptance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadDryRunPlan {
    /// Provider the request resolved to (`hf`, `direct`, or
    /// `github_release`; adapter providers resolve to their mapped
    /// provider-neutral plan).
    pub provider: DownloadProvider,
    /// Resolved revision; `None` means the mutable default (`main`) and no
    /// full commit SHA is invented.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Files the plan would fetch.
    pub files: Vec<DownloadDryRunFile>,
    /// Option rejections/warnings gathered while planning (never secrets).
    pub notes: Vec<String>,
    /// Named curated bootstrap profile when this plan aggregates a profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Known bytes that must transfer (aggregate profile plans only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_to_transfer: Option<u64>,
    /// Actual bytes already present and verified (aggregate profile plans only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_already_present: Option<u64>,
    /// Files whose source reported no size; never coerced to zero.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_sizes: Vec<DownloadBootstrapUnknownSize>,
    /// Per-role aggregate states (aggregate profile plans only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub items: Vec<DownloadBootstrapPlanItem>,
}

/// Start one managed download (`POST /v1/downloads`).
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadRequest {
    /// `HuggingFace` repo id (`owner/name`); together with `file` it derives
    /// the source URL `https://huggingface.co/{repo}/resolve/main/{file}`
    /// and enables the LFS sha256 checksum check when the API reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    /// File path inside `repo` (its last segment becomes the local file
    /// name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Direct download URL; the alternative to `repo` + `file`. Exactly one
    /// source form must be present. For `polyhaven` this carries the asset
    /// id instead of a URL (the `llama_server` source-spec precedent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Target modality (see `DownloadKind`).
    pub kind: DownloadKind,
    /// Provider selection. Omitted: inferred (`repo`+`file` → `hf`, `url`
    /// → `direct`). `comfyui_node`/`llama_server` are reserved and rejected
    /// before enqueue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<DownloadProvider>,
    /// `HF` revision. Must be exactly 40 lowercase hex characters (a full
    /// commit SHA) when supplied; omitted keeps the legacy `main` default
    /// (recorded as mutable, never invented into a SHA). For
    /// `github_release` this is the release tag instead (omitted resolves
    /// the latest release).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// `HF` repo namespace selector (`hf` provider only): `"model"` (the
    /// default when omitted) or `"dataset"`. Model repos resolve under
    /// `huggingface.co/api/models` + `/{repo}/resolve/...`; dataset repos
    /// under `huggingface.co/api/datasets` + `/datasets/{repo}/resolve/...`.
    /// Any other value is refused by name. This is NOT `kind`: `kind` is
    /// the caller-chosen landing modality and is unchanged for datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_kind: Option<String>,
    /// Repo-relative file path under the destination. The new-style single
    /// file spelling; supplying both `file` and `path` is ambiguous and
    /// rejected. Confined to the managed subroot (no `..`, absolute paths,
    /// backslashes or control characters). For `polyhaven`, the exact
    /// file name to select from the asset file listing (plain name only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// `HF` tree plans only: glob patterns selecting repo files to fetch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow_patterns: Vec<String>,
    /// `HF` tree plans only: glob patterns excluding selected repo files.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ignore_patterns: Vec<String>,
    /// Relative subdirectory under the managed kind root the target (or
    /// tree root) lands in. Confined like `path`; never an arbitrary caller
    /// path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination_root: Option<String>,
    /// NAME of the env var holding the bearer credential used at fetch
    /// time (`[A-Z_][A-Z0-9_]*`). The value is resolved only inside the
    /// fetch and never appears in DTOs, sidecars, logs or errors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_env: Option<String>,
    /// Optional PER-REQUEST credential VALUE for the external source
    /// (bearer token sent to the provider host on this request's
    /// metadata + fetch calls only). Overrides `token_env` and any
    /// `[downloads]` default for THIS request; the server env /
    /// `honkbox.env` need NOT hold the secret. The value is never
    /// persisted to download state, sidecars, logs, metrics, or
    /// responses, and never placed in a URL. Prefer `token_env` when
    /// the secret already lives in the server environment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    /// Expected sha256 of the fetched bytes (64 lowercase hex). Enforced
    /// for every provider; a mismatch deletes staging and never commits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Plan only: return the resolved plan without touching disk or
    /// creating a download id (HTTP 200 `DownloadDryRunPlan`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<bool>,
    /// Resume policy: `false` discards stale staging before the pull;
    /// `true` reuses it only when source, revision, destination and
    /// expected digest all match. Omitted keeps the legacy behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<bool>,
    /// Named curated bootstrap profile (`starter`, `tts-kokoro`, or
    /// `chat-tiny`). When set, the request expands that profile through the
    /// same managed download path and may not be combined with artifact
    /// source fields (`repo`, `file`, `url`, `kind`, `provider`, `revision`,
    /// `path`, patterns, destination, tokens, or expected digest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// One acceptance inside a named-profile bootstrap submission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadProfileAccepted {
    /// Curated role label.
    pub role: String,
    /// Download id (`dl_<ulid>`) for this role.
    pub id: String,
    /// State at acceptance for this role.
    pub state: DownloadStatus,
}

/// 202 acceptance body (`POST /v1/downloads`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadAccepted {
    /// Download id (`dl_<ulid>`); poll/cancel with it.
    pub id: String,
    /// State at acceptance: `queued` normally, `done` when the target file
    /// already existed (`already_present`), or the in-flight state when an
    /// identical download is already running (single-flight join).
    pub state: DownloadStatus,
    /// Named curated bootstrap profile when this acceptance came from one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// One acceptance per unique artifact when `profile` is set.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub downloads: Vec<DownloadProfileAccepted>,
}

/// One managed download's progress (`GET /v1/downloads[/id]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadState {
    /// Download id (`dl_<ulid>`).
    pub id: String,
    /// Lifecycle state.
    pub state: DownloadStatus,
    /// Bytes committed to the `.part` file so far.
    pub bytes_done: u64,
    /// Expected total size; absent until the server reports a length
    /// (and on terminal states where none was ever learned).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_total: Option<u64>,
    /// Source URL the bytes are fetched from.
    pub source: String,
    /// Final file path under the managed models root.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_path: Option<String>,
    /// Failure reason (only when `state` is `failed`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Ranged resume is possible for this source: the server supplied a
    /// strong `ETag` (usable as `If-Range` validator) and advertised
    /// `Accept-Ranges: bytes`. `false` means the next pull cold-restarts.
    pub resumable: bool,
    /// `done` because the target file already existed (no bytes fetched).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub already_present: bool,
    /// Provider this download runs under (absent for legacy states).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<DownloadProvider>,
    /// Full revision the plan was pinned to (absent: mutable default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Failure taxonomy for `failed` states; absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_class: Option<DownloadFailureClass>,
    /// How far byte verification got (absent for legacy states).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification_state: Option<DownloadVerificationState>,
    /// Source of the enforced digest, when one is enforced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest_source: Option<DownloadDigestSource>,
    /// Digest being enforced (64 lowercase hex), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Why the source is not resumable, when `resumable` is `false` and
    /// the reason is known (e.g. `no strong validator`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumable_reason: Option<String>,
    /// Post-completion registry refresh outcome.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_outcome: Option<DownloadRefreshOutcome>,
    /// Refresh failure detail (never a secret, never a credential).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_error: Option<String>,
    /// Why `already_present` is set (e.g. verified existing bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub already_present_reason: Option<String>,
    /// Named reason the provider credential was dropped for this download
    /// (e.g. `cross_host_redirect`); absent when it was never dropped.
    /// Never the credential value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_dropped: Option<String>,
}

/// Re-hash request (`POST /v1/downloads/verify`): one managed file, named
/// by its kind subroot and a confined relative path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadVerifyRequest {
    /// Target modality; its managed subroot the path is relative to.
    pub kind: DownloadKind,
    /// Confined relative path under the kind subroot (no `..`, absolute
    /// paths, backslashes or control characters).
    pub path: String,
}

/// Verdict of one managed-file re-hash (`POST /v1/downloads/verify`). The
/// bytes are always streamed fresh — a sidecar whose fingerprint no longer
/// describes the file is never trusted — and a mismatch never deletes or
/// repairs anything.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadVerifyResult {
    /// Target modality (echo of the request).
    pub kind: DownloadKind,
    /// Confined relative path (echo of the request).
    pub path: String,
    /// `verified` when the recomputed digest matches the recorded claim
    /// (or no claim existed, so the fresh digest is the only recorded
    /// truth); `failed` on a recorded-claim mismatch. No other state is
    /// produced: the hash either agrees with a claim or disagrees.
    pub state: DownloadVerificationState,
    /// The freshly computed SHA-256 (64 lowercase hex).
    pub sha256: String,
    /// The digest claim the fresh hash was compared against, when the
    /// file carries a well-formed sidecar digest (`None`: nothing was
    /// recorded, so the re-hash only produced a local fact).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// File size in bytes (the fingerprinted length).
    pub bytes: u64,
}

/// Import request (`POST /v1/models/import`): copy a local file into the
/// managed root. The source file is never moved, renamed or deleted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ModelImportRequest {
    /// Target modality; its managed subroot the destination is relative to.
    pub kind: DownloadKind,
    /// Confined relative destination path under the kind subroot. An
    /// existing destination is refused, never overwritten.
    pub path: String,
    /// Absolute path of the file on the server host to copy FROM.
    pub source_path: String,
}

/// Import result (`POST /v1/models/import`): what was copied and how it
/// was recorded. The digest is computed from the copied bytes in bounded
/// 1 MiB chunks and persisted beside the file as a locally computed
/// digest; provenance stays `user_supplied` by the scan default — no
/// provider, revision or licence is ever inferred from the file name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ModelImportResult {
    /// Target modality (echo of the request).
    pub kind: DownloadKind,
    /// Confined relative destination path (echo of the request).
    pub path: String,
    /// Copied byte count.
    pub bytes: u64,
    /// SHA-256 of the copied bytes (64 lowercase hex).
    pub sha256: String,
}
/// Download list envelope (`GET /v1/downloads`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct DownloadList {
    /// Known downloads, sorted by id.
    pub downloads: Vec<DownloadState>,
}
