//! Provider adapters over the options contract
//! (`FEAT-download-provider-adapters`).
//!
//! Every adapter translates ONE provider's native source forms into the
//! provider-neutral download plan shapes the option contract already
//! owns (single-flight identity, digest verification, destination
//! confinement, atomic commit). None of them executes anything, touches
//! a process `argv`, or reads a credential value:
//!
//! - `hf`: revision-pinned (40-hex SHA) tree-API filename discovery,
//!   `allow_patterns`/`ignore_patterns` glob filtering, local-dir
//!   confinement mapping, and LFS `sha256` extraction. The legacy
//!   single-file `repo`+`file` request never routes through the tree
//!   adapter — it stays the default.
//! - `llama_server`: parses `-hf <repo>:<quant>`, `--hf-repo <repo>` +
//!   `--hf-file <file>`, `-mu`/`--model-url <url>` into validated `hf` /
//!   `direct` plans. `-dr`/`--docker-repo` and ANY unknown flag are
//!   named rejections, so no client string can survive into a managed
//!   engine's argv (this adapter only ever produces download plans).
//!   Auth stays in the operator env: `token_env` is a NAME, honored
//!   unchanged from the request.
//! - `github_release`: release-asset metadata (`digest` sha256 +
//!   `browser_download_url`) extracted here; URL discovery itself is the
//!   manager's metadata lookup (same fail-closed shape as `hf`).
//! - `comfyui_node`: pre-staged, declared source/weight roots plus
//!   documented mirror env var NAMES only — pure local manifest
//!   resolution with digest verification. It never calls
//!   `ComfyUI-Manager`, never installs custom node packs, and never
//!   triggers a node-runtime auto-fetch; a missing pre-staged weight is
//!   a refusal, not a fetch.

use std::path::{Path, PathBuf};

use honkbox_api_types::{DownloadProvider, DownloadRequest};
use sha2::{Digest, Sha256};

use super::options::{validate_relative, validate_sha256};
use super::staged_tree::TreeComponent;
use super::state::EnqueueError;

/// One `llama_server` source spec parsed into a typed, provider-neutral
/// shape. Nothing here is ever executed; the mapping target is a download
/// plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LlamaSource {
    /// `-hf <repo>:<quant>` → an `HF` tree plan selecting
    /// `*<quant>.gguf`.
    HfQuant {
        /// `owner/name` repo id (revalidated by the plan pipeline).
        repo: String,
        /// Quantization tag (`Q4_K_M`); becomes an `allow_pattern`.
        quant: String,
    },
    /// `--hf-repo <repo>` + `--hf-file <file>` → the legacy single-file
    /// `HF` plan.
    HfFile {
        /// `owner/name` repo id.
        repo: String,
        /// Repo-relative file path.
        file: String,
    },
    /// `-mu`/`--model-url <url>` → a direct single-URL plan.
    Url {
        /// Absolute http(s) URL (revalidated by the plan pipeline).
        url: String,
    },
}

/// Plausible `owner/name` repo shape (charset only; the plan pipeline
/// re-validates the full rule).
fn plausible_repo(repo: &str) -> bool {
    let plausible = |part: &str| {
        !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    repo.split_once('/').is_some_and(|(owner, name)| {
        plausible(owner) && plausible(name) && !repo.starts_with('.') && repo.len() <= 193
    })
}

/// Parse one `llama_server` source spec. Unknown flags and unsupported
/// source forms (docker refs) are named rejections — parse-fail-closed,
/// never a passthrough.
///
/// # Errors
/// [`EnqueueError::InvalidSource`] for an empty spec;
/// [`EnqueueError::BadSpec`] for any unrecognized flag, dangling value,
/// or the unsupported `-dr`/`--docker-repo` form.
#[allow(clippy::too_many_lines)] // one documented decision branch per arm
pub(super) fn parse_llama_source(spec: &str) -> Result<LlamaSource, EnqueueError> {
    let mut hf_quant: Option<(String, String)> = None;
    let mut hf_repo: Option<String> = None;
    let mut hf_file: Option<String> = None;
    let mut model_url: Option<String> = None;
    let mut tokens = spec.split_whitespace().map(str::to_owned);
    while let Some(token) = tokens.next() {
        // A flag's value is the next token unless it starts with `-`.
        let mut value = || {
            tokens
                .next()
                .filter(|value| !value.starts_with('-'))
                .ok_or_else(|| EnqueueError::BadSpec(format!("flag {token:?} needs a value")))
        };
        match token.as_str() {
            "-hf" => {
                if hf_quant.is_some()
                    || hf_repo.is_some()
                    || hf_file.is_some()
                    || model_url.is_some()
                {
                    return Err(EnqueueError::BadSpec(
                        "conflicting source modes: -hf cannot combine with --hf-repo/--hf-file or --model-url".to_owned(),
                    ));
                }
                let raw = value()?;
                let (repo, quant) = raw
                    .rsplit_once(':')
                    .map(|(repo, quant)| (repo.to_owned(), quant.to_owned()))
                    .unwrap_or((raw.clone(), String::new()));
                if !plausible_repo(&repo)
                    || quant.is_empty()
                    || !quant
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
                {
                    return Err(EnqueueError::BadSpec(format!(
                        "-hf wants owner/name:quant, got {raw:?}"
                    )));
                }
                hf_quant = Some((repo, quant));
            }
            "--hf-repo" => {
                if hf_quant.is_some() || hf_repo.is_some() || model_url.is_some() {
                    return Err(EnqueueError::BadSpec(
                        "conflicting or duplicate --hf-repo".to_owned(),
                    ));
                }
                let repo = value()?;
                if !plausible_repo(&repo) {
                    return Err(EnqueueError::BadSpec(format!(
                        "--hf-repo wants owner/name, got {repo:?}"
                    )));
                }
                hf_repo = Some(repo);
            }
            "--hf-file" => {
                if hf_quant.is_some() || hf_file.is_some() || model_url.is_some() {
                    return Err(EnqueueError::BadSpec(
                        "conflicting or duplicate --hf-file".to_owned(),
                    ));
                }
                let file = value()?;
                if file.is_empty() {
                    return Err(EnqueueError::BadSpec("--hf-file needs a file".to_owned()));
                }
                hf_file = Some(file);
            }
            "-mu" | "--model-url" => {
                if hf_quant.is_some()
                    || hf_repo.is_some()
                    || hf_file.is_some()
                    || model_url.is_some()
                {
                    return Err(EnqueueError::BadSpec(
                        "conflicting or duplicate --model-url".to_owned(),
                    ));
                }
                let url = value()?;
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    return Err(EnqueueError::BadSpec(
                        "--model-url wants an absolute http(s) URL".to_owned(),
                    ));
                }
                model_url = Some(url);
            }
            "-dr" | "--docker-repo" => {
                return Err(EnqueueError::BadSpec(
                    "docker sources are not supported: declare a direct model URL instead"
                        .to_owned(),
                ));
            }
            unknown => {
                return Err(EnqueueError::BadSpec(format!(
                    "unrecognized llama_server source flag {unknown:?}"
                )));
            }
        }
    }
    // Exactly one source mode may survive the loop; the repo/file pair
    // must be complete.
    if hf_repo.is_some() != hf_file.is_some() {
        return Err(EnqueueError::BadSpec(
            "--hf-repo and --hf-file must be supplied together".to_owned(),
        ));
    }
    let set = usize::from(hf_quant.is_some())
        + usize::from(hf_repo.is_some())
        + usize::from(model_url.is_some());
    if set == 0 {
        return Err(EnqueueError::InvalidSource);
    }
    if set > 1 {
        return Err(EnqueueError::BadSpec(
            "conflicting source modes: supply exactly one of -hf, --hf-repo/--hf-file, --model-url"
                .to_owned(),
        ));
    }
    if let Some((repo, quant)) = hf_quant {
        Ok(LlamaSource::HfQuant { repo, quant })
    } else if let (Some(repo), Some(file)) = (hf_repo, hf_file) {
        Ok(LlamaSource::HfFile { repo, file })
    } else {
        // The `set` check above guarantees `model_url` is the survivor.
        Ok(LlamaSource::Url {
            url: model_url.unwrap_or_default(),
        })
    }
}

/// Map a parsed `llama_server` spec onto the provider-neutral request
/// shape the plan pipeline already validates (`hf` or `direct`). The
/// caller's credential/destination/digest/planning options ride along
/// unchanged (the option matrix pre-checked them for `llama_server`);
/// source fields are REPLACED by the parsed spec.
///
/// # Errors
/// [`EnqueueError::InvalidSource`] when no source spec string was
/// supplied (the spec rides the `url` field for this provider);
/// [`EnqueueError::BadSpec`] per [`parse_llama_source`].
pub(super) fn normalize_llama_request(
    mut request: DownloadRequest,
) -> Result<DownloadRequest, EnqueueError> {
    let spec = request.url.clone().ok_or(EnqueueError::InvalidSource)?;
    let source = parse_llama_source(&spec)?;
    request.provider = Some(match source {
        LlamaSource::Url { .. } => DownloadProvider::Direct,
        _ => DownloadProvider::Hf,
    });
    request.url = None;
    request.repo = None;
    request.file = None;
    request.path = None;
    request.allow_patterns = Vec::new();
    request.ignore_patterns = Vec::new();
    match source {
        LlamaSource::HfQuant { repo, quant } => {
            request.repo = Some(repo);
            request.allow_patterns = vec![format!("*{quant}.gguf")];
        }
        LlamaSource::HfFile { repo, file } => {
            request.repo = Some(repo);
            request.file = Some(file);
        }
        LlamaSource::Url { url } => {
            request.url = Some(url);
        }
    }
    Ok(request)
}

/// One weight declared by a pre-staged `comfyui_node` manifest.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
struct ManifestWeight {
    /// Destination-relative path under the declared source root.
    path: String,
    /// sha256 the operator pinned for the pre-staged bytes (64 lowercase
    /// hex); verified, never fetched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}

/// A pre-staged `comfyui_node` manifest: declared source/weight roots and
/// documented mirror env var NAMES. No fetcher, no node runtime.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
struct ComfyManifest {
    /// Declared pre-staged root (relative, confined under the managed
    /// kind dir) the weights already live under.
    #[serde(default)]
    source_root: String,
    /// Weights the plan requires to be present.
    weights: Vec<ManifestWeight>,
    /// Mirror env var NAMES (documented operator mirrors; values are
    /// never read here).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    mirror_env: Vec<String>,
}

/// Is `name` an env var NAME (`[A-Z_][A-Z0-9_]*`)? Names only — the value
/// behind a mirror env var is never read by the adapter.
fn is_env_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    let first_ok = bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_uppercase() || byte == b'_');
    let rest_ok =
        bytes.all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    first_ok && rest_ok
}

/// Stream `path` through SHA-256 (small pre-staged weights; sync is fine
/// inside the caller's prepare step).
fn sha256_of(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|err| err.to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buf).map_err(|err| err.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let mut out = String::with_capacity(64);
    for byte in hasher.finalize() {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

/// Resolved pre-staged manifest: verified components plus the paths the
/// plan records.
#[derive(Debug)]
pub(super) struct PrestagedPlan {
    /// Verified components (digest-checked where the manifest pinned one).
    pub(super) comps: Vec<TreeComponent>,
    /// The manifest file itself (the plan's target/identity anchor).
    pub(super) manifest_path: PathBuf,
}

/// Resolve a `comfyui_node` request's pre-staged manifest: pure local
/// file resolution with digest verification. A missing or digest-
/// mismatched pre-staged weight is a named refusal — never an auto-fetch,
/// a `ComfyUI-Manager` call, or a node-pack install.
///
/// # Errors
/// [`EnqueueError::BadSpec`] for an unreadable/malformed manifest, an
/// escaping path, a mirror NAME that is not an env var NAME, a missing
/// pre-staged weight, or a digest mismatch.
pub(super) fn resolve_prestaged(
    kind_dir: &Path,
    manifest_rel: &str,
) -> Result<PrestagedPlan, EnqueueError> {
    let manifest_path = kind_dir.join(manifest_rel);
    let raw = std::fs::read_to_string(&manifest_path).map_err(|err| {
        EnqueueError::BadSpec(format!(
            "pre-staged manifest unreadable: {manifest_rel}: {err}"
        ))
    })?;
    let manifest: ComfyManifest = serde_json::from_str(&raw)
        .map_err(|err| EnqueueError::BadSpec(format!("pre-staged manifest malformed: {err}")))?;
    let source_rel = if manifest.source_root.is_empty() {
        "."
    } else {
        manifest.source_root.as_str()
    };
    validate_relative(source_rel, "manifest source_root")?;
    let source_root = kind_dir.join(source_rel);
    for name in &manifest.mirror_env {
        if !is_env_name(name) {
            return Err(EnqueueError::BadSpec(format!(
                "mirror env {name:?} is not an env var NAME"
            )));
        }
    }
    let mut comps = Vec::with_capacity(manifest.weights.len());
    for weight in &manifest.weights {
        validate_relative(&weight.path, "manifest weight path")?;
        let expected = validate_sha256(weight.sha256.as_deref())?;
        let path = source_root.join(&weight.path);
        let meta = std::fs::symlink_metadata(&path).map_err(|_| {
            EnqueueError::BadSpec(format!("pre-staged weight missing: {}", weight.path))
        })?;
        if !meta.is_file() {
            return Err(EnqueueError::BadSpec(format!(
                "pre-staged weight missing: {}",
                weight.path
            )));
        }
        if let Some(expected) = &expected {
            let got = sha256_of(&path).map_err(|err| {
                EnqueueError::BadSpec(format!(
                    "pre-staged weight unreadable: {}: {err}",
                    weight.path
                ))
            })?;
            if got != *expected {
                return Err(EnqueueError::BadSpec(format!(
                    "pre-staged weight digest mismatch: {}",
                    weight.path
                )));
            }
        }
        comps.push(TreeComponent {
            rel_path: weight.path.clone(),
            expected_sha256: expected,
            size: Some(meta.len()),
        });
    }
    if comps.is_empty() {
        return Err(EnqueueError::BadSpec(
            "pre-staged manifest declares no weights".to_owned(),
        ));
    }
    Ok(PrestagedPlan {
        comps,
        manifest_path,
    })
}

/// Validate a Poly Haven asset id (`[A-Za-z0-9_-]`, bounded; reused
/// `BadRepo` since it is the repo-shaped source-name rejection).
///
/// # Errors
/// [`EnqueueError::BadRepo`] for an empty, over-long, or off-charset id.
pub(super) fn validate_polyhaven_asset(asset: &str) -> Result<(), EnqueueError> {
    let plausible = !asset.is_empty()
        && asset.len() <= 128
        && asset
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    if plausible {
        Ok(())
    } else {
        Err(EnqueueError::BadRepo(asset.to_owned()))
    }
}

/// Collect every file leaf (`{url, size}`) of a Poly Haven files listing,
/// keyed by the leaf name (the object key at the leaf).
fn polyhaven_leaves(
    value: &serde_json::Value,
    key: &str,
    out: &mut Vec<(String, String, Option<u64>)>,
) {
    let Some(map) = value.as_object() else { return };
    if let Some(url) = map.get("url").and_then(serde_json::Value::as_str) {
        let size = map.get("size").and_then(serde_json::Value::as_u64);
        out.push((key.to_owned(), url.to_owned(), size));
    }
    for (child_key, child) in map {
        if !matches!(child_key.as_str(), "url" | "size" | "md5") {
            polyhaven_leaves(child, child_key, out);
        }
    }
}

/// Pick one file from a Poly Haven files listing by exact name: a leaf
/// whose key equals `wanted` wins; otherwise the first leaf whose URL
/// basename equals `wanted`. Bundle `include` members are leaves too
/// (the walk recurses into every nested object). The published per-file
/// `md5` is deliberately NOT returned: honkbox verifies sha256 only
/// (research §1.5), so a caller `expected_sha256` remains the only
/// enforced digest for this provider.
#[must_use]
pub(super) fn polyhaven_leaf(
    files: &serde_json::Value,
    wanted: &str,
) -> Option<(String, Option<u64>)> {
    let mut leaves = Vec::new();
    polyhaven_leaves(files, "", &mut leaves);
    let leaf = leaves
        .iter()
        .find(|(key, _, _)| key == wanted)
        .or_else(|| {
            leaves
                .iter()
                .find(|(_, url, _)| url.rsplit('/').next() == Some(wanted))
        })?;
    Some((leaf.1.clone(), leaf.2))
}

/// Extract the published LFS digest from one HF tree-API sibling entry:
/// the API reports it as `lfs.sha256` on most repos and `lfs.oid` (the
/// git-lfs object id, a sha256 of the content) on others.
#[must_use]
pub(super) fn hf_lfs_digest(sibling: &serde_json::Value) -> Option<String> {
    sibling
        .pointer("/lfs/sha256")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            sibling
                .pointer("/lfs/oid")
                .and_then(serde_json::Value::as_str)
        })
        .map(str::to_owned)
}

/// Extract the published size (plain or LFS) from one sibling entry.
#[must_use]
pub(super) fn hf_sibling_size(sibling: &serde_json::Value) -> Option<u64> {
    sibling
        .get("size")
        .and_then(serde_json::Value::as_u64)
        .or_else(|| {
            sibling
                .pointer("/lfs/size")
                .and_then(serde_json::Value::as_u64)
        })
}

/// Extract the published sha256 from one `GitHub` release-asset entry:
/// assets uploaded since 2025-03-10 carry `digest: "sha256:<hex>"`.
/// Any other shape (absent, another algorithm, malformed hex) yields
/// `None` — the caller then proceeds unverified under the existing
/// vocabulary, exactly like an `HF` sibling with no LFS metadata.
#[must_use]
pub(super) fn github_asset_digest(asset: &serde_json::Value) -> Option<String> {
    let digest = asset.get("digest")?.as_str()?;
    let hex = digest.strip_prefix("sha256:")?;
    let ok = hex.len() == 64
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    ok.then(|| hex.to_owned())
}
/// Extract the published sha256 from one `ModelScope` repo-files entry:
/// the listing reports `Sha256` per file. Hex case is normalized to
/// lowercase (the listing's casing is not part of its contract); any
/// other shape (absent, non-hex, wrong length) yields `None`.
#[must_use]
pub(super) fn modelscope_file_digest(file: &serde_json::Value) -> Option<String> {
    let hex = file.get("Sha256")?.as_str()?;
    let ok = hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit());
    ok.then(|| hex.to_ascii_lowercase())
}

/// Extract the published size from one `ModelScope` repo-files entry.
#[must_use]
pub(super) fn modelscope_file_size(file: &serde_json::Value) -> Option<u64> {
    file.get("Size").and_then(serde_json::Value::as_u64)
}

/// Extract `(download_url, size)` for one file of a `Zenodo` record:
/// the `files[]` entry whose `key` equals `wanted`; the download link
/// is its `links.self`; `size` is required (a sizeless entry yields
/// `None` and the caller refuses fail-closed). The published per-file
/// `checksum` (`md5:<hex>`) is deliberately NOT returned: honkbox
/// verifies sha256 only (research §1.5), so a caller `expected_sha256`
/// remains the only enforced digest for this provider — the same
/// precedent as `polyhaven_leaf`.
#[must_use]
pub(super) fn zenodo_file_entry(record: &serde_json::Value, wanted: &str) -> Option<(String, u64)> {
    let entry = record
        .get("files")?
        .as_array()?
        .iter()
        .find(|f| f.get("key").and_then(serde_json::Value::as_str) == Some(wanted))?;
    let url = entry.pointer("/links/self")?.as_str()?.to_owned();
    let size = entry.get("size")?.as_u64()?;
    Some((url, size))
}

/// Extract `(download_url, size)` for one ZIP of an `ambientCG` asset
/// listing (`full_json` with `downloadData`): the `zip.downloads[]`
/// entry whose `fileName` equals `wanted` (or whose
/// `fullDownloadPath` ends with `/<wanted>`); `fullDownloadPath` is
/// the URL and `size` is required (number or numeric string;
/// sizeless yields `None` and the caller refuses fail-closed). The
/// API publishes NO digest, so nothing digest-shaped is returned: a
/// caller `expected_sha256` over the ZIP bytes remains the only
/// enforced digest (Zenodo/Poly Haven precedent). Field names are
/// `[INFERENCE]` from the research doc's shape sketch; the loopback
/// fixture pins our accepted shape and a live spike is owed.
#[must_use]
pub(super) fn ambientcg_zip_download(
    listing: &serde_json::Value,
    asset: &str,
    wanted: &str,
) -> Option<(String, u64)> {
    let found = listing.get("foundAssets")?.as_array()?;
    let asset_entry = found
        .iter()
        .find(|entry| entry.get("id").and_then(serde_json::Value::as_str) == Some(asset));
    let asset_entry = if let Some(entry) = asset_entry {
        entry
    } else {
        let first = found.first()?;
        // A listing that names a DIFFERENT asset refuses rather
        // than downloading the wrong asset's ZIP.
        if first
            .get("id")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|id| id != asset)
        {
            return None;
        }
        first
    };
    let downloads = asset_entry
        .pointer("/downloadFolders/default/downloadFiletypeCategories/zip/downloads")?
        .as_array()?;
    let entry = downloads.iter().find(|entry| {
        entry.get("fileName").and_then(serde_json::Value::as_str) == Some(wanted)
            || entry
                .get("fullDownloadPath")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|url| url.rsplit('/').next() == Some(wanted))
    })?;
    let url = entry.get("fullDownloadPath")?.as_str()?.to_owned();
    let size = match entry.get("size")? {
        serde_json::Value::Number(number) => number.as_u64()?,
        serde_json::Value::String(text) => text.trim().parse::<u64>().ok()?,
        _ => return None,
    };
    Some((url, size))
}
/// Minimal glob matcher for `allow_patterns`/`ignore_patterns`: `*`
/// matches any run (including `/`), `?` matches exactly one char.
#[must_use]
pub(super) fn glob_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let (mut pi, mut ti, mut star, mut mark) = (0usize, 0usize, None, 0usize);
    while ti < text.len() {
        if pi < pattern.len() && (pattern[pi] == '?' || pattern[pi] == text[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pattern.len() && pattern[pi] == '*' {
            star = Some(pi);
            pi += 1;
            mark = ti;
        } else if let Some(star) = star {
            pi = star + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == '*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// Filter the repo tree through `allow_patterns`/`ignore_patterns` and
/// map each surviving repo file onto its confined local destination
/// path (`local_dir` mapping). Returns the tree components in repo
/// order; component ORDERING (shared components first) is the prepare
/// gate's concern.
///
/// # Errors
/// [`EnqueueError::BadFileName`] when nothing matches;
/// [`EnqueueError::PathEscape`] when a repo path would escape the
/// destination root.
pub(super) fn filter_tree(
    siblings: Vec<(String, Option<u64>, Option<String>)>,
    allow_patterns: &[String],
    ignore_patterns: &[String],
) -> Result<Vec<TreeComponent>, EnqueueError> {
    let mut tree = Vec::new();
    for (rel, size, sha) in siblings {
        if !allow_patterns.is_empty() && !allow_patterns.iter().any(|p| glob_match(p, &rel)) {
            continue;
        }
        if ignore_patterns.iter().any(|p| glob_match(p, &rel)) {
            continue;
        }
        validate_relative(&rel, "repo path")?;
        tree.push(TreeComponent {
            rel_path: rel,
            expected_sha256: sha,
            size,
        });
    }
    if tree.is_empty() {
        return Err(EnqueueError::BadFileName(
            "no repo file matches the patterns".to_owned(),
        ));
    }
    Ok(tree)
}

#[cfg(test)]
#[path = "adapters/tests.rs"]
mod tests;
