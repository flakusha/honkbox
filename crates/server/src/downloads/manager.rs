use std::collections::HashMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    DownloadAccepted, DownloadDigestSource, DownloadDryRunFile, DownloadDryRunPlan, DownloadKind,
    DownloadProvider, DownloadRefreshOutcome, DownloadRequest, DownloadState, DownloadStatus,
    DownloadVerificationState,
};
use sha2::{Digest, Sha256};
use tokio::sync::{Notify, Semaphore};
use tokio_util::sync::CancellationToken;

use super::adapters;
use super::fetch::run_download;
use super::options::{
    check_url_credentials, strip_query, validate_ambientcg_asset, validate_hf_kind,
    validate_modelscope_revision, validate_options, validate_relative, validate_release_tag,
    validate_revision, validate_sha256, validate_token, validate_token_env, validate_zenodo_record,
};
use super::prepare_gate;
use super::sidecars::remove_sidecars;
use super::staged_tree::{self, StagedPlan, TreeComponent};
use super::state::{
    CancelError, DownloadManager, EnqueueError, Entry, FlightKey, HfKind, Job, MAX_CONCURRENT,
    METADATA_TIMEOUT,
};

/// Resolved `HF` sibling metadata for one file: published digest + size.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SiblingInfo {
    /// sha256 published by the repo API (`lfs.sha256`), when present.
    sha256: Option<String>,
    /// Published size in bytes, when present.
    size: Option<u64>,
}

/// RAII rollback for the synchronous single-flight claim in
/// [`DownloadManager::launch`]: the plan key is claimed before any await so
/// a concurrent identical enqueue can never fall through to a second
/// launch, and this guard removes the claim on every fallible early-return
/// between the claim and the task spawn. Disarmed once the spawned task
/// owns the download (its terminal writers release the key).
struct KeyClaimGuard<'a> {
    in_flight: &'a Mutex<HashMap<FlightKey, String>>,
    key: FlightKey,
    id: String,
    armed: bool,
}

impl KeyClaimGuard<'_> {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for KeyClaimGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut in_flight = self
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if in_flight.get(&self.key).map(String::as_str) == Some(self.id.as_str()) {
            in_flight.remove(&self.key);
        }
    }
}

/// A fully validated, provider-resolved download plan (internal). Built by
/// [`DownloadManager::prepare`]; consumed by [`DownloadManager::launch`].
pub(super) struct Plan {
    /// Metrics label + managed subdir owner.
    pub(super) kind: DownloadKind,
    /// Resolved (active) provider.
    pub(super) provider: DownloadProvider,
    /// `HF` repo namespace (`Model` for every non-`hf` provider).
    pub(super) hf_kind: HfKind,
    /// Full revision pin (absent: mutable default).
    pub(super) revision: Option<String>,
    /// Full fetch URL (queries kept for the fetch only).
    pub(super) fetch_url: String,
    /// Redacted source (query/fragment stripped) for DTOs/sidecars.
    pub(super) state_source: String,
    /// Final FILE path (single) or tree ROOT directory (tree plans).
    pub(super) dest: PathBuf,
    /// Tree components (empty: single-file plan).
    pub(super) tree: Vec<TreeComponent>,
    /// True when the single file must go through the staged plan/commit
    /// boundary (`path`/`destination_root` requests); legacy pulls keep the
    /// `.part` flow byte-for-byte.
    pub(super) staged: bool,
    /// True for pre-staged `comfyui_node` plans: nothing is fetched, the
    /// manifest-resolved weights are verified in place and the download
    /// resolves immediately as `done` + `already_present`.
    pub(super) prestaged: bool,
    /// Expected sha256 enforced for this download.
    pub(super) expected_sha: Option<String>,
    /// Where the enforced digest came from.
    pub(super) digest_source: Option<DownloadDigestSource>,
    /// Expected size when the source publishes one (dry-run detail).
    pub(super) expected_size: Option<u64>,
    /// Tree destination root (`Some` for multi-file plans; staged single
    /// files keep `None` and commit beside their final file).
    pub(super) tree_root: Option<PathBuf>,
    /// NAME of the env var holding the fetch credential.
    pub(super) token_env: Option<String>,
    /// Per-request credential VALUE (memory-only; overrides `token_env`
    /// resolution at fetch time). Never persisted or echoed.
    pub(super) token: Option<String>,
    /// Resume policy from the request.
    pub(super) resume: Option<bool>,
    /// Single-flight identity.
    pub(super) key: FlightKey,
}

impl DownloadManager {
    /// Build a supervisor; `models_root` is the managed `<data_dir>/models`
    /// directory (`None` refuses starts). Fails only if the HTTP client
    /// cannot be constructed (TLS backend init).
    pub fn new(models_root: Option<PathBuf>) -> Result<Self, String> {
        // Direct connections only: no ambient proxy env (local-first box;
        // keeps tests hermetic against an ambient `HTTP_PROXY`).
        let client = reqwest::Client::builder()
            .user_agent(concat!("honkbox/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(Duration::from_secs(30))
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| format!("download HTTP client: {err}"))?;
        Ok(Self {
            entries: Mutex::new(HashMap::new()),
            in_flight: Mutex::new(HashMap::new()),
            dest_claims: Mutex::new(std::collections::HashSet::new()),
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT)),
            client,
            models_root,
            rescan: Arc::new(Notify::new()),
            default_hf_token_env: None,
            default_civitai_token_env: None,
            default_github_token_env: None,
            default_modelscope_token_env: None,
            default_zenodo_token_env: None,
            #[cfg(test)]
            allow_non_public_hosts: false,
            #[cfg(test)]
            hf_fixture_base: None,
            #[cfg(test)]
            polyhaven_fixture_base: None,
            #[cfg(test)]
            github_fixture_base: None,
            #[cfg(test)]
            modelscope_fixture_base: None,
            #[cfg(test)]
            zenodo_fixture_base: None,
            #[cfg(test)]
            ambientcg_fixture_base: None,
        })
    }

    /// Configure default provider token env-var NAMES (from `[downloads]` config).
    /// Values are never stored; only env-var names.
    #[allow(dead_code)] // used by bin wiring; unused in some test targets
    pub fn with_download_defaults(
        mut self,
        hf_token_env: Option<String>,
        civitai_token_env: Option<String>,
        github_token_env: Option<String>,
        modelscope_token_env: Option<String>,
        zenodo_token_env: Option<String>,
    ) -> Self {
        self.default_hf_token_env = hf_token_env;
        self.default_civitai_token_env = civitai_token_env;
        self.default_github_token_env = github_token_env;
        self.default_modelscope_token_env = modelscope_token_env;
        self.default_zenodo_token_env = zenodo_token_env;
        self
    }

    /// Pick the configured default token env-var NAME for a request that omitted
    /// `token_env`. HF uses the HF default; direct Civitai URLs use the Civitai
    /// default. No other case gets a default.
    fn default_token_env(&self, provider: DownloadProvider, url: Option<&str>) -> Option<&str> {
        match provider {
            DownloadProvider::Hf => self.default_hf_token_env.as_deref(),
            DownloadProvider::Direct | DownloadProvider::LlamaServer => {
                if is_civitai_url(url) {
                    self.default_civitai_token_env.as_deref()
                } else {
                    None
                }
            }
            DownloadProvider::Polyhaven
            | DownloadProvider::ComfyuiNode
            | DownloadProvider::AmbientCg => None,
            DownloadProvider::GithubRelease => self.default_github_token_env.as_deref(),
            DownloadProvider::ModelScope => self.default_modelscope_token_env.as_deref(),
            DownloadProvider::Zenodo => self.default_zenodo_token_env.as_deref(),
        }
    }

    /// Test-only manager that trusts loopback fixtures. The field it sets is
    /// `cfg(test)`, so this escape hatch cannot exist in the shipped binary.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn new_for_fixture(models_root: Option<PathBuf>) -> Result<Self, String> {
        let mut manager = Self::new(models_root)?;
        manager.allow_non_public_hosts = true;
        Ok(manager)
    }

    /// Test-only override for the `HF` metadata/resolve bases (a local
    /// `TcpListener` fixture base); absent from the shipped binary.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_hf_fixture_base(&mut self, base: Option<String>) {
        self.hf_fixture_base = base;
    }

    /// Test-only override for the `PolyHaven` files API base (a local
    /// `TcpListener` fixture base); absent from the shipped binary.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_polyhaven_fixture_base(&mut self, base: Option<String>) {
        self.polyhaven_fixture_base = base;
    }

    /// `cfg(test)` only: point the `GitHub` REST base at a local fixture.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_github_fixture_base(&mut self, base: Option<String>) {
        self.github_fixture_base = base;
    }

    /// `cfg(test)` only: point the `ModelScope` host root at a local fixture.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_modelscope_fixture_base(&mut self, base: Option<String>) {
        self.modelscope_fixture_base = base;
    }

    /// `cfg(test)` only: point the `Zenodo` REST base at a local fixture.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_zenodo_fixture_base(&mut self, base: Option<String>) {
        self.zenodo_fixture_base = base;
    }

    /// `cfg(test)` only: point the `ambientCG` API base at a local fixture.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_ambientcg_fixture_base(&mut self, base: Option<String>) {
        self.ambientcg_fixture_base = base;
    }

    /// The rescan signal, fired after every committed file; wire it to the
    /// registry refresh loop so completed downloads appear in
    /// `GET /v1/models` with their normal slug.
    pub fn rescan_signal(&self) -> Arc<Notify> {
        Arc::clone(&self.rescan)
    }

    /// SSRF guard: reject URLs that could reach a non-public network before
    /// any request is made. Literal IPs are classified directly; DNS names are
    /// resolved with tokio and every answer must be public. Resolution errors
    /// and empty answers are refusals — validation never falls open.
    async fn validate_source_url(url: &str) -> Result<(), EnqueueError> {
        Self::validate_url(url, false).await
    }

    /// Shared SSRF guard for enqueue and one-hop redirect resolution: reject
    /// URLs that could reach a non-public network before any request is
    /// made. `allow_loopback` is the fixture-only relaxation (never true in
    /// the shipped binary).
    pub(super) async fn validate_url(url: &str, allow_loopback: bool) -> Result<(), EnqueueError> {
        let parsed = reqwest::Url::parse(url).map_err(|_| EnqueueError::UnsafeUrl)?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(EnqueueError::UnsafeUrl);
        }
        let accepted =
            |ip: IpAddr| Self::is_public_address(ip) || (allow_loopback && ip.is_loopback());
        let host = parsed.host_str().ok_or(EnqueueError::UnsafeUrl)?;
        if parsed.domain().is_some() {
            // ponytail: DNS rebinding ceiling; pin resolved IP + Host header if adversarial DNS matters.
            let port = parsed.port_or_known_default().unwrap_or(443);
            let addresses: Vec<_> = tokio::net::lookup_host((host, port))
                .await
                .map_err(|_| EnqueueError::UnsafeUrl)?
                .collect();
            if addresses.is_empty() || addresses.iter().any(|socket| !accepted(socket.ip())) {
                return Err(EnqueueError::UnsafeUrl);
            }
        } else {
            // IPv6 literals arrive bracketed from `host_str`.
            let ip: IpAddr = host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse()
                .map_err(|_| EnqueueError::UnsafeUrl)?;
            if !accepted(ip) {
                return Err(EnqueueError::UnsafeUrl);
            }
        }
        Ok(())
    }

    /// True only for globally-routable addresses. Covers loopback, RFC1918
    /// private, link-local (incl. 169.254.169.254 metadata), CGNAT 100.64/10
    /// (incl. Alibaba metadata 100.100.100.200), IPv6 ULA (incl. `fd00:ec2::254`
    /// IMDS), IPv6 link-local, and other special-use ranges.
    fn is_public_address(ip: IpAddr) -> bool {
        match ip {
            IpAddr::V4(v4) => {
                let [first, second, ..] = v4.octets();
                !v4.is_unspecified()
                    && !v4.is_loopback()
                    && !v4.is_private()
                    && !v4.is_link_local()
                    && !v4.is_multicast()
                    && !v4.is_broadcast()
                    && !v4.is_documentation()
                    && !(first == 100 && (64..=127).contains(&second))
            }
            IpAddr::V6(v6) => {
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    Self::is_public_address(IpAddr::V4(mapped))
                } else {
                    let segments = v6.segments();
                    !(v6.is_unspecified()
                        || v6.is_loopback()
                        || v6.is_multicast()
                        || v6.is_unicast_link_local()
                        || v6.is_unique_local()
                        || (segments[0] == 0x2001 && segments[1] == 0x0db8))
                }
            }
        }
    }

    /// Accept a download request: run the option contract (provider
    /// matrix, revision/digest/path/credential validation), resolve the
    /// plan under the managed root, verify pre-existing targets, then
    /// launch (or join an identical in-flight twin). `dry_run` requests
    /// resolve through [`DownloadManager::dry_run`] instead.
    pub async fn enqueue(
        self: &Arc<Self>,
        request: DownloadRequest,
    ) -> Result<DownloadAccepted, EnqueueError> {
        let plan = self.prepare(request).await?;
        self.launch(plan).await
    }

    /// Dry-run planning: everything `enqueue` resolves — provider, source,
    /// revision, file list, sizes, expected digests — without touching disk
    /// or creating a download id. Option refusals surface as the same
    /// `EnqueueError` rejections an enqueue would produce.
    pub async fn dry_run(
        self: &Arc<Self>,
        request: DownloadRequest,
    ) -> Result<DownloadDryRunPlan, EnqueueError> {
        let (_, plan) = self.plan_and_dry_run(request).await?;
        Ok(plan)
    }

    /// Resolve the internal validated [`Plan`] together with its public
    /// [`DownloadDryRunPlan`]. Used by [`DownloadManager::dry_run`], so every
    /// aggregate planner built on dry-run shares one per-item planning path.
    pub(super) async fn plan_and_dry_run(
        self: &Arc<Self>,
        request: DownloadRequest,
    ) -> Result<(Plan, DownloadDryRunPlan), EnqueueError> {
        let plan = self.prepare(request).await?;
        let dry = dry_run_plan(&plan);
        Ok((plan, dry))
    }

    /// Post-completion registry refresh reporting: every `done` entry whose
    /// refresh is still `queued` lands on `succeeded`/`failed`. A failed
    /// refresh NEVER touches the committed file (metadata only).
    pub fn mark_refresh(&self, outcome: &Result<(), String>) {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for entry in entries.values() {
            let mut guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.state == DownloadStatus::Done
                && guard.refresh_outcome == DownloadRefreshOutcome::Queued
            {
                match outcome {
                    Ok(()) => guard.refresh_outcome = DownloadRefreshOutcome::Succeeded,
                    Err(err) => {
                        guard.refresh_outcome = DownloadRefreshOutcome::Failed;
                        guard.refresh_error = Some(err.clone());
                    }
                }
            }
        }
    }

    /// Test-only override for the `token_env` lookup (integration tests
    /// cannot mutate the process environment under `forbid(unsafe_code)`).
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn set_token_env_override(name: &str, value: Option<&str>) {
        let mut slot = super::state::TOKEN_ENV_OVERRIDES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let map = slot.get_or_insert_with(Default::default);
        match value {
            Some(value) => {
                map.insert(name.to_owned(), value.to_owned());
            }
            None => {
                map.remove(name);
            }
        }
    }

    /// Test hook: enqueue a direct URL with an injected checksum (no HF API
    /// in tests; the integration suite compiles this module under
    /// `cfg(test)`). Unused inside the bin's own test build — only the
    /// integration suite calls it.
    #[cfg(test)]
    #[allow(dead_code)]
    pub async fn enqueue_with_sha(
        self: &Arc<Self>,
        kind: DownloadKind,
        url: String,
        expected_sha: Option<String>,
    ) -> Result<DownloadAccepted, EnqueueError> {
        let name = Self::url_file_name(&url)?;
        let request = DownloadRequest {
            hf_kind: None,
            repo: None,
            file: None,
            url: Some(url.clone()),
            kind,
            provider: None,
            revision: None,
            path: None,
            allow_patterns: Vec::new(),
            ignore_patterns: Vec::new(),
            destination_root: None,
            token_env: None,
            token: None,
            expected_sha256: expected_sha,
            dry_run: None,
            resume: None,
            profile: None,
        };
        let mut plan = self.prepare(request).await?;
        // The caller's URL/`name` resolution outranks the helper's: keep
        // the exact target the test expects (identical here, but explicit).
        plan.dest = self.target_dir(kind)?.join(name);
        plan.key.destination = plan.dest.display().to_string();
        self.launch(plan).await
    }

    /// Validate the request against the option contract and resolve it to
    /// a concrete plan. Disk-neutral: the only IO is the read-only HF
    /// metadata lookup and SSRF DNS resolution.
    #[allow(clippy::too_many_lines)] // one linear validate → resolve pipeline
    async fn prepare(&self, request: DownloadRequest) -> Result<Plan, EnqueueError> {
        // Server misconfiguration outranks caller-payload checks (500 first).
        if self.models_root.is_none() {
            return Err(EnqueueError::NoModelsRoot);
        }
        let inferred = if request.repo.is_some() {
            DownloadProvider::Hf
        } else {
            DownloadProvider::Direct
        };
        let provider = request.provider.unwrap_or(inferred);
        validate_options(&request, provider)?;
        // Adapter providers resolve to provider-neutral requests before
        // the plan pipeline runs: `llama_server` parses its source spec
        // into an `hf`/`direct` request; `comfyui_node` is resolved into
        // a pre-staged plan further down (it never fetches).
        let request = if provider == DownloadProvider::LlamaServer {
            adapters::normalize_llama_request(request)?
        } else {
            request
        };
        let provider = request.provider.unwrap_or(inferred);
        // `github_release` reads `revision` as a release tag and
        // `modelscope` as a branch/tag/commit name; every other
        // provider keeps the HF full-commit-SHA rule.
        let revision = if provider == DownloadProvider::GithubRelease {
            validate_release_tag(request.revision.as_deref())?
        } else if provider == DownloadProvider::ModelScope {
            validate_modelscope_revision(request.revision.as_deref())?
        } else {
            validate_revision(request.revision.as_deref())?
        };
        let mut expected = validate_sha256(request.expected_sha256.as_deref())?;
        let token_env = validate_token_env(
            request
                .token_env
                .as_deref()
                .or_else(|| self.default_token_env(provider, request.url.as_deref())),
        )?;
        let token = validate_token(request.token.as_deref())?;
        // `hf_kind` support per provider was already refused by name in
        // `validate_options`; the value set is closed here (payload-free).
        let hf_kind = validate_hf_kind(request.hf_kind.as_deref())?;
        if let Some(root) = request.destination_root.as_deref() {
            validate_relative(root, "destination_root")?;
        }
        let kind = request.kind;
        let kind_dir = self.target_dir(kind)?;
        let dest_root = match request.destination_root.as_deref() {
            Some(root) => kind_dir.join(root),
            None => kind_dir.clone(),
        };
        let mut digest_source = if expected.is_some() {
            Some(DownloadDigestSource::Request)
        } else {
            None
        };
        let mut expected_size = None;

        // Pre-staged `comfyui_node` plan: the manifest declares weights
        // that MUST already exist (verified locally, digests enforced);
        // nothing is fetched and no node runtime is ever touched.
        if provider == DownloadProvider::ComfyuiNode {
            let manifest_rel = request.path.as_deref().ok_or(EnqueueError::InvalidSource)?;
            // Fail closed: a pre-staged plan has exactly one source — the
            // manifest. Any fetch-shaped source is a refusal, never a fetch.
            if request.repo.is_some() || request.file.is_some() || request.url.is_some() {
                return Err(EnqueueError::InvalidSource);
            }
            let prestaged_dir = kind_dir.clone();
            let prestaged_rel = manifest_rel.to_owned();
            let prestaged = tokio::task::spawn_blocking(move || {
                adapters::resolve_prestaged(&prestaged_dir, &prestaged_rel)
            })
            .await
            .map_err(|err| EnqueueError::Metadata(err.to_string()))??;
            expected_size = Some(
                prestaged
                    .comps
                    .iter()
                    .map(|comp| comp.size.unwrap_or(0))
                    .sum(),
            );
            let source = manifest_rel.to_owned();
            let key = FlightKey {
                provider,
                source: source.clone(),
                revision: revision.clone(),
                destination: prestaged.manifest_path.display().to_string(),
                expected_sha: None,
            };
            return Ok(Plan {
                kind,
                provider,
                hf_kind,
                revision,
                fetch_url: String::new(),
                state_source: source,
                dest: prestaged.manifest_path,
                tree: prestaged.comps,
                tree_root: None,
                staged: false,
                prestaged: true,
                expected_sha: None,
                digest_source: None,
                expected_size,
                token_env,
                token,
                resume: request.resume,
                key,
            });
        }

        // Source resolution. Tree plans (patterns present) fetch many files
        // into a staged tree; everything else is a single file.
        let (fetch_url, state_source, dest, tree, tree_root, staged) = if !request
            .allow_patterns
            .is_empty()
            || !request.ignore_patterns.is_empty()
        {
            if request.file.is_some() || request.path.is_some() {
                return Err(EnqueueError::ConflictingFiles);
            }
            if request.expected_sha256.is_some() {
                return Err(EnqueueError::UnsupportedOption {
                    option: "expected_sha256",
                    provider,
                });
            }
            let repo = request.repo.as_deref().ok_or(EnqueueError::InvalidSource)?;
            Self::validate_repo(repo)?;
            let siblings = self
                .hf_tree_siblings(repo, revision.as_deref(), hf_kind)
                .await?;
            let mut tree =
                adapters::filter_tree(siblings, &request.allow_patterns, &request.ignore_patterns)?;
            // Shared components (tokenizer/vae/text_encoder/mmproj/
            // config) fetch BEFORE the primary weight file so an
            // interrupted pull keeps the small shared pieces.
            prepare_gate::order_components_first(&mut tree);
            let source = format!("{}/{repo}", self.hf_resolve_base_for(hf_kind));
            (
                source.clone(),
                source,
                dest_root.clone(),
                tree,
                Some(dest_root),
                true,
            )
        } else {
            let (repo_path, local) = match provider {
                DownloadProvider::Hf => {
                    let repo = request.repo.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    Self::validate_repo(repo)?;
                    if let Some(file) = request.file.as_deref() {
                        // Empty or `?`/`#`-carrying names are unusable:
                        // `?`/`#` would split the resolve URL (HF file
                        // names never contain them); reject instead of
                        // mangling the source.
                        if file.is_empty() || file.contains(['?', '#']) {
                            return Err(EnqueueError::BadFileName(file.to_owned()));
                        }
                        let local = file.rsplit('/').next().unwrap_or(file).to_owned();
                        // The local name is one path segment: `..`/`.` would
                        // aim the destination outside (or at) the kind dir
                        // itself (same guard as the ModelScope arm).
                        if local.is_empty() || local == "." || local == ".." {
                            return Err(EnqueueError::BadFileName(file.to_owned()));
                        }
                        (file.to_owned(), local)
                    } else if let Some(path) = request.path.as_deref() {
                        validate_relative(path, "path")?;
                        (path.to_owned(), path.to_owned())
                    } else {
                        return Err(EnqueueError::InvalidSource);
                    }
                }
                DownloadProvider::Direct => {
                    let url = request.url.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    // Credential-bearing URLs are refused before any
                    // request can carry them (userinfo/fragment/params).
                    check_url_credentials(url)?;
                    (String::new(), Self::url_file_name(url)?)
                }
                DownloadProvider::Polyhaven => {
                    // `path` IS the exact file name to select from the
                    // asset listing; directories are not selectable.
                    let wanted = request.path.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    validate_relative(wanted, "path")?;
                    if wanted.contains('/') || wanted.contains('\\') {
                        return Err(EnqueueError::BadFileName(wanted.to_owned()));
                    }
                    (String::new(), wanted.to_owned())
                }
                DownloadProvider::GithubRelease => {
                    let repo = request.repo.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    Self::validate_repo(repo)?;
                    // Asset names are flat (no path separators); `path`
                    // is refused by the option matrix for this provider.
                    let file = request.file.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    if file.is_empty()
                        || file.contains(['/', '\\', '?', '#'])
                        || file.chars().any(char::is_control)
                    {
                        return Err(EnqueueError::BadFileName(file.to_owned()));
                    }
                    (file.to_owned(), file.to_owned())
                }
                DownloadProvider::ModelScope => {
                    let repo = request.repo.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    Self::validate_repo(repo)?;
                    // `file` IS the repo path (subdirectories allowed,
                    // like HF); the local name is its last segment. The
                    // metadata listing must publish this exact path or
                    // the plan refuses (fail-closed).
                    let file = request.file.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    if file.is_empty() || file.contains(['?', '#', '\\']) {
                        return Err(EnqueueError::BadFileName(file.to_owned()));
                    }
                    let local = file.rsplit('/').next().unwrap_or(file).to_owned();
                    if local.is_empty() || local == "." || local == ".." {
                        return Err(EnqueueError::BadFileName(file.to_owned()));
                    }
                    (file.to_owned(), local)
                }
                DownloadProvider::Zenodo => {
                    // `repo` IS the numeric record id or DOI (validated
                    // to the bare record id here; the metadata lookup
                    // uses it verbatim). `file` is the flat record file
                    // key (no path separators, like a release asset).
                    let record = validate_zenodo_record(request.repo.as_deref())?;
                    let file = request.file.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    if file.is_empty()
                        || file.contains(['/', '\\', '?', '#'])
                        || file.chars().any(char::is_control)
                    {
                        return Err(EnqueueError::BadFileName(file.to_owned()));
                    }
                    (record, file.to_owned())
                }
                DownloadProvider::AmbientCg => {
                    // `repo` IS the asset id (validated to a single
                    // path-safe token); `file` is the exact ZIP file
                    // name from the asset listing (flat, like a Zenodo
                    // file key). The ZIP lands in staging for verified
                    // extraction under `models/asset/<asset-id>/`.
                    let asset = validate_ambientcg_asset(request.repo.as_deref())?;
                    let file = request.file.as_deref().ok_or(EnqueueError::InvalidSource)?;
                    if file.is_empty()
                        || file.contains(['/', '\\', '?', '#'])
                        || file.chars().any(char::is_control)
                    {
                        return Err(EnqueueError::BadFileName(file.to_owned()));
                    }
                    (asset.clone(), format!("{asset}/{file}"))
                }
                // Adapter providers never reach this arm: `llama_server`
                // was normalized to `hf`/`direct` above and `comfyui_node`
                // resolved into its pre-staged plan earlier.
                DownloadProvider::ComfyuiNode | DownloadProvider::LlamaServer => {
                    return Err(EnqueueError::InvalidSource);
                }
            };
            let (fetch_url, state_source) = if provider == DownloadProvider::Hf {
                let repo = request.repo.as_deref().unwrap_or_default();
                let rev = revision.as_deref().unwrap_or("main");
                let url = format!(
                    "{}/{repo}/resolve/{rev}/{repo_path}",
                    self.hf_resolve_base_for(hf_kind)
                );
                // Source-published digest must agree with a
                // caller-supplied one, and fills the gap otherwise.
                // Credential for this metadata call, in precedence order:
                // per-request VALUE, else the env value behind the
                // `token_env` NAME. Neither is stored anywhere.
                let token_val = token.clone().or_else(|| {
                    token_env
                        .as_deref()
                        .and_then(super::state::resolve_token_env)
                });
                let info = hf_sibling_info(
                    &self.client,
                    &self.hf_api_base_for(hf_kind),
                    repo,
                    revision.as_deref(),
                    &repo_path,
                    token_val.as_deref(),
                )
                .await?;
                if let Some(published) = info.as_ref().and_then(|i| i.sha256.clone()) {
                    match &expected {
                        Some(want) if *want != published => {
                            return Err(EnqueueError::Sha256Mismatch);
                        }
                        Some(_) => {
                            digest_source = Some(DownloadDigestSource::Both);
                        }
                        None => {
                            expected = Some(published);
                            digest_source = Some(DownloadDigestSource::HfLfs);
                        }
                    }
                }
                expected_size = info.and_then(|i| i.size);
                let redacted = strip_query(&url);
                (url, redacted)
            } else if provider == DownloadProvider::Polyhaven {
                // Asset id rides `url`; the listing resolves the exact
                // file (`path`, validated above) to its CDN URL. No
                // credential exists for this provider (`token_env`
                // refused in the option matrix); the shared client UA
                // carries the ToS attribution (research section 2.4).
                let asset = request.url.as_deref().unwrap_or_default();
                adapters::validate_polyhaven_asset(asset)?;
                let wanted = request.path.as_deref().unwrap_or_default();
                let (url, size) =
                    polyhaven_file_info(&self.client, &self.polyhaven_api_base(), asset, wanted)
                        .await?;
                expected_size = size;
                let redacted = strip_query(&url);
                (url, redacted)
            } else if provider == DownloadProvider::GithubRelease {
                let repo = request.repo.as_deref().unwrap_or_default();
                // Credential for this metadata call, in precedence order:
                // per-request VALUE, else the env value behind the
                // `token_env` NAME. Neither is stored anywhere (the NAME
                // rides the plan; the value rides this call + the fetch).
                let token_val = token.clone().or_else(|| {
                    token_env
                        .as_deref()
                        .and_then(super::state::resolve_token_env)
                });
                let (info, url) = github_asset_info(
                    &self.client,
                    &self.github_api_base(),
                    repo,
                    revision.as_deref(),
                    &repo_path,
                    token_val,
                )
                .await?;
                check_url_credentials(&url)?;
                if let Some(published) = info.sha256.clone() {
                    match &expected {
                        Some(want) if *want != published => {
                            return Err(EnqueueError::Sha256Mismatch);
                        }
                        Some(_) => {
                            digest_source = Some(DownloadDigestSource::Both);
                        }
                        None => {
                            expected = Some(published);
                            digest_source = Some(DownloadDigestSource::GithubRelease);
                        }
                    }
                }
                expected_size = info.size;
                let redacted = strip_query(&url);
                (url, redacted)
            } else if provider == DownloadProvider::ModelScope {
                let repo = request.repo.as_deref().unwrap_or_default();
                // Same credential precedence as `github_release`:
                // per-request VALUE, else the env value behind the
                // `token_env` NAME; neither is stored anywhere.
                let token_val = token.clone().or_else(|| {
                    token_env
                        .as_deref()
                        .and_then(super::state::resolve_token_env)
                });
                let (info, url) = modelscope_file_info(
                    &self.client,
                    &self.modelscope_base(),
                    repo,
                    revision.as_deref(),
                    &repo_path,
                    token_val,
                )
                .await?;
                check_url_credentials(&url)?;
                if let Some(published) = info.sha256.clone() {
                    match &expected {
                        Some(want) if *want != published => {
                            return Err(EnqueueError::Sha256Mismatch);
                        }
                        Some(_) => {
                            digest_source = Some(DownloadDigestSource::Both);
                        }
                        None => {
                            expected = Some(published);
                            digest_source = Some(DownloadDigestSource::ModelScope);
                        }
                    }
                }
                expected_size = info.size;
                let redacted = strip_query(&url);
                (url, redacted)
            } else if provider == DownloadProvider::Zenodo {
                // Same credential precedence as `github_release`:
                // per-request VALUE, else the env value behind the
                // `token_env` NAME; neither is stored anywhere. No
                // source digest is enforced (records publish md5
                // only, below the sha256 vocabulary — Poly Haven
                // precedent); a caller `expected_sha256` still applies
                // via `expected`/`digest_source` above.
                let token_val = token.clone().or_else(|| {
                    token_env
                        .as_deref()
                        .and_then(super::state::resolve_token_env)
                });
                let (info, url) = zenodo_file_info(
                    &self.client,
                    &self.zenodo_base(),
                    &repo_path,
                    &local,
                    token_val,
                )
                .await?;
                check_url_credentials(&url)?;
                expected_size = info.size;
                let redacted = strip_query(&url);
                (url, redacted)
            } else if provider == DownloadProvider::AmbientCg {
                // Anonymous public API: no credential exists for this
                // provider (`token`/`token_env` refused in the option
                // matrix). No source digest is enforced (the API
                // publishes none); the listing size IS enforced and a
                // caller `expected_sha256` over the ZIP bytes still
                // applies via `expected`/`digest_source` above. The
                // plan is always staged so the ZIP is verified before
                // extraction (see `staged` below).
                let (info, url) =
                    ambientcg_file_info(&self.client, &self.ambientcg_base(), &repo_path, &local)
                        .await?;
                check_url_credentials(&url)?;
                expected_size = info.size;
                let redacted = strip_query(&url);
                (url, redacted)
            } else {
                let url = request.url.clone().unwrap_or_default();
                let redacted = strip_query(&url);
                (url, redacted)
            };
            // `ambient_cg` is always staged: the ZIP must pass the
            // digest/size check inside staging before extraction. Only the
            // HF single-file plan resolves per-component URLs from a repo
            // root, so only it stages just for a `destination_root`; for
            // every other provider that would rebuild the fetch URL from
            // the repo root and send the provider credential elsewhere.
            let staged = request.path.is_some()
                || provider == DownloadProvider::AmbientCg
                || (request.destination_root.is_some() && provider == DownloadProvider::Hf);
            let dest = dest_root.join(&local);
            (fetch_url, state_source, dest, Vec::new(), None, staged)
        };

        // Reject unsafe destinations before any request carries this URL
        // (tree components all resolve to the fixed HF host, which needs no
        // SSRF screening).
        let validate = {
            #[cfg(test)]
            {
                !self.allow_non_public_hosts
            }
            #[cfg(not(test))]
            {
                true
            }
        };
        if validate && tree_root.is_none() {
            Self::validate_source_url(&fetch_url).await?;
        }
        let key = FlightKey {
            provider,
            source: state_source.clone(),
            revision: revision.clone(),
            destination: dest.display().to_string(),
            expected_sha: expected.clone(),
        };
        Ok(Plan {
            kind,
            provider,
            hf_kind,
            revision,
            fetch_url,
            state_source,
            dest,
            tree,
            tree_root,
            staged,
            prestaged: false,
            expected_sha: expected,
            digest_source,
            expected_size,
            token_env,
            token,
            resume: request.resume,
            key,
        })
    }

    /// Launch a validated plan: resume policy, pre-existing target
    /// verification, single-flight join, then the spawned task (legacy
    /// `.part` flow or staged plan/commit boundary).
    #[allow(clippy::too_many_lines)] // one linear resume → verify → launch pipeline
    async fn launch(self: &Arc<Self>, plan: Plan) -> Result<DownloadAccepted, EnqueueError> {
        let id = format!("dl_{}", ulid::Ulid::new());
        // Single-flight: join only an IDENTICAL plan (identity includes
        // provider, source, revision, destination and expected digest).
        // The key is CLAIMED here — synchronously, before any await — so a
        // concurrent identical enqueue can never slip past this check and
        // discard this launch's staging dir mid-setup (a `resume != true`
        // relaunch discards staging). `guard` rolls the claim back on every
        // early-return below and is disarmed once the task owns the
        // download.
        let guard = loop {
            // Check + claim under ONE lock scope: on a multi-thread runtime
            // a gap between the two acquisitions would let two threads both
            // observe `None` and both insert (the race this loop closes).
            let claimed = {
                let mut in_flight = self
                    .in_flight
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                match in_flight.get(&plan.key) {
                    None => {
                        in_flight.insert(plan.key.clone(), id.clone());
                        None
                    }
                    Some(owner) => Some(owner.clone()),
                }
            };
            let Some(owner) = claimed else {
                break KeyClaimGuard {
                    in_flight: &self.in_flight,
                    key: plan.key.clone(),
                    id: id.clone(),
                    armed: true,
                };
            };
            // The owner's entry is inserted later in its own launch;
            // bounded-wait for it before deciding join vs takeover.
            let Some(entry) = self.wait_join_entry(&plan.key, &owner).await else {
                // Owner vanished (or stalled past the bound) without an
                // entry: reclaim its stale key so this loop terminates.
                let mut in_flight = self
                    .in_flight
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if in_flight.get(&plan.key).map(String::as_str) == Some(owner.as_str()) {
                    in_flight.remove(&plan.key);
                }
                drop(in_flight);
                continue;
            };
            {
                let guard = entry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if !guard.is_terminal() {
                    let state = guard.state;
                    drop(guard);
                    return Ok(DownloadAccepted {
                        id: owner,
                        state,
                        profile: None,
                        downloads: Vec::new(),
                    });
                }
            }
            // Terminal owner: drop its stale claim and take over (loop back
            // to the synchronous claim; a live newer twin joins instead).
            let mut in_flight = self
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if in_flight.get(&plan.key).map(String::as_str) == Some(owner.as_str()) {
                in_flight.remove(&plan.key);
            }
        };
        // Pre-staged plans never fetch: the manifest-resolved weights
        // were verified during prepare, so the download resolves as an
        // already-present done entry without touching the fetcher.
        if plan.prestaged {
            let verified = plan.tree.iter().all(|comp| comp.expected_sha256.is_some());
            return Ok(self.insert_present(
                &plan,
                Some("pre-staged manifest satisfied"),
                if verified {
                    DownloadVerificationState::Verified
                } else {
                    DownloadVerificationState::NotRequested
                },
            ));
        }
        // `resume: false` discards stale staging before anything else.
        if plan.resume == Some(false) {
            if plan.tree_root.is_none() {
                remove_sidecars(&plan.dest).await;
            }
            staged_tree::discard(&staged_tree::staging_dir(
                plan.tree_root.as_ref().unwrap_or(&plan.dest),
                &plan.key,
            ));
        }
        // `ambient_cg` never takes the already-present shortcut: its
        // dest is the ZIP, and a pre-existing ZIP proves nothing about
        // the extracted tree — the staged verify+extract+commit runs.
        if plan.tree_root.is_none()
            && plan.provider != DownloadProvider::AmbientCg
            && plan.dest.is_file()
        {
            return self.claim_existing(plan).await;
        }
        let mut fetch_list = Vec::new();
        if let Some(root) = &plan.tree_root {
            for comp in &plan.tree {
                let final_path = root.join(&comp.rel_path);
                let present = final_path
                    .symlink_metadata()
                    .is_ok_and(|meta| meta.is_file());
                if !present {
                    fetch_list.push(comp.clone());
                    continue;
                }
                // An existing component is verified against its requested
                // digest or the plan is refused — never claimed blindly.
                if let Some(expected) = &comp.expected_sha256 {
                    let got = self.hash_existing(&final_path).await?;
                    if got.as_deref() != Some(expected.as_str()) {
                        return Err(EnqueueError::TargetConflict(comp.rel_path.clone()));
                    }
                }
            }
            // Join components another tree plan is already fetching (same
            // repo source/revision/digest) instead of duplicating bytes;
            // committed twins drop out of the fetch list.
            prepare_gate::join_shared_components(
                self,
                &plan.key,
                plan.tree_root.as_deref(),
                &mut fetch_list,
            )
            .await?;
        }
        let staging = if plan.tree_root.is_some() || plan.staged {
            let base = plan.tree_root.as_ref().unwrap_or(&plan.dest);
            let dir = staged_tree::staging_dir(base, &plan.key);
            let staged_plan = StagedPlan {
                source: plan.state_source.clone(),
                revision: plan.revision.clone(),
                destination: plan.key.destination.clone(),
                expected_sha256: plan.expected_sha.clone(),
            };
            if plan.resume == Some(true) && staged_tree::plan_matches(&dir, &staged_plan) {
                // Reuse: source/revision/destination/expected digest all
                // match the persisted plan identity.
            } else {
                staged_tree::discard(&dir);
                std::fs::create_dir_all(&dir)
                    .map_err(|err| EnqueueError::CreateDir(err.to_string()))?;
                staged_tree::write_plan(&dir, &staged_plan);
            }
            Some(dir)
        } else {
            None
        };
        if plan.tree_root.is_some() && fetch_list.is_empty() {
            return Ok(self.insert_present(
                &plan,
                Some("existing tree matched every requested digest"),
                DownloadVerificationState::Verified,
            ));
        }
        // The final directory is created here (not by the task) so an
        // unusable root fails the POST instead of the download.
        if let Some(parent) = plan.dest.parent()
            && let Err(err) = std::fs::create_dir_all(parent)
        {
            return Err(EnqueueError::CreateDir(err.to_string()));
        }
        // Legacy `.part` flow only: one writer per destination. Staged/tree
        // plans land per-file through no-replace commits and stay shareable.
        if staging.is_none() {
            let mut claims = self
                .dest_claims
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !claims.insert(plan.dest.clone()) {
                return Err(EnqueueError::TargetBusy(plan.dest.display().to_string()));
            }
        }
        let verified_pending = plan.expected_sha.is_some()
            || plan.tree.iter().all(|comp| comp.expected_sha256.is_some());
        let entry = Arc::new(Mutex::new(Entry {
            state: DownloadStatus::Queued,
            bytes_done: 0,
            bytes_total: plan.expected_size,
            source: plan.state_source.clone(),
            target: plan.dest.clone(),
            error: None,
            resumable: false,
            already_present: false,
            already_present_reason: None,
            provider: Some(plan.provider),
            revision: plan.revision.clone(),
            failure_class: None,
            verification_state: if verified_pending {
                DownloadVerificationState::Pending
            } else {
                DownloadVerificationState::NotRequested
            },
            digest_source: plan.digest_source,
            expected_sha256: plan.expected_sha.clone(),
            resumable_reason: None,
            auth_dropped: None,
            refresh_outcome: DownloadRefreshOutcome::NotApplicable,
            refresh_error: None,
            token: CancellationToken::new(),
        }));
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), Arc::clone(&entry));
        // Per-component single-flight identities: independent tree plans
        // derive the same keys and join instead of duplicating fetches.
        let component_keys: Vec<FlightKey> = fetch_list
            .iter()
            .map(|comp| prepare_gate::component_flight_key(&plan.key, comp))
            .collect();
        {
            let mut in_flight = self
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for key in &component_keys {
                in_flight.insert(key.clone(), id.clone());
            }
        }
        #[cfg(test)]
        let allow_loopback_redirect = self.allow_non_public_hosts;
        #[cfg(not(test))]
        let allow_loopback_redirect = false;
        let job = Job {
            id: id.clone(),
            kind: plan.kind,
            url: plan.fetch_url,
            state_source: plan.state_source,
            target: plan.dest.clone(),
            expected_sha: plan.expected_sha,
            digest_source: plan.digest_source,
            provider: plan.provider,
            hf_kind: plan.hf_kind,
            revision: plan.revision,
            token_env: plan.token_env,
            token: plan.token,
            component_keys,
            key: plan.key,
            progress_offset: 0,
            staging: staging.clone(),
            allow_loopback_redirect,
            entry,
        };
        // Detached for the download's lifetime (it outlives the POST that
        // started it); the supervisor registry keeps it reachable.
        if let (Some(staging), Some(root)) = (
            staging,
            plan.tree_root.or_else(|| {
                plan.staged
                    .then(|| plan.dest.parent().map(Path::to_path_buf))
                    .flatten()
            }),
        ) {
            let comps = if plan.tree.is_empty() {
                vec![TreeComponent {
                    rel_path: plan
                        .dest
                        .file_name()
                        .map_or_default(|name| name.to_string_lossy().into_owned()),
                    expected_sha256: job.expected_sha.clone(),
                    size: plan.expected_size,
                }]
            } else {
                fetch_list
            };
            tokio::spawn(staged_tree::run_tree_download(
                Arc::clone(self),
                job,
                comps,
                staging,
                root,
            ));
        } else {
            tokio::spawn(run_download(Arc::clone(self), job));
        }
        // The task owns the download (its terminal writers release the key
        // and the destination claim); the rollback guard is spent.
        guard.disarm();
        Ok(DownloadAccepted {
            id,
            state: DownloadStatus::Queued,
            profile: None,
            downloads: Vec::new(),
        })
    }

    /// Bounded wait for a join target's registry entry: the owner inserts
    /// it later in its own `launch` (after its synchronous key claim), so a
    /// concurrent joiner may briefly see the key without an entry. `None`
    /// when the key stops mapping to `owner` (owner failed and its rollback
    /// guard removed the claim — exit immediately, never spin) or after the
    /// bound (owner still launching; the caller reclaims). The tick and
    /// iteration count mirror the owner's own longest legitimate
    /// pre-entry wait (`prepare_gate::JOIN_WAIT` × `JOIN_WAIT_ITERATIONS` =
    /// 5 min), so a live owner is never reclaimed early.
    async fn wait_join_entry(&self, key: &FlightKey, owner: &str) -> Option<Arc<Mutex<Entry>>> {
        for _ in 0..prepare_gate::JOIN_WAIT_ITERATIONS {
            let found = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(owner)
                .cloned();
            if found.is_some() {
                return found;
            }
            let still_owners = self
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(key)
                .map(String::as_str)
                == Some(owner);
            if !still_owners {
                return None;
            }
            tokio::time::sleep(prepare_gate::JOIN_WAIT).await;
        }
        None
    }

    /// A pre-existing single-file target: verify the existing bytes when a
    /// digest was requested, refuse on mismatch (or when only a revision
    /// was pinned and nothing can bind the bytes to it — fail closed), and
    /// otherwise take the legacy `already_present` shortcut.
    async fn claim_existing(&self, plan: Plan) -> Result<DownloadAccepted, EnqueueError> {
        let name = plan
            .dest
            .file_name()
            .map_or_default(|name| name.to_string_lossy().into_owned());
        if let Some(expected) = plan.expected_sha.clone() {
            let got = self.hash_existing(&plan.dest).await?;
            if got.as_deref() == Some(expected.as_str()) {
                return Ok(self.insert_present(
                    &plan,
                    Some("target existed and matched the requested digest"),
                    DownloadVerificationState::Verified,
                ));
            }
            return Err(EnqueueError::TargetConflict(name));
        }
        if plan.revision.is_some() {
            // A revision was pinned but no digest can bind these bytes to
            // it: refuse rather than claim the file.
            return Err(EnqueueError::TargetConflict(name));
        }
        Ok(self.insert_present(&plan, None, DownloadVerificationState::NotRequested))
    }

    /// Insert a `done` + `already_present` entry for a verified (or legacy
    /// unchecked) pre-existing target. The registry refresh is `skipped`:
    /// nothing new was committed.
    fn insert_present(
        &self,
        plan: &Plan,
        reason: Option<&str>,
        verification: DownloadVerificationState,
    ) -> DownloadAccepted {
        let id = self.insert(Entry {
            state: DownloadStatus::Done,
            bytes_done: 0,
            bytes_total: plan.expected_size,
            source: plan.state_source.clone(),
            target: plan.dest.clone(),
            error: None,
            resumable: false,
            already_present: true,
            already_present_reason: reason.map(str::to_owned),
            provider: Some(plan.provider),
            revision: plan.revision.clone(),
            failure_class: None,
            verification_state: verification,
            digest_source: plan.digest_source,
            expected_sha256: plan.expected_sha.clone(),
            resumable_reason: None,
            auth_dropped: None,
            refresh_outcome: DownloadRefreshOutcome::Skipped,
            refresh_error: None,
            token: CancellationToken::new(),
        });
        DownloadAccepted {
            id,
            state: DownloadStatus::Done,
            profile: None,
            downloads: Vec::new(),
        }
    }

    /// SHA-256 of an existing file, computed on the blocking pool. `None`
    /// on read failure (callers refuse rather than guess).
    pub(crate) async fn hash_existing(&self, path: &Path) -> Result<Option<String>, EnqueueError> {
        let path = path.to_path_buf();
        tokio::task::spawn_blocking(move || {
            let Ok(mut file) = std::fs::File::open(&path) else {
                return None;
            };
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; 1024 * 1024];
            loop {
                match std::io::Read::read(&mut file, &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(read) => hasher.update(&buf[..read]),
                }
            }
            Some(super::resume::hex_lower(&hasher.finalize()))
        })
        .await
        .map_err(|err| EnqueueError::Metadata(err.to_string()))
    }

    /// List a repo revision's files as `(rfilename, size, lfs sha256)` via
    /// the `HF` API. Unavailable metadata FAILS the tree plan (fail-closed:
    /// a tree without digests cannot be verified before commit).
    async fn hf_tree_siblings(
        &self,
        repo: &str,
        revision: Option<&str>,
        hf_kind: HfKind,
    ) -> Result<Vec<(String, Option<u64>, Option<String>)>, EnqueueError> {
        let api_base = self.hf_api_base_for(hf_kind);
        let url = match revision {
            Some(rev) => format!("{api_base}/{repo}/revision/{rev}?blobs=true"),
            None => format!("{api_base}/{repo}?blobs=true"),
        };
        let response = match self.client.get(&url).timeout(METADATA_TIMEOUT).send().await {
            Ok(response) if response.status().is_success() => response,
            Ok(response) => {
                return Err(EnqueueError::Metadata(format!(
                    "HF metadata lookup failed: HTTP {}",
                    response.status()
                )));
            }
            Err(err) => {
                return Err(EnqueueError::Metadata(format!(
                    "HF metadata lookup failed: {err}"
                )));
            }
        };
        let body: serde_json::Value = response
            .json()
            .await
            .map_err(|err| EnqueueError::Metadata(format!("HF metadata decode failed: {err}")))?;
        let siblings = body
            .get("siblings")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| EnqueueError::Metadata("HF metadata has no siblings".to_owned()))?;
        Ok(siblings
            .iter()
            .filter_map(|sibling| {
                let rel = sibling.get("rfilename")?.as_str()?.to_owned();
                Some((
                    rel,
                    adapters::hf_sibling_size(sibling),
                    adapters::hf_lfs_digest(sibling),
                ))
            })
            .collect())
    }

    /// Resolve a confined relative path under a kind's managed subroot.
    /// Shared by the verify verb and the local import route: every caller
    /// payload path runs `validate_relative` before any filesystem access.
    pub(crate) fn managed_file(
        &self,
        kind: DownloadKind,
        sub: &str,
    ) -> Result<PathBuf, EnqueueError> {
        validate_relative(sub, "path")?;
        self.target_dir(kind).map(|dir| dir.join(sub))
    }

    /// Record a verification verdict on every entry whose final target is
    /// `target`. Terminal entries are updated too: a re-hash verdict is
    /// valid history about the committed file. Returns how many entries
    /// were updated (0: no tracked download owns that file).
    pub fn set_verification_state(&self, target: &Path, state: DownloadVerificationState) -> usize {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut updated = 0;
        for entry in entries.values() {
            let mut guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.target == target {
                guard.verification_state = state;
                updated += 1;
            }
        }
        updated
    }

    /// Cancel a download: triggers its token; the task stops at the next
    /// chunk boundary, deletes `.part` + meta, and lands in `cancelled`.
    /// A `queued` download never starts. Errors once terminal (409).
    pub fn cancel(&self, id: &str) -> Result<(), CancelError> {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = entries
            .get(id)
            .ok_or_else(|| CancelError::Unknown(id.to_owned()))?;
        let mut guard = entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_terminal() {
            return Err(CancelError::Terminal);
        }
        guard.token.cancel();
        guard.state = DownloadStatus::Cancelled;
        Ok(())
    }

    /// Snapshot of all downloads, sorted by id.
    pub fn states(&self) -> Vec<DownloadState> {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut out: Vec<_> = entries
            .iter()
            .map(|(id, entry)| {
                entry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .dto(id, self.models_root.as_deref())
            })
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    /// Snapshot of one download; `None` for an unknown id.
    pub fn state(&self, id: &str) -> Option<DownloadState> {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        entries.get(id).map(|entry| {
            entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .dto(id, self.models_root.as_deref())
        })
    }

    /// Insert a ready entry and return its fresh id.
    fn insert(&self, entry: Entry) -> String {
        let id = format!("dl_{}", ulid::Ulid::new());
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), Arc::new(Mutex::new(entry)));
        id
    }

    /// Managed target directory for a kind. `sd` writes under
    /// `checkpoints/` so the registry classifies both `.safetensors` and
    /// `.gguf` SD weights (root-level `ComfyUI` `.gguf` files would not).
    /// `upscaler` writes under `sd/upscale_models/`, the scanned `ComfyUI`
    /// `upscale_models` category (`comfyui_dirs` covers `models/sd`), so the
    /// rescan surfaces the weight; a `models/upscale_models` root is covered
    /// by no scan root and would stay invisible to the catalog.
    fn target_dir(&self, kind: DownloadKind) -> Result<PathBuf, EnqueueError> {
        let root = self
            .models_root
            .as_ref()
            .ok_or(EnqueueError::NoModelsRoot)?;
        Ok(match kind {
            DownloadKind::Llm => root.join("llm"),
            DownloadKind::Sd => root.join("sd").join("checkpoints"),
            DownloadKind::Stt => root.join("stt"),
            DownloadKind::Tts => root.join("tts"),
            DownloadKind::Ocr => root.join("ocr"),
            DownloadKind::Upscaler => root.join("sd").join("upscale_models"),
            // Poly Haven CC0 assets: not model weights, no scan root
            // catalogs them (see `DownloadKind::Asset`).
            DownloadKind::Asset => root.join("asset"),
        })
    }

    /// Plausible `HuggingFace` `owner/name` repo id (charset + no dot-leading
    /// components; the resolve URL is built from it unescaped).
    fn validate_repo(repo: &str) -> Result<(), EnqueueError> {
        let plausible = |part: &str| {
            !part.is_empty()
                && part.len() <= 96
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        match repo.split_once('/') {
            Some((owner, name)) if plausible(owner) && plausible(name) => Ok(()),
            _ => Err(EnqueueError::BadRepo(repo.to_owned())),
        }
    }

    /// Local file name from a URL: last path segment (query/fragment
    /// stripped), sanitized for the filesystem (percent-encoding is kept
    /// as-is — a valid, if ugly, file name).
    fn url_file_name(url: &str) -> Result<String, EnqueueError> {
        let path = url.split(['?', '#']).next().unwrap_or(url);
        let raw = path.rsplit('/').next().unwrap_or("");
        let name = raw.trim();
        let usable = !name.is_empty()
            && name != "."
            && name != ".."
            && name.len() <= 200
            && !name
                .chars()
                .any(|c| c == '/' || c == '\\' || c.is_control());
        if usable {
            Ok(name.to_owned())
        } else {
            Err(EnqueueError::BadFileName(url.to_owned()))
        }
    }
}

/// Public dry-run projection of an internal [`Plan`], returned by
/// [`DownloadManager::dry_run`].
fn dry_run_plan(plan: &Plan) -> DownloadDryRunPlan {
    let mut notes = Vec::new();
    if plan.provider == DownloadProvider::Hf && plan.revision.is_none() {
        notes.push(
            "revision omitted: mutable default `main` (provenance records it mutable; no full SHA invented)"
                .to_owned(),
        );
    }
    let files: Vec<DownloadDryRunFile> = if plan.tree.is_empty() {
        vec![DownloadDryRunFile {
            path: plan
                .dest
                .file_name()
                .map_or_default(|name| name.to_string_lossy().into_owned()),
            bytes_total: plan.expected_size,
            expected_sha256: plan.expected_sha.clone(),
        }]
    } else {
        plan.tree
            .iter()
            .map(|comp| DownloadDryRunFile {
                path: comp.rel_path.clone(),
                bytes_total: comp.size,
                expected_sha256: comp.expected_sha256.clone(),
            })
            .collect()
    };
    DownloadDryRunPlan {
        provider: plan.provider,
        revision: plan.revision.clone(),
        files,
        notes,
        profile: None,
        bytes_to_transfer: None,
        bytes_already_present: None,
        unknown_sizes: Vec::new(),
        items: Vec::new(),
    }
}

/// True when `url` targets Civitai (host is `civitai.com` or a subdomain).
fn is_civitai_url(url: Option<&str>) -> bool {
    let Some(url) = url else { return false };
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let host = host.to_ascii_lowercase();
    host == "civitai.com" || host.ends_with(".civitai.com")
}

/// Resolve one `GitHub` release asset to its download URL, verifying the
/// repo/asset identity and surfacing the published `sha256` digest when the
/// release record carries one (GitHub began publishing asset digests
/// 2025-03-10). `revision == None` means "latest release".
///
/// # Errors
/// Unavailable metadata (HTTP/network/decode) fails the plan, and a release
/// that publishes no such asset fails the plan (never a silent unverified
/// guess at the URL). Metadata that resolves but publishes no `digest` (assets
/// uploaded before 2025-03-10) yields `sha256: None` and proceeds unverified
/// under the existing vocabulary.
async fn github_asset_info(
    client: &reqwest::Client,
    api_base: &str,
    repo: &str,
    tag: Option<&str>,
    file: &str,
    token: Option<String>,
) -> Result<(SiblingInfo, String), EnqueueError> {
    let url = match tag {
        Some(tag) => format!("{api_base}/{repo}/releases/tags/{tag}"),
        None => format!("{api_base}/{repo}/releases/latest"),
    };
    let mut request = client
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .timeout(METADATA_TIMEOUT);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request
        .send()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("GitHub metadata lookup failed: {err}")))?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "GitHub metadata lookup failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("GitHub metadata decode failed: {err}")))?;
    let Some(asset) = body
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .and_then(|assets| {
            assets
                .iter()
                .find(|a| a.get("name").and_then(serde_json::Value::as_str) == Some(file))
        })
    else {
        return Err(EnqueueError::Metadata(format!(
            "GitHub release asset not found: {repo} {file}"
        )));
    };
    let download_url = asset
        .get("browser_download_url")
        .and_then(serde_json::Value::as_str)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| {
            EnqueueError::Metadata("GitHub release asset has no download URL".to_owned())
        })?
        .to_owned();
    Ok((
        SiblingInfo {
            sha256: adapters::github_asset_digest(asset),
            size: asset.get("size").and_then(serde_json::Value::as_u64),
        },
        download_url,
    ))
}
/// Resolve one `ModelScope` file: `GET {base}/api/v1/models/{repo}/repo/files`
/// (recursive listing for the revision) and pick the entry whose `Path`
/// equals `file`, then derive the resolve URL
/// `{base}/models/{repo}/resolve/{rev}/{file}`. Mirrors
/// `github_asset_info` fail-closed handling: unavailable metadata or an
/// unpublished path FAILS the plan (unlike HF, the listing is the only
/// source of the published digest here). The resolve-URL shape is the
/// SDK convention (research §1.1); the metadata endpoint is documented
/// there.
async fn modelscope_file_info(
    client: &reqwest::Client,
    base: &str,
    repo: &str,
    revision: Option<&str>,
    file: &str,
    token: Option<String>,
) -> Result<(SiblingInfo, String), EnqueueError> {
    let rev = revision.unwrap_or("master");
    let url = format!("{base}/api/v1/models/{repo}/repo/files?Revision={rev}&Recursive=true");
    let mut request = client.get(&url).timeout(METADATA_TIMEOUT);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.map_err(|err| {
        EnqueueError::Metadata(format!("ModelScope metadata lookup failed: {err}"))
    })?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "ModelScope metadata lookup failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response.json().await.map_err(|err| {
        EnqueueError::Metadata(format!("ModelScope metadata decode failed: {err}"))
    })?;
    let entry = body
        .pointer("/Data/Files")
        .and_then(serde_json::Value::as_array)
        .and_then(|files| {
            files
                .iter()
                .find(|f| f.get("Path").and_then(serde_json::Value::as_str) == Some(file))
        })
        .ok_or_else(|| {
            EnqueueError::Metadata(format!(
                "ModelScope repo {repo}@{rev} publishes no file named {file}"
            ))
        })?;
    let download_url = format!("{base}/models/{repo}/resolve/{rev}/{file}");
    Ok((
        SiblingInfo {
            sha256: adapters::modelscope_file_digest(entry),
            size: adapters::modelscope_file_size(entry),
        },
        download_url,
    ))
}
/// Resolve one `Zenodo` file: `GET {base}/api/records/{record}` and
/// pick the `files[]` entry whose `key` equals `file` (see
/// `adapters::zenodo_file_entry`); the entry's `links.self` is the
/// download URL and its `size` is enforced. Mirrors
/// `modelscope_file_info` fail-closed handling: unavailable metadata,
/// an unknown record/file, or a sizeless entry FAILS the plan — unlike
/// HF there is no derivable fallback URL. The published per-file
/// `checksum` is `md5:` only and is not enforced (sha256-only
/// vocabulary, Poly Haven precedent); a caller `expected_sha256`
/// still applies. The record GET shape and `files[]` field names
/// follow the documented REST surface (research §1.1).
async fn zenodo_file_info(
    client: &reqwest::Client,
    base: &str,
    record: &str,
    file: &str,
    token: Option<String>,
) -> Result<(SiblingInfo, String), EnqueueError> {
    let url = format!("{base}/api/records/{record}");
    let mut request = client.get(&url).timeout(METADATA_TIMEOUT);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request
        .send()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("Zenodo metadata lookup failed: {err}")))?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "Zenodo metadata lookup failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("Zenodo metadata decode failed: {err}")))?;
    let (download_url, size) = adapters::zenodo_file_entry(&body, file).ok_or_else(|| {
        EnqueueError::Metadata(format!(
            "Zenodo record {record} publishes no usable file named {file}"
        ))
    })?;
    Ok((
        SiblingInfo {
            sha256: None,
            size: Some(size),
        },
        download_url,
    ))
}

/// Resolve one `ambientCG` asset ZIP: `GET {base}/api/v2/full_json`
/// with `include=downloadData` for the asset, then pick `wanted`
/// (exact ZIP file name) from `zip.downloads[]` (see
/// `adapters::ambientcg_zip_download`). Fail-closed like
/// `zenodo_file_info`: any transport/HTTP/decode/absent-file/size
/// failure refuses the plan. The API publishes no digest, so
/// `SiblingInfo.sha256` is always `None`; the published size is
/// required and enforced at fetch and again at extraction open.
async fn ambientcg_file_info(
    client: &reqwest::Client,
    base: &str,
    asset: &str,
    wanted: &str,
) -> Result<(SiblingInfo, String), EnqueueError> {
    let zip_name = wanted.rsplit('/').next().unwrap_or(wanted);
    let url = format!("{base}/api/v2/full_json?include=downloadData&id={asset}");
    let response = client
        .get(&url)
        .timeout(METADATA_TIMEOUT)
        .send()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("ambientCG listing failed: {err}")))?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "ambientCG listing failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("ambientCG listing decode failed: {err}")))?;
    let (download_url, size) = adapters::ambientcg_zip_download(&body, asset, zip_name)
        .ok_or_else(|| {
            EnqueueError::Metadata(format!(
                "ambientCG asset {asset} publishes no ZIP named {zip_name} with a size"
            ))
        })?;
    Ok((
        SiblingInfo {
            sha256: None,
            size: Some(size),
        },
        download_url,
    ))
}
/// Resolve one Poly Haven file: `GET {api_base}/files/{asset}` and pick
/// `wanted` from the listing (see `adapters::polyhaven_leaf`). Mirrors
/// `hf_sibling_info` fail-closed metadata handling, except absence must
/// fail the plan: unlike HF, the CDN URL is not derivable without the
/// listing. The published per-file md5 is not enforced (sha256-only
/// vocabulary); a caller `expected_sha256` still applies.
async fn polyhaven_file_info(
    client: &reqwest::Client,
    api_base: &str,
    asset: &str,
    wanted: &str,
) -> Result<(String, Option<u64>), EnqueueError> {
    let url = format!("{api_base}/files/{asset}");
    let response = client
        .get(&url)
        .timeout(METADATA_TIMEOUT)
        .send()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("Poly Haven files lookup failed: {err}")))?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "Poly Haven files lookup failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("Poly Haven files decode failed: {err}")))?;
    adapters::polyhaven_leaf(&body, wanted).ok_or_else(|| {
        EnqueueError::Metadata(format!(
            "Poly Haven asset {asset} publishes no file named {wanted}"
        ))
    })
}

/// Fetch the HF repo metadata and return the file's published digest and
/// size when the API reports them. Metadata that is UNAVAILABLE (HTTP
/// error, network error, undecodable body) FAILS the plan: a download must
/// never silently degrade to unverified. Metadata that is available but
/// publishes no digest for the file yields `Ok(None)` and proceeds
/// unverified under the existing vocabulary (`digest_source: None`).
async fn hf_sibling_info(
    client: &reqwest::Client,
    api_base: &str,
    repo: &str,
    revision: Option<&str>,
    file: &str,
    token: Option<&str>,
) -> Result<Option<SiblingInfo>, EnqueueError> {
    let url = match revision {
        Some(rev) => format!("{api_base}/{repo}/revision/{rev}?blobs=true"),
        None => format!("{api_base}/{repo}?blobs=true"),
    };
    // Same credential discipline as the fetch: the VALUE rides this one
    // bearer header only — never a log line, DTO, cache entry or sidecar.
    let mut request = client.get(&url).timeout(METADATA_TIMEOUT);
    if let Some(value) = token {
        request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {value}"));
    }
    let response = request
        .send()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("HF metadata lookup failed: {err}")))?;
    if !response.status().is_success() {
        return Err(EnqueueError::Metadata(format!(
            "HF metadata lookup failed: HTTP {}",
            response.status()
        )));
    }
    let body: serde_json::Value = response
        .json()
        .await
        .map_err(|err| EnqueueError::Metadata(format!("HF metadata decode failed: {err}")))?;
    let Some(sibling) = body
        .get("siblings")
        .and_then(serde_json::Value::as_array)
        .and_then(|siblings| {
            siblings
                .iter()
                .find(|s| s.get("rfilename").and_then(serde_json::Value::as_str) == Some(file))
        })
    else {
        // Metadata is available; it simply publishes nothing for this file.
        return Ok(None);
    };
    Ok(Some(SiblingInfo {
        sha256: adapters::hf_lfs_digest(sibling),
        size: adapters::hf_sibling_size(sibling),
    }))
}
