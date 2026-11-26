use std::collections::HashMap;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    DownloadAccepted, DownloadKind, DownloadRequest, DownloadState, DownloadStatus,
};
use tokio::sync::{Notify, Semaphore};
use tokio_util::sync::CancellationToken;

use super::fetch::run_download;
use super::state::{
    CancelError, DownloadManager, EnqueueError, Entry, HF_API_BASE, HF_RESOLVE_BASE, Job,
    MAX_CONCURRENT, METADATA_TIMEOUT,
};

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
            sem: Arc::new(Semaphore::new(MAX_CONCURRENT)),
            client,
            models_root,
            rescan: Arc::new(Notify::new()),
            #[cfg(test)]
            allow_non_public_hosts: false,
        })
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
        let parsed = reqwest::Url::parse(url).map_err(|_| EnqueueError::UnsafeUrl)?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(EnqueueError::UnsafeUrl);
        }
        let host = parsed.host_str().ok_or(EnqueueError::UnsafeUrl)?;
        if parsed.domain().is_some() {
            // ponytail: DNS rebinding ceiling; pin resolved IP + Host header if adversarial DNS matters.
            let port = parsed.port_or_known_default().unwrap_or(443);
            let addresses: Vec<_> = tokio::net::lookup_host((host, port))
                .await
                .map_err(|_| EnqueueError::UnsafeUrl)?
                .collect();
            if addresses.is_empty()
                || addresses
                    .iter()
                    .any(|socket| !Self::is_public_address(socket.ip()))
            {
                return Err(EnqueueError::UnsafeUrl);
            }
        } else {
            // IPv6 literals arrive bracketed from `host_str`.
            let ip: IpAddr = host
                .trim_start_matches('[')
                .trim_end_matches(']')
                .parse()
                .map_err(|_| EnqueueError::UnsafeUrl)?;
            if !Self::is_public_address(ip) {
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

    /// Accept a download request: validate, resolve the target under the
    /// managed root, look up the HF checksum when a repo file is requested,
    /// then enqueue (or join an in-flight twin). Returns the accepted id.
    pub async fn enqueue(
        self: &Arc<Self>,
        request: DownloadRequest,
    ) -> Result<DownloadAccepted, EnqueueError> {
        // Exactly one source form.
        let (repo, file) = match (&request.repo, &request.file, &request.url) {
            (Some(repo), Some(file), None) => (Some(repo), Some(file)),
            (None, None, Some(_)) => (None, None),
            _ => return Err(EnqueueError::InvalidSource),
        };
        let url = match (repo, file) {
            (Some(repo), Some(file)) => {
                Self::validate_repo(repo)?;
                // `?`/`#` would split the resolve URL (HF file names never
                // contain them); reject instead of mangling the source.
                if file.contains(['?', '#']) {
                    return Err(EnqueueError::BadFileName(file.clone()));
                }
                format!("{HF_RESOLVE_BASE}/{repo}/resolve/main/{file}")
            }
            (None, None) => request.url.clone().unwrap_or_default(),
            _ => return Err(EnqueueError::InvalidSource),
        };
        // Server misconfiguration outranks caller-URL checks (500, not 400).
        if self.models_root.is_none() {
            return Err(EnqueueError::NoModelsRoot);
        }
        // Reject unsafe destinations before any request carries this URL.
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
        if validate {
            Self::validate_source_url(&url).await?;
        }
        let name = Self::url_file_name(&url)?;
        let expected_sha = match (repo, file) {
            (Some(repo), Some(file)) => hf_expected_sha256(&self.client, repo, file).await,
            (None, None) => None,
            _ => return Err(EnqueueError::InvalidSource),
        };
        self.enqueue_planned(request.kind, url, &name, expected_sha)
    }

    /// Test hook: enqueue with an injected checksum (no HF API in tests;
    /// the integration suite compiles this module under `cfg(test)`).
    /// Unused inside the bin's own test build — only the integration suite
    /// calls it.
    #[cfg(test)]
    #[allow(dead_code)]
    pub fn enqueue_with_sha(
        self: &Arc<Self>,
        kind: DownloadKind,
        url: String,
        expected_sha: Option<String>,
    ) -> Result<DownloadAccepted, EnqueueError> {
        let name = Self::url_file_name(&url)?;
        self.enqueue_planned(kind, url, &name, expected_sha)
    }

    /// Enqueue with a pre-planned source (split out so tests can inject a
    /// checksum without talking to the HF API).
    fn enqueue_planned(
        self: &Arc<Self>,
        kind: DownloadKind,
        url: String,
        name: &str,
        expected_sha: Option<String>,
    ) -> Result<DownloadAccepted, EnqueueError> {
        let dir = self.target_dir(kind)?;
        let target = dir.join(name);
        // Single-flight: join an identical in-flight download.
        {
            let in_flight = self
                .in_flight
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(id) = in_flight.get(&target) {
                let entries = self
                    .entries
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(entry) = entries.get(id) {
                    let guard = entry
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if !guard.is_terminal() {
                        return Ok(DownloadAccepted {
                            id: id.clone(),
                            state: guard.state,
                        });
                    }
                }
            }
        }
        // Target already present: done without fetching anything.
        if target.is_file() {
            let id = self.insert(Entry {
                state: DownloadStatus::Done,
                bytes_done: 0,
                bytes_total: None,
                source: url,
                target,
                error: None,
                resumable: false,
                already_present: true,
                token: CancellationToken::new(),
            });
            return Ok(DownloadAccepted {
                id,
                state: DownloadStatus::Done,
            });
        }
        // The final directory is created here (not by the task) so an
        // unusable root fails the POST instead of the download.
        if let Err(err) = std::fs::create_dir_all(&dir) {
            return Err(EnqueueError::CreateDir(err.to_string()));
        }
        let id = format!("dl_{}", ulid::Ulid::new());
        let entry = Arc::new(Mutex::new(Entry {
            state: DownloadStatus::Queued,
            bytes_done: 0,
            bytes_total: None,
            source: url.clone(),
            target: target.clone(),
            error: None,
            resumable: false,
            already_present: false,
            token: CancellationToken::new(),
        }));
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), Arc::clone(&entry));
        self.in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(target.clone(), id.clone());
        let job = Job {
            id: id.clone(),
            kind,
            url,
            target,
            expected_sha,
            entry,
        };
        // Detached for the download's lifetime (it outlives the POST that
        // started it); the supervisor registry keeps it reachable.
        tokio::spawn(run_download(Arc::clone(self), job));
        Ok(DownloadAccepted {
            id,
            state: DownloadStatus::Queued,
        })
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
                    .dto(id)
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
                .dto(id)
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

/// Fetch the HF repo metadata and return the file's LFS sha256 when the
/// API publishes one. Absent/unavailable metadata never fails the download
/// — the checksum policy is "enforce when the source provides one".
async fn hf_expected_sha256(client: &reqwest::Client, repo: &str, file: &str) -> Option<String> {
    let url = format!("{HF_API_BASE}/{repo}?blobs=true");
    let response = match client.get(url).timeout(METADATA_TIMEOUT).send().await {
        Ok(response) if response.status().is_success() => response,
        Ok(response) => {
            tracing::warn!(
                %repo,
                status = %response.status(),
                "HF metadata unavailable; downloading without checksum"
            );
            return None;
        }
        Err(err) => {
            tracing::warn!(%repo, %err, "HF metadata lookup failed; downloading without checksum");
            return None;
        }
    };
    let body: serde_json::Value = match response.json().await {
        Ok(body) => body,
        Err(err) => {
            tracing::warn!(%repo, %err, "HF metadata decode failed; downloading without checksum");
            return None;
        }
    };
    body.get("siblings")
        .and_then(serde_json::Value::as_array)
        .and_then(|siblings| {
            siblings
                .iter()
                .find(|s| s.get("rfilename").and_then(serde_json::Value::as_str) == Some(file))
        })
        .and_then(|s| s.pointer("/lfs/sha256"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}
