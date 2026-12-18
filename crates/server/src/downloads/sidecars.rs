use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::resume::Negotiated;
use super::state::{Job, META_SUFFIX, PART_SUFFIX, PartMeta};

/// Delete `.part` + meta sidecar (best effort; used on cancel and commit).
pub(super) async fn remove_sidecars(target: &Path) {
    let _ = tokio::fs::remove_file(with_suffix(target, PART_SUFFIX)).await;
    let _ = tokio::fs::remove_file(with_suffix(target, META_SUFFIX)).await;
}

/// `<final><suffix>` sibling path (same directory → same filesystem).
pub(super) fn with_suffix(target: &Path, suffix: &str) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Persist/refresh the meta sidecar after the headers land (so a crash
/// mid-body is resumable against the negotiated validator + total).
pub(super) async fn record_meta(
    meta_path: &Path,
    job: &Job,
    negotiated: &Negotiated,
    resolved_url: &str,
    auth_dropped: Option<&str>,
) {
    // The resolved CDN URL is provenance only, and still query-stripped:
    // signed URLs rotate, so resume identity stays the redacted source plus
    // the pinned validator.
    let resolved_url = (resolved_url != job.url).then(|| super::options::strip_query(resolved_url));
    write_meta(
        meta_path,
        &PartMeta {
            // The REDACTED source (query/fragment stripped): sidecars never
            // carry the internal query. Resume identity compares against
            // the same redacted form.
            url: job.state_source.clone(),
            etag: negotiated.etag.clone(),
            bytes_total: negotiated.total,
            sha256: negotiated.expected_sha.clone(),
            resolved_url,
            auth_dropped: auth_dropped.map(str::to_owned),
        },
    )
    .await;
}

/// Read + parse the meta sidecar; any failure means "no usable resume
/// state" (a cold restart overwrites it).
pub(super) async fn read_meta(path: &Path) -> Option<PartMeta> {
    let raw = tokio::fs::read_to_string(path).await.ok()?;
    serde_json::from_str(&raw).ok()
}

/// Persist the meta sidecar (tiny file, sync write; failure only loses
/// resumability of a *future* crash and is logged).
pub(super) async fn write_meta(path: &Path, meta: &PartMeta) {
    match serde_json::to_string(meta) {
        Ok(json) => {
            if let Err(err) = tokio::fs::write(path, json).await {
                tracing::warn!(path = %path.display(), %err, "download meta write failed");
            }
        }
        Err(err) => tracing::warn!(%err, "download meta encode failed"),
    }
}

/// Count stale `*.part` files under the managed models root (startup log;
/// the age-bounded sweep is [`sweep_stale_parts`]).
#[must_use]
pub fn count_stale_parts(root: Option<&Path>) -> usize {
    parts_under(root).len()
}

/// Startup sweep age for orphaned `.part` partials: one week. The threshold
/// is an explicit policy constant, not an implicit default: nothing is ever
/// removed when [`sweep_stale_parts`] is given `None`.
pub const STALE_PART_MAX_AGE: Duration = Duration::from_hours(7 * 24);

/// Outcome of one [`sweep_stale_parts`] pass.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SweepReport {
    /// Removed `.part` targets (the final path; its meta sibling went too).
    pub removed: Vec<PathBuf>,
    /// Partials kept because a live job owns their destination.
    pub kept_live: usize,
    /// Partials kept because they are younger than the threshold, or their
    /// age could not be read (an unprovable age never deletes bytes).
    pub kept_young: usize,
}

/// Sweep orphaned `.part` + `.part.meta.json` pairs under the managed models
/// root. `max_age = None` disables the sweep entirely (no file is removed);
/// a partial whose destination is claimed by a live job always survives,
/// whatever its age. Destination identity is the lexical target path, the
/// same key `DownloadManager`'s destination claims use.
pub fn sweep_stale_parts(
    root: Option<&Path>,
    max_age: Option<Duration>,
    live: &HashSet<PathBuf>,
    now: SystemTime,
) -> SweepReport {
    let mut report = SweepReport::default();
    let (Some(root), Some(max_age)) = (root, max_age) else {
        return report;
    };
    for part in parts_under(Some(root)) {
        let Some(target) = part
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .and_then(|name| name.strip_suffix(PART_SUFFIX))
            .map(|stem| part.with_file_name(stem))
        else {
            continue;
        };
        if live.contains(&target) {
            report.kept_live += 1;
            continue;
        }
        let aged = std::fs::metadata(&part)
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_some_and(|age| age >= max_age);
        if !aged {
            report.kept_young += 1;
            continue;
        }
        if std::fs::remove_file(&part).is_ok() {
            let _ = std::fs::remove_file(with_suffix(&target, META_SUFFIX));
            report.removed.push(target);
        }
    }
    report
}

/// Every `*.part` file under `root` (bounded depth).
fn parts_under(root: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(root) = root {
        walk_parts(root, 0, &mut out);
    }
    out
}

/// Recursive `*.part` collector (bounded depth; `models/{kind}/file.part`).
fn walk_parts(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_parts(&path, depth + 1, out);
        } else if path
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|name| name.ends_with(PART_SUFFIX))
        {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::resume::Negotiated;
    use super::super::state::{Entry, FlightKey, HfKind, Job, META_SUFFIX, PART_SUFFIX, PartMeta};
    use super::*;

    use std::collections::HashSet;
    use std::fs;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, SystemTime};

    use honkbox_api_types::{
        DownloadKind, DownloadProvider, DownloadRefreshOutcome, DownloadStatus,
        DownloadVerificationState,
    };
    use tokio_util::sync::CancellationToken;

    /// Per-test scratch directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(tag: &str) -> Scratch {
        let pid = std::process::id();
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-sidecars-{tag}-{pid}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch dir created");
        Scratch(dir)
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        fs::write(path, bytes).expect("file written");
    }

    fn set_mtime(path: &Path, mtime: SystemTime) {
        fs::File::options()
            .write(true)
            .open(path)
            .expect("reopen")
            .set_modified(mtime)
            .expect("mtime set");
    }

    /// Everything a spawned download needs, reduced to the fields the meta
    /// sidecar reads (`url`, `state_source`, `target`).
    fn job(url: &str, state_source: &str, target: &Path) -> Job {
        Job {
            id: "dl_test".to_owned(),
            kind: DownloadKind::Llm,
            url: url.to_owned(),
            state_source: state_source.to_owned(),
            target: target.to_path_buf(),
            expected_sha: None,
            digest_source: None,
            provider: DownloadProvider::Direct,
            hf_kind: HfKind::Model,
            revision: None,
            token_env: None,
            token: None,
            key: FlightKey {
                provider: DownloadProvider::Direct,
                source: state_source.to_owned(),
                revision: None,
                destination: target.display().to_string(),
                expected_sha: None,
            },
            component_keys: Vec::new(),
            progress_offset: 0,
            staging: None,
            allow_loopback_redirect: false,
            entry: Arc::new(Mutex::new(Entry {
                state: DownloadStatus::Running,
                bytes_done: 0,
                bytes_total: None,
                source: state_source.to_owned(),
                target: target.to_path_buf(),
                error: None,
                resumable: false,
                already_present: false,
                already_present_reason: None,
                provider: Some(DownloadProvider::Direct),
                revision: None,
                failure_class: None,
                verification_state: DownloadVerificationState::NotRequested,
                digest_source: None,
                expected_sha256: None,
                resumable_reason: None,
                auth_dropped: None,
                refresh_outcome: DownloadRefreshOutcome::NotApplicable,
                refresh_error: None,
                token: CancellationToken::new(),
            })),
        }
    }

    fn negotiated(
        etag: Option<&str>,
        total: Option<u64>,
        expected_sha: Option<&str>,
    ) -> Negotiated {
        Negotiated {
            append: false,
            start_done: 0,
            total,
            etag: etag.map(str::to_owned),
            can_resume: etag.is_some(),
            expected_sha: expected_sha.map(str::to_owned),
        }
    }

    /// Sidecars are `<final><suffix>` siblings: the suffix is appended to the
    /// whole path, so a dotted file name keeps every dot.
    #[test]
    fn with_suffix_appends_to_the_whole_path() {
        let target = Path::new("/models/llm/q4_k_m.v1.0.safetensors");
        assert_eq!(
            with_suffix(target, PART_SUFFIX),
            PathBuf::from("/models/llm/q4_k_m.v1.0.safetensors.part")
        );
        assert_eq!(
            with_suffix(target, META_SUFFIX),
            PathBuf::from("/models/llm/q4_k_m.v1.0.safetensors.part.meta.json")
        );
        assert_eq!(
            with_suffix(Path::new("bare.gguf"), ".sha256.json"),
            PathBuf::from("bare.gguf.sha256.json")
        );
    }

    /// The meta sidecar keeps the documented `{url, etag, bytes_total, sha256?}`
    /// shape: absent optional fields are omitted rather than written as
    /// `null`, and a record reads back unchanged.
    #[tokio::test]
    async fn meta_sidecar_omits_absent_fields_and_round_trips() {
        let dir = scratch("meta-round-trip");
        let meta_path = dir.path().join("model.gguf.part.meta.json");
        write_meta(
            &meta_path,
            &PartMeta {
                url: "https://example.test/weights".to_owned(),
                etag: None,
                bytes_total: Some(12),
                sha256: None,
                resolved_url: None,
                auth_dropped: Some("cross_host_redirect".to_owned()),
            },
        )
        .await;
        assert_eq!(
            fs::read_to_string(&meta_path).expect("sidecar"),
            r#"{"url":"https://example.test/weights","bytes_total":12,"auth_dropped":"cross_host_redirect"}"#
        );
        let read_back = read_meta(&meta_path).await.expect("sidecar parses");
        assert_eq!(read_back.url, "https://example.test/weights");
        assert_eq!(read_back.bytes_total, Some(12));
        assert_eq!(
            read_back.auth_dropped.as_deref(),
            Some("cross_host_redirect")
        );
        assert!(read_back.etag.is_none());
        assert!(read_back.sha256.is_none());
        assert!(read_back.resolved_url.is_none());

        let digest = "a".repeat(64);
        write_meta(
            &meta_path,
            &PartMeta {
                url: "https://example.test/weights".to_owned(),
                etag: Some("\"linked\"".to_owned()),
                bytes_total: Some(12),
                sha256: Some(digest.clone()),
                resolved_url: Some("https://cdn.test/weights".to_owned()),
                auth_dropped: None,
            },
        )
        .await;
        let read_back = read_meta(&meta_path).await.expect("full sidecar parses");
        assert_eq!(read_back.etag.as_deref(), Some("\"linked\""));
        assert_eq!(read_back.sha256.as_deref(), Some(digest.as_str()));
        assert_eq!(
            read_back.resolved_url.as_deref(),
            Some("https://cdn.test/weights")
        );
        assert_eq!(read_back.auth_dropped, None);
    }

    /// Any failure to read or parse the meta sidecar means "no usable
    /// resume state" — never a panic and never a half-parsed record.
    #[tokio::test]
    async fn unreadable_or_malformed_meta_is_no_resume_state() {
        let dir = scratch("meta-malformed");
        assert!(
            read_meta(&dir.path().join("absent.meta.json"))
                .await
                .is_none()
        );
        for junk in ["not json", "[]", r#"{"url":5}"#, r#"{"etag":"only"}"#] {
            let path = dir.path().join("junk.meta.json");
            write_file(&path, junk.as_bytes());
            assert!(read_meta(&path).await.is_none(), "{junk}");
        }
    }

    /// Cancel and commit both remove `.part` + meta and nothing else: the
    /// committed final file and its digest sidecar survive, and a second
    /// call over already-absent sidecars is harmless.
    #[tokio::test]
    async fn remove_sidecars_deletes_part_and_meta_only() {
        let dir = scratch("remove");
        let target = dir.path().join("model.gguf");
        write_file(&target, b"final");
        write_file(&with_suffix(&target, PART_SUFFIX), b"partial");
        write_file(&with_suffix(&target, META_SUFFIX), b"{}");
        write_file(&with_suffix(&target, ".sha256.json"), b"{}");
        remove_sidecars(&target).await;
        assert!(target.is_file());
        assert!(with_suffix(&target, ".sha256.json").is_file());
        assert!(!with_suffix(&target, PART_SUFFIX).exists());
        assert!(!with_suffix(&target, META_SUFFIX).exists());
        remove_sidecars(&target).await;
        remove_sidecars(&dir.path().join("never-existed.gguf")).await;
    }

    /// The meta sidecar never carries the internal query: `url` is the
    /// redacted source, and the resolved CDN URL is recorded — query- and
    /// fragment-stripped — only when the fetch actually moved off the
    /// source.
    #[tokio::test]
    async fn record_meta_stores_the_redacted_source_and_a_stripped_resolved_url() {
        let dir = scratch("record-meta");
        let target = dir.path().join("model.gguf");
        let meta_path = with_suffix(&target, META_SUFFIX);
        let digest = "a".repeat(64);
        let redirected = job(
            "https://example.test/weights?token=secret",
            "https://example.test/weights",
            &target,
        );
        record_meta(
            &meta_path,
            &redirected,
            &negotiated(Some("\"linked\""), Some(42), Some(digest.as_str())),
            "https://cdn.test/weights?X-Amz-Signature=secret#frag",
            Some("cross_host_redirect"),
        )
        .await;
        let raw = fs::read_to_string(&meta_path).expect("meta sidecar");
        assert!(
            !raw.contains("secret"),
            "query leaked into the sidecar: {raw}"
        );
        assert!(
            !raw.contains('?'),
            "no query survives in the sidecar: {raw}"
        );
        let recorded = read_meta(&meta_path).await.expect("sidecar parses");
        assert_eq!(recorded.url, "https://example.test/weights");
        assert_eq!(
            recorded.resolved_url.as_deref(),
            Some("https://cdn.test/weights")
        );
        assert_eq!(recorded.etag.as_deref(), Some("\"linked\""));
        assert_eq!(recorded.bytes_total, Some(42));
        assert_eq!(recorded.sha256.as_deref(), Some(digest.as_str()));
        assert_eq!(
            recorded.auth_dropped.as_deref(),
            Some("cross_host_redirect")
        );

        // No redirect: the resolved URL equals the source and is not recorded.
        let direct = job(
            "https://example.test/weights",
            "https://example.test/weights",
            &target,
        );
        record_meta(
            &meta_path,
            &direct,
            &negotiated(None, Some(42), None),
            "https://example.test/weights",
            None,
        )
        .await;
        let raw = fs::read_to_string(&meta_path).expect("meta sidecar");
        assert!(!raw.contains("resolved_url"), "{raw}");
        let recorded = read_meta(&meta_path).await.expect("sidecar parses");
        assert_eq!(recorded.resolved_url, None);
        assert_eq!(recorded.auth_dropped, None);
    }

    /// The sweep finds `models/{kind}/file.part` and reports the final
    /// target it reclaimed, but its walk is bounded: a partial nested more
    /// than four directories below the root is out of reach and untouched.
    #[test]
    fn sweep_walks_a_bounded_depth_and_reports_final_targets() {
        let dir = scratch("sweep-depth");
        let root = dir.path().join("models");
        let shallow = root.join("llm/x.gguf.part");
        fs::create_dir_all(shallow.parent().expect("parent")).expect("llm dir");
        write_file(&shallow, b"partial");
        write_file(&root.join("llm/x.gguf.part.meta.json"), b"{}");
        // Four directory levels below the root: still in reach.
        let deepest = root.join("a/b/c/d/ok.gguf.part");
        fs::create_dir_all(deepest.parent().expect("parent")).expect("deep dir");
        write_file(&deepest, b"partial");
        // Five levels below the root: beyond the bounded walk.
        let out_of_reach = root.join("a/b/c/d/e/hidden.gguf.part");
        fs::create_dir_all(out_of_reach.parent().expect("parent")).expect("deeper dir");
        write_file(&out_of_reach, b"partial");
        let aged = SystemTime::now() - Duration::from_hours(192);
        for part in [&shallow, &deepest, &out_of_reach] {
            set_mtime(part, aged);
        }
        assert_eq!(
            count_stale_parts(Some(&root)),
            2,
            "the bounded walk never reaches five levels down"
        );

        let mut removed = sweep_stale_parts(
            Some(&root),
            Some(STALE_PART_MAX_AGE),
            &HashSet::new(),
            SystemTime::now(),
        )
        .removed;
        removed.sort();
        let mut expected = vec![root.join("llm/x.gguf"), root.join("a/b/c/d/ok.gguf")];
        expected.sort();
        assert_eq!(removed, expected);
        assert!(!shallow.exists());
        assert!(!root.join("llm/x.gguf.part.meta.json").exists());
        assert!(!deepest.exists());
        assert!(out_of_reach.is_file());
    }

    /// No configured models root means no sweep and nothing to count.
    #[test]
    fn no_root_removes_nothing() {
        let live = HashSet::new();
        assert_eq!(
            sweep_stale_parts(None, Some(Duration::ZERO), &live, SystemTime::now()),
            SweepReport::default()
        );
        assert_eq!(count_stale_parts(None), 0);
    }

    /// An age that cannot be proven never deletes bytes: a partial whose
    /// mtime lies after `now` is kept and counted as young.
    #[test]
    fn a_partial_newer_than_now_is_kept() {
        let dir = scratch("sweep-future");
        let part = dir.path().join("model.gguf.part");
        write_file(&part, b"partial");
        let an_hour_ago = SystemTime::now() - Duration::from_secs(3_600);
        let report = sweep_stale_parts(
            Some(dir.path()),
            Some(Duration::ZERO),
            &HashSet::new(),
            an_hour_ago,
        );
        assert_eq!(report.kept_young, 1);
        assert!(report.removed.is_empty(), "removed: {:?}", report.removed);
        assert!(part.is_file());
    }

    /// The startup policy is one week and the threshold is inclusive: a
    /// partial exactly `STALE_PART_MAX_AGE` old is swept, one millisecond
    /// less is kept.
    #[test]
    fn the_sweep_age_threshold_is_inclusive() {
        assert_eq!(STALE_PART_MAX_AGE, Duration::from_hours(168));
        let dir = scratch("sweep-threshold");
        let part = dir.path().join("model.gguf.part");
        write_file(&part, b"partial");
        set_mtime(&part, SystemTime::now() - Duration::from_hours(192));
        // Read back the stamp the filesystem actually kept, so coarse
        // timestamp granularity cannot move the boundary.
        let mtime = fs::metadata(&part)
            .expect("stamp")
            .modified()
            .expect("mtime");
        let live = HashSet::new();
        let just_young = sweep_stale_parts(
            Some(dir.path()),
            Some(STALE_PART_MAX_AGE),
            &live,
            mtime + STALE_PART_MAX_AGE - Duration::from_millis(1),
        );
        assert_eq!((just_young.kept_young, just_young.removed.len()), (1, 0));
        assert!(part.is_file());
        let at_threshold = sweep_stale_parts(
            Some(dir.path()),
            Some(STALE_PART_MAX_AGE),
            &live,
            mtime + STALE_PART_MAX_AGE,
        );
        assert_eq!(at_threshold.removed, vec![dir.path().join("model.gguf")]);
        assert!(!part.exists());
    }
}
