//! Contract tests for the admin shared-library exporter
//! (`FEAT-shared-asset-export`): dry-run planning, symlink/hardlink/verified
//! copy/config-pointer execution, named fail-closed codes, dangling export
//! reporting, source/HF-cache immutability and admin scope enforcement.

// No lib target on this binary crate, so include the modules directly.
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
// arrives through the included routes module (a second `mod` would load
// the file twice)
use routes::runtime_config;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_registry::{LibraryMethod, LibraryPlan, RootKind};
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, set_env_var};
use serde_json::Value;
use sha2::{Digest, Sha256};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let base = honkbox_residency::bucket_dir("server-tests").expect("tmp bucket");
        let dir = base.join(format!(
            "hb-shared-library-export-{label}-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, bytes).expect("write fixture file");
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut out = BTreeMap::new();
    if root.exists() {
        collect_tree(root, root, &mut out);
    }
    out
}

fn collect_tree(root: &Path, current: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
    for entry in fs::read_dir(current).expect("read dir") {
        let path = entry.expect("entry").path();
        let relative = path.strip_prefix(root).expect("relative").to_path_buf();
        let meta = fs::symlink_metadata(&path).expect("lstat");
        if meta.file_type().is_symlink() {
            let target = fs::read_link(&path).expect("read link");
            out.insert(relative, Some(target.display().to_string().into_bytes()));
        } else if meta.is_dir() {
            out.insert(relative, None);
            collect_tree(root, &path, out);
        } else {
            out.insert(relative, Some(fs::read(&path).expect("read file")));
        }
    }
}

fn no_staging_files(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(".export.")
                && !Path::new(&name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp")),
            "staging file left behind: {}",
            entry.path().display()
        );
    }
}

#[test]
fn dry_run_returns_digest_size_method_destination_conflict_and_writes_nothing() {
    let dir = TempDir::new("dry-run");
    let source = dir.path().join("source/model.bin");
    let bytes = b"shared-library-dry-run-payload";
    write_file(&source, bytes);
    let data = dir.path().join("data");

    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("dry-run plan");
    assert_eq!(plan.method, LibraryMethod::VerifiedCopy);
    assert_eq!(
        plan.source_digest.as_deref(),
        Some(sha256_hex(bytes).as_str())
    );
    assert_eq!(plan.source_bytes, Some(bytes.len() as u64));
    assert_eq!(
        plan.path,
        data.join("Models/comfy/shared/model.bin"),
        "destination is routed under the honkbox Models root"
    );
    assert_eq!(plan.conflict_action, "create");
    assert!(!plan.dangling);
    assert!(!plan.wrote);
    assert!(!data.exists(), "dry-run must not create the library tree");
    assert!(!plan.path.exists(), "dry-run must not write destination");
    assert!(
        !plan.sidecar_path.as_deref().expect("sidecar path").exists(),
        "dry-run must not write sidecar"
    );
    assert!(source.is_file());

    // Same digest already at destination plans a skip without writing.
    let first = plan.execute().expect("execute first export");
    assert!(first.wrote);
    let second = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("second plan");
    assert_eq!(second.conflict_action, "skip");
    assert!(second.deduped);
    let skipped = second.execute().expect("skip existing");
    assert!(!skipped.wrote);
}

#[cfg(unix)]
#[test]
fn symlink_export_works_and_never_moves_source() {
    let dir = TempDir::new("symlink");
    let source = dir.path().join("source/model.bin");
    let bytes = b"symlink-export-bytes";
    write_file(&source, bytes);
    let data = dir.path().join("data");
    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:links/model.bin",
        &source,
        LibraryMethod::Symlink,
    )
    .expect("plan symlink");
    assert_eq!(plan.method.label(), "symlink");
    let outcome = plan.execute().expect("execute symlink");
    assert!(outcome.wrote);
    let dest = &outcome.path;
    assert!(
        fs::symlink_metadata(dest)
            .expect("lstat")
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        fs::read_link(dest).expect("readlink"),
        fs::canonicalize(&source).expect("canonical")
    );
    assert_eq!(fs::read(dest).expect("read through link"), bytes);
    assert!(source.is_file(), "source is never moved");
    let sidecar = outcome.sidecar_path.clone().expect("sidecar");
    assert!(sidecar.is_file());
    no_staging_files(dest.parent().expect("parent"));
}

#[test]
fn hardlink_export_works_on_one_device() {
    let dir = TempDir::new("hardlink");
    let source = dir.path().join("source/model.bin");
    let bytes = b"hardlink-export-bytes";
    write_file(&source, bytes);
    let data = dir.path().join("data");
    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Llm,
        "llm:shared/model.bin",
        &source,
        LibraryMethod::Hardlink,
    )
    .expect("plan hardlink");
    let outcome = plan.execute().expect("execute hardlink");
    assert!(outcome.wrote);
    assert!(outcome.path.is_file());
    assert!(
        !fs::symlink_metadata(&outcome.path)
            .expect("lstat")
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&outcome.path).expect("read dest"), bytes);
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let src_meta = fs::metadata(&source).expect("source meta");
        let dst_meta = fs::metadata(&outcome.path).expect("dest meta");
        assert_eq!(src_meta.dev(), dst_meta.dev());
        assert_eq!(src_meta.ino(), dst_meta.ino(), "hardlink shares the inode");
    }
    assert_eq!(fs::read(&source).expect("source"), bytes);
    no_staging_files(outcome.path.parent().expect("parent"));
}

#[cfg(unix)]
#[test]
fn cross_device_hardlink_is_refused_by_name_without_copy_fallback() {
    use std::os::unix::fs::MetadataExt;
    let shm = PathBuf::from("/dev/shm");
    assert!(shm.is_dir(), "cross-device fixture needs /dev/shm");
    let source_dir = shm.join(format!(
        "hb-shared-export-cross-device-{}-{}",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&source_dir).expect("create shm source dir");
    let source = source_dir.join("model.bin");
    let bytes = b"cross-device-source-bytes";
    write_file(&source, bytes);
    let dir = TempDir::new("cross-device");
    let data = dir.path().join("data");
    let source_dev = fs::metadata(&source).expect("source meta").dev();
    let data_dev = fs::metadata(dir.path()).expect("data meta").dev();
    assert_ne!(source_dev, data_dev, "fixture must span two devices");

    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::Hardlink,
    )
    .expect("plan cross-device hardlink");
    let err = plan.execute().expect_err("cross-device hardlink must fail");
    assert_eq!(err.code(), "cross-device-hardlink");
    assert_eq!(err.status(), 409);
    assert!(!plan.path.exists(), "no silent copy fallback");
    assert!(!plan.sidecar_path.as_deref().expect("sidecar").exists());
    assert_eq!(fs::read(&source).expect("source untouched"), bytes);
    fs::remove_dir_all(&source_dir).ok();
}

#[test]
fn verified_copy_is_staged_verified_and_committed_with_matching_digest() {
    let dir = TempDir::new("copy");
    let source = dir.path().join("source/model.bin");
    let bytes = vec![0x5au8; 1024 * 1024 + 137];
    write_file(&source, &bytes);
    let data = dir.path().join("data");
    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("plan copy");
    assert_eq!(plan.method.label(), "verified-copy");
    assert!(!plan.path.exists());
    let outcome = plan.execute().expect("execute copy");
    assert!(outcome.wrote);
    let copied = fs::read(&outcome.path).expect("read copy");
    assert_eq!(copied, bytes);
    assert_eq!(sha256_hex(&copied), sha256_hex(&bytes));
    assert_eq!(outcome.sidecar.sha256, sha256_hex(&bytes));
    assert_eq!(outcome.sidecar.bytes, bytes.len() as u64);
    assert!(outcome.sidecar_path.as_deref().expect("sidecar").is_file());
    assert_eq!(fs::read(&source).expect("source unchanged"), bytes);
    no_staging_files(outcome.path.parent().expect("parent"));

    // Verification happens on the staged copy before commit: if the source
    // changes after planning, the mismatch refuses and never creates dest.
    let stale_source = dir.path().join("source/stale.bin");
    write_file(&stale_source, b"planned-bytes");
    let stale_plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/stale.bin",
        &stale_source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("plan stale copy");
    write_file(&stale_source, b"changed-after-plan");
    let err = stale_plan
        .execute()
        .expect_err("staged verification must fail");
    assert_eq!(err.code(), "verify-mismatch");
    assert!(!stale_plan.path.exists(), "no in-place destination write");
    assert!(
        !stale_plan
            .sidecar_path
            .as_deref()
            .expect("sidecar")
            .exists()
    );
    no_staging_files(stale_plan.path.parent().expect("parent"));
}

#[test]
fn config_pointer_export_writes_pointer_reference() {
    let dir = TempDir::new("pointer");
    let source = dir.path().join("source/model.bin");
    let bytes = b"config-pointer-bytes";
    write_file(&source, bytes);
    let data = dir.path().join("data");
    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:pointers/model.bin",
        &source,
        LibraryMethod::ConfigPointer,
    )
    .expect("plan pointer");
    assert_eq!(plan.method.label(), "config-pointer");
    let outcome = plan.execute().expect("execute pointer");
    assert!(outcome.wrote);
    let pointer: Value =
        serde_json::from_slice(&fs::read(&outcome.path).expect("read pointer")).expect("json");
    assert_eq!(
        pointer["target"].as_str(),
        Some(
            fs::canonicalize(&source)
                .expect("canonical")
                .to_string_lossy()
                .as_ref()
        )
    );
    assert_eq!(pointer["sha256"].as_str(), Some(sha256_hex(bytes).as_str()));
    assert_eq!(pointer["bytes"].as_u64(), Some(bytes.len() as u64));
    assert_eq!(pointer["method"].as_str(), Some("config-pointer"));
    assert_eq!(fs::read(&source).expect("source unchanged"), bytes);
    no_staging_files(outcome.path.parent().expect("parent"));
}

#[test]
fn traversal_is_refused_with_named_code() {
    let dir = TempDir::new("traversal");
    let source = dir.path().join("source/model.bin");
    write_file(&source, b"traversal-source");
    let data = dir.path().join("data");
    for slug in [
        "../outside.bin",
        "comfy:../outside.bin",
        "comfy:shared/../../outside.bin",
        "comfy:/absolute/outside.bin",
    ] {
        let err = LibraryPlan::plan_export(
            &data,
            RootKind::Comfy,
            slug,
            &source,
            LibraryMethod::VerifiedCopy,
        )
        .expect_err("traversal must be refused");
        assert_eq!(err.code(), "invalid-slug", "slug {slug}");
    }
    assert!(!dir.path().join("outside.bin").exists());
    assert!(!data.exists());
}

#[cfg(unix)]
#[test]
fn symlink_escape_is_refused_with_named_code() {
    let dir = TempDir::new("escape");
    let source = dir.path().join("source/model.bin");
    write_file(&source, b"escape-source");
    let data = dir.path().join("data");
    let outside = dir.path().join("outside");
    fs::create_dir_all(data.join("Models/comfy")).expect("library dirs");
    fs::create_dir_all(&outside).expect("outside dir");
    std::os::unix::fs::symlink(&outside, data.join("Models/comfy/shared")).expect("escape symlink");

    let err = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect_err("symlinked destination ancestor must be refused");
    assert_eq!(err.code(), "symlink-escape");
    assert!(!outside.join("model.bin").exists());
    assert!(
        fs::read_dir(&outside)
            .expect("outside listing")
            .next()
            .is_none(),
        "nothing written outside the library root"
    );
}

#[test]
fn no_replace_race_is_refused_with_named_code() {
    let dir = TempDir::new("race");
    let source = dir.path().join("source/model.bin");
    let bytes = b"race-source";
    write_file(&source, bytes);
    let data = dir.path().join("data");
    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("plan creating export");
    assert_eq!(plan.conflict_action, "create");
    // Another actor creates the destination after the plan (the no-replace
    // race window); execution must refuse rather than overwrite.
    write_file(&plan.path, b"racer-wins");
    let err = plan.execute().expect_err("race must fail closed");
    assert_eq!(err.code(), "no-replace-race");
    assert_eq!(fs::read(&plan.path).expect("racer file"), b"racer-wins");
    assert!(!plan.sidecar_path.as_deref().expect("sidecar").exists());
    no_staging_files(plan.path.parent().expect("parent"));
}

#[cfg(unix)]
#[test]
fn dangling_export_is_reported_not_hidden() {
    let dir = TempDir::new("dangling");
    let source = dir.path().join("source/model.bin");
    write_file(&source, b"dangling-source");
    let data = dir.path().join("data");
    let dest = data.join("Models/comfy/shared/model.bin");
    fs::create_dir_all(dest.parent().expect("dest parent")).expect("dest dirs");
    std::os::unix::fs::symlink(dir.path().join("missing-target"), &dest)
        .expect("dangling destination symlink");

    let plan = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/model.bin",
        &source,
        LibraryMethod::VerifiedCopy,
    )
    .expect("plan reports dangling destination");
    assert!(plan.dangling, "dangling destination is reported in plan");
    assert_eq!(plan.conflict_action, "refuse");
    let err = plan.execute().expect_err("dangling destination refused");
    assert_eq!(err.code(), "dangling-export");
    assert_eq!(err.status(), 410);
    assert!(
        fs::symlink_metadata(&dest)
            .expect("dangling link preserved")
            .file_type()
            .is_symlink()
    );

    // A dangling source symlink is also reported, never treated as missing
    // silently or exported as valid bytes.
    let dangling_source = dir.path().join("source/dangling.bin");
    std::os::unix::fs::symlink(dir.path().join("nowhere"), &dangling_source)
        .expect("dangling source symlink");
    let err = LibraryPlan::plan_export(
        &data,
        RootKind::Comfy,
        "comfy:shared/source-dangling.bin",
        &dangling_source,
        LibraryMethod::VerifiedCopy,
    )
    .expect_err("dangling source reported");
    assert_eq!(err.code(), "dangling-export");
}

#[test]
fn export_never_writes_under_hf_cache_source() {
    let dir = TempDir::new("hf-cache");
    let hf_root = dir.path().join("hf");
    let snapshot = hf_root.join("hub/models--org--repo/snapshots/rev/model.gguf");
    let blob = hf_root.join("hub/models--org--repo/blobs/blob-digest");
    let bytes = b"hf-snapshot-model-bytes";
    write_file(&snapshot, bytes);
    write_file(&blob, bytes);
    let before = snapshot_tree(&hf_root);
    assert!(!before.is_empty());

    let data = dir.path().join("data");
    let methods = [
        LibraryMethod::VerifiedCopy,
        LibraryMethod::Hardlink,
        LibraryMethod::ConfigPointer,
        LibraryMethod::Symlink,
    ];
    for (index, method) in methods.into_iter().enumerate() {
        let slug = format!("comfy:shared/hf-export-{index}.gguf");
        let plan = LibraryPlan::plan_export(&data, RootKind::Comfy, &slug, &snapshot, method)
            .expect("plan export from HF cache");
        assert!(plan.path.starts_with(data.join("Models/comfy")));
        let outcome = plan.execute().expect("execute export from HF cache");
        assert!(outcome.wrote);
        assert!(outcome.path.starts_with(data.join("Models/comfy")));
    }
    let after = snapshot_tree(&hf_root);
    assert_eq!(after, before, "HF cache path set and bytes are untouched");
    assert!(
        !data.join("Models/comfy/shared").starts_with(&hf_root),
        "export destination is never in the HF cache layout"
    );
}

// ------------------------------------------------------------- admin HTTP

const ADMIN_ENV: &str = "HONKBOX_SL_EXPORT_ADMIN_KEY";
const RW_ENV: &str = "HONKBOX_SL_EXPORT_RW_KEY";
const LEGACY_ENV: &str = "HONKBOX_SL_EXPORT_LEGACY_KEY";
const ADMIN_KEY: &str = "sl-export-admin-key";
const RW_KEY: &str = "sl-export-rw-key";
const LEGACY_KEY: &str = "sl-export-legacy-key";

fn scoped_config(dir: &Path) -> config::LoadedConfig {
    let toml_path = dir.join("honkbox.toml");
    let toml = concat!(
        "[server]\n",
        "auth = \"bearer\"\n",
        "\n",
        "[auth]\n",
        "api_key_env = \"HONKBOX_SL_EXPORT_LEGACY_KEY\"\n",
        "\n",
        "[[auth.scopes]]\n",
        "api_key_env = \"HONKBOX_SL_EXPORT_ADMIN_KEY\"\n",
        "scopes = [\"admin\"]\n",
        "\n",
        "[[auth.scopes]]\n",
        "api_key_env = \"HONKBOX_SL_EXPORT_RW_KEY\"\n",
        "scopes = [\"read\", \"write\"]\n"
    );
    fs::write(&toml_path, toml).expect("write honkbox.toml");
    config::load(Some(toml_path), Some(dir.to_path_buf())).expect("load scoped config")
}

fn app(loaded: &config::LoadedConfig, root: &Path) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: loaded.auth.clone(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: Some(root.to_path_buf()),
        artifacts: Arc::new(crate::artifacts::Registry::new(
            Some(root.to_path_buf()),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(
            downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
                .expect("download manager"),
        ),
    })
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn http_export_requires_admin_and_dry_run_reports_without_writing() {
    let dir = TempDir::new("http");
    let loaded = scoped_config(dir.path());
    runtime_config::configure(&loaded);
    set_env_var(ADMIN_ENV, Some(ADMIN_KEY));
    set_env_var(RW_ENV, Some(RW_KEY));
    set_env_var(LEGACY_ENV, Some(LEGACY_KEY));

    let root = dir.path().join("data");
    fs::create_dir_all(&root).expect("data dir");
    let source = dir.path().join("source/model.bin");
    let bytes = b"http-export-payload";
    write_file(&source, bytes);
    let app = app(&loaded, &root);
    let server = TestServer::start(salvo_app::router(&app)).await;

    let body = serde_json::json!({
        "slug": "comfy:shared/model.bin",
        "root": "comfy",
        "source_path": source.display().to_string(),
        "method": "verified-copy",
        "dry_run": true,
    });
    let destination = root.join("Models/comfy/shared/model.bin");

    // Non-admin (read/write) key is refused with the named scope error and
    // writes nothing at all.
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .header("authorization", format!("Bearer {RW_KEY}"))
                .json(&body),
        )
        .await;
    let status = response.status;
    let text = response.text();
    assert_eq!(status, StatusCode::FORBIDDEN, "{text}");
    assert!(
        text.contains("insufficient_scope") && text.contains("admin"),
        "{text}"
    );
    assert!(!destination.exists());
    assert!(
        !root.join("Models").exists(),
        "unauthorized request wrote nothing"
    );

    // Missing token is refused too.
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .json(&body),
        )
        .await;
    assert_eq!(response.status, StatusCode::UNAUTHORIZED);
    assert!(!root.join("Models").exists());

    // Admin dry-run returns digest/size/method/destination/conflict action
    // and still writes nothing.
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .header("authorization", format!("Bearer {ADMIN_KEY}"))
                .json(&body),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let plan: Value = response.json().expect("dry-run JSON");
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["wrote"], false);
    assert_eq!(plan["method"], "verified-copy");
    assert_eq!(plan["source_digest"], sha256_hex(bytes));
    assert_eq!(plan["source_bytes"], bytes.len() as u64);
    assert_eq!(plan["destination"], destination.display().to_string());
    assert_eq!(plan["conflict_action"], "create");
    assert_eq!(plan["dangling"], false);
    assert!(!destination.exists(), "dry-run writes nothing");
    assert!(
        !root.join("Models").exists(),
        "dry-run creates no directories"
    );

    // dry_run is mandatory: omitting it is a 400 and never executes.
    let mut missing_dry_run = body.clone();
    missing_dry_run
        .as_object_mut()
        .expect("object")
        .remove("dry_run");
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .header("authorization", format!("Bearer {ADMIN_KEY}"))
                .json(&missing_dry_run),
        )
        .await;
    assert_eq!(
        response.status,
        StatusCode::BAD_REQUEST,
        "{}",
        response.text()
    );
    assert!(!destination.exists());

    // Admin execute writes the export; the source file stays where it was.
    let mut execute = body.clone();
    execute["dry_run"] = serde_json::json!(false);
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .header("authorization", format!("Bearer {ADMIN_KEY}"))
                .json(&execute),
        )
        .await;
    assert_eq!(response.status, StatusCode::OK, "{}", response.text());
    let result: Value = response.json().expect("execute JSON");
    assert_eq!(result["wrote"], true);
    assert_eq!(fs::read(&destination).expect("exported bytes"), bytes);
    assert!(source.is_file(), "user file is never moved");
    assert_eq!(fs::read(&source).expect("source bytes"), bytes);

    // Traversal over the route keeps its named code in the error envelope.
    let mut bad_slug = execute.clone();
    bad_slug["slug"] = serde_json::json!("comfy:../escape.bin");
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/shared-library/export"))
                .header("authorization", format!("Bearer {ADMIN_KEY}"))
                .json(&bad_slug),
        )
        .await;
    assert_eq!(
        response.status,
        StatusCode::BAD_REQUEST,
        "{}",
        response.text()
    );
    assert!(response.text().contains("invalid-slug"));

    server.shutdown().await;
    set_env_var(ADMIN_ENV, None);
    set_env_var(RW_ENV, None);
    set_env_var(LEGACY_ENV, None);
}
