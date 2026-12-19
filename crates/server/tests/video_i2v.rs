//! `POST /v1/jobs/video-frames` contract tests (`FEAT-video-i2v-frames`).
//!
//! Covers the happy paths through the Salvo `TestServer` (an existing job
//! bundle PNG artifact as init image, and a bounded data URI), rejected
//! over-cap requests and bad init images that never register a job, and the
//! pre-existing direct `jobs::video_frames` bundle pipeline. Deterministic:
//! fixed seeds, per-test data dirs, no clock or network dependence.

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
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[allow(dead_code)]
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[path = "support/listener.rs"]
mod listener;

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use honkbox_api_types::{ModelCatalog, ModelCatalogEntry, VideoFramesAccepted};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use honkbox_sd_core::{GeneratedImage, OutputFormat, encode_image_ref};
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use routes::{AppConfig, AuthConfig};

/// The admission ledger is process-global with one SD slot; serialize the
/// accepted-job tests so a sibling job cannot turn a 202 into a 429.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

fn temp_data_dir(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-video-i2v-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp data dir");
    dir
}

fn base_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::<ModelCatalogEntry>::new(),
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
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir,
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            None,
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

async fn post(app: &Arc<AppConfig>, body: Value) -> (StatusCode, Option<String>, Value) {
    let server = TestServer::start(salvo_app::router(app)).await;
    let response = server.post_json("/v1/jobs/video-frames", &body).await;
    server.shutdown().await;
    let job_id = response
        .headers
        .get("x-job-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    (
        response.status,
        job_id,
        response.json().unwrap_or(Value::Null),
    )
}

fn error_code(body: &Value) -> &str {
    body["error"]["code"].as_str().unwrap_or_default()
}

fn gradient_png() -> (GeneratedImage, Vec<u8>) {
    let rgba = (0..16u8)
        .flat_map(|y| {
            (0..16u8).flat_map(move |x| [x.wrapping_mul(16), y.wrapping_mul(16), 128, 255])
        })
        .collect();
    let init = GeneratedImage {
        width: 16,
        height: 16,
        rgba,
    };
    let png = encode_image_ref(&init, OutputFormat::Png, 90).expect("gradient PNG");
    (init, png)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

/// Bundle dirs whose last-written sidecar (`timeline.otio`) is present.
fn wait_for_bundles(data_dir: &Path, expected: usize) -> Vec<PathBuf> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(data_dir.join("jobs")).map_or_else(
            |_| Vec::new(),
            |entries| {
                entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.join("timeline.otio").is_file())
                    .collect()
            },
        );
        dirs.sort();
        if dirs.len() >= expected {
            return dirs;
        }
        assert!(
            Instant::now() < deadline,
            "video bundle never landed (found {}, expected {expected})",
            dirs.len()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Wait until the worker dropped the registry guard/lease after committing.
fn wait_for_job_release(job_id: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let live = jobs_registry::global().list();
        if !live.iter().any(|job| job.id == job_id) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "video job {job_id} stayed registered after committing its bundle"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[tokio::test]
async fn happy_path_artifact_ref_writes_deterministic_bundle() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("happy-artifact");
    let (_, init_png) = gradient_png();
    // A previously generated job bundle PNG artifact the route references.
    let init_bundle = ulid::Ulid::new().to_string();
    let init_dir = data_dir.join("jobs").join(&init_bundle);
    std::fs::create_dir_all(&init_dir).expect("init bundle dir");
    std::fs::write(init_dir.join("final_00.png"), &init_png).expect("init artifact png");

    let body = json!({
        "init_image": {"artifact": {"bundle": init_bundle, "name": "final_00.png"}},
        "prompt": "a lantern",
        "seed": 7,
        "fps": 12,
        "width": 16,
        "height": 16,
        "frames": 5,
        "checkpoint": "stub",
    });
    let app = Arc::new(base_config(Some(data_dir.clone())));
    let (status, job_id, response) = post(&app, body).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{response}");
    let accepted: VideoFramesAccepted = serde_json::from_value(response).expect("accepted body");
    assert_eq!(accepted.status, "queued");
    assert_eq!((accepted.width, accepted.height), (16, 16));
    assert_eq!(accepted.fps, 12);
    assert_eq!(accepted.timeline, "timeline.json");
    assert_eq!(accepted.otio, "timeline.otio");
    assert_eq!(
        accepted.frames,
        vec![
            "frame_00.png",
            "frame_01.png",
            "frame_02.png",
            "frame_03.png",
            "frame_04.png"
        ]
    );
    assert_eq!(job_id.as_deref(), Some(accepted.job_id.as_str()));

    let bundle = wait_for_bundles(&data_dir, 1).remove(0);
    wait_for_job_release(&accepted.job_id);

    assert_eq!(bundle.parent(), Some(data_dir.join("jobs").as_path()));
    assert_ne!(bundle, init_dir, "video bundle is a new job dir");
    for frame in &accepted.frames {
        let bytes = std::fs::read(bundle.join(frame)).expect("frame committed");
        assert_eq!(&bytes[1..4], b"PNG", "{frame} is a PNG");
        let decoded = image::load_from_memory(&bytes).expect("frame decodes");
        assert_eq!((decoded.width(), decoded.height()), (16, 16));
    }
    let timeline: Value = serde_json::from_slice(
        &std::fs::read(bundle.join("timeline.json")).expect("timeline sidecar"),
    )
    .expect("timeline JSON");
    assert_eq!(timeline["schema"], "honkbox.video-frames/1");
    assert_eq!(timeline["engine"], "cpu");
    assert_eq!(timeline["prompt"], "a lantern");
    assert_eq!(timeline["seed"], 7);
    assert_eq!(timeline["checkpoint"], "stub");
    assert_eq!(timeline["fps"], 12);
    assert_eq!(timeline["width"], 16);
    assert_eq!(timeline["height"], 16);
    assert_eq!(timeline["frame_count"], 5);
    assert_eq!(timeline["init_sha256"], sha256_hex(&init_png));

    let otio: Value =
        serde_json::from_slice(&std::fs::read(bundle.join("timeline.otio")).expect("OTIO sidecar"))
            .expect("OTIO JSON");
    let clips = otio["tracks"]["children"][0]["children"]
        .as_array()
        .expect("track children");
    assert_eq!(clips.len(), 5, "one clip per committed frame");
    for (index, clip) in clips.iter().enumerate() {
        assert_eq!(
            clip["media_reference"]["target_url"],
            accepted.frames[index]
        );
        assert_eq!(clip["source_range"]["start_time"]["rate"], 12.0);
    }
    assert!(
        std::fs::read_dir(&bundle)
            .expect("list bundle")
            .all(|entry| entry.is_ok_and(|entry| {
                !entry
                    .path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
            })),
        "no .part leftovers"
    );
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn data_uri_init_defaults_and_replays_byte_identically() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("data-uri");
    let (_, init_png) = gradient_png();
    let data_uri = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&init_png)
    );
    let body = json!({
        "init_image": {"data_uri": data_uri},
        "prompt": "a lantern",
        "frames": 5,
        "seed": 7,
    });
    let app = Arc::new(base_config(Some(data_dir.clone())));
    let (status, _, first_response) = post(&app, body.clone()).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{first_response}");
    let first: VideoFramesAccepted =
        serde_json::from_value(first_response).expect("first accepted");
    assert_eq!((first.width, first.height), (16, 16));
    assert_eq!(first.fps, 24, "fps defaults to 24");
    wait_for_bundles(&data_dir, 1);
    wait_for_job_release(&first.job_id);

    let (status, _, second_response) = post(&app, body).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{second_response}");
    let second: VideoFramesAccepted =
        serde_json::from_value(second_response).expect("second accepted");
    assert_eq!(second.frames, first.frames);
    let bundles = wait_for_bundles(&data_dir, 2);
    wait_for_job_release(&second.job_id);
    assert_eq!(bundles.len(), 2);
    for name in first
        .frames
        .iter()
        .map(String::as_str)
        .chain(["timeline.json", "timeline.otio"])
    {
        assert_eq!(
            std::fs::read(bundles[0].join(name)).expect("first bundle file"),
            std::fs::read(bundles[1].join(name)).expect("second bundle file"),
            "{name} must be byte-identical for the same request"
        );
    }
    let timeline: Value = serde_json::from_slice(
        &std::fs::read(bundles[0].join("timeline.json")).expect("timeline sidecar"),
    )
    .expect("timeline JSON");
    assert_eq!(timeline["seed"], 7);
    assert_eq!(timeline["fps"], 24);
    assert_eq!(timeline["checkpoint"], Value::Null);
    assert_eq!(timeline["init_sha256"], sha256_hex(&init_png));
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn over_cap_request_is_rejected_without_job_registration() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("over-cap");
    let (_, init_png) = gradient_png();
    let data_uri = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&init_png)
    );
    let app = Arc::new(base_config(Some(data_dir.clone())));
    for (body, fragment) in [
        (
            json!({"init_image": {"data_uri": data_uri}, "prompt": "a lantern", "frames": 98}),
            "frames 98 outside",
        ),
        (
            json!({
                "init_image": {"data_uri": data_uri},
                "prompt": "a lantern",
                "frames": 5,
                "width": 2048,
                "height": 16,
            }),
            "width 2048 outside",
        ),
        (
            json!({"init_image": {"data_uri": data_uri}, "prompt": "a lantern", "frames": 4}),
            "frames 4 outside",
        ),
    ] {
        let (status, job_id, response) = post(&app, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {response}");
        assert_eq!(error_code(&response), "invalid_video_frames_request");
        assert!(job_id.is_none(), "rejected request registers no job");
        let message = response["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(fragment), "{body}: {message}");
        assert!(
            jobs_registry::global().list().is_empty(),
            "a rejected request never enters the registry"
        );
        assert!(
            !data_dir.join("jobs").exists(),
            "a rejected request writes no bundle"
        );
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

#[tokio::test]
async fn bad_init_image_is_rejected_without_job_registration() {
    let _guard = SLOT_LOCK.lock().await;
    let data_dir = temp_data_dir("bad-init");
    let (_, init_png) = gradient_png();
    let data_uri = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&init_png)
    );
    let valid_bundle = ulid::Ulid::new().to_string();
    let app = Arc::new(base_config(Some(data_dir.clone())));
    for (body, fragment) in [
        (
            json!({
                "init_image": {"artifact": {"bundle": "not-a-ulid", "name": "final_00.png"}},
                "prompt": "a lantern",
                "frames": 5,
            }),
            "26-character Crockford ULID",
        ),
        (
            json!({
                "init_image": {"artifact": {"bundle": valid_bundle, "name": "final_00.png"}},
                "prompt": "a lantern",
                "frames": 5,
            }),
            "not found",
        ),
        (
            json!({
                "init_image": {"artifact": {"bundle": valid_bundle, "name": "final_00.txt"}},
                "prompt": "a lantern",
                "frames": 5,
            }),
            "top-level .png",
        ),
        (
            json!({
                "init_image": {"data_uri": "data:image/png;base64,bm90IGEgcG5n"},
                "prompt": "a lantern",
                "frames": 5,
            }),
            "init image undecodable",
        ),
        (
            json!({
                "init_image": {"data_uri": data_uri},
                "prompt": "a lantern",
                "frames": 5,
                "width": 32,
                "height": 16,
            }),
            "asked for 32x16",
        ),
    ] {
        let (status, job_id, response) = post(&app, body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body} -> {response}");
        assert_eq!(error_code(&response), "invalid_video_frames_request");
        assert!(job_id.is_none(), "bad init image registers no job");
        let message = response["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(fragment), "{body}: {message}");
        assert!(
            jobs_registry::global().list().is_empty(),
            "a bad init image never enters the registry"
        );
        assert!(
            !data_dir.join("jobs").exists(),
            "a bad init image writes no bundle"
        );
    }
    std::fs::remove_dir_all(&data_dir).ok();
}

/// The route reuses the pre-existing direct bundle pipeline unchanged: a
/// `jobs::video_frames` call with the same init image still commits the same
/// frame names and sidecars.
#[test]
fn pre_existing_video_frames_bundle_pipeline_is_unchanged() {
    let data_dir = temp_data_dir("direct-pipeline");
    let (_, init_png) = gradient_png();
    let decoded = jobs::video_frames::decode_init_png(&init_png).expect("decode init");
    let valid = jobs::video_frames::validate_job(&jobs::video_frames::VideoFramesJob {
        prompt: "a lantern".to_owned(),
        seed: 7,
        fps: 24,
        width: 16,
        height: 16,
        frames: 5,
        checkpoint: Some("stub".to_owned()),
    })
    .expect("valid job");
    let live = AtomicBool::new(false);
    let frames = jobs::video_frames::render_cpu_frames(&decoded, valid.frames, valid.seed, &live)
        .expect("render");
    let frames_png = jobs::video_frames::encode_frames_png(&frames).expect("encode");
    let sidecar = jobs::video_frames::build_sidecar(&valid, &sha256_hex(&init_png));
    let (dir, names) =
        jobs::video_frames::write_video_bundle(&data_dir, &frames_png, &sidecar, &live)
            .expect("bundle");
    assert_eq!(
        names,
        jobs::video_frames::layout_for(5, false).unwrap().frames
    );
    for name in &names {
        assert!(dir.join(name).is_file(), "{name} committed");
    }
    assert!(dir.join("timeline.json").is_file());
    assert!(dir.join("timeline.otio").is_file());
    std::fs::remove_dir_all(&data_dir).ok();
}
