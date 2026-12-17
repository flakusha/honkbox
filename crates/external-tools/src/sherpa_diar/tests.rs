use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// Unique per-test scratch directory; nothing is shared between tests.
fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-sherpa-diar-{}-{}-{tag}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[cfg(unix)]
fn fake_binary(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = scratch(tag);
    let path = dir.join("sherpa-onnx-diar-adapter");
    let staged = dir.join("adapter.staged");
    std::fs::write(&staged, script).expect("fake binary");
    let mut perms = std::fs::metadata(&staged).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&staged, perms).expect("chmod");
    std::fs::rename(staged, &path).expect("rename");
    path
}

fn write_config(tag: &str, body: &str) -> PathBuf {
    let dir = scratch(tag);
    let path = dir.join("diar.json");
    std::fs::write(&path, body).expect("config");
    path
}

const SEGMENTS_OK: &str = r#"{
  "model_version": "sherpa-onnx 1.10.30 3dspeaker_speakerdihard",
  "segments": [
    {"speaker": "0", "start": 1.25, "end": 3.5},
    {"speaker": "1", "start": 0.0, "end": 1.0, "confidence": 0.9},
    {"speaker": "speaker_0", "start": 3.5, "end": 4.0, "confidence": 1.5}
  ]
}"#;

#[test]
fn parse_output_sorts_clamps_and_normalizes_labels() {
    let (version, turns) = parse_output(SEGMENTS_OK).expect("parse");
    assert_eq!(
        version.as_deref(),
        Some("sherpa-onnx 1.10.30 3dspeaker_speakerdihard")
    );
    assert_eq!(turns.len(), 3);
    assert_eq!(turns[0].speaker, "speaker_1");
    assert_eq!((turns[0].start_ms, turns[0].end_ms), (0, 1_000));
    assert!((turns[0].confidence - 0.9).abs() < 1e-6);
    assert_eq!(turns[1].speaker, "speaker_0");
    assert_eq!((turns[1].start_ms, turns[1].end_ms), (1_250, 3_500));
    assert_eq!(turns[1].confidence, 0.0);
    assert_eq!((turns[2].start_ms, turns[2].end_ms), (3_500, 4_000));
    assert_eq!(turns[2].confidence, 1.0, "confidence clamped into 0..=1");
}

#[test]
fn parse_output_accepts_an_honest_empty_result() {
    let (version, turns) =
        parse_output(r#"{"model_version": "v9", "segments": []}"#).expect("parse");
    assert_eq!(version.as_deref(), Some("v9"));
    assert!(turns.is_empty(), "expected no turns");
}

#[test]
fn non_json_and_backwards_segments_are_named_errors() {
    let err = parse_output("not json").expect_err("named error");
    assert!(matches!(err, SherpaDiarError::Output(_)), "{err}");
    let err = parse_output(r#"{"segments": [{"speaker": "0", "start": 2.0, "end": 1.0}]}"#)
        .expect_err("named error");
    assert!(
        matches!(err, SherpaDiarError::Output(ref detail) if detail.contains("ends before")),
        "{err}"
    );
}

#[test]
fn argv_order_is_config_then_wav() {
    let args = diarize_args(Path::new("diar.json"), Path::new("clip.wav"));
    assert_eq!(args, vec!["--config", "diar.json", "--wav", "clip.wav"]);
    assert_eq!(adapter(), PathBuf::from(DEFAULT_ADAPTER));
}

#[test]
fn config_identity_tracks_exact_bytes() {
    let config = write_config("identity", r#"{"model": "a"}"#);
    let first = config_identity(&config).expect("hash");
    std::fs::write(&config, r#"{"model": "b"}"#).expect("rewrite");
    let second = config_identity(&config).expect("hash");
    assert_ne!(first, second);
    assert_eq!(first.len(), 64);
    let err = config_identity(&config.with_extension("missing")).expect_err("named error");
    assert!(matches!(err, SherpaDiarError::Io(_)), "{err}");
}

#[cfg(unix)]
#[test]
fn a_fake_adapter_round_trips_into_the_sidecar() {
    let dir = scratch("roundtrip");
    let bin = fake_binary(
        "roundtrip",
        &format!(
            "#!/bin/sh\nif [ \"$1\" != \"--config\" ] || [ \"$3\" != \"--wav\" ]; then exit 9; fi\nprintf '%s' '{}'\n",
            SEGMENTS_OK.replace('\n', " ")
        ),
    );
    let config = write_config("roundtrip", r#"{"cluster": "cosine"}"#);
    std::fs::write(dir.join("clip.wav"), b"fake wav bytes").expect("wav");
    let result = diarize(
        &bin,
        &dir,
        &config,
        Path::new("clip.wav"),
        &AtomicBool::new(false),
    )
    .expect("run");
    assert_eq!(result.engine_id, ENGINE_ID);
    assert_eq!(result.config_hash, config_identity(&config).expect("hash"));
    assert_eq!(result.speakers, vec!["speaker_1", "speaker_0"]);
    assert_eq!(result.duration_ms, 4_000);
    assert!(result.millis <= DEFAULT_DEADLINE.as_secs() + 1);

    let path = write_sidecar(&dir, &result).expect("sidecar");
    assert_eq!(
        path.file_name()
            .map(std::path::Path::new)
            .and_then(std::path::Path::to_str),
        Some(SIDECAR_FILE)
    );
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("read")).expect("json");
    assert_eq!(doc["schema"], json!(SIDECAR_SCHEMA));
    assert_eq!(doc["engine_id"], json!(ENGINE_ID));
    assert_eq!(doc["config_hash"], json!(result.config_hash));
    assert_eq!(doc["model_version"], json!(result.model_version));
    assert_eq!(doc["turns"].as_array().map(Vec::len), Some(3));
}

#[cfg(unix)]
#[test]
fn a_failing_adapter_is_a_named_failure() {
    let dir = scratch("failing");
    let bin = fake_binary("failing", "#!/bin/sh\necho 'model missing' >&2\nexit 3\n");
    let config = write_config("failing", "{}");
    let err = diarize(
        &bin,
        &dir,
        &config,
        Path::new("clip.wav"),
        &AtomicBool::new(false),
    )
    .expect_err("named");
    assert!(matches!(err, SherpaDiarError::Failed(3)), "{err}");
}

#[cfg(unix)]
#[test]
fn cancelling_a_hanging_adapter_returns_far_before_the_deadline() {
    // Sleeper that never reads the marker: only the wired cancel flag
    // (kill-on-cancel) stops it well before the 120 s deadline.
    let dir = scratch("cancel");
    let bin = fake_binary("cancel", "#!/bin/sh\nexec sleep 30\n");
    let config = write_config("cancel", "{}");
    let flag = std::sync::Arc::new(AtomicBool::new(false));
    let writer = flag.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(120));
        writer.store(true, Ordering::Release);
    });
    let started = Instant::now();
    let err = diarize(&bin, &dir, &config, Path::new("clip.wav"), &flag).expect_err("cancelled");
    let elapsed = started.elapsed();
    assert!(
        matches!(err, SherpaDiarError::Failed(_)),
        "{err} after {elapsed:?}"
    );
    assert!(dir.join("cancel").is_file(), "marker still written");
    assert!(
        elapsed < Duration::from_secs(5),
        "cancel must kill fast, not at the deadline: {elapsed:?}"
    );
}

#[test]
fn a_missing_adapter_is_a_process_error() {
    let dir = scratch("missing");
    let config = write_config("missing", "{}");
    let bin = dir.join("no-such-adapter");
    let err = diarize(
        &bin,
        &dir,
        &config,
        Path::new("clip.wav"),
        &AtomicBool::new(false),
    )
    .expect_err("named");
    assert!(
        matches!(err, SherpaDiarError::Process(ProcessError::Unavailable(_))),
        "{err}"
    );
}

/// Live round trip: needs the operator's sherpa-onnx adapter, a segmentation
/// model and a real WAV. Never run in CI; no download happens here.
#[test]
#[ignore = "live sherpa-onnx adapter + model required"]
fn live_adapter_round_trip() {
    let dir = scratch("live");
    let config = write_config("live", "{}");
    let result = diarize(
        &adapter(),
        &dir,
        &config,
        Path::new("bounded-sample.wav"),
        &AtomicBool::new(false),
    )
    .expect("live run");
    let path = write_sidecar(&dir, &result).expect("sidecar");
    println!("sidecar: {}", path.display());
}
