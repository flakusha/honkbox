use super::*;

fn req() -> TranscribeRequest {
    TranscribeRequest {
        model: "stub".into(),
        language: None,
        translate: false,
    }
}

#[test]
fn stub_roundtrip() {
    let stt = StubStt;
    assert_eq!(stt.backend_id(), "stub-stt");
    let pcm = vec![0i16; 16_000];
    let t = stt.transcribe(&pcm, 16_000, &req()).unwrap();
    assert_eq!(t.backend_id, "stub-stt");
    assert_eq!(t.text, "stub transcription");
    assert_eq!(t.segments.len(), 1);
    assert_eq!((t.segments[0].start_ms, t.segments[0].end_ms), (0, 1000));
}

#[test]
fn stub_rejects_empty() {
    assert!(matches!(
        StubStt.transcribe(&[], 16_000, &req()),
        Err(SttError::Empty)
    ));
}

#[test]
fn stub_rejects_zero_sample_rate_like_whisper() {
    // Same input contract as the whisper backend: a zero rate is a named
    // `Format` rejection, never a silent 1 Hz substitution.
    let pcm = vec![0i16; 16];
    assert!(matches!(
        StubStt.transcribe(&pcm, 0, &req()),
        Err(SttError::Format(_))
    ));
}

#[test]
fn whisper_load_missing_file_errors() {
    let err = WhisperStt::load(Path::new("/nonexistent/ggml-tiny.bin")).unwrap_err();
    assert!(matches!(err, SttError::Io(_)));
}

#[test]
fn whisper_label_is_compiled_truth_never_a_runtime_vulkan_claim() {
    // Runtime device probe unavailable in vendored whisper-rs-sys 0.15:
    // the label must say "compiled", never plain "whisper-vulkan".
    assert_eq!(whisper_backend_id(true, false), "whisper-vulkan-compiled");
    assert_eq!(whisper_backend_id(true, true), "whisper-cpu");
    assert_eq!(whisper_backend_id(false, false), "whisper-cpu");
    assert_eq!(whisper_backend_id(false, true), "whisper-cpu");
}
