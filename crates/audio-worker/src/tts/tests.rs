use super::*;

fn req(text: &str) -> SynthesizeRequest {
    SynthesizeRequest {
        model: "stub".into(),
        text: text.into(),
        voice: None,
        sample_rate: None,
    }
}

#[test]
fn stub_roundtrip() {
    let tts = StubTts;
    assert_eq!(tts.backend_id(), "stub-tts");
    let out = tts.synthesize(&req("hello")).unwrap();
    assert_eq!(out.sample_rate, 24_000);
    assert_eq!(out.pcm16.len(), 24_000);
    assert!(out.pcm16.iter().any(|&s| s != 0)); // oscillates
    // deterministic: same input, same output
    assert_eq!(out.pcm16, tts.synthesize(&req("hello")).unwrap().pcm16);
    // honors requested rate
    let out8 = tts
        .synthesize(&SynthesizeRequest {
            sample_rate: Some(8000),
            ..req("hi")
        })
        .unwrap();
    assert_eq!((out8.sample_rate, out8.pcm16.len()), (8000, 8000));
}

#[test]
fn stub_rejects_empty() {
    assert!(matches!(StubTts.synthesize(&req("")), Err(TtsError::Empty)));
    assert!(matches!(
        StubTts.synthesize(&req("   ")),
        Err(TtsError::Empty)
    ));
}

#[test]
fn kokoro_load_missing_file_errors() {
    let err = KokoroTts::load(Path::new("/nonexistent/kokoro")).unwrap_err();
    assert!(matches!(err, TtsError::Io(_)));
}
