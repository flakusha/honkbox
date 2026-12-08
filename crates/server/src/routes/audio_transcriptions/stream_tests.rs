use super::*;

#[test]
fn fixed_windows_split_and_cover_all_samples() {
    // 16 kHz, 5 s window = 80_000 samples.
    let windows = fixed_windows(200_000, 16_000, STREAM_WINDOW_MS);
    assert_eq!(windows.len(), 3);
    assert_eq!(windows[0].start, 0);
    assert_eq!(windows[0].end - windows[0].start, 80_000);
    assert_eq!(windows[1].start, 80_000);
    assert_eq!(windows[2].end, 200_000);
    assert_eq!(windows[2].end_ms, samples_to_ms(200_000, 16_000));
}

#[test]
fn fixed_windows_accept_short_and_reject_degenerate_inputs() {
    let short = fixed_windows(25_000, 16_000, STREAM_WINDOW_MS);
    assert_eq!(short.len(), 1);
    assert_eq!(short[0].end, 25_000);
    assert_eq!(fixed_windows(0, 16_000, STREAM_WINDOW_MS).len(), 0);
    assert_eq!(fixed_windows(100, 0, STREAM_WINDOW_MS).len(), 0);
    assert_eq!(fixed_windows(100, 16_000, 0).len(), 0);
}

#[test]
fn total_duration_cap_yields_bounded_window_count() {
    let samples = ms_to_samples(STREAM_TOTAL_MS, 16_000);
    assert_eq!(samples_to_ms(samples, 16_000), STREAM_TOTAL_MS);
    let windows = fixed_windows(samples, 16_000, STREAM_WINDOW_MS);
    assert_eq!(
        windows.len(),
        usize::try_from(STREAM_TOTAL_MS / STREAM_WINDOW_MS).unwrap()
    );
    assert!(windows.len() <= STREAM_MAX_FRAMES);
}

#[test]
fn stream_frames_serialize_in_order_with_wire_phases() {
    let frame = TranscriptionStreamEvent {
        seq: 0,
        phase: TranscriptionStreamPhase::Partial,
        text: "hi".to_owned(),
        start_ms: 0,
        end_ms: 100,
    };
    let json = serde_json::to_string(&frame).unwrap();
    assert!(json.starts_with("{\"seq\":0,\"phase\":\"partial\""));
    assert!(json.contains("\"end_ms\":100"));
}

#[test]
fn stream_query_flag_defaults_off() {
    let query: AudioSampleRateQuery = serde_json::from_str(r#"{"sample_rate":8000}"#).unwrap();
    assert!(!query.stream.unwrap_or(false));
    let query: AudioSampleRateQuery = serde_json::from_str(r#"{"stream":true}"#).unwrap();
    assert_eq!(query.stream, Some(true));
}
