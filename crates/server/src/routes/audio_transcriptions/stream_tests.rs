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

#[test]
fn fixed_plan_counts_windows_and_caps_allowed() {
    let plan = StreamWindowPlan::fixed(200_000, 16_000);
    assert_eq!(plan.windows_planned, 3);
    assert_eq!(plan.windows_allowed, 3);
    assert_eq!(plan.window_ms, STREAM_WINDOW_MS);
    assert_eq!(plan.source, StreamWindowSource::Fixed);
}

#[test]
fn plan_caps_allowed_at_frame_ceiling() {
    let plan = StreamWindowPlan::from_planned(STREAM_MAX_FRAMES + 5, StreamWindowSource::Fixed);
    assert_eq!(plan.windows_planned, STREAM_MAX_FRAMES + 5);
    assert_eq!(plan.windows_allowed, STREAM_MAX_FRAMES);
}

#[test]
fn fixed_plan_matches_chunker_for_degenerate_inputs() {
    let plan = StreamWindowPlan::fixed(0, 16_000);
    assert_eq!(plan.windows_planned, 0);
    assert_eq!(plan.windows_allowed, 0);
    assert_eq!(plan.source, StreamWindowSource::Fixed);
}

#[cfg(feature = "audio-vad")]
#[test]
fn plan_from_vad_source_keeps_counts_and_labels_source() {
    let plan = StreamWindowPlan::from_planned(12, StreamWindowSource::Vad);
    assert_eq!(plan.windows_planned, 12);
    assert_eq!(plan.windows_allowed, 12);
    assert_eq!(plan.source, StreamWindowSource::Vad);
}

#[test]
fn break_classification_splits_cancel_from_deadline() {
    assert_eq!(stream_exit_on_break(true), StreamExitReason::Cancelled);
    assert_eq!(stream_exit_on_break(false), StreamExitReason::Deadline);
    assert_ne!(stream_exit_on_break(true), stream_exit_on_break(false));
}

#[test]
fn exit_reasons_are_distinct_outcomes() {
    let all = [
        StreamExitReason::Completed,
        StreamExitReason::Cancelled,
        StreamExitReason::Deadline,
        StreamExitReason::ClientDisconnected,
        StreamExitReason::TranscribeError,
    ];
    for (i, a) in all.iter().enumerate() {
        for b in all.iter().skip(i + 1) {
            assert_ne!(a, b, "{a:?} and {b:?} must stay distinct");
        }
    }
}
