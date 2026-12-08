use super::*;

fn raw(speaker: &str, start: i64, end: i64, confidence: f32) -> (String, i64, i64, f32) {
    (speaker.to_owned(), start, end, confidence)
}

#[test]
fn samples_become_milliseconds_in_start_order() {
    // Two speakers interleaved: speaker_1 opens although speaker_0 is listed first.
    let turns = normalise(
        vec![
            raw("speaker_1", 0, 16_000, 0.9),
            raw("speaker_0", 8_000, 24_000, 0.5),
            raw("speaker_1", 32_000, 48_000, 0.7),
        ],
        16_000,
    );
    let spans: Vec<(&str, u64, u64)> = turns
        .iter()
        .map(|s| (s.speaker.as_str(), s.start_ms, s.end_ms))
        .collect();
    assert_eq!(
        spans,
        vec![
            ("speaker_1", 0, 1_000),
            ("speaker_0", 500, 1_500),
            ("speaker_1", 2_000, 3_000)
        ]
    );
}

#[test]
fn a_speaker_never_speaks_twice_at_one_instant() {
    let turns = normalise(
        vec![
            raw("speaker_0", 0, 16_000, 0.9),
            raw("speaker_0", 8_000, 12_000, 0.9),
            raw("speaker_0", 12_000, 32_000, 0.8),
        ],
        16_000,
    );
    assert_eq!(turns.len(), 2);
    assert_eq!((turns[1].start_ms, turns[1].end_ms), (1_000, 2_000));
}

#[test]
fn bad_spans_are_dropped_and_confidence_is_clamped() {
    let turns = normalise(
        vec![
            raw("speaker_0", 16_000, 8_000, 0.9),
            raw("speaker_0", 8_000, 8_000, 0.9),
            raw("", 0, 8_000, 0.9),
            raw("speaker_2", 0, 8_000, 7.0),
        ],
        16_000,
    );
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].speaker, "speaker_2");
    assert!((turns[0].confidence - 1.0).abs() <= f32::EPSILON);
}

#[test]
fn zero_rate_or_negative_offsets_never_panic() {
    assert_eq!(
        normalise(vec![raw("speaker_0", 0, 16_000, 1.0)], 0).len(),
        0
    );
    let turns = normalise(vec![raw("speaker_0", -5, 16_000, 1.0)], 16_000);
    assert_eq!(turns[0].start_ms, 0);
}

#[test]
fn empty_audio_is_rejected_before_any_model_load() {
    assert_eq!(diarize(&[], 16_000), Err(DiarizationError::Empty));
}

#[cfg(not(all(feature = "audio-cpp", feature = "audio-cpp-sortformer-diar-v2")))]
#[test]
fn a_build_without_the_family_answers_the_named_refusal() {
    const {
        assert!(!COMPILED);
    }
    assert_eq!(DIAR_FAMILIES.len(), 0);
    let err = diarize(&[0, 0, 0], 16_000).expect_err("uncompiled family must fail");
    let DiarizationError::Unsupported(message) = err else {
        panic!("expected Unsupported, got {err:?}");
    };
    assert!(message.contains("audio-cpp-diarization"), "{message}");
    assert!(message.contains(FAMILY), "{message}");
}
