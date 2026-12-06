//! TASK-voice-turn-detection integration tests.
//!
//! Each test owns its own VAD-frame/STT-partial fixture and detector instance:
//! no audio hardware, models, fixed ports, or shared state; dropping a detector
//! drops all timer state cleanly.

#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/voice_turn_detection.rs"]
mod voice_turn_detection;

use honkbox_audio_worker::VadFrameDecision;
use voice_turn_detection::{
    EndOfUtteranceReason, MAX_MIN_SPEECH_MS, MAX_PARTIALS_PER_TURN, MAX_SILENCE_TIMEOUT_MS,
    SEMANTIC_STOP_POLICY, SttPartial, TurnDetectorConfig, TurnDetectorError, TurnEventKind,
    VadFrameInput, VoiceTurnDetector,
};

fn vad(
    seq: u64,
    offset_ms: u64,
    duration_ms: u32,
    speech_prob: f32,
    wall_time_ms: u64,
) -> VadFrameInput {
    VadFrameInput {
        frame: VadFrameDecision {
            seq,
            offset_ms,
            duration_ms,
            speech_prob,
        },
        wall_time_ms,
    }
}

#[test]
fn sustained_speech_and_silence_hangover_emit_named_end_of_utterance() {
    let config = TurnDetectorConfig {
        speech_threshold: 0.5,
        min_speech_ms: 96,
        silence_timeout_ms: 128,
        max_turn_duration_ms: 5_000,
        root_seed: 42,
    };
    let mut detector = VoiceTurnDetector::new(config).expect("valid config");

    // 3 × 32 ms speech = 96 ms reaches min_speech_ms on the third frame.
    assert_eq!(
        detector.ingest_vad(vad(1, 0, 32, 0.9, 1_000)).unwrap(),
        None
    );
    assert_eq!(
        detector.ingest_vad(vad(2, 32, 32, 0.85, 1_032)).unwrap(),
        None
    );
    let started = detector
        .ingest_vad(vad(3, 64, 32, 0.92, 1_064))
        .unwrap()
        .expect("turn should open once min_speech_ms is met");
    assert_eq!(started.kind, TurnEventKind::TurnStarted);
    assert_eq!(started.speech_ms, 96);
    assert_eq!(started.semantic_stop, SEMANTIC_STOP_POLICY);
    assert!(detector.is_in_turn());

    detector
        .ingest_partial(SttPartial {
            seq: 1,
            offset_ms: 96,
            wall_time_ms: 1_090,
            text: "turn on".to_owned(),
            is_final: false,
        })
        .unwrap();
    detector
        .ingest_partial(SttPartial {
            seq: 2,
            offset_ms: 128,
            wall_time_ms: 1_120,
            text: "turn on the lamp".to_owned(),
            is_final: true,
        })
        .unwrap();

    // 4 × 32 ms silence = 128 ms hits silence_timeout_ms on the fourth silence frame.
    assert_eq!(
        detector.ingest_vad(vad(4, 96, 32, 0.1, 1_130)).unwrap(),
        None
    );
    assert_eq!(
        detector.ingest_vad(vad(5, 128, 32, 0.05, 1_162)).unwrap(),
        None
    );
    assert_eq!(
        detector.ingest_vad(vad(6, 160, 32, 0.1, 1_194)).unwrap(),
        None
    );
    let ended = detector
        .ingest_vad(vad(7, 192, 32, 0.0, 1_226))
        .unwrap()
        .expect("end_of_utterance after hangover timeout");
    assert_eq!(ended.kind, TurnEventKind::EndOfUtterance);
    assert_eq!(ended.turn_id, started.turn_id);
    assert_eq!(ended.reason, Some(EndOfUtteranceReason::SilenceTimeout));
    assert_eq!(ended.transcript, "turn on the lamp");
    assert_eq!(ended.partials_count, 2);
    assert_eq!(ended.silence_ms, 128);
    assert_eq!(ended.seq, 1);
    assert_eq!(ended.wall_time_ms, 1_226);
    assert!(!detector.is_in_turn());
}

#[test]
fn brief_backchannel_below_min_speech_does_not_open_turn() {
    let config = TurnDetectorConfig {
        min_speech_ms: 160,
        silence_timeout_ms: 96,
        ..TurnDetectorConfig::default()
    };
    let mut detector = VoiceTurnDetector::new(config).expect("valid config");

    // Two 32 ms speech frames (64 ms < 160 ms) followed by silence reset cleanly.
    assert_eq!(detector.ingest_vad(vad(1, 0, 32, 0.8, 100)).unwrap(), None);
    assert_eq!(detector.ingest_vad(vad(2, 32, 32, 0.8, 132)).unwrap(), None);
    assert_eq!(detector.ingest_vad(vad(3, 64, 32, 0.1, 164)).unwrap(), None);
    assert!(!detector.is_in_turn());
}

#[test]
fn replay_hash_and_turn_id_are_deterministic_and_exclude_wall_clock_and_seq() {
    let run = |wall_offset: u64, seq_offset: u64| {
        let mut detector = VoiceTurnDetector::new(TurnDetectorConfig {
            min_speech_ms: 64,
            silence_timeout_ms: 64,
            root_seed: 777,
            ..TurnDetectorConfig::default()
        })
        .expect("detector");
        let started = detector
            .ingest_vad(vad(seq_offset + 1, 0, 64, 0.9, wall_offset + 10))
            .unwrap()
            .expect("started");
        detector
            .ingest_partial(SttPartial {
                seq: seq_offset + 1,
                offset_ms: 64,
                wall_time_ms: wall_offset + 20,
                text: "hello there".to_owned(),
                is_final: false,
            })
            .unwrap();
        let ended = detector
            .ingest_vad(vad(seq_offset + 2, 64, 64, 0.1, wall_offset + 90))
            .unwrap()
            .expect("ended");
        (started, ended)
    };

    let (start_a, end_a) = run(1_000, 0);
    let (start_b, end_b) = run(999_000, 500);
    assert_eq!(start_a.turn_id, start_b.turn_id);
    assert_eq!(end_a.turn_id, end_b.turn_id);
    assert_ne!(end_a.wall_time_ms, end_b.wall_time_ms);
    assert_eq!(start_a.replay_hash, start_b.replay_hash);
    assert_eq!(end_a.replay_hash, end_b.replay_hash);
}

#[test]
fn bounded_timers_max_turn_duration_and_invalid_inputs_are_enforced() {
    assert!(matches!(
        VoiceTurnDetector::new(TurnDetectorConfig {
            silence_timeout_ms: MAX_SILENCE_TIMEOUT_MS + 1,
            ..TurnDetectorConfig::default()
        }),
        Err(TurnDetectorError::InvalidConfig(_))
    ));
    assert!(matches!(
        VoiceTurnDetector::new(TurnDetectorConfig {
            min_speech_ms: MAX_MIN_SPEECH_MS + 1,
            ..TurnDetectorConfig::default()
        }),
        Err(TurnDetectorError::InvalidConfig(_))
    ));

    let mut detector = VoiceTurnDetector::new(TurnDetectorConfig {
        min_speech_ms: 50,
        silence_timeout_ms: 500,
        max_turn_duration_ms: 150,
        root_seed: 9,
        ..TurnDetectorConfig::default()
    })
    .expect("valid bounded config");
    assert!(
        detector
            .ingest_vad(vad(1, 0, 50, 0.9, 10))
            .unwrap()
            .is_some()
    );
    assert!(
        detector
            .ingest_vad(vad(2, 50, 50, 0.9, 60))
            .unwrap()
            .is_none()
    );
    let forced = detector
        .ingest_vad(vad(3, 100, 50, 0.9, 110))
        .unwrap()
        .expect("hard max_turn_duration_ms cap must close the turn");
    assert_eq!(forced.kind, TurnEventKind::EndOfUtterance);
    assert_eq!(forced.reason, Some(EndOfUtteranceReason::MaxTurnDuration));
    assert!(!detector.is_in_turn());

    // Out-of-order VAD sequence is refused by name.
    assert!(matches!(
        detector.ingest_vad(vad(2, 150, 50, 0.9, 160)),
        Err(TurnDetectorError::OutOfOrderSequence { stream: "vad", .. })
    ));

    // Bounded partial count is enforced.
    assert!(
        detector
            .ingest_vad(vad(4, 200, 50, 0.9, 210))
            .unwrap()
            .is_some()
    );
    for seq in 1..=u64::from(MAX_PARTIALS_PER_TURN) {
        detector
            .ingest_partial(SttPartial {
                seq,
                offset_ms: 200,
                wall_time_ms: 210 + seq,
                text: "word".to_owned(),
                is_final: false,
            })
            .unwrap();
    }
    assert!(matches!(
        detector.ingest_partial(SttPartial {
            seq: u64::from(MAX_PARTIALS_PER_TURN) + 1,
            offset_ms: 200,
            wall_time_ms: 999,
            text: "overflow".to_owned(),
            is_final: false,
        }),
        Err(TurnDetectorError::PartialsLimitExceeded {
            cap: MAX_PARTIALS_PER_TURN
        })
    ));
}
