//! `TASK-voice-barge-in-contract`: sustained user speech during TTS
//! playback cancels the TTS and LLM stages by name and keeps the STT
//! partials; short backchannel blips cancel nothing; played-audio
//! timestamps are published for consumer AEC. STT, TTS and LLM stages run
//! over the landed stub pipelines; each stage runner polls its own
//! `StageTokens` flag (the LLM stream also aborts its `StubLlm`). No mic,
//! speaker, model, GPU, fixed port, or process-global cancel state.

#[path = "../src/voice_barge_in.rs"]
mod voice_barge_in;

use honkbox_api_types::{
    BargeInVerdict, StageCancelReason, VoiceEvent, VoiceEventType, VoiceStage,
};
use honkbox_audio_worker::{
    SttPipeline, StubStt, StubTts, SynthesizeRequest, TranscribeRequest, TtsPipeline,
};
use honkbox_llm_worker::{ChatMessage, ChatRequest, LlmPipeline, StubLlm};
use voice_barge_in::{
    BoundedEventSink, DEFAULT_MIN_SPEECH_MS, DEFAULT_SINK_CAPACITY, Playback, VoiceTurn,
};

const RATE: u32 = 16_000;

fn stt_request() -> TranscribeRequest {
    TranscribeRequest {
        model: String::new(),
        language: None,
        translate: false,
    }
}

fn tts_request(text: &str) -> SynthesizeRequest {
    SynthesizeRequest {
        model: String::new(),
        text: text.to_owned(),
        voice: None,
        sample_rate: Some(RATE),
    }
}

/// One STT window over the landed stub: the partial joins the turn prefix.
fn listen(turn: &mut VoiceTurn, samples: usize) {
    let pcm = vec![0i16; samples];
    let transcript = StubStt
        .transcribe(&pcm, RATE, &stt_request())
        .expect("stub transcription");
    assert!(!turn.tokens().cancel_requested(VoiceStage::Stt));
    turn.stt_partial(&transcript.text);
}

/// TTS playback over the landed stub, one synthesis per chunk, the stage
/// token polled between chunks and playback published per played chunk.
/// Returns `(chunks played, played milliseconds)`.
fn speak(
    turn: &VoiceTurn,
    sink: &BoundedEventSink,
    chunks: &[&str],
    played_ms: u32,
) -> (usize, u32) {
    let mut played_ms = played_ms;
    for (index, text) in chunks.iter().enumerate() {
        if turn.tokens().cancel_requested(VoiceStage::Tts) {
            return (index, played_ms);
        }
        let samples = StubTts
            .synthesize(&tts_request(text))
            .expect("stub synthesis")
            .pcm16
            .len();
        let duration_ms = u32::try_from(samples).unwrap_or(u32::MAX) * 1000 / RATE;
        let until = played_ms.saturating_add(duration_ms);
        let chunk = u32::try_from(index).unwrap_or(u32::MAX);
        if !turn.on_chunk_played(played_ms, until, chunk, sink) {
            return (index, played_ms);
        }
        played_ms = until;
    }
    (chunks.len(), played_ms)
}

fn events_of(sink: &BoundedEventSink, kind: VoiceEventType) -> Vec<VoiceEvent> {
    sink.snapshot()
        .into_iter()
        .filter(|event| event.event == kind)
        .collect()
}

#[test]
fn sustained_speech_during_playback_cancels_tts_and_llm_but_keeps_stt() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    listen(&mut turn, 1600);
    assert!(turn.llm_started());
    listen(&mut turn, 1600);
    assert!(turn.tts_started());
    let chunks = ["first sentence", "second sentence", "third sentence"];
    assert_eq!(speak(&turn, &sink, &chunks[..1], 0).0, 1);

    let verdict = turn.on_user_speech(400, &sink);
    assert_eq!(verdict, BargeInVerdict::CancelTtsAndLlm);
    assert_eq!(turn.barge_ins(), 1);
    assert_eq!(turn.backchannels(), 0);
    // Stage-granular: TTS and LLM are cancelled, STT never is, and the
    // partials spoken before and after the barge-in form the next prefix.
    assert!(turn.tokens().cancel_requested(VoiceStage::Tts));
    assert!(turn.tokens().cancel_requested(VoiceStage::Llm));
    assert!(!turn.tokens().cancel_requested(VoiceStage::Stt));
    assert_eq!(turn.playback(), Playback::Idle);
    assert_eq!(turn.stt_prefix(), "stub transcription stub transcription");
    listen(&mut turn, 800);
    assert_eq!(
        turn.stt_prefix(),
        "stub transcription stub transcription stub transcription"
    );
    // Unplayed audio is discarded: no new played_audio, nothing restarts.
    let before = sink.snapshot().len();
    assert_eq!(speak(&turn, &sink, &chunks, 0).0, 0);
    assert!(!turn.tts_started());
    assert!(!turn.llm_started());
    assert_eq!(sink.snapshot().len(), before);

    // The decision and both cancellations share one bounded event shape.
    let decisions = events_of(&sink, VoiceEventType::BargeInDecision);
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].speech_ms, Some(400));
    assert_eq!(decisions[0].verdict, Some(BargeInVerdict::CancelTtsAndLlm));
    let cancelled = events_of(&sink, VoiceEventType::StageCancelled);
    assert_eq!(cancelled.len(), 2);
    assert_eq!(cancelled[0].stage, Some(VoiceStage::Tts));
    assert_eq!(cancelled[1].stage, Some(VoiceStage::Llm));
    assert!(
        cancelled
            .iter()
            .all(|event| event.reason == Some(StageCancelReason::BargeIn))
    );
    // Decision first, then the cancellations, all with increasing seq.
    assert!(decisions[0].seq < cancelled[0].seq && cancelled[0].seq < cancelled[1].seq);
}

#[test]
fn short_backchannel_blip_does_not_cancel_any_stage() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.llm_started());
    assert!(turn.tts_started());
    assert_eq!(speak(&turn, &sink, &["keep going"], 0).0, 1);

    assert_eq!(
        turn.on_user_speech(120, &sink),
        BargeInVerdict::IgnoreBackchannel
    );
    // 249 ms is still under the threshold; 250 ms is the first barge-in.
    assert_eq!(
        turn.on_user_speech(249, &sink),
        BargeInVerdict::IgnoreBackchannel
    );
    assert_eq!(
        turn.backchannels(),
        2,
        "false triggers are counted, not classified"
    );
    assert_eq!(turn.barge_ins(), 0);
    assert_eq!(turn.playback(), Playback::Speaking);
    for stage in [VoiceStage::Llm, VoiceStage::Tts, VoiceStage::Stt] {
        assert!(!turn.tokens().cancel_requested(stage));
    }
    assert_eq!(events_of(&sink, VoiceEventType::StageCancelled).len(), 0);
    // Playback continues past the blip.
    assert_eq!(speak(&turn, &sink, &["and more"], 900).0, 1);

    assert_eq!(
        turn.on_user_speech(250, &sink),
        BargeInVerdict::CancelTtsAndLlm
    );
    assert!(turn.tokens().cancel_requested(VoiceStage::Tts));
}

#[test]
fn speech_before_playback_cancels_only_the_llm_and_tts_never_starts() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.llm_started());
    assert_eq!(turn.on_user_speech(300, &sink), BargeInVerdict::CancelLlm);
    assert!(turn.tokens().cancel_requested(VoiceStage::Llm));
    assert!(!turn.tokens().cancel_requested(VoiceStage::Tts));
    let cancelled = events_of(&sink, VoiceEventType::StageCancelled);
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].stage, Some(VoiceStage::Llm));
    // Never start a later stage after an earlier one lost its cancel race.
    assert!(!turn.tts_started());
    assert_eq!(turn.playback(), Playback::Idle);
    assert!(!turn.on_chunk_played(0, 500, 0, &sink));
    assert_eq!(events_of(&sink, VoiceEventType::PlayedAudio).len(), 0);
}

#[test]
fn barge_in_cancels_in_flight_llm_stream_through_its_stage_token() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    listen(&mut turn, 1600);
    assert!(turn.llm_started());

    let request = ChatRequest {
        messages: vec![ChatMessage {
            content: "hello".to_owned(),
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    };
    let stub = StubLlm::default();
    let full = stub.complete(&request).expect("stub completion");
    let mut accepted: Vec<String> = Vec::new();
    let mut cancel_observed = false;
    // The LLM stage runner polls its own stage token between streamed
    // pieces and aborts the pipeline when the token is marked, the same
    // way `speak` polls the TTS token between played chunks.
    let streamed = stub
        .complete_stream(&request, &mut |piece| {
            if turn.tokens().cancel_requested(VoiceStage::Llm) {
                cancel_observed = true;
                stub.abort();
                return;
            }
            accepted.push(piece.to_owned());
            if accepted.len() == 1 {
                assert_eq!(turn.on_user_speech(400, &sink), BargeInVerdict::CancelLlm);
            }
        })
        .expect("stub stream");

    assert!(
        cancel_observed,
        "the in-flight LLM stage must observe the barge-in cancel token"
    );
    assert_eq!(accepted.len(), 1);
    assert!(
        streamed.tokens < full.tokens && streamed.text.len() < full.text.len(),
        "the aborted stub stream must stop before the full reply"
    );
    assert!(turn.tokens().cancel_requested(VoiceStage::Llm));
    assert!(!turn.tokens().cancel_requested(VoiceStage::Tts));
    assert!(!turn.tokens().cancel_requested(VoiceStage::Stt));
    assert_eq!(turn.playback(), Playback::Idle);
    assert_eq!(turn.barge_ins(), 1);
    // STT partials remain the next-turn prefix and no stage restarts.
    assert_eq!(turn.stt_prefix(), "stub transcription");
    assert!(!turn.llm_started());
    assert!(!turn.tts_started());
}

#[test]
fn barge_in_records_decision_then_llm_cancellation_in_order() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.llm_started());

    assert_eq!(turn.on_user_speech(300, &sink), BargeInVerdict::CancelLlm);
    let events = sink.snapshot();
    assert_eq!(events.len(), 2);
    // Decision first, then one cancellation per affected stage: LLM only.
    assert_eq!(events[0].seq, 1);
    assert_eq!(events[0].event, VoiceEventType::BargeInDecision);
    assert_eq!(events[0].speech_ms, Some(300));
    assert_eq!(events[0].verdict, Some(BargeInVerdict::CancelLlm));
    assert_eq!(events[0].stage, None);
    assert_eq!(events[0].reason, None);
    assert_eq!(events[1].seq, 2);
    assert_eq!(events[1].event, VoiceEventType::StageCancelled);
    assert_eq!(events[1].stage, Some(VoiceStage::Llm));
    assert_eq!(events[1].reason, Some(StageCancelReason::BargeIn));
    assert_eq!(events[1].speech_ms, None);
    assert_eq!(events[1].verdict, None);
    assert_eq!(sink.dropped(), 0);
}

#[test]
fn speech_after_generation_finished_cancels_only_tts() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.llm_started());
    turn.llm_finished();
    assert!(turn.tts_started());
    assert_eq!(
        turn.on_user_speech(600, &sink),
        BargeInVerdict::CancelTts,
        "the verdict must name exactly the stages it cancelled"
    );
    let cancelled = events_of(&sink, VoiceEventType::StageCancelled);
    assert_eq!(cancelled.len(), 1);
    assert_eq!(cancelled[0].stage, Some(VoiceStage::Tts));
}

#[test]
fn speech_while_idle_is_not_a_barge_in() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert_eq!(
        turn.on_user_speech(2_000, &sink),
        BargeInVerdict::NotDuringPlayback
    );
    assert_eq!(
        turn.on_user_speech(10, &sink),
        BargeInVerdict::NotDuringPlayback
    );
    assert_eq!((turn.barge_ins(), turn.backchannels()), (0, 0));
    assert_eq!(events_of(&sink, VoiceEventType::StageCancelled).len(), 0);
    // A turn end while idle cancels nothing.
    assert_eq!(turn.end(&sink).len(), 0);
}

#[test]
fn turn_end_cancels_running_stages_by_name() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.llm_started());
    assert!(turn.tts_started());
    let ended = turn.end(&sink);
    assert_eq!(ended, vec![VoiceStage::Tts, VoiceStage::Llm]);
    let cancelled = events_of(&sink, VoiceEventType::StageCancelled);
    assert_eq!(cancelled.len(), 2);
    assert!(
        cancelled
            .iter()
            .all(|event| event.reason == Some(StageCancelReason::TurnEnded))
    );
    assert_eq!(turn.playback(), Playback::Idle);
    assert!(
        turn.end(&sink).is_empty(),
        "ending twice cancels nothing new"
    );
}

#[test]
fn played_audio_timestamps_are_published_for_consumer_aec() {
    let sink = BoundedEventSink::new(DEFAULT_SINK_CAPACITY);
    let mut turn = VoiceTurn::new(DEFAULT_MIN_SPEECH_MS);
    assert!(turn.tts_started());
    let (_, played_ms) = speak(&turn, &sink, &["alpha", "beta"], 0);
    let played = events_of(&sink, VoiceEventType::PlayedAudio);
    assert_eq!(played.len(), 2);
    assert_eq!(played[0].played_from_ms, Some(0));
    assert_eq!(played[0].chunk, Some(0));
    assert_eq!(played[1].played_from_ms, played[0].played_to_ms);
    assert_eq!(played[1].played_to_ms, Some(played_ms));
    assert!(played.iter().all(|event| event.aec_required == Some(true)));
    assert!(played.windows(2).all(|pair| pair[0].seq < pair[1].seq));
    // The wire shape names the event and the AEC requirement.
    let json = serde_json::to_value(&played[0]).expect("serialize event");
    assert_eq!(json["event"], "played_audio");
    assert_eq!(json["aec_required"], true);
    assert_eq!(json["stage"], serde_json::Value::Null);
    assert!(
        serde_json::to_string(&played[0])
            .expect("json")
            .contains("\"seq\":")
    );
}

#[test]
fn sink_is_bounded_and_counts_evictions() {
    let sink = BoundedEventSink::new(4);
    let empty = VoiceEvent {
        seq: 0,
        event: VoiceEventType::BargeInDecision,
        speech_ms: None,
        verdict: None,
        stage: None,
        reason: None,
        played_from_ms: None,
        played_to_ms: None,
        chunk: None,
        aec_required: None,
    };
    for speech_ms in 0..10u32 {
        sink.emit(|seq| VoiceEvent {
            seq,
            speech_ms: Some(speech_ms),
            verdict: Some(BargeInVerdict::NotDuringPlayback),
            ..empty.clone()
        });
    }
    let retained = sink.snapshot();
    assert_eq!(retained.len(), 4);
    assert_eq!(sink.dropped(), 6);
    assert_eq!(retained[0].speech_ms, Some(6));
    assert_eq!(retained[3].seq, 10);
}
