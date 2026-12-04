//! Stage-granular voice barge-in contract (TASK-voice-barge-in-contract).
//!
//! One barge-in decision over VAD speech duration and the current TTS
//! playback state. Sustained user speech during playback cancels the TTS and
//! LLM stages through their OWN tokens — never a whole-job kill — and keeps
//! the STT partials as the next turn's prefix. Short blips (backchannels)
//! cancel nothing and are counted as false-trigger candidates; no semantic
//! classification is claimed. Played-audio timestamps are published in the
//! same bounded event shape because the consumer needs them for echo
//! cancellation (server-side echo removal is not provided).
//!
//! Shadow harness: the realtime transport is owned by the envelope/stream
//! tickets; this module is the stage contract those transports drive.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use honkbox_api_types::{
    BargeInVerdict, StageCancelReason, VoiceEvent, VoiceEventType, VoiceStage,
};

/// Sustained-speech threshold: a shorter blip is a backchannel candidate.
pub(crate) const DEFAULT_MIN_SPEECH_MS: u32 = 250;
/// Default bounded sink capacity, in events.
pub(crate) const DEFAULT_SINK_CAPACITY: usize = 256;

/// One cancel flag per stage. There is no whole-job token by design.
#[derive(Debug, Default)]
pub(crate) struct StageTokens {
    llm: AtomicBool,
    tts: AtomicBool,
}

impl StageTokens {
    /// Whether a cancel was requested for `stage`. `Stt` is never
    /// cancelled by a barge-in, so it always reads `false`.
    pub(crate) fn cancel_requested(&self, stage: VoiceStage) -> bool {
        match stage {
            VoiceStage::Stt => false,
            VoiceStage::Llm => self.llm.load(Ordering::Acquire),
            VoiceStage::Tts => self.tts.load(Ordering::Acquire),
        }
    }

    fn mark(&self, stage: VoiceStage) {
        match stage {
            VoiceStage::Stt => {}
            VoiceStage::Llm => self.llm.store(true, Ordering::Release),
            VoiceStage::Tts => self.tts.store(true, Ordering::Release),
        }
    }
}

/// Bounded per-stream event sink: the newest `capacity` events are kept,
/// older ones are counted in [`BoundedEventSink::dropped`] (never dropped
/// silently). Owned by one stream; no process-global state.
#[derive(Debug)]
pub(crate) struct BoundedEventSink {
    capacity: usize,
    events: Mutex<VecDeque<VoiceEvent>>,
    seq: AtomicU64,
    dropped: AtomicU64,
}

impl BoundedEventSink {
    /// A sink keeping at most `capacity` events (at least one).
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            events: Mutex::new(VecDeque::new()),
            seq: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
        }
    }

    /// Stamp the next `seq`, build the event and append it.
    pub(crate) fn emit(&self, build: impl FnOnce(u64) -> VoiceEvent) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        if events.len() >= self.capacity {
            events.pop_front();
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
        events.push_back(build(seq));
    }

    /// Retained events, oldest first.
    pub(crate) fn snapshot(&self) -> Vec<VoiceEvent> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Events evicted by the capacity bound.
    pub(crate) fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// TTS playback state of the turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Playback {
    /// Nothing is playing.
    Idle,
    /// TTS audio is being handed to the speaker.
    Speaking,
}

/// One voice turn: the playback state, the per-stage tokens, the STT
/// prefix, and the trigger counters.
#[derive(Debug)]
pub(crate) struct VoiceTurn {
    min_speech_ms: u32,
    playback: Playback,
    llm_running: bool,
    tokens: StageTokens,
    stt_prefix: String,
    backchannels: u32,
    barge_ins: u32,
}

impl VoiceTurn {
    /// A turn whose barge-in threshold is `min_speech_ms`.
    pub(crate) fn new(min_speech_ms: u32) -> Self {
        Self {
            min_speech_ms,
            playback: Playback::Idle,
            llm_running: false,
            tokens: StageTokens::default(),
            stt_prefix: String::new(),
            backchannels: 0,
            barge_ins: 0,
        }
    }

    /// The per-stage cancel flags the stage runners poll.
    pub(crate) fn tokens(&self) -> &StageTokens {
        &self.tokens
    }

    /// Current playback state.
    pub(crate) fn playback(&self) -> Playback {
        self.playback
    }

    /// Ignored short blips (false-trigger candidates of an energy-only gate).
    pub(crate) fn backchannels(&self) -> u32 {
        self.backchannels
    }

    /// Barge-ins that cancelled at least one stage.
    pub(crate) fn barge_ins(&self) -> u32 {
        self.barge_ins
    }

    /// The STT partials kept as the next turn's prefix.
    pub(crate) fn stt_prefix(&self) -> &str {
        &self.stt_prefix
    }

    /// Append one STT partial. Never cleared by a barge-in.
    pub(crate) fn stt_partial(&mut self, text: &str) {
        if !self.stt_prefix.is_empty() {
            self.stt_prefix.push(' ');
        }
        self.stt_prefix.push_str(text);
    }

    /// LLM generation started. `false` when its stage was already
    /// cancelled — a later stage never starts after an earlier one stopped.
    pub(crate) fn llm_started(&mut self) -> bool {
        self.llm_running = !self.tokens.cancel_requested(VoiceStage::Llm);
        self.llm_running
    }

    /// LLM generation finished on its own.
    pub(crate) fn llm_finished(&mut self) {
        self.llm_running = false;
    }

    /// TTS playback started. `false` when the TTS stage was already
    /// cancelled — a later stage never starts after an earlier one stopped.
    pub(crate) fn tts_started(&mut self) -> bool {
        if self.tokens.cancel_requested(VoiceStage::Tts) {
            return false;
        }
        self.playback = Playback::Speaking;
        true
    }

    /// TTS playback finished on its own.
    pub(crate) fn tts_finished(&mut self) {
        self.playback = Playback::Idle;
    }

    /// End the turn (disconnect, timeout or failure): every still-running
    /// stage is cancelled by name with `turn_ended`. Returns those stages.
    pub(crate) fn end(&mut self, sink: &BoundedEventSink) -> Vec<VoiceStage> {
        let mut ended = Vec::new();
        if self.playback == Playback::Speaking {
            ended.push(VoiceStage::Tts);
        }
        if self.llm_running {
            ended.push(VoiceStage::Llm);
        }
        for stage in &ended {
            self.tokens.mark(*stage);
            sink.emit(|seq| stage_event(seq, *stage, StageCancelReason::TurnEnded));
        }
        self.playback = Playback::Idle;
        self.llm_running = false;
        ended
    }

    /// The one barge-in decision. `speech_ms` is the sustained user speech
    /// the VAD observed. Records the decision first, then one cancellation
    /// per affected stage (TTS before LLM).
    pub(crate) fn on_user_speech(
        &mut self,
        speech_ms: u32,
        sink: &BoundedEventSink,
    ) -> BargeInVerdict {
        let speaking = self.playback == Playback::Speaking;
        let generating = self.llm_running;
        let barge_in = (speaking || generating) && speech_ms >= self.min_speech_ms;
        let verdict = if !(speaking || generating) {
            BargeInVerdict::NotDuringPlayback
        } else if !barge_in {
            self.backchannels += 1;
            BargeInVerdict::IgnoreBackchannel
        } else {
            self.barge_ins += 1;
            self.playback = Playback::Idle;
            self.llm_running = false;
            if speaking && generating {
                BargeInVerdict::CancelTtsAndLlm
            } else if speaking {
                BargeInVerdict::CancelTts
            } else {
                BargeInVerdict::CancelLlm
            }
        };
        sink.emit(|seq| decision_event(seq, speech_ms, verdict));
        if barge_in && speaking {
            self.tokens.mark(VoiceStage::Tts);
            sink.emit(|seq| stage_event(seq, VoiceStage::Tts, StageCancelReason::BargeIn));
        }
        if barge_in && generating {
            self.tokens.mark(VoiceStage::Llm);
            sink.emit(|seq| stage_event(seq, VoiceStage::Llm, StageCancelReason::BargeIn));
        }
        verdict
    }

    /// Publish one played chunk. `false` when nothing is playing (the
    /// chunk was discarded unplayed) — no timestamp is published for it.
    pub(crate) fn on_chunk_played(
        &self,
        from_ms: u32,
        to_ms: u32,
        chunk: u32,
        sink: &BoundedEventSink,
    ) -> bool {
        if self.playback != Playback::Speaking {
            return false;
        }
        sink.emit(|seq| VoiceEvent {
            seq,
            event: VoiceEventType::PlayedAudio,
            played_from_ms: Some(from_ms),
            played_to_ms: Some(to_ms),
            chunk: Some(chunk),
            aec_required: Some(true),
            ..empty_event()
        });
        true
    }
}

/// An event with every optional field absent.
fn empty_event() -> VoiceEvent {
    VoiceEvent {
        seq: 0,
        event: VoiceEventType::PlayedAudio,
        speech_ms: None,
        verdict: None,
        stage: None,
        reason: None,
        played_from_ms: None,
        played_to_ms: None,
        chunk: None,
        aec_required: None,
    }
}

fn decision_event(seq: u64, speech_ms: u32, verdict: BargeInVerdict) -> VoiceEvent {
    VoiceEvent {
        seq,
        event: VoiceEventType::BargeInDecision,
        speech_ms: Some(speech_ms),
        verdict: Some(verdict),
        ..empty_event()
    }
}

fn stage_event(seq: u64, stage: VoiceStage, reason: StageCancelReason) -> VoiceEvent {
    VoiceEvent {
        seq,
        event: VoiceEventType::StageCancelled,
        stage: Some(stage),
        reason: Some(reason),
        ..empty_event()
    }
}
