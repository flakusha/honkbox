//! Voice turn envelope DTOs (TASK-voice-barge-in-contract): the bounded
//! event shape a realtime voice stream records its barge-in decisions,
//! stage cancellations and played-audio timestamps in.

use super::{Deserialize, Serialize, TS, ToSchema};

/// One stage of a voice turn. `Stt` is never cancelled by a barge-in: the
/// user's partial transcript is the next turn's prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoiceStage {
    /// Speech-to-text (partials are preserved across a barge-in).
    Stt,
    /// LLM generation.
    Llm,
    /// TTS synthesis and playback.
    Tts,
}

/// Why a stage was cancelled. Never a whole-job kill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum StageCancelReason {
    /// Sustained user speech during playback or generation.
    BargeIn,
    /// The turn ended (disconnect, timeout or failure).
    TurnEnded,
}

/// One barge-in decision over VAD speech duration and playback state.
/// Backchannels are ignored by duration only — no semantic classification
/// is claimed; ignored blips are counted as false-trigger candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum BargeInVerdict {
    /// Sustained speech during playback: TTS and LLM cancelled, STT kept.
    CancelTtsAndLlm,
    /// Sustained speech during playback after generation finished: TTS
    /// cancelled only.
    CancelTts,
    /// Sustained speech before playback started: LLM cancelled only.
    CancelLlm,
    /// Speech shorter than the sustain threshold during playback or
    /// generation: nothing cancelled (a backchannel candidate).
    IgnoreBackchannel,
    /// Speech while nothing was playing or generating.
    NotDuringPlayback,
}

/// Which kind of record a [`VoiceEvent`] carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoiceEventType {
    /// A barge-in decision: `speech_ms` and `verdict`.
    BargeInDecision,
    /// A stage cancellation: `stage` and `reason`.
    StageCancelled,
    /// Audio handed to the speaker: `played_from_ms`, `played_to_ms`,
    /// `chunk`, `aec_required`.
    PlayedAudio,
}

impl VoiceEventType {
    /// Wire label (the JSON `event` value and the SSE `event:` line).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::BargeInDecision => "barge_in_decision",
            Self::StageCancelled => "stage_cancelled",
            Self::PlayedAudio => "played_audio",
        }
    }
}

/// One bounded voice event. A fixed shape: every field exists on every
/// event and is absent (`null`) when the event kind does not carry it.
///
/// `played_audio` timestamps exist for one reason: the CONSUMER must run
/// acoustic echo cancellation against what it actually played. honkbox does
/// not remove echo server-side and never will from timestamps alone —
/// `aec_required` is `true` on every `played_audio` event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct VoiceEvent {
    /// Monotonic sequence number within the stream (1, 2, 3, …).
    pub seq: u64,
    /// Record kind.
    pub event: VoiceEventType,
    /// Observed sustained speech, in milliseconds (`barge_in_decision`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_ms: Option<u32>,
    /// Decision outcome (`barge_in_decision`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<BargeInVerdict>,
    /// Stage this record names (`stage_cancelled`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<VoiceStage>,
    /// Why the stage was cancelled (`stage_cancelled`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<StageCancelReason>,
    /// Turn-relative playback start of the chunk, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub played_from_ms: Option<u32>,
    /// Turn-relative playback end of the chunk, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub played_to_ms: Option<u32>,
    /// Zero-based chunk index in playback order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    /// Always `true` on `played_audio`: consumer-side echo cancellation is
    /// required; server-side echo removal is not provided.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aec_required: Option<bool>,
}
