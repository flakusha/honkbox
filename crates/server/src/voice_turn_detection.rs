//! Voice turn detection composition (TASK-voice-turn-detection).
//!
//! Consumes VAD frame probabilities (`honkbox_audio_worker::VadFrameDecision`)
//! and ordered STT partial transcripts to emit named turn lifecycle events
//! (`turn_started` and `end_of_utterance`) from minimum sustained speech plus a
//! bounded silence hangover timer.
//!
//! # Scope and documented ceiling
//!
//! - **Semantic-stop classification is explicitly deferred** (`SEMANTIC_STOP_POLICY == "deferred"`).
//! - **Backchannel false-trigger ceiling**: brief backchannels (`"mm-hm"`,
//!   `"uh-huh"`) shorter than `min_speech_ms` (default 250 ms) are suppressed
//!   before a turn opens; sustained backchannels meeting or exceeding
//!   `min_speech_ms` will still open a turn until a semantic classifier lands.
//! - **Bounded timers, zero OS threads**: every timer advances strictly from
//!   validated frame durations and is capped at construction; dropping the
//!   detector drops all timer state immediately.
//! - **Deterministic replay**: `turn_id` is drawn from
//!   `jobs::determinism::stage_stream(root_seed, "voice.turn_detection")`.
//!   Event records retain `seq` and `wall_time_ms` for observability while
//!   excluding both from `replay_hash`.

use std::fmt;

use honkbox_audio_worker::{VAD_SPEECH_THRESHOLD, VadError, VadFrameDecision};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::jobs::determinism::{StageStream, canonical_hash, stage_stream};

/// Stage label passed to `determinism::stage_stream` for turn replay ids.
pub const TURN_DETECTION_STAGE: &str = "voice.turn_detection";
/// Honest declaration that semantic-stop classification is not implemented.
pub const SEMANTIC_STOP_POLICY: &str = "deferred";
/// Default minimum sustained speech required to open a turn (suppresses brief blips/backchannels).
pub const DEFAULT_MIN_SPEECH_MS: u32 = 250;
/// Default silence hangover required to emit `end_of_utterance`.
pub const DEFAULT_SILENCE_TIMEOUT_MS: u32 = 700;
/// Default hard ceiling on a single turn duration.
pub const DEFAULT_MAX_TURN_DURATION_MS: u32 = 60_000;
/// Hard upper bound on `min_speech_ms`.
pub const MAX_MIN_SPEECH_MS: u32 = 2_000;
/// Hard upper bound on `silence_timeout_ms`.
pub const MAX_SILENCE_TIMEOUT_MS: u32 = 5_000;
/// Hard upper bound on `max_turn_duration_ms`.
pub const MAX_TURN_DURATION_MS: u32 = 60_000;
/// Hard upper bound on STT partials accepted within a single turn.
pub const MAX_PARTIALS_PER_TURN: u32 = 512;

/// Hand-rolled error enum for turn-detection configuration and ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnDetectorError {
    /// Invalid configuration parameter (rejected, never clamped).
    InvalidConfig(String),
    /// Malformed VAD frame decision.
    InvalidVadFrame(String),
    /// Non-monotonic input sequence number.
    OutOfOrderSequence {
        /// Which input stream regressed (`"vad"` or `"stt_partial"`).
        stream: &'static str,
        /// Last accepted sequence number.
        last: u64,
        /// Rejected incoming sequence number.
        got: u64,
    },
    /// STT partial count for one turn exceeded [`MAX_PARTIALS_PER_TURN`].
    PartialsLimitExceeded {
        /// Enforced cap.
        cap: u32,
    },
}

impl fmt::Display for TurnDetectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid turn detector config: {msg}"),
            Self::InvalidVadFrame(msg) => write!(f, "invalid vad frame: {msg}"),
            Self::OutOfOrderSequence { stream, last, got } => {
                write!(f, "out-of-order {stream} sequence: got {got}, last {last}")
            }
            Self::PartialsLimitExceeded { cap } => {
                write!(
                    f,
                    "turn partial count exceeded cap of {cap} — rejected, not truncated"
                )
            }
        }
    }
}

impl std::error::Error for TurnDetectorError {}

impl From<VadError> for TurnDetectorError {
    fn from(err: VadError) -> Self {
        Self::InvalidVadFrame(err.to_string())
    }
}

/// Bounded configuration for [`VoiceTurnDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnDetectorConfig {
    /// Probability threshold in `(0.0, 1.0]` classifying a VAD frame as speech.
    pub speech_threshold: f32,
    /// Minimum sustained speech in ms before a turn opens (`1..=MAX_MIN_SPEECH_MS`).
    pub min_speech_ms: u32,
    /// Trailing silence hangover in ms to close an active turn (`1..=MAX_SILENCE_TIMEOUT_MS`).
    pub silence_timeout_ms: u32,
    /// Hard upper bound on a single turn duration (`min_speech_ms..=MAX_TURN_DURATION_MS`).
    pub max_turn_duration_ms: u32,
    /// Deterministic root seed feeding `determinism::stage_stream`.
    pub root_seed: u64,
}

impl Default for TurnDetectorConfig {
    fn default() -> Self {
        Self {
            speech_threshold: VAD_SPEECH_THRESHOLD,
            min_speech_ms: DEFAULT_MIN_SPEECH_MS,
            silence_timeout_ms: DEFAULT_SILENCE_TIMEOUT_MS,
            max_turn_duration_ms: DEFAULT_MAX_TURN_DURATION_MS,
            root_seed: 0,
        }
    }
}

impl TurnDetectorConfig {
    /// Validate every bound strictly (reject-not-clamp).
    pub fn validate(&self) -> Result<(), TurnDetectorError> {
        if !self.speech_threshold.is_finite()
            || self.speech_threshold <= 0.0
            || self.speech_threshold > 1.0
        {
            return Err(TurnDetectorError::InvalidConfig(format!(
                "speech_threshold {} must be finite in (0.0, 1.0]",
                self.speech_threshold
            )));
        }
        if self.min_speech_ms == 0 || self.min_speech_ms > MAX_MIN_SPEECH_MS {
            return Err(TurnDetectorError::InvalidConfig(format!(
                "min_speech_ms {} must be in 1..={MAX_MIN_SPEECH_MS}",
                self.min_speech_ms
            )));
        }
        if self.silence_timeout_ms == 0 || self.silence_timeout_ms > MAX_SILENCE_TIMEOUT_MS {
            return Err(TurnDetectorError::InvalidConfig(format!(
                "silence_timeout_ms {} must be in 1..={MAX_SILENCE_TIMEOUT_MS}",
                self.silence_timeout_ms
            )));
        }
        if self.max_turn_duration_ms < self.min_speech_ms
            || self.max_turn_duration_ms > MAX_TURN_DURATION_MS
        {
            return Err(TurnDetectorError::InvalidConfig(format!(
                "max_turn_duration_ms {} must be in {}..={MAX_TURN_DURATION_MS}",
                self.max_turn_duration_ms, self.min_speech_ms
            )));
        }
        Ok(())
    }
}

/// One VAD decision paired with its capture wall-clock timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadFrameInput {
    /// Portable VAD frame probability and duration.
    pub frame: VadFrameDecision,
    /// Wall-clock timestamp in ms (retained on emitted events, excluded from replay hash).
    pub wall_time_ms: u64,
}

/// One ordered STT partial transcript update.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SttPartial {
    /// Monotonic partial sequence number.
    pub seq: u64,
    /// Audio stream offset in ms.
    pub offset_ms: u64,
    /// Wall-clock timestamp in ms (excluded from replay hash).
    pub wall_time_ms: u64,
    /// Latest partial transcript text.
    pub text: String,
    /// Whether the STT engine marked this partial final.
    pub is_final: bool,
}

/// Named turn lifecycle event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnEventKind {
    /// Sustained speech reached `min_speech_ms` and opened a turn.
    TurnStarted,
    /// Silence hangover or hard duration bound closed the active turn.
    EndOfUtterance,
}

/// Why an `end_of_utterance` event fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndOfUtteranceReason {
    /// Trailing silence reached `silence_timeout_ms`.
    SilenceTimeout,
    /// Turn elapsed time reached the bounded `max_turn_duration_ms` cap.
    MaxTurnDuration,
}

/// Emitted turn event with observability metadata (`seq`, `wall_time_ms`) and
/// a canonical `replay_hash` that excludes both.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnEvent {
    /// Named event kind.
    pub kind: TurnEventKind,
    /// Deterministic replay id drawn from `determinism::stage_stream`.
    pub turn_id: String,
    /// Monotonic event sequence number (excluded from `replay_hash`).
    pub seq: u64,
    /// Wall-clock timestamp in ms (excluded from `replay_hash`).
    pub wall_time_ms: u64,
    /// Accumulated speech duration in ms for this turn.
    pub speech_ms: u32,
    /// Trailing silence duration in ms at emission time.
    pub silence_ms: u32,
    /// Latest ordered STT partial text observed for this turn.
    pub transcript: String,
    /// Number of STT partials attached to this turn.
    pub partials_count: u32,
    /// Closing reason (`Some` for `EndOfUtterance`, `None` for `TurnStarted`).
    pub reason: Option<EndOfUtteranceReason>,
    /// Honest semantic-stop policy status (`"deferred"`).
    pub semantic_stop: String,
    /// Canonical SHA-256 hex replay hash excluding `seq` and `wall_time_ms`.
    pub replay_hash: String,
}

impl TurnEvent {
    /// Compute the canonical replay hash over the deterministic fields only,
    /// explicitly excluding `seq` and `wall_time_ms`.
    #[must_use]
    pub fn compute_replay_hash(
        kind: TurnEventKind,
        turn_id: &str,
        speech_ms: u32,
        silence_ms: u32,
        transcript: &str,
        partials_count: u32,
        reason: Option<EndOfUtteranceReason>,
    ) -> String {
        canonical_hash(&json!({
            "kind": kind,
            "turn_id": turn_id,
            "speech_ms": speech_ms,
            "silence_ms": silence_ms,
            "transcript": transcript,
            "partials_count": partials_count,
            "reason": reason,
            "semantic_stop": SEMANTIC_STOP_POLICY,
        }))
    }
}

#[derive(Debug, Default)]
enum DetectorState {
    #[default]
    Idle,
    Candidate {
        speech_ms: u32,
        transcript: String,
        partials_count: u32,
    },
    InTurn {
        turn_id: String,
        speech_ms: u32,
        silence_ms: u32,
        turn_elapsed_ms: u32,
        transcript: String,
        partials_count: u32,
    },
}

/// Per-session voice turn detector combining VAD frame probabilities and
/// ordered STT partials with bounded hangover timers.
#[derive(Debug)]
pub struct VoiceTurnDetector {
    config: TurnDetectorConfig,
    ids: StageStream,
    state: DetectorState,
    last_vad_seq: Option<u64>,
    last_partial_seq: Option<u64>,
    next_event_seq: u64,
}

impl VoiceTurnDetector {
    /// Build a validated detector with its own deterministic `StageStream`.
    pub fn new(config: TurnDetectorConfig) -> Result<Self, TurnDetectorError> {
        config.validate()?;
        Ok(Self {
            ids: stage_stream(config.root_seed, TURN_DETECTION_STAGE),
            config,
            state: DetectorState::Idle,
            last_vad_seq: None,
            last_partial_seq: None,
            next_event_seq: 0,
        })
    }

    /// True while a turn is currently open (sustained speech met `min_speech_ms`).
    #[must_use]
    pub fn is_in_turn(&self) -> bool {
        matches!(self.state, DetectorState::InTurn { .. })
    }

    /// Ingest one ordered STT partial transcript.
    #[allow(clippy::needless_pass_by_value)] // stream seam hands over one owned partial
    pub fn ingest_partial(&mut self, partial: SttPartial) -> Result<(), TurnDetectorError> {
        if let Some(last) = self.last_partial_seq
            && partial.seq <= last
        {
            return Err(TurnDetectorError::OutOfOrderSequence {
                stream: "stt_partial",
                last,
                got: partial.seq,
            });
        }
        self.last_partial_seq = Some(partial.seq);
        let text = partial.text.trim();
        match &mut self.state {
            DetectorState::Idle => {}
            DetectorState::Candidate {
                transcript,
                partials_count,
                ..
            }
            | DetectorState::InTurn {
                transcript,
                partials_count,
                ..
            } => {
                if *partials_count >= MAX_PARTIALS_PER_TURN {
                    return Err(TurnDetectorError::PartialsLimitExceeded {
                        cap: MAX_PARTIALS_PER_TURN,
                    });
                }
                *partials_count = partials_count.saturating_add(1);
                if !text.is_empty() {
                    transcript.clear();
                    transcript.push_str(text);
                }
            }
        }
        Ok(())
    }

    /// Ingest one VAD frame decision and advance the turn/hangover state machine.
    pub fn ingest_vad(
        &mut self,
        input: VadFrameInput,
    ) -> Result<Option<TurnEvent>, TurnDetectorError> {
        input.frame.validate()?;
        if let Some(last) = self.last_vad_seq
            && input.frame.seq <= last
        {
            return Err(TurnDetectorError::OutOfOrderSequence {
                stream: "vad",
                last,
                got: input.frame.seq,
            });
        }
        self.last_vad_seq = Some(input.frame.seq);
        let is_speech = input.frame.is_speech(self.config.speech_threshold);
        let duration = input.frame.duration_ms;

        if is_speech {
            self.handle_speech(duration, input.wall_time_ms)
        } else {
            Ok(self.handle_silence(duration, input.wall_time_ms))
        }
    }

    #[allow(clippy::unnecessary_wraps)] // keeps speech and silence arms symmetric at the caller
    fn handle_speech(
        &mut self,
        duration_ms: u32,
        wall_time_ms: u64,
    ) -> Result<Option<TurnEvent>, TurnDetectorError> {
        match std::mem::take(&mut self.state) {
            DetectorState::Idle => {
                if duration_ms >= self.config.min_speech_ms {
                    Ok(Some(self.open_turn(
                        duration_ms,
                        String::new(),
                        0,
                        wall_time_ms,
                    )))
                } else {
                    self.state = DetectorState::Candidate {
                        speech_ms: duration_ms,
                        transcript: String::new(),
                        partials_count: 0,
                    };
                    Ok(None)
                }
            }
            DetectorState::Candidate {
                speech_ms,
                transcript,
                partials_count,
            } => {
                let next_speech = speech_ms.saturating_add(duration_ms);
                if next_speech >= self.config.min_speech_ms {
                    Ok(Some(self.open_turn(
                        next_speech,
                        transcript,
                        partials_count,
                        wall_time_ms,
                    )))
                } else {
                    self.state = DetectorState::Candidate {
                        speech_ms: next_speech,
                        transcript,
                        partials_count,
                    };
                    Ok(None)
                }
            }
            DetectorState::InTurn {
                turn_id,
                speech_ms,
                turn_elapsed_ms,
                transcript,
                partials_count,
                ..
            } => {
                let next_speech = speech_ms.saturating_add(duration_ms);
                let next_elapsed = turn_elapsed_ms.saturating_add(duration_ms);
                if next_elapsed >= self.config.max_turn_duration_ms {
                    let event = self.build_event(
                        TurnEventKind::EndOfUtterance,
                        turn_id,
                        wall_time_ms,
                        next_speech,
                        0,
                        transcript,
                        partials_count,
                        Some(EndOfUtteranceReason::MaxTurnDuration),
                    );
                    self.state = DetectorState::Idle;
                    Ok(Some(event))
                } else {
                    self.state = DetectorState::InTurn {
                        turn_id,
                        speech_ms: next_speech,
                        silence_ms: 0,
                        turn_elapsed_ms: next_elapsed,
                        transcript,
                        partials_count,
                    };
                    Ok(None)
                }
            }
        }
    }

    fn handle_silence(&mut self, duration_ms: u32, wall_time_ms: u64) -> Option<TurnEvent> {
        match std::mem::take(&mut self.state) {
            DetectorState::Idle | DetectorState::Candidate { .. } => {
                // Brief speech shorter than `min_speech_ms` (noise / short backchannel)
                // resets without opening a turn.
                self.state = DetectorState::Idle;
                None
            }
            DetectorState::InTurn {
                turn_id,
                speech_ms,
                silence_ms,
                turn_elapsed_ms,
                transcript,
                partials_count,
            } => {
                let next_silence = silence_ms.saturating_add(duration_ms);
                let next_elapsed = turn_elapsed_ms.saturating_add(duration_ms);
                let reason = if next_silence >= self.config.silence_timeout_ms {
                    Some(EndOfUtteranceReason::SilenceTimeout)
                } else if next_elapsed >= self.config.max_turn_duration_ms {
                    Some(EndOfUtteranceReason::MaxTurnDuration)
                } else {
                    None
                };
                if let Some(reason) = reason {
                    let event = self.build_event(
                        TurnEventKind::EndOfUtterance,
                        turn_id,
                        wall_time_ms,
                        speech_ms,
                        next_silence,
                        transcript,
                        partials_count,
                        Some(reason),
                    );
                    self.state = DetectorState::Idle;
                    Some(event)
                } else {
                    self.state = DetectorState::InTurn {
                        turn_id,
                        speech_ms,
                        silence_ms: next_silence,
                        turn_elapsed_ms: next_elapsed,
                        transcript,
                        partials_count,
                    };
                    None
                }
            }
        }
    }

    fn open_turn(
        &mut self,
        speech_ms: u32,
        transcript: String,
        partials_count: u32,
        wall_time_ms: u64,
    ) -> TurnEvent {
        let turn_id = format!("turn-{:016x}", self.ids.next_u64());
        let event = self.build_event(
            TurnEventKind::TurnStarted,
            turn_id.clone(),
            wall_time_ms,
            speech_ms,
            0,
            transcript.clone(),
            partials_count,
            None,
        );
        self.state = DetectorState::InTurn {
            turn_id,
            speech_ms,
            silence_ms: 0,
            turn_elapsed_ms: speech_ms,
            transcript,
            partials_count,
        };
        event
    }

    #[allow(clippy::too_many_arguments)]
    fn build_event(
        &mut self,
        kind: TurnEventKind,
        turn_id: String,
        wall_time_ms: u64,
        speech_ms: u32,
        silence_ms: u32,
        transcript: String,
        partials_count: u32,
        reason: Option<EndOfUtteranceReason>,
    ) -> TurnEvent {
        let seq = self.next_event_seq;
        self.next_event_seq = self.next_event_seq.saturating_add(1);
        let replay_hash = TurnEvent::compute_replay_hash(
            kind,
            &turn_id,
            speech_ms,
            silence_ms,
            &transcript,
            partials_count,
            reason,
        );
        TurnEvent {
            kind,
            turn_id,
            seq,
            wall_time_ms,
            speech_ms,
            silence_ms,
            transcript,
            partials_count,
            reason,
            semantic_stop: SEMANTIC_STOP_POLICY.to_owned(),
            replay_hash,
        }
    }
}
