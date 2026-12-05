//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// `POST /v1/audio/transcriptions` plain shape (`response_format` absent
/// or `"json"`; REQ-9).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct TranscriptionText {
    /// The transcript text.
    pub text: String,
}

/// `POST /v1/audio/transcriptions` verbose shape
/// (`response_format = "verbose_json"`; REQ-9): the transcript plus the
/// STT worker's timestamped segments (millisecond integers, honkbox
/// segment shape).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct TranscriptionVerbose {
    /// The transcript text.
    pub text: String,
    /// Timestamped segments from the STT worker.
    pub segments: Vec<TranscriptSegment>,
}

/// One speaker's continuous stretch in a [`Diarization`].
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct SpeakerTurn {
    /// Speaker label (e.g. `"speaker_0"`).
    pub speaker: String,
    /// Turn start in milliseconds from the start of the upload.
    pub start_ms: u64,
    /// Turn end (exclusive) in milliseconds.
    pub end_ms: u64,
    /// Upstream confidence, `0.0..=1.0`.
    pub confidence: f32,
}

/// `POST /v1/audio/diarize` response (TASK-audiocpp-diarization): who
/// speaks when, over the whole upload. Turns are ordered by start time and
/// never overlap for one speaker.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct Diarization {
    /// Worker backend id (`"audiocpp-diar:sortformer_diar_v2"`).
    pub backend_id: String,
    /// Length of the upload in milliseconds.
    pub duration_ms: u64,
    /// Wall-clock inference time in milliseconds.
    pub millis: u64,
    /// Distinct speaker labels, in order of first speech.
    pub speakers: Vec<String>,
    /// Speech spans over the upload.
    pub turns: Vec<SpeakerTurn>,
}

/// Phase of a [`TranscriptionStreamEvent`] frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptionStreamPhase {
    /// One bounded audio window was transcribed; more may follow.
    Partial,
    /// Terminal frame: all windows done, cancelled, or the deadline hit.
    Final,
}

/// One ordered frame of the SSE streaming-transcription feed
/// (`POST /v1/audio/transcriptions?stream=true`). Frames arrive in strict
/// `seq` order with no gaps; `final` is always last. Carried as SSE `data:`
/// on an existing route, so it needs no OpenAPI/TS schema entry of its own.
#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionStreamEvent {
    /// Monotonic, gap-free frame index (0-based).
    pub seq: u32,
    /// `partial` for a window result, `final` for the terminal frame.
    pub phase: TranscriptionStreamPhase,
    /// Transcript text for this window (empty for a silent window).
    pub text: String,
    /// Window start offset in milliseconds.
    pub start_ms: u32,
    /// Window end offset in milliseconds.
    pub end_ms: u32,
}

/// `POST /v1/audio/speech` request (REQ-9). `model` is optional (server
/// default TTS); `response_format` accepts `wav` (default, RIFF/WAVE
/// container), `pcm` (raw little-endian signed 16-bit mono samples,
/// matching the `OpenAI` pcm semantics — no container, no header), `flac`
/// (lossless FLAC), or `opus` (Ogg-encapsulated gapless Opus); anything
/// else is an explicit 400.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct SpeechRequest {
    /// Model id (alias or registry slug); omitted → server default TTS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Text to synthesize (required).
    pub input: String,
    /// Voice name; passed through to the TTS worker (Kokoro voice or
    /// backend default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Output format: `wav` (default), `pcm` (raw s16le, no container),
    /// `flac` (lossless), or `opus` (Ogg-encapsulated, gapless).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
}

/// One TTS voice entry of `GET /v1/audio/voices` (`data[]`). Entries describe
/// the loaded backend only: Kokoro serves its documented static set, while
/// backends without a voice-enumeration surface contribute no entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct Voice {
    /// Voice id to pass as `/v1/audio/speech` `voice` (e.g. `af_heart` for
    /// Kokoro).
    pub id: String,
    /// Always `"voice"` (OpenAI-style entry tag).
    pub object: String,
    /// Language/locale tag derived from the Kokoro voice prefix
    /// (e.g. `en-US`).
    pub language: String,
    /// `female` or `male`, from the Kokoro prefix.
    pub gender: String,
}

/// `GET /v1/audio/voices` response: OpenAI-style list envelope whose `data`
/// depends on the loaded TTS backend. `kokoro-cpu` serves the statically
/// documented Kokoro set (the backend cannot enumerate voices at runtime);
/// other backends, including `stub-tts`, return an empty `data` rather than
/// advertising another backend's ids. The `object: "list"` envelope is stable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct VoiceList {
    /// Always `"list"`.
    pub object: String,
    /// Voices supported by the loaded backend; empty when it cannot
    /// enumerate them.
    pub data: Vec<Voice>,
}

/// One transcript segment.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct TranscriptSegment {
    /// Segment start, milliseconds from the audio start.
    pub start_ms: u32,
    /// Segment end, milliseconds from the audio start.
    pub end_ms: u32,
    /// Segment text.
    pub text: String,
}

/// Transcription result.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct Transcript {
    /// Which backend produced this.
    pub backend_id: String,
    /// Full transcription text.
    pub text: String,
    /// Timestamped segments, in order.
    pub segments: Vec<TranscriptSegment>,
    /// Wall-clock time in milliseconds.
    pub millis: u64,
}

/// Speech synthesis request.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct SynthesizeRequest {
    /// Model id (informational; the backend is chosen by the server).
    pub model: String,
    /// Text to synthesize.
    pub text: String,
    /// Voice name; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Output sample rate in Hz; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    /// Per-request residency budget for this model's swap entry, in seconds
    /// (NEW-8; same contract as `ChatRequest::ttl_seconds`). Over-cap
    /// values are clamped at the route; audio pipelines are startup-loaded
    /// today, so the advice takes effect once per-kind swap lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
}
