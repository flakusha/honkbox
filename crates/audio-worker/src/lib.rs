//! Sync speech-to-text / text-to-speech pipelines (Whisper, Kokoro) + WAV helpers.
//!
//! CPU-only by default. `stt-vulkan` (default) builds Whisper with the Vulkan
//! backend; `vad` pulls in `ort` for Silero VAD (non-default, CPU build clean
//! of ONNX/CUDA otherwise).

pub mod stft_stub;
mod stt;
mod tts;
#[cfg(feature = "vad")]
mod vad;
// audio.cpp engine backend (TASK-audiocpp-stt-provider): compiled only with
// the non-default `audio-cpp` feature; the probe const is ALWAYS defined so
// the capability document cannot drift from the binary (same pattern as
// `VAD_COMPILED`).
#[cfg(feature = "audio-cpp")]
mod audiocpp;
#[cfg(feature = "audio-cpp")]
mod audiocpp_tts;

#[cfg(feature = "audio-cpp")]
pub use audiocpp::{AudioCppStt, BACKEND_ID as AUDIOCPP_BACKEND_ID};
// Speaker diarization (TASK-audiocpp-diarization): probe consts and the named
// refusal are always compiled; the engine type needs both features.
mod audiocpp_diar;
pub mod voice_consent;
#[cfg(all(feature = "audio-cpp", feature = "audio-cpp-sortformer-diar-v2"))]
pub use audiocpp_diar::AudioCppDiar;
pub use audiocpp_diar::{
    COMPILED as AUDIOCPP_DIAR_COMPILED, DIAR_FAMILIES as AUDIOCPP_DIAR_FAMILIES, Diarization,
    DiarizationError, FAMILY as AUDIOCPP_DIAR_FAMILY, SpeakerSpan, diarize,
    unavailable_message as audiocpp_diar_unavailable_message,
};

#[cfg(feature = "audio-cpp")]
pub use audiocpp_tts::{AudioCppTts, BACKEND_ID as AUDIOCPP_TTS_BACKEND_ID};
pub use stft_stub::{
    SYNTHESIS_NORMALIZATION, StftConfig, StftError, StftFrame, analyze, causal_conv1d, synthesize,
};
pub use stt::{StubStt, WhisperStt};
pub use tts::{KOKORO_VOICES, KokoroTts, StubTts};
#[cfg(feature = "vad")]
pub use vad::{SileroVad, VadSpan};

/// Backend id reported by [`KokoroTts`] and matched by the
/// `GET /v1/audio/voices` route. Shared so a rename cannot silently drift
/// the worker id from the route comparison.
pub const KOKORO_BACKEND_ID: &str = "kokoro-cpu";

/// `true` when THIS build compiles Silero VAD (`vad` feature) — the same
/// compile probe the capability advertisement reports as `features.vad`, so
/// the document cannot drift from the binary.
pub const VAD_COMPILED: bool = cfg!(feature = "vad");

/// `true` when THIS build compiles the audio.cpp engine (`audio-cpp`
/// feature) — the compile probe for the capability advertisement
/// (TASK-audiocpp-capabilities); honest absence in default builds.
pub const AUDIOCPP_COMPILED: bool = cfg!(feature = "audio-cpp");

/// Default audio.cpp ASR family (eSpeak-free). Unconditional: the CLI seam
/// names it (clap default + honest error text) even in builds without the
/// `audio-cpp` feature.
pub const AUDIOCPP_DEFAULT_FAMILY: &str = "qwen3_asr";

/// STT families compiled into THIS build (TASK-audiocpp-capabilities).
/// `qwen3_asr` needs both the engine and its weak loader feature:
/// `audio-cpp` alone has no ASR loader, so an engine-only build reports
/// no family.
pub const AUDIOCPP_STT_FAMILIES: &[&str] =
    if cfg!(all(feature = "audio-cpp", feature = "audio-cpp-qwen3-asr")) {
        &["qwen3_asr"]
    } else {
        &[]
    };

/// Default audio.cpp TTS family (eSpeak-free).
pub const AUDIOCPP_DEFAULT_TTS_FAMILY: &str = "moss_tts_nano";

/// eSpeak-dependent audio.cpp TTS families explicitly denied in honkbox.
pub const AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES: &[&str] =
    &["kokoro_tts", "sanotts", "inflect_v2", "piper_tts"];

/// Returns `true` when `family` is an eSpeak-dependent TTS family that honkbox
/// refuses to load.
#[must_use]
pub fn is_espeak_denied_tts_family(family: &str) -> bool {
    AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES.contains(&family)
}

/// TTS families compiled into THIS build (empty unless an eSpeak-free TTS loader
/// feature is compiled alongside `audio-cpp`).
pub const AUDIOCPP_TTS_FAMILIES: &[&str] = &[];

use flacenc::error::Verify as _;

use std::fmt;

macro_rules! audio_error {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Debug)]
        pub enum $name {
            /// Filesystem failure (missing model file, unreadable path, ...).
            Io(String),
            /// Model file rejected or backend failed to load it.
            Model(String),
            /// Backend ran but inference itself failed.
            Inference(String),
            /// Malformed container, bad rate, or otherwise invalid input.
            Format(String),
            /// Empty input where audio or text was required.
            Empty,
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    Self::Io(e) => write!(f, "io error: {e}"),
                    Self::Model(e) => write!(f, "model error: {e}"),
                    Self::Inference(e) => write!(f, "inference error: {e}"),
                    Self::Format(e) => write!(f, "format error: {e}"),
                    Self::Empty => write!(f, "empty input"),
                }
            }
        }

        impl std::error::Error for $name {}

        impl From<std::io::Error> for $name {
            fn from(e: std::io::Error) -> Self {
                Self::Io(e.to_string())
            }
        }
    };
}

audio_error!(SttError, "Speech-to-text failure.");
audio_error!(TtsError, "Text-to-speech failure.");
audio_error!(VadError, "Voice-activity-detection failure.");

/// Default Silero VAD speech probability threshold (shared with feature-off
/// turn-detection callers so threshold semantics cannot drift).
pub const VAD_SPEECH_THRESHOLD: f32 = 0.5;

/// Portable per-frame VAD decision consumed by turn detection.
/// Compiled unconditionally (no `ort` dependency) so turn-detection composition
/// works with both Silero VAD and deterministic stub fixtures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadFrameDecision {
    /// Monotonic frame sequence number.
    pub seq: u64,
    /// Audio stream offset in milliseconds.
    pub offset_ms: u64,
    /// Frame duration in milliseconds (must be non-zero).
    pub duration_ms: u32,
    /// Speech probability in `[0.0, 1.0]`.
    pub speech_prob: f32,
}

impl VadFrameDecision {
    /// Validate probability finiteness/range and positive frame duration.
    pub fn validate(&self) -> Result<(), VadError> {
        if self.duration_ms == 0 {
            return Err(VadError::Format(
                "vad frame duration must be non-zero".into(),
            ));
        }
        if !self.speech_prob.is_finite() || !(0.0..=1.0).contains(&self.speech_prob) {
            return Err(VadError::Format(format!(
                "vad speech_prob {} must be finite in [0.0, 1.0]",
                self.speech_prob
            )));
        }
        Ok(())
    }

    /// True when this frame meets or exceeds `threshold`.
    #[must_use]
    pub fn is_speech(&self, threshold: f32) -> bool {
        self.speech_prob.is_finite() && self.speech_prob >= threshold
    }
}

/// STT request: `model` selects the backend weights, `sample_rate` travels
/// separately on [`SttPipeline::transcribe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscribeRequest {
    /// Model selector (path or registry id, backend-defined).
    pub model: String,
    /// BCP-47 language hint (`None` = auto-detect).
    pub language: Option<String>,
    /// Translate the output to English (whisper.cpp `translate`; the
    /// `/v1/audio/translations` semantics). Ignored by the stub backend.
    pub translate: bool,
}

/// One timestamped STT segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptSegment {
    /// Segment start in milliseconds.
    pub start_ms: u32,
    /// Segment end in milliseconds.
    pub end_ms: u32,
    /// Segment text.
    pub text: String,
}

/// STT result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// Backend that produced this transcript (see `backend_id`).
    pub backend_id: String,
    /// Full concatenated text.
    pub text: String,
    /// Timestamped segments.
    pub segments: Vec<TranscriptSegment>,
    /// Wall-clock inference time in milliseconds.
    pub millis: u64,
}

/// TTS request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizeRequest {
    /// Model selector (path or registry id, backend-defined).
    pub model: String,
    /// Text to speak.
    pub text: String,
    /// Voice preset (`None` = backend default).
    pub voice: Option<String>,
    /// Desired output rate; backends honor trivial (integer-ratio) resamples
    /// and otherwise return their native rate.
    pub sample_rate: Option<u32>,
}

/// Worker-internal mono PCM16 result (not an API type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesizedAudio {
    /// Output sample rate in Hz.
    pub sample_rate: u32,
    /// Mono PCM16 samples.
    pub pcm16: Vec<i16>,
}

/// Blocking speech-to-text pipeline over mono PCM16 audio.
///
/// Backend ids: `"stub-stt"` | `"whisper-vulkan-compiled"` | `"whisper-cpu"`.
/// No runtime Vulkan-use claim exists for whisper: vendored
/// whisper-rs-sys 0.15 exports no `ggml_backend_vk_*` enumeration, so
/// the Vulkan label states compiled truth only (see `stt.rs`).
pub trait SttPipeline: Send + Sync {
    /// Transcribe mono PCM16 at `sample_rate` Hz.
    fn transcribe(
        &self,
        pcm16: &[i16],
        sample_rate: u32,
        req: &TranscribeRequest,
    ) -> Result<Transcript, SttError>;
    /// Stable backend id.
    fn backend_id(&self) -> &'static str;
}

/// Blocking text-to-speech pipeline producing mono PCM16 audio.
///
/// Backend ids: `"stub-tts"` | `"kokoro-cpu"`.
pub trait TtsPipeline: Send + Sync {
    /// Synthesize `req.text` to mono PCM16.
    fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizedAudio, TtsError>;
    /// Stable backend id.
    fn backend_id(&self) -> &'static str;
}

/// Lanczos-windowed sinc resampler for mono f32 PCM (STT/VAD downmix and TTS
/// rate honors). The tap count is fixed, so work per output sample is bounded.
const RESAMPLE_HALF_TAPS: usize = 32;

// Anti-alias cutoff = `min(from_rate, to_rate)/2`; the 0.8 guard leaves a
// Lanczos transition band so near-Nyquist tones cannot fold into 16 kHz output.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(crate) fn resample_f32(input: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if input.is_empty() || from_rate == 0 || to_rate == 0 || from_rate == to_rate {
        return input.to_vec();
    }
    let out_len = (u64::try_from(input.len()).unwrap_or(u64::MAX) * u64::from(to_rate)
        / u64::from(from_rate)) as usize;
    let step = f64::from(from_rate) / f64::from(to_rate);
    let cutoff_cycles = f64::from(from_rate.min(to_rate)) * 0.4 / f64::from(from_rate);
    let last = input.len() - 1;
    // Fixed DC norm: local per-sample sums approach zero for out-of-band input,
    // which would amplify that band instead of filtering it.
    let kernel = |offset: f64| {
        let arg = 2.0 * cutoff_cycles * offset * std::f64::consts::PI;
        let window_arg = offset * std::f64::consts::PI / RESAMPLE_HALF_TAPS as f64;
        let sinc = if arg.abs() < f64::EPSILON {
            1.0
        } else {
            arg.sin() / arg
        };
        let window = if window_arg.abs() < f64::EPSILON {
            1.0
        } else {
            window_arg.sin() / window_arg
        };
        sinc * window
    };
    let norm: f64 = (0..=2 * RESAMPLE_HALF_TAPS)
        .map(|tap| kernel(tap as f64 - RESAMPLE_HALF_TAPS as f64))
        .sum();
    (0..out_len.max(1))
        .map(|i| {
            let pos = i as f64 * step;
            let center = pos as usize;
            let first = center.saturating_sub(RESAMPLE_HALF_TAPS);
            let end = center.saturating_add(RESAMPLE_HALF_TAPS).min(last);
            let acc: f64 = input[first..=end]
                .iter()
                .enumerate()
                .map(|(tap, &sample)| kernel(pos - (first + tap) as f64) * f64::from(sample))
                .sum();
            if norm.abs() < f64::EPSILON {
                0.0
            } else {
                (acc / norm) as f32
            }
        })
        .collect()
}

/// Ceiling on the WAV `data` chunk: RIFF sizes are u32 LE, so a payload
/// that would not fit would silently wrap (a corrupt file mapped to
/// success). 100 bytes of header keep `36 + data_len` inside `u32::MAX`.
pub const WAV_MAX_PCM_BYTES: usize = u32::MAX as usize - 100;

/// The WAV `data` chunk length for `pcm_len` PCM16 samples (2 bytes each):
/// `None` past the RIFF ceiling. This IS the check [`encode_wav`]
/// performs, factored out so the oversized boundary is unit-testable
/// without materializing a 4 GiB buffer (R3-10).
#[must_use]
pub fn wav_data_len(pcm_len: usize) -> Option<u32> {
    let bytes = pcm_len.checked_mul(2)?;
    if bytes > WAV_MAX_PCM_BYTES {
        return None;
    }
    u32::try_from(bytes).ok()
}

/// Encode mono PCM16 as a 16-bit RIFF/WAVE file.
///
/// # Errors
///
/// [`EncodeError::Format`] when the PCM payload exceeds the RIFF chunk
/// ceiling ([`WAV_MAX_PCM_BYTES`]) — refused instead of writing wrapped
/// u32 sizes (R3-10).
pub fn encode_wav(sample_rate: u32, pcm: &[i16]) -> Result<Vec<u8>, EncodeError> {
    let data_len = wav_data_len(pcm.len()).ok_or_else(|| {
        EncodeError::Format(format!(
            "pcm payload is {} bytes; the RIFF ceiling is {WAV_MAX_PCM_BYTES}",
            pcm.len().saturating_mul(2)
        ))
    })?;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

/// Decode a 16-bit mono PCM WAV file; returns `(sample_rate, samples)`.
/// Rejects non-PCM16, stereo, and malformed RIFF (≤64 lines by contract).
pub fn decode_wav(bytes: &[u8]) -> Result<(u32, Vec<i16>), SttError> {
    let bad = |why: &str| SttError::Format(why.into());
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a RIFF/WAVE file"));
    }
    let mut rate: Option<u32> = None;
    let mut data: Option<&[u8]> = None;
    let mut off = 12;
    while off + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()) as usize;
        let body = off + 8;
        let end = body.saturating_add(size);
        if end > bytes.len() {
            return Err(bad("chunk overruns file"));
        }
        match &bytes[off..off + 4] {
            b"fmt " => {
                if size < 16 {
                    return Err(bad("fmt chunk too small"));
                }
                let format = u16::from_le_bytes(bytes[body..body + 2].try_into().unwrap());
                let channels = u16::from_le_bytes(bytes[body + 2..body + 4].try_into().unwrap());
                let bits = u16::from_le_bytes(bytes[body + 14..body + 16].try_into().unwrap());
                if format != 1 || channels != 1 || bits != 16 {
                    return Err(bad("only mono PCM16 supported"));
                }
                rate = Some(u32::from_le_bytes(
                    bytes[body + 4..body + 8].try_into().unwrap(),
                ));
            }
            b"data" => data = Some(&bytes[body..end]),
            _ => {}
        }
        off = end + (size & 1); // word-align
    }
    let (Some(rate), Some(data)) = (rate, data) else {
        return Err(bad("missing fmt or data chunk"));
    };
    if data.len() % 2 != 0 {
        return Err(bad("odd data length"));
    }
    Ok((
        rate,
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c))
            .collect(),
    ))
}

audio_error!(EncodeError, "Audio encoding failure.");

/// Fixed FLAC block size (frames); 4096 is the encoder's own default scale.
const FLAC_BLOCK_SIZE: usize = 4096;
/// Opus frame length: 20 ms, the crate's documented sweet spot.
const OPUS_FRAME_MS: u32 = 20;
/// Default Opus bitrate for mono speech (matches the crate's own example).
const OPUS_BITRATE_BPS: i32 = 64_000;

/// Encode mono PCM16 as FLAC (lossless) via pure-Rust `flacenc`.
///
/// No system codecs, no shared state: the config is verified per call and the
/// sink is call-local. Kokoro's native 24 kHz (and the stub's 8 kHz) pass
/// through untouched — FLAC stores any rate.
pub fn encode_flac(sample_rate: u32, pcm: &[i16]) -> Result<Vec<u8>, EncodeError> {
    use flacenc::component::BitRepr;
    if pcm.is_empty() {
        return Err(EncodeError::Empty);
    }
    let signal: Vec<i32> = pcm.iter().map(|&s| i32::from(s)).collect();
    let source = flacenc::source::MemSource::from_samples(&signal, 1, 16, sample_rate as usize);
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|err| EncodeError::Format(format!("bad flac config: {err:?}")))?;
    let stream = flacenc::encode_with_fixed_block_size(&config, source, FLAC_BLOCK_SIZE)
        .map_err(|err| EncodeError::Format(format!("flac encode failed: {err:?}")))?;
    let mut sink = flacenc::bitsink::ByteSink::with_capacity(stream.count_bits());
    stream
        .write(&mut sink)
        .map_err(|err| EncodeError::Format(format!("flac sink failed: {err:?}")))?;
    Ok(sink.into_inner())
}

/// Samples the last Opus packet must cover so the stream trims exactly to
/// the input length (RFC 7845 §4.4 end-trim).
fn opus_final_duration(final_granule: u64, written_granule: i64) -> Result<u32, EncodeError> {
    let lag = final_granule.saturating_sub(written_granule.unsigned_abs());
    u32::try_from(lag)
        .map_err(|_| EncodeError::Format(format!("opus final granule out of range: {lag}")))
}

/// Encode mono PCM16 as Ogg-encapsulated Opus (RFC 7845, gapless) via
/// pure-Rust `opus-pure`.
///
/// Same honesty contract as the crate's own `encode` example: the encoder's
/// real `pre_skip` flushes the tail, and the last packet carries the exact
/// final granule so a decoder trims back to precisely `pcm.len()` samples.
/// Only the five Opus-native rates are accepted; anything else is a `Format`
/// error (the rate is server-side data, never user input).
pub fn encode_opus(sample_rate: u32, pcm: &[i16]) -> Result<Vec<u8>, EncodeError> {
    if pcm.is_empty() {
        return Err(EncodeError::Empty);
    }
    let rate = i32::try_from(sample_rate)
        .map_err(|_| EncodeError::Format(format!("opus rate out of range: {sample_rate}")))?;
    let mut encoder = opus_pure::OpusEncoder::new(rate, 1, opus_pure::Application::Audio)
        .map_err(|err| EncodeError::Format(format!("opus rejects rate {sample_rate}: {err:?}")))?;
    encoder.bitrate_bps = OPUS_BITRATE_BPS;
    let frame = sample_rate as usize * OPUS_FRAME_MS as usize / 1_000;
    let head = opus_pure::OpusHead::for_encoder(&encoder, sample_rate);
    let mut tags = opus_pure::OpusTags::new();
    tags.push("ENCODER", "honkbox")
        .map_err(|err| EncodeError::Format(format!("opus tags failed: {err:?}")))?;
    // Every Opus rate divides 48 kHz, so granule conversions are exact.
    let ticks = 48_000 / sample_rate as usize;
    let lookahead = (head.pre_skip as usize).div_ceil(ticks);
    let frames = (pcm.len() + lookahead).div_ceil(frame);
    let tail = u64::try_from(pcm.len() * ticks).unwrap_or(u64::MAX);
    let final_granule = u64::from(head.pre_skip) + tail;
    let mut writer = opus_pure::OggOpusWriter::with_tags(Vec::new(), head, tags)
        .map_err(|err| EncodeError::Format(format!("opus ogg failed: {err:?}")))?;
    let mut packet = vec![0u8; opus_pure::MAX_PACKET_BYTES];
    let mut block = vec![0i16; frame];
    for i in 0..frames {
        let start = (i * frame).min(pcm.len());
        let end = (start + frame).min(pcm.len());
        block[..end - start].copy_from_slice(&pcm[start..end]);
        block[end - start..].fill(0);
        let n = encoder
            .encode_s16(&block, frame, &mut packet)
            .map_err(|err| EncodeError::Format(format!("opus packet failed: {err:?}")))?;
        if i + 1 == frames {
            let duration = opus_final_duration(final_granule, writer.granule())?;
            writer
                .write_packet_with_duration(&packet[..n], duration)
                .map_err(|err| EncodeError::Format(format!("opus last packet failed: {err:?}")))?;
        } else {
            writer
                .write_packet(&packet[..n])
                .map_err(|err| EncodeError::Format(format!("opus packet write failed: {err:?}")))?;
        }
    }
    writer
        .finish()
        .map_err(|err| EncodeError::Format(format!("opus finish failed: {err:?}")))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
