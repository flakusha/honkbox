//! audio.cpp STT backend (`audio-cpp` feature): [`AudioCppStt`] over the
//! vendored engine.
//!
//! The `audio-cpp` crate (Apache-2.0, `launcher-rs/audio-cpp-rs`) wraps the
//! vendored audio.cpp engine (`audio-cpp-sys` → `CMake` `engine_runtime` +
//! ggml 0.12.0; pinned in `vendor.manifest.toml`). Family set follows the
//! cargo features: `audio-cpp` compiles the engine core + bundled
//! silero/marblenet VAD; `audio-cpp-qwen3-asr` adds the default ASR loader
//! (`qwen3_asr`, eSpeak-free). Unknown families are a loud named error at
//! load — honest absence, never a silent fallback (see
//! `Registry::supports_family`).
//!
//! `translate` is NOT supported here: whisper.cpp owns `/v1/audio/
//! translations` in this build (audio.cpp translate-capable families are a
//! per-family decision for a later ticket).

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use audio_cpp::options::request as opts;
use audio_cpp::{Backend, Model, ModelFamily, Registry, Request, RunMode, TaskKind, WavAudio};

use super::{
    SttError, SttPipeline, TranscribeRequest, Transcript, TranscriptSegment, resample_f32,
};

/// Whisper.cpp owns 16 kHz mono; audio.cpp ASR families expect the same.
const TARGET_RATE: u32 = 16_000;

/// Stable base backend id (the transcript carries `audiocpp-stt:<family>`).
pub const BACKEND_ID: &str = "audiocpp-stt";

/// Env knob selecting the per-session CPU thread count for audio.cpp
/// STT/TTS/diarization sessions (`HONKBOX_AUDIOCPP_THREADS`).
const SESSION_THREADS_ENV: &str = "HONKBOX_AUDIOCPP_THREADS";

/// Ceiling for audio.cpp offline CPU sessions. A single offline request does
/// not scale past a modest core count (ggml graph parallelism flattens well
/// below this), so a huge host clamps here instead of spawning every core
/// into one oversubscribed session.
const MAX_SESSION_THREADS: usize = 16;

/// Per-session CPU thread count shared by all three audio.cpp task-session
/// call sites (ASR, TTS, diarization). Read from the env at call time, same
/// convention as the other runtime `HONKBOX_*` knobs (no cache, no config
/// file surface).
pub(crate) fn audiocpp_session_threads() -> i32 {
    let raw = std::env::var_os(SESSION_THREADS_ENV).map(|value| {
        value
            .into_string()
            .unwrap_or_else(|bytes| bytes.to_string_lossy().into_owned())
    });
    // `create_task_session` takes an i32 thread count; saturate absurd env values.
    i32::try_from(resolve_session_threads(raw.as_deref())).unwrap_or(i32::MAX)
}

/// Pure resolver core, split from the env read so tests need no env access.
/// `Some("")` and `Some(whitespace)` behave like absence (silently default);
/// any other unparsable or non-positive value warns (on every call while the
/// variable holds that value) with the variable name and the raw text before
/// falling back.
fn resolve_session_threads(raw: Option<&str>) -> usize {
    let Some(raw) = raw else {
        return default_session_threads();
    };
    if let Some(threads) = parse_session_threads(raw) {
        threads
    } else {
        if !raw.trim().is_empty() {
            tracing::warn!(
                "{SESSION_THREADS_ENV}: ignoring invalid thread count {raw:?}; \
                 using clamped available parallelism"
            );
        }
        default_session_threads()
    }
}

/// `Some(trimmed positive count)` for valid values, `None` otherwise.
fn parse_session_threads(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|&threads| threads > 0)
}

/// Default path: host parallelism, clamped to [`MAX_SESSION_THREADS`]; the
/// `max(1)` keeps the clamp helper deterministic in isolation
/// (`available_parallelism` itself can never yield zero).
fn default_session_threads() -> usize {
    clamp_session_threads(
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
    )
}

fn clamp_session_threads(threads: usize) -> usize {
    threads.clamp(1, MAX_SESSION_THREADS)
}

/// audio.cpp STT pipeline. `Send + Sync` via an internal mutex — the binding
/// types are deliberately `Send + !Sync` (C handles are not thread-safe;
/// separate handles may run concurrently), so one mutex-guarded model is the
/// same shape as [`super::WhisperStt`]'s context.
pub struct AudioCppStt {
    model: Mutex<Model>,
    family: String,
}

impl std::fmt::Debug for AudioCppStt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioCppStt")
            .field("family", &self.family)
            .finish_non_exhaustive()
    }
}

impl AudioCppStt {
    /// Load audio.cpp weights from `model_path` for `family` (e.g.
    /// `"qwen3_asr"`). The family is validated against the engine registry
    /// BEFORE load: an uncompiled family is a named [`SttError::Model`]
    /// listing what this build actually has.
    pub fn load(model_path: &Path, family: &str) -> Result<Self, SttError> {
        if !model_path.exists() {
            return Err(SttError::Io(format!(
                "model not found: {}",
                model_path.display()
            )));
        }
        let registry =
            Registry::new().map_err(|e| SttError::Model(format!("registry init failed: {e}")))?;
        let compiled = registry
            .families()
            .map_err(|e| SttError::Model(format!("registry family probe failed: {e}")))?;
        if !registry.supports_family(family) {
            return Err(SttError::Model(format!(
                "audio.cpp family `{family}` is not compiled into this build \
                 (compiled families: {}); enable the matching `audio-cpp-*` \
                 cargo feature or pick another family",
                compiled.join(", ")
            )));
        }
        let model = registry
            .load(
                &model_path.to_string_lossy(),
                Some(ModelFamily::from(family)),
                None,
            )
            .map_err(|e| SttError::Model(format!("audio.cpp load failed ({family}): {e}")))?;
        Ok(Self {
            model: Mutex::new(model),
            family: family.to_owned(),
        })
    }

    /// The family this pipeline was loaded with.
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Mono PCM16 at `sample_rate` → engine buffer at 16 kHz mono f32.
    fn engine_audio(pcm16: &[i16], sample_rate: u32) -> WavAudio {
        let f32_pcm: Vec<f32> = pcm16.iter().map(|&s| f32::from(s) / 32_768.0).collect();
        let samples = resample_f32(&f32_pcm, sample_rate, TARGET_RATE);
        WavAudio {
            sample_rate: i32::try_from(TARGET_RATE).unwrap_or(i32::MAX),
            channels: 1,
            samples,
        }
    }
}

impl SttPipeline for AudioCppStt {
    fn transcribe(
        &self,
        pcm16: &[i16],
        sample_rate: u32,
        req: &TranscribeRequest,
    ) -> Result<Transcript, SttError> {
        if pcm16.is_empty() {
            return Err(SttError::Empty);
        }
        if sample_rate == 0 {
            return Err(SttError::Format("sample rate must be non-zero".into()));
        }
        if req.translate {
            return Err(SttError::Format(format!(
                "translate-to-English is not supported by the audio.cpp family `{}`; \
                 `/v1/audio/translations` is whisper.cpp-only in this build",
                self.family
            )));
        }
        let started = Instant::now();
        let wav = Self::engine_audio(pcm16, sample_rate);
        // Whole-input span in ms (StubStt shape): audio.cpp word timestamps
        // are family-gated (qwen3_asr needs a forced-aligner session option),
        // so the honest MVP contract is one full-audio segment; per-word
        // segmentation upgrades later behind `RETURN_TIMESTAMPS`.
        let duration_ms = u32::try_from(
            u64::try_from(wav.samples.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(1_000)
                / u64::from(TARGET_RATE),
        )
        .unwrap_or(u32::MAX);
        let mut request = Request::asr(wav);
        if let Some(language) = &req.language {
            request = request.option(opts::LANGUAGE, language.clone());
        }
        let model = self
            .model
            .lock()
            .map_err(|e| SttError::Inference(format!("model mutex poisoned: {e}")))?;
        let session = model
            .create_task_session(
                TaskKind::Asr,
                RunMode::Offline,
                Backend::Cpu,
                0,
                crate::audiocpp::audiocpp_session_threads(),
                None,
            )
            .map_err(|e| SttError::Inference(format!("session create failed: {e}")))?;
        let result = session
            .run_offline(request)
            .map_err(|e| SttError::Inference(e.to_string()))?;
        let text = result
            .text_output
            .ok_or_else(|| {
                SttError::Inference(format!("family `{}` produced no text output", self.family))
            })?
            .text;
        Ok(Transcript {
            backend_id: format!("{}:{}", BACKEND_ID, self.family),
            text: text.trim().to_owned(),
            segments: vec![TranscriptSegment {
                start_ms: 0,
                end_ms: duration_ms,
                text: text.trim().to_owned(),
            }],
            millis: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        })
    }

    fn backend_id(&self) -> &'static str {
        BACKEND_ID
    }
}

#[cfg(test)]
#[path = "audiocpp/tests.rs"]
mod tests;

// The env read itself is a one-line `var_os`; everything observable is in the
// pure core below, so the tests stay env-free (no test-scoped env races).
#[cfg(test)]
mod session_threads_tests {
    use super::{
        MAX_SESSION_THREADS, clamp_session_threads, default_session_threads, parse_session_threads,
        resolve_session_threads,
    };

    #[test]
    fn parse_positive_value_passes_through() {
        assert_eq!(parse_session_threads("4"), Some(4));
        assert_eq!(parse_session_threads("1"), Some(1));
    }

    #[test]
    fn parse_trims_surrounding_whitespace() {
        assert_eq!(parse_session_threads(" 8 "), Some(8));
        assert_eq!(parse_session_threads("\t2\n"), Some(2));
    }

    #[test]
    fn parse_zero_is_rejected() {
        assert_eq!(parse_session_threads("0"), None);
        assert_eq!(parse_session_threads(" 0 "), None);
    }

    #[test]
    fn parse_junk_text_is_rejected() {
        assert_eq!(parse_session_threads("abc"), None);
        assert_eq!(parse_session_threads("-3"), None);
        assert_eq!(parse_session_threads("3.5"), None);
    }

    #[test]
    fn parse_blank_text_is_rejected() {
        assert_eq!(parse_session_threads(""), None);
        assert_eq!(parse_session_threads("   "), None);
    }

    #[test]
    fn clamp_applies_ceiling() {
        assert_eq!(clamp_session_threads(usize::MAX), MAX_SESSION_THREADS);
        assert_eq!(
            clamp_session_threads(MAX_SESSION_THREADS + 1),
            MAX_SESSION_THREADS
        );
        assert_eq!(
            clamp_session_threads(MAX_SESSION_THREADS),
            MAX_SESSION_THREADS
        );
    }

    #[test]
    fn clamp_keeps_floor_of_one() {
        assert_eq!(clamp_session_threads(0), 1);
        assert_eq!(clamp_session_threads(1), 1);
    }

    #[test]
    fn default_is_clamped_and_positive() {
        let default = default_session_threads();
        assert!(default >= 1);
        assert!(default <= MAX_SESSION_THREADS);
    }

    #[test]
    fn resolve_absent_env_takes_default_path() {
        assert_eq!(resolve_session_threads(None), default_session_threads());
    }

    #[test]
    fn resolve_blank_env_behaves_like_absence() {
        assert_eq!(resolve_session_threads(Some("")), default_session_threads());
        assert_eq!(
            resolve_session_threads(Some("  ")),
            default_session_threads()
        );
    }

    #[test]
    fn resolve_valid_value_is_used_verbatim() {
        assert_eq!(resolve_session_threads(Some(" 8 ")), 8);
        assert_eq!(resolve_session_threads(Some("1")), 1);
    }

    #[test]
    fn resolve_invalid_or_zero_falls_back_without_panicking() {
        assert_eq!(
            resolve_session_threads(Some("0")),
            default_session_threads()
        );
        assert_eq!(
            resolve_session_threads(Some("abc")),
            default_session_threads()
        );
        assert_eq!(
            resolve_session_threads(Some("-3")),
            default_session_threads()
        );
    }
}
