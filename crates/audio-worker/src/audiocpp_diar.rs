//! audio.cpp speaker diarization (TASK-audiocpp-diarization): speakers x
//! time spans over one uploaded audio job.
//!
//! The engine type [`AudioCppDiar`] exists only when the engine
//! (`audio-cpp`) AND the family loader (`audio-cpp-sortformer-diar-v2`,
//! Sortformer v2.1) are compiled. The probe consts, the span normalisation
//! and the named refusal are always compiled, so a build without the family
//! reports the same honest absence the STT seam does — never a silent
//! empty result.

use std::fmt;

/// Backend id reported in every [`Diarization`].
pub const BACKEND_ID: &str = "audiocpp-diar";

/// The one diarization family this module loads (Sortformer v2.1).
pub const FAMILY: &str = "sortformer_diar_v2";

/// `true` when THIS build compiles the engine and the diarization family.
pub const COMPILED: bool = cfg!(all(
    feature = "audio-cpp",
    feature = "audio-cpp-sortformer-diar-v2"
));

/// Diarization families compiled into THIS build (capability table).
pub const DIAR_FAMILIES: &[&str] = if COMPILED { &[FAMILY] } else { &[] };

/// One speaker's continuous stretch: `[start_ms, end_ms)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerSpan {
    /// Upstream speaker label (e.g. `"speaker_0"`).
    pub speaker: String,
    /// Span start in milliseconds from the start of the upload.
    pub start_ms: u64,
    /// Span end (exclusive) in milliseconds.
    pub end_ms: u64,
    /// Upstream confidence, clamped to `0.0..=1.0`.
    pub confidence: f32,
}

/// Result of one diarization run.
#[derive(Debug, Clone, PartialEq)]
pub struct Diarization {
    /// `"audiocpp-diar:sortformer_diar_v2"`.
    pub backend_id: String,
    /// Length of the upload in milliseconds.
    pub duration_ms: u64,
    /// Wall-clock inference time in milliseconds.
    pub millis: u64,
    /// Distinct speaker labels, in order of first speech.
    pub speakers: Vec<String>,
    /// Speech spans, ordered by start time; non-overlapping per speaker.
    pub turns: Vec<SpeakerSpan>,
}

/// Diarization failures. [`Self::Unsupported`] is the named refusal a build
/// without the family (or a process without a model path) returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiarizationError {
    /// The family is not compiled in, or no model path is configured.
    Unsupported(String),
    /// The model file was rejected or failed to load.
    Model(String),
    /// The engine ran but inference itself failed.
    Inference(String),
    /// Empty audio where samples were required.
    Empty,
}

impl fmt::Display for DiarizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(message) => write!(f, "diarization unavailable: {message}"),
            Self::Model(message) => write!(f, "diarization model failed: {message}"),
            Self::Inference(message) => write!(f, "diarization inference failed: {message}"),
            Self::Empty => write!(f, "diarization needs audio samples"),
        }
    }
}

impl std::error::Error for DiarizationError {}

/// The refusal text a build without the family answers (same shape as the
/// STT seam's `--stt-backend audio-cpp` error).
pub fn unavailable_message() -> String {
    format!(
        "error: speaker diarization requires the `audio-cpp` cargo feature plus the \
         `{FAMILY}` family; this build compiles neither — rebuild with \
         `cargo build -p honkbox-server --features audio-cpp-diarization`"
    )
}

/// Milliseconds for `samples` at `rate` Hz (saturating).
fn to_ms(samples: i64, rate: u32) -> u64 {
    if samples <= 0 || rate == 0 {
        return 0;
    }
    let samples = u64::try_from(samples).unwrap_or(u64::MAX);
    samples.saturating_mul(1_000) / u64::from(rate)
}

/// Order upstream `(speaker, start_sample, end_sample, confidence)` turns
/// into the wire contract: sample offsets become milliseconds at `rate`,
/// inverted or empty spans are dropped, spans are sorted by start time, and
/// a speaker's overlapping spans are cut back so no speaker speaks twice at
/// one instant (the later span keeps only its non-overlapping tail).
fn normalise(raw: Vec<(String, i64, i64, f32)>, rate: u32) -> Vec<SpeakerSpan> {
    let mut spans: Vec<SpeakerSpan> = raw
        .into_iter()
        .filter_map(|(speaker, start, end, confidence)| {
            let start_ms = to_ms(start, rate);
            let end_ms = to_ms(end, rate);
            (end_ms > start_ms && !speaker.is_empty()).then_some(SpeakerSpan {
                speaker,
                start_ms,
                end_ms,
                confidence: confidence.clamp(0.0, 1.0),
            })
        })
        .collect();
    spans.sort_by(|a, b| {
        a.start_ms
            .cmp(&b.start_ms)
            .then_with(|| a.speaker.cmp(&b.speaker))
            .then_with(|| a.end_ms.cmp(&b.end_ms))
    });
    let mut open: Vec<(String, u64)> = Vec::new();
    spans.retain(|span| {
        let Some((_, until)) = open.iter_mut().find(|(who, _)| *who == span.speaker) else {
            open.push((span.speaker.clone(), span.end_ms));
            return true;
        };
        if span.start_ms >= *until {
            *until = span.end_ms;
            return true;
        }
        if span.end_ms <= *until {
            return false;
        }
        span.start_ms = *until;
        *until = span.end_ms;
        true
    });
    spans
}

/// Diarize mono PCM16 at `sample_rate` with the process-wide model.
///
/// The model is loaded once from `HONKBOX_AUDIOCPP_DIAR_MODEL` (path to a
/// `sortformer_diar_v2` GGUF). Builds without the family answer the named
/// [`DiarizationError::Unsupported`] — never an empty span list.
pub fn diarize(pcm16: &[i16], sample_rate: u32) -> Result<Diarization, DiarizationError> {
    if pcm16.is_empty() {
        return Err(DiarizationError::Empty);
    }
    if !COMPILED {
        return Err(DiarizationError::Unsupported(unavailable_message()));
    }
    compiled::run(pcm16, sample_rate)
}

#[cfg(all(feature = "audio-cpp", feature = "audio-cpp-sortformer-diar-v2"))]
mod compiled {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use audio_cpp::{Backend, Model, ModelFamily, Registry, Request, RunMode, TaskKind, WavAudio};

    use super::super::resample_f32;
    use super::{BACKEND_ID, Diarization, DiarizationError, FAMILY, normalise};

    /// Environment variable naming the diarization GGUF path.
    pub(super) const MODEL_PATH_ENV: &str = "HONKBOX_AUDIOCPP_DIAR_MODEL";

    /// Model runs at 16 kHz mono; upstream spans are samples at that rate.
    const TARGET_RATE: u32 = 16_000;

    /// Loaded Sortformer weights (`Send + Sync` via the internal mutex).
    pub struct AudioCppDiar {
        model: Mutex<Model>,
    }

    impl std::fmt::Debug for AudioCppDiar {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("AudioCppDiar").finish_non_exhaustive()
        }
    }

    impl AudioCppDiar {
        /// Load `sortformer_diar_v2` weights. The family is checked against
        /// the engine registry BEFORE load: a file for another family (or a
        /// family this build did not compile) is a named model error.
        pub fn load(model_path: &Path) -> Result<Self, DiarizationError> {
            if !model_path.is_file() {
                return Err(DiarizationError::Model(format!(
                    "model not found: {}",
                    model_path.display()
                )));
            }
            let registry = Registry::new()
                .map_err(|e| DiarizationError::Model(format!("registry init failed: {e}")))?;
            let compiled = registry.families().map_err(|e| {
                DiarizationError::Model(format!("registry family probe failed: {e}"))
            })?;
            if !registry.supports_family(FAMILY) {
                return Err(DiarizationError::Model(format!(
                    "audio.cpp family `{FAMILY}` is not compiled into this build \
                     (compiled families: {}); enable the `audio-cpp-sortformer-diar-v2` \
                     cargo feature",
                    compiled.join(", ")
                )));
            }
            let model = registry
                .load(
                    &model_path.to_string_lossy(),
                    Some(ModelFamily::from(FAMILY)),
                    None,
                )
                .map_err(|e| {
                    DiarizationError::Model(format!("audio.cpp load failed ({FAMILY}): {e}"))
                })?;
            Ok(Self {
                model: Mutex::new(model),
            })
        }

        /// Mono PCM16 at `sample_rate` -> engine buffer at 16 kHz mono f32.
        fn engine_audio(pcm16: &[i16], sample_rate: u32) -> WavAudio {
            let f32_pcm: Vec<f32> = pcm16.iter().map(|&s| f32::from(s) / 32_768.0).collect();
            WavAudio {
                sample_rate: i32::try_from(TARGET_RATE).unwrap_or(i32::MAX),
                channels: 1,
                samples: resample_f32(&f32_pcm, sample_rate, TARGET_RATE),
            }
        }
    }

    /// The process-wide model, loaded on first use from [`MODEL_PATH_ENV`];
    /// a failure is remembered, not retried per request.
    fn global() -> Result<Arc<AudioCppDiar>, DiarizationError> {
        static MODEL: OnceLock<Result<Arc<AudioCppDiar>, String>> = OnceLock::new();
        MODEL
            .get_or_init(|| {
                let path = std::env::var_os(MODEL_PATH_ENV)
                    .map(PathBuf::from)
                    .ok_or_else(|| {
                        format!("{MODEL_PATH_ENV} is not set: point it at a `{FAMILY}` GGUF")
                    })?;
                AudioCppDiar::load(&path)
                    .map(Arc::new)
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .cloned()
            .map_err(DiarizationError::Unsupported)
    }

    pub(super) fn run(pcm16: &[i16], sample_rate: u32) -> Result<Diarization, DiarizationError> {
        if sample_rate == 0 {
            return Err(DiarizationError::Inference(
                "sample rate must be non-zero".to_owned(),
            ));
        }
        let started = Instant::now();
        let pipeline = global()?;
        let wav = AudioCppDiar::engine_audio(pcm16, sample_rate);
        let duration_ms = u64::try_from(wav.samples.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(1_000)
            / u64::from(TARGET_RATE);
        let model = pipeline
            .model
            .lock()
            .map_err(|e| DiarizationError::Inference(format!("model mutex poisoned: {e}")))?;
        let session = model
            .create_task_session(TaskKind::Diar, RunMode::Offline, Backend::Cpu, 0, 4, None)
            .map_err(|e| DiarizationError::Inference(format!("session create failed: {e}")))?;
        let result = session
            .run_offline(Request::diar(wav))
            .map_err(|e| DiarizationError::Inference(e.to_string()))?;
        let turns = normalise(
            result
                .speaker_turns
                .into_iter()
                .map(|turn| {
                    (
                        turn.speaker_id,
                        turn.span.start_sample,
                        turn.span.end_sample,
                        turn.confidence,
                    )
                })
                .collect(),
            TARGET_RATE,
        );
        let mut speakers: Vec<String> = Vec::new();
        for turn in &turns {
            if !speakers.contains(&turn.speaker) {
                speakers.push(turn.speaker.clone());
            }
        }
        Ok(Diarization {
            backend_id: format!("{BACKEND_ID}:{FAMILY}"),
            duration_ms,
            millis: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            speakers,
            turns,
        })
    }

    /// Compiled-path sanity: the engine exposes the family we load, and a
    /// missing file is a named model error.
    #[test]
    fn registry_names_the_family_and_a_missing_file_is_named() {
        let registry = Registry::new().expect("registry");
        assert!(registry.supports_family(FAMILY), "family missing");
        let missing = AudioCppDiar::load(Path::new("/nonexistent/sortformer.gguf"))
            .expect_err("missing file must fail");
        assert!(matches!(missing, DiarizationError::Model(_)));
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(turns[0].confidence, 1.0);
    }

    #[test]
    fn zero_rate_or_negative_offsets_never_panic() {
        assert!(normalise(vec![raw("speaker_0", 0, 16_000, 1.0)], 0).is_empty());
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
        assert!(!COMPILED);
        assert!(DIAR_FAMILIES.is_empty());
        let err = diarize(&[0, 0, 0], 16_000).expect_err("uncompiled family must fail");
        let DiarizationError::Unsupported(message) = err else {
            panic!("expected Unsupported, got {err:?}");
        };
        assert!(message.contains("audio-cpp-diarization"), "{message}");
        assert!(message.contains(FAMILY), "{message}");
    }
}
