//! audio.cpp TTS backend (`audio-cpp` feature): [`AudioCppTts`] over the
//! vendored engine for eSpeak-free TTS families.
//!
//! eSpeak-dependent families (`kokoro_tts`, `sanotts`, `inflect_v2`, `piper_tts`)
//! are explicitly rejected with [`TtsError::Format`] (HTTP 400) and
//! `AUDIOCPP_STATIC_ESPEAK` is never set.

use std::path::Path;
use std::sync::Mutex;

use audio_cpp::{
    Backend, Model, ModelFamily, Registry, Request, RunMode, TaskKind, VoiceCondition,
};

use super::{
    AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES, SynthesizeRequest, SynthesizedAudio, TtsError,
    TtsPipeline, is_espeak_denied_tts_family, resample_f32,
};
use crate::tts::f32_to_i16;

/// Stable base backend id.
pub const BACKEND_ID: &str = "audiocpp-tts";

/// Map a known eSpeak-free TTS family to its static `backend_id()` string.
fn family_backend_id(family: &str) -> &'static str {
    match family {
        "moss_tts_nano" | "moss-tts-nano" => "audiocpp-tts-moss-tts-nano",
        "pocket_tts" | "pockettts" => "audiocpp-tts-pockettts",
        _ => BACKEND_ID,
    }
}

/// audio.cpp TTS pipeline (`Send + Sync` via internal mutex around the C handle).
pub struct AudioCppTts {
    model: Mutex<Model>,
    family: String,
    backend_id: &'static str,
}

impl std::fmt::Debug for AudioCppTts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioCppTts")
            .field("family", &self.family)
            .field("backend_id", &self.backend_id)
            .finish_non_exhaustive()
    }
}

impl AudioCppTts {
    /// Load audio.cpp TTS weights from `model_path` for an eSpeak-free `family`.
    ///
    /// # Errors
    /// - [`TtsError::Format`] if `family` is in [`AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES`].
    /// - [`TtsError::Io`] if `model_path` does not exist on disk.
    /// - [`TtsError::Model`] if the engine registry fails or does not compile `family`.
    pub fn load(model_path: &Path, family: &str) -> Result<Self, TtsError> {
        if is_espeak_denied_tts_family(family) {
            return Err(TtsError::Format(format!(
                "audio.cpp TTS family `{family}` requires eSpeak and is disabled in honkbox \
                 (denied families: {})",
                AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES.join(", ")
            )));
        }
        if !model_path.is_file() {
            return Err(TtsError::Io(format!(
                "model not found: {}",
                model_path.display()
            )));
        }
        let registry =
            Registry::new().map_err(|e| TtsError::Model(format!("registry init failed: {e}")))?;
        let compiled = registry
            .families()
            .map_err(|e| TtsError::Model(format!("registry family probe failed: {e}")))?;
        if !registry.supports_family(family) {
            return Err(TtsError::Model(format!(
                "audio.cpp TTS family `{family}` is not compiled into this build \
                 (compiled families: {})",
                compiled.join(", ")
            )));
        }
        let model = registry
            .load(
                &model_path.to_string_lossy(),
                Some(ModelFamily::from(family)),
                None,
            )
            .map_err(|e| TtsError::Model(format!("audio.cpp TTS load failed ({family}): {e}")))?;
        Ok(Self {
            model: Mutex::new(model),
            family: family.to_owned(),
            backend_id: family_backend_id(family),
        })
    }

    /// The family this pipeline was loaded with.
    #[must_use]
    pub fn family(&self) -> &str {
        &self.family
    }
}

impl TtsPipeline for AudioCppTts {
    fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizedAudio, TtsError> {
        if req.text.trim().is_empty() {
            return Err(TtsError::Empty);
        }
        if req.sample_rate == Some(0) {
            return Err(TtsError::Format("sample rate must be non-zero".into()));
        }
        let mut request = Request::tts(req.text.as_str());
        if let Some(voice) = req.voice.as_deref() {
            request = request.voice(VoiceCondition::cached(voice));
        }
        let model = self
            .model
            .lock()
            .map_err(|e| TtsError::Inference(format!("model mutex poisoned: {e}")))?;
        let session = model
            .create_task_session(
                TaskKind::Tts,
                RunMode::Offline,
                Backend::Cpu,
                0,
                crate::audiocpp::audiocpp_session_threads(),
                None,
            )
            .map_err(|e| TtsError::Inference(format!("session create failed: {e}")))?;
        let result = session
            .run_offline(request)
            .map_err(|e| TtsError::Inference(format!("audio.cpp TTS failed: {e}")))?;
        let audio = result
            .audio_output
            .ok_or_else(|| TtsError::Inference("audio.cpp TTS returned no audio".into()))?;
        let samples = audio
            .samples
            .as_ref()
            .ok_or_else(|| TtsError::Inference("audio.cpp TTS returned no samples".into()))?;
        let native = u32::try_from(audio.sample_rate)
            .ok()
            .filter(|&r| r > 0)
            .ok_or_else(|| {
                TtsError::Inference("audio.cpp TTS returned invalid sample rate".into())
            })?;
        if samples.is_empty() {
            return Err(TtsError::Inference(
                "audio.cpp TTS returned empty samples".into(),
            ));
        }
        let (pcm16, sample_rate) = match req.sample_rate {
            Some(want) if want != native && (want % native == 0 || native % want == 0) => {
                (f32_to_i16(&resample_f32(samples, native, want)), want)
            }
            _ => (f32_to_i16(samples), native),
        };
        Ok(SynthesizedAudio { sample_rate, pcm16 })
    }

    fn backend_id(&self) -> &'static str {
        self.backend_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn espeak_denied_families_are_rejected_before_fs_probe() {
        let dummy = PathBuf::from("/nonexistent/model.gguf");
        for family in AUDIOCPP_ESPEAK_DENIED_TTS_FAMILIES {
            let err = AudioCppTts::load(&dummy, family).expect_err("denied family must fail");
            assert!(
                matches!(err, TtsError::Format(_)),
                "expected Format error for {family}, got {err:?}"
            );
        }
    }

    #[test]
    fn missing_model_file_returns_io_error() {
        let dummy = PathBuf::from("/nonexistent/moss_tts_nano.gguf");
        let err = AudioCppTts::load(&dummy, "moss_tts_nano").expect_err("missing file must fail");
        assert!(matches!(err, TtsError::Io(_)));
    }
}
