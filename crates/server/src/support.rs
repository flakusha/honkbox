// size-allow: 320 - verdict derivation + compiled-set wiring in one module
//! Per-entry support verdict (discovery plan §4): a pure derivation from
//! the entry's probed detection plus the build's compiled backend set.
//! Truth is never hand-listed here: ash archs/dtypes come from the
//! ash-backend consts beside their dispatch/decode, llama archs from the
//! canonical family table (pinned against the vendored enum by test), and
//! compiled facts from `cfg`/worker consts at the one wiring point
//! ([`CompiledSet::from_cfg`]).
//!
//! `measured` is always `false`: no evidence registry exists yet, so no
//! build may claim a model was benchmarked. The CLI table is the only
//! consumer this tranche; the wire DTO widening is deferred (no codegen).

use honkbox_registry::{CatalogEntry, ModelFileMetadata, ModelKind};

/// Verdict state (plan §4.1 wire strings, 1:1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SupportState {
    Supported,
    UnsupportedArch,
    UnsupportedQuant,
    UnsupportedKind,
    UnknownArch,
    UnknownQuant,
    StubOnly,
    NotApplicable,
}

/// One verdict: `measured` stays separate from `supported` forever.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SupportVerdict {
    pub(crate) state: SupportState,
    /// Serving backend ids, most-native first; `"stub"` only for `StubOnly`.
    pub(crate) backends: Vec<&'static str>,
    pub(crate) measured: bool,
    pub(crate) reason: Option<&'static str>,
}

impl SupportVerdict {
    fn new(state: SupportState, backends: Vec<&'static str>) -> Self {
        let reason = match state {
            SupportState::Supported => None,
            SupportState::UnsupportedArch => Some("arch-not-in-backend"),
            SupportState::UnsupportedQuant => Some("dtype-not-covered"),
            SupportState::UnsupportedKind => Some("backend-not-compiled"),
            SupportState::UnknownArch => Some("no-arch-in-header"),
            SupportState::UnknownQuant => Some("no-quant-in-header"),
            SupportState::StubOnly => Some("stub-backend"),
            SupportState::NotApplicable => Some("component"),
        };
        Self {
            state,
            backends,
            measured: false,
            reason,
        }
    }
}

/// The compiled facts a verdict may use, one fabrication point for tests.
// Legit flag bundle: one bool per independently-compiled backend, set
// only at the `from_cfg` fabrication point.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledSet {
    pub(crate) ash_llm: bool,
    pub(crate) ash_llm_arches: &'static [&'static str],
    pub(crate) ash_dtypes: &'static [u32],
    pub(crate) llama_cpp: bool,
    pub(crate) ash_sd: bool,
    pub(crate) sd_cpp: bool,
    pub(crate) whisper: bool,
    pub(crate) kokoro: bool,
    pub(crate) audio_cpp: bool,
    pub(crate) ocr_ocrs: bool,
}

impl CompiledSet {
    /// This build's compiled set. Ash tables are the ash-backend consts
    /// behind the `ash-llm` feature; llama/sd-cpp/whisper/kokoro are
    /// non-optional dependencies of this binary (server `Cargo.toml`), so
    /// no feature can switch them off.
    #[must_use]
    pub(crate) fn from_cfg() -> Self {
        #[cfg(feature = "ash-llm")]
        let (arches, dtypes): (&'static [&'static str], &'static [u32]) = (
            honkbox_ash_backend::llm::ASH_LLM_ARCHES,
            honkbox_ash_backend::checkpoint::SUPPORTED_GGML_DTYPES,
        );
        #[cfg(not(feature = "ash-llm"))]
        let (arches, dtypes): (&'static [&'static str], &'static [u32]) = (&[], &[]);
        Self {
            ash_llm: cfg!(feature = "ash-llm"),
            ash_llm_arches: arches,
            ash_dtypes: dtypes,
            llama_cpp: true,
            ash_sd: cfg!(feature = "ash-sd"),
            sd_cpp: true,
            whisper: true,
            kokoro: true,
            audio_cpp: honkbox_audio_worker::AUDIOCPP_COMPILED,
            ocr_ocrs: honkbox_recognition_worker::OCR_COMPILED,
        }
    }
}

/// Probed detection a verdict reads; borrowed from one catalog entry.
pub(crate) struct VerdictInput<'a> {
    pub(crate) kind: ModelKind,
    /// Canonical family id; `None` = absent or unlisted raw arch.
    pub(crate) family_id: Option<&'static str>,
    /// `general.file_type` for GGUF; `None` = absent or non-GGUF.
    pub(crate) file_type: Option<u64>,
    /// Nominal quant label known (GGUF `file_type` transcribed, or a
    /// safetensors dominant dtype).
    pub(crate) quant_known: bool,
    /// Complete-walk ggml tensor types (GGUF only; empty = unknown).
    pub(crate) tensor_dtypes: &'a [u32],
}

/// Detection inputs for one catalog entry.
#[must_use]
pub(crate) fn input_of(entry: &CatalogEntry) -> VerdictInput<'_> {
    match &entry.metadata {
        Some(ModelFileMetadata::Gguf(gguf)) => VerdictInput {
            kind: entry.kind,
            family_id: gguf
                .architecture
                .as_deref()
                .and_then(honkbox_registry::canonical_family_id),
            file_type: gguf.file_type,
            quant_known: gguf.quant_label().is_some(),
            tensor_dtypes: &gguf.tensor_dtypes,
        },
        Some(ModelFileMetadata::Safetensors(st)) => VerdictInput {
            kind: entry.kind,
            family_id: match st.base_model.as_deref() {
                Some("sd15") => Some("sd15"),
                Some("sdxl") => Some("sdxl"),
                Some("sd3") => Some("sd3"),
                _ => None,
            },
            file_type: None,
            quant_known: !st.dtype_counts.is_empty(),
            tensor_dtypes: &[],
        },
        None => VerdictInput {
            kind: entry.kind,
            family_id: None,
            file_type: None,
            quant_known: false,
            tensor_dtypes: &[],
        },
    }
}

/// Verdict for one catalog entry under this build's compiled set.
#[must_use]
pub(crate) fn verdict_for(entry: &CatalogEntry) -> SupportVerdict {
    verdict(&input_of(entry), &CompiledSet::from_cfg())
}

/// Ash quant leg: `Some(true)` only on a complete tensor walk whose dtypes
/// are all covered; `Some(false)` on a known unsupported dtype; `None`
/// when the walk is incomplete (quant unproven, never failed outright).
fn ash_quant(input: &VerdictInput<'_>, compiled: &CompiledSet) -> Option<bool> {
    (!input.tensor_dtypes.is_empty()).then(|| {
        input
            .tensor_dtypes
            .iter()
            .all(|dtype| compiled.ash_dtypes.contains(dtype))
    })
}

/// LLM-shaped kinds (chat + embeddings ride the same loaders).
fn llm_verdict(input: &VerdictInput<'_>, compiled: &CompiledSet) -> SupportVerdict {
    let Some(family) = input.family_id else {
        return SupportVerdict::new(SupportState::UnknownArch, Vec::new());
    };
    let ash_arch = compiled.ash_llm && compiled.ash_llm_arches.contains(&family);
    let ash_quant = ash_quant(input, compiled);
    // Llama quant leg: only a present-but-untranscribed `file_type` (a
    // number outside the vendored enum) refuses; absent stays loadable.
    let llama_quant_bad = input.file_type.is_some() && !input.quant_known;
    let mut backends: Vec<&'static str> = Vec::new();
    if ash_arch && ash_quant == Some(true) {
        backends.push("ash-llm");
    }
    if compiled.llama_cpp && !llama_quant_bad {
        backends.push("llama-cpp");
    }
    if !backends.is_empty() {
        return SupportVerdict::new(SupportState::Supported, backends);
    }
    let real_compiled = compiled.llama_cpp || compiled.ash_llm;
    let state = if (ash_arch && ash_quant == Some(false)) || llama_quant_bad {
        SupportState::UnsupportedQuant
    } else if ash_arch && ash_quant.is_none() {
        SupportState::UnknownQuant
    } else if real_compiled {
        SupportState::UnsupportedArch
    } else {
        SupportState::StubOnly
    };
    let backends = if state == SupportState::StubOnly {
        vec!["stub"]
    } else {
        Vec::new()
    };
    SupportVerdict::new(state, backends)
}

/// SD checkpoints: sd-cpp is kind-level (family surface unspiked, P2);
/// ash-sd only for its implemented family list.
fn sd_verdict(input: &VerdictInput<'_>, compiled: &CompiledSet) -> SupportVerdict {
    let mut backends: Vec<&'static str> = Vec::new();
    if compiled.ash_sd
        && input
            .family_id
            .is_some_and(|family| crate::backends::SD_FAMILIES.contains(&family))
    {
        backends.push("ash-sd");
    }
    if compiled.sd_cpp {
        backends.push("sd-cpp");
    }
    if !backends.is_empty() {
        return SupportVerdict::new(SupportState::Supported, backends);
    }
    let state = if compiled.ash_sd {
        match input.family_id {
            Some(_) => SupportState::UnsupportedArch,
            None => SupportState::UnknownArch,
        }
    } else {
        SupportState::StubOnly
    };
    let backends = if state == SupportState::StubOnly {
        vec!["stub"]
    } else {
        Vec::new()
    };
    SupportVerdict::new(state, backends)
}

/// The pure verdict fn: `(detection, compiled set) -> verdict`.
#[must_use]
pub(crate) fn verdict(input: &VerdictInput<'_>, compiled: &CompiledSet) -> SupportVerdict {
    match input.kind {
        ModelKind::Llm | ModelKind::Embedding => llm_verdict(input, compiled),
        ModelKind::Sd => sd_verdict(input, compiled),
        ModelKind::Stt => {
            let mut backends = Vec::new();
            if compiled.audio_cpp {
                backends.push("audio-cpp");
            }
            if compiled.whisper {
                backends.push("whisper");
            }
            kind_level(backends)
        }
        ModelKind::Tts => {
            let mut backends = Vec::new();
            if compiled.audio_cpp {
                backends.push("audio-cpp");
            }
            if compiled.kokoro {
                backends.push("kokoro");
            }
            kind_level(backends)
        }
        ModelKind::Ocr => {
            let backends = if compiled.ocr_ocrs {
                vec!["ocrs"]
            } else {
                Vec::new()
            };
            kind_level(backends)
        }
        // Components need no verdict of their own (plan §4.1).
        ModelKind::Lora
        | ModelKind::ControlLora
        | ModelKind::IpAdapter
        | ModelKind::ControlNet
        | ModelKind::Vae
        | ModelKind::Tae
        | ModelKind::TextEncoder
        | ModelKind::Upscaler
        | ModelKind::VisionProjector
        | ModelKind::SpeculativeDecoder => {
            SupportVerdict::new(SupportState::NotApplicable, Vec::new())
        }
        ModelKind::Unknown => {
            if input.family_id.is_some() {
                SupportVerdict::new(SupportState::UnsupportedKind, Vec::new())
            } else {
                SupportVerdict::new(SupportState::UnknownArch, Vec::new())
            }
        }
    }
}

fn kind_level(backends: Vec<&'static str>) -> SupportVerdict {
    if backends.is_empty() {
        SupportVerdict::new(SupportState::StubOnly, vec!["stub"])
    } else {
        SupportVerdict::new(SupportState::Supported, backends)
    }
}

#[cfg(test)]
#[path = "support/tests.rs"]
mod tests;
