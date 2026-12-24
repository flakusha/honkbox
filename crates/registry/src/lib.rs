// size-allow: 950 - scan + catalog + kind ladder in one module
//! Model-dir scan: find LLM + `ComfyUI` weight files under configured roots
//! and collect them into a unified catalog (`catalog`).
//!
//! Sync; std (+ `serde_json` for safetensors headers only). Slug contract:
//! `llm:<posix-relative-path>` for files under an `llm_dir`,
//! `comfy:<posix-relative-path>` for files under a `comfyui_dir` (e.g.
//! `comfy:checkpoints/sdxl.safetensors`), and `stt:` / `tts:` likewise for
//! files under the audio roots, and `ocr:` under an OCR weights root.
//! Relative paths are measured from the root;
//! separators are always `/`. LLM files in the `huggingface_hub` cache layout
//! (`hub/models--<owner>--<name>/snapshots/<sha>/…`) keep their slug but take
//! the repo id (`<owner>/<name>`) as category.

use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};

pub mod db;
pub mod fit;
/// Synthetic GGUF fixtures for tests here and in dependent crates.
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
pub mod kv_guidance;
mod metadata;
pub mod provenance;
pub mod refresh;
mod shared_library;
pub mod split_gguf;

pub use db::env_db_path as registry_db_path;
pub use db::{AliasRow, DB_ENV, Db, DbError, DbResult, EntryOverride, SCHEMA_VERSION};
pub use fit::{
    AcceleratorKind, FitConfidence, FitLevel, FitReport, MachineProfile, ModelFitInput, RunMode,
    analyze_fit, detect_local_machine_profile,
};
pub use kv_guidance::{KvGuidance, kv_guidance, kv_guidance_for};
pub use metadata::canonical_family_id;
pub use metadata::probe_model_file;
pub use metadata::probe_quant_label;
pub use metadata::{
    ArchMetadata, Detection, FamilySource, Geometry, GgufMetadata, ModelFileMetadata, ProbeState,
    QuantSource, SafetensorsMetadata, probe_tensor_count,
};
pub use provenance::{
    CONVERTER_REVISION_MISMATCH, Confidence, ConversionProvenance, CuratedIdentity, IdentityStatus,
    PROBE_VERSION, PROVENANCE_SCHEMA_VERSION, ProvenanceRecord, evaluate, evaluate_converted,
};
pub use refresh::{
    DEFAULT_MAX_CONSECUTIVE_FAILURES, HashLookup, IdentifiedSource, LookupOutcome,
    REMOTE_HASH_LOOKUP, RefreshOptions, RefreshOutcome, RefreshReport, is_sha256_digest,
    merge_remote_fields, refresh_provenance,
};
pub use shared_library::{
    LIBRARY_SIDECAR_SUFFIX, LibraryCatalog, LibraryError, LibraryMethod, LibraryPlan,
    LibrarySidecar, ResolvedLibraryModel, library_path, method_for_platform, plan_provision,
};
mod presets;
pub use presets::{
    PRESET_MANIFEST_REL, PRESET_SCHEMA_VERSION, Preset, PresetLoadError, PresetManifest,
    empty_preset_manifest, load_presets, preset_manifest_path,
};
pub use split_gguf::{
    GroupedModelEntry, SplitGgufComponent, SplitGgufError, SplitGgufPart, group_split_gguf,
    merge_output_path, parse_split_gguf_filename,
};

/// Which kind of root a model file was found under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootKind {
    /// A language-model directory (HF cache layout).
    Llm,
    /// The `ComfyUI` base folder (`checkpoints/`, `loras/`, … beneath it).
    Comfy,
    /// Speech-to-text weights (whisper ggml/gguf).
    Stt,
    /// Text-to-speech weights (kokoro safetensors, piper onnx).
    Tts,
    /// OCR weights (ocrs text-detection + text-recognition, `.rten`/`.onnx`).
    Ocr,
}

/// Configured model roots to scan.
#[derive(Debug, Clone)]
pub struct ModelRoots {
    /// LLM roots (e.g. `~/.cache/huggingface/`); every entry is scanned.
    pub llm_dirs: Vec<PathBuf>,
    /// `ComfyUI` base folders (`checkpoints/`, `loras/`, … beneath each);
    /// every entry is scanned.
    pub comfyui_dirs: Vec<PathBuf>,
    /// Speech-to-text weight directories; every entry is scanned.
    pub stt_dirs: Vec<PathBuf>,
    /// Text-to-speech weight directories; every entry is scanned.
    pub tts_dirs: Vec<PathBuf>,
    /// OCR weight directories; every entry is scanned.
    pub ocr_dirs: Vec<PathBuf>,
}

/// One discovered model file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct FoundModel {
    /// Which kind of root this file was found under.
    pub root: RootKind,
    /// `ComfyUI`: first path component (`checkpoints`, `loras`, …) or `"root"`;
    /// LLM: the HF repo id (`<owner>/<name>`) for a `huggingface_hub` cache
    /// layout, else the parent dir file name or `"root"` if directly under
    /// the root.
    pub category: String,
    /// Absolute path to the file.
    pub path: PathBuf,
    /// `llm:` / `comfy:` + posix-style path relative to the root.
    pub slug: String,
    /// File size in bytes.
    pub bytes: u64,
    /// Split-GGUF parts (`*-00001-of-000NN.gguf`) this entry groups: empty for
    /// a normal single file, `1..=total` in order for a complete set (in which
    /// case `path` is part 1 and `bytes` is the sum across parts).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<split_gguf::SplitGgufComponent>,
}

impl FoundModel {
    /// The publisher-sidecar SHA-256 recorded beside this file by the
    /// download commit, when its size+mtime stamp still describes the file
    /// on disk ([`artifact_meta::sidecar_sha256`]). `None` claims nothing: a
    /// stale, missing or malformed sidecar, a mismatch marker, or a `local`
    /// admission sidecar (written by the deferred admission fill, see
    /// [`Self::checksum_state`]) is not a publisher digest. The known
    /// length+mtime-preserving replacement gap is documented there, not
    /// closed. A grouped split-GGUF set is a digest of part 1 only, so no
    /// digest is claimed for the set.
    #[must_use]
    pub fn sha256(&self) -> Option<String> {
        if self.components.is_empty() {
            artifact_meta::sidecar_sha256(&self.path)
        } else {
            None
        }
    }

    /// [`Self::sha256`] without the grouped-set guard, for callers that
    /// know the path they are asking about.
    #[must_use]
    pub fn sidecar_sha256(&self) -> Option<String> {
        artifact_meta::sidecar_sha256(&self.path)
    }

    /// Checksum state for this file (`artifact_meta::checksum_state`):
    /// `Verified` when a well-formed sidecar stamp still describes these bytes,
    /// `Mismatch` when bytes differ from the recorded digest — inference must
    /// refuse, bytes kept — and `Unknown` when the sidecar is absent,
    /// malformed, stale or unreadable.
    #[must_use]
    pub fn checksum_state(&self) -> artifact_meta::ChecksumState {
        artifact_meta::checksum_state(&self.path)
    }
}

impl serde::Serialize for RootKind {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(match self {
            RootKind::Llm => "llm",
            RootKind::Comfy => "comfy",
            RootKind::Stt => "stt",
            RootKind::Tts => "tts",
            RootKind::Ocr => "ocr",
        })
    }
}

/// Modality of a catalog entry. Header-first ladder (see `classify_kind`):
/// GGUF `general.type` / `general.architecture` and safetensors tensor-name
/// cascades win over the root kind + `ComfyUI` category directory; the
/// directory mapping is the fallback, and probed-but-unrecognized files are
/// [`ModelKind::Unknown`] instead of misfiled as [`ModelKind::Sd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Language-model weights under an LLM root.
    Llm,
    /// Stable-Diffusion weights: `ComfyUI` `checkpoints`/`diffusion_models`/
    /// `unet` categories, or safetensors files with UNet/DiT block markers.
    Sd,
    /// `ControlNet` conditioning weights (`controlnet` category or the
    /// `control_model.`/`input_hint_block.` tensor cascade).
    ControlNet,
    /// `LoRA` adapter (`loras` category, the `LoRA` tensor cascade, or a GGUF
    /// with `general.type == lora-adapter` under any root).
    Lora,
    /// Embedding / textual-inversion weights (`embeddings` category).
    Embedding,
    /// Standalone VAE weights (`vae` category or the `decoder.conv_in`
    /// tensor cascade).
    Vae,
    /// Speech-to-text weights under an STT root.
    Stt,
    /// Text-to-speech weights under a TTS root.
    Tts,
    /// OCR weights under an OCR root.
    Ocr,
    /// Text-encoder weights (`text_encoders`/`clip` categories or the TE
    /// tensor-name ladder). Pairing compatibility is not inferred here.
    TextEncoder,
    /// Tiny autoencoder (`vae_approx` category or the `taesd_decoder.`
    /// tensor prefix).
    Tae,
    /// GGUF vision projector (`*mmproj*.gguf`): never chat weights; pairs
    /// with a sibling text model via [`sibling_mmproj`] (two entries, not
    /// one merged kind).
    VisionProjector,
    /// Draft / speculative-decoding weights (`llama.cpp` draft `architecture`
    /// values or `eagle`/`medusa`/`mtp`/`dflash` file-name tokens).
    SpeculativeDecoder,
    /// ESRGAN-style upscaler (`upscale_models` category or the
    /// `conv_first.`/`body.`/`conv_last.` tensor triple).
    Upscaler,
    /// `LoRA` adapter for `ControlNet` (`LoRA` keys plus `ControlNet` keys,
    /// or `LoRA` keys under the `controlnet` category).
    ControlLora,
    /// IP-Adapter conditioning weights (`ip_adapter.`/`image_proj.` keys).
    IpAdapter,
    /// Probed but unrecognized: kept out of every pipeline instead of
    /// misfiled as `sd` (`InvokeAI` `Unknown_Config` idiom).
    Unknown,
}

impl serde::Serialize for ModelKind {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(match self {
            ModelKind::Llm => "llm",
            ModelKind::Sd => "sd",
            ModelKind::ControlNet => "controlnet",
            ModelKind::Lora => "lora",
            ModelKind::Embedding => "embedding",
            ModelKind::Vae => "vae",
            ModelKind::Stt => "stt",
            ModelKind::Tts => "tts",
            ModelKind::Ocr => "ocr",
            ModelKind::TextEncoder => "text-encoder",
            ModelKind::Tae => "tae",
            ModelKind::VisionProjector => "vision-projector",
            ModelKind::SpeculativeDecoder => "speculative-decoder",
            ModelKind::Upscaler => "upscaler",
            ModelKind::ControlLora => "control-lora",
            ModelKind::IpAdapter => "ip-adapter",
            ModelKind::Unknown => "unknown",
        })
    }
}

/// One unified catalog entry: a scan hit plus its modality. Same walk as
/// `FoundModel`; the kind mapping lives in one place (`From<&FoundModel>`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CatalogEntry {
    /// `llm:` / `comfy:` + posix-style path relative to the root (stable id).
    pub slug: String,
    /// Modality derived from the root kind and category.
    pub kind: ModelKind,
    /// `ComfyUI` category or the LLM category (see `FoundModel`).
    pub category: String,
    /// Absolute path to the file.
    pub path: PathBuf,
    /// File size in bytes.
    pub bytes: u64,
    /// Optional header-derived metadata (GGUF / safetensors), probed at
    /// catalog-build time; `None` for other extensions or unreadable headers.
    pub metadata: Option<ModelFileMetadata>,
    /// Split-GGUF parts (`*-00001-of-000NN.gguf`) this entry groups: empty for
    /// a normal single file, `1..=total` in order for a complete set (the
    /// entry then IS the set: `path` is part 1, `bytes` the sum of all parts).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<split_gguf::SplitGgufComponent>,
    /// Deterministic arch/quant/probe-state summary from the same one header
    /// read as `metadata` (see [`metadata::Detection`]); `None` for entries
    /// that were not probed in this process (e.g. SQLite-cached offline rows).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detection: Option<metadata::Detection>,
}

impl CatalogEntry {
    /// The publisher-sidecar SHA-256 recorded beside this file by the
    /// download commit, when its size+mtime stamp still describes the file
    /// on disk ([`artifact_meta::sidecar_sha256`]). `None` claims nothing; a
    /// `local` admission sidecar is not a publisher digest — use
    /// [`Self::checksum_state`] for the recorded admission state. A grouped
    /// split-GGUF set is a digest of part 1 only, so no digest is claimed for
    /// the set.
    #[must_use]
    pub fn sha256(&self) -> Option<String> {
        if self.components.is_empty() {
            artifact_meta::sidecar_sha256(&self.path)
        } else {
            None
        }
    }

    /// Checksum state for this file (`artifact_meta::checksum_state`):
    /// `Verified` when a well-formed sidecar stamp still describes these bytes,
    /// `Mismatch` when bytes differ from the recorded digest — inference must
    /// refuse, bytes kept — and `Unknown` when the sidecar is absent,
    /// malformed, stale or unreadable.
    #[must_use]
    pub fn checksum_state(&self) -> artifact_meta::ChecksumState {
        artifact_meta::checksum_state(&self.path)
    }

    /// The crate-level `is_llm_embedding_candidate` for this entry:
    /// header-first,
    /// LLM-kind-only detection of an obvious embedding (dense-vector) model.
    /// The additive capability signal for `/v1/embeddings`; it never changes
    /// [`ModelKind`], so textual-inversion `Embedding` entries are unaffected.
    #[must_use]
    pub fn is_llm_embedding_candidate(&self) -> bool {
        is_llm_embedding_candidate(self.kind, &self.path, self.metadata.as_ref())
    }
}

/// Reads a few KB of header per file (GGUF/safetensors probing, see
/// `metadata::probe_with_tensors`); any probe failure is a silent `None`,
/// never an error. The kind comes from the header-first ladder
/// (`classify_kind`), not the folder alone.
impl From<&FoundModel> for CatalogEntry {
    fn from(m: &FoundModel) -> Self {
        let ext = ext_of(&m.path).unwrap_or_default();
        // Unknown-extension files reach the catalog only via the content
        // sniff (`visit`); probe those by sniffed container, never by name.
        let sniffed = !matches!(ext.as_str(), "gguf" | "safetensors");
        let sniff_hit = sniffed.then(|| metadata::sniff_format(&m.path)).flatten();
        let probe_ext = sniff_hit.unwrap_or(&ext);
        let (metadata, tensors, probe_state) =
            metadata::probe_with_tensors(&m.path, probe_ext, m.root == RootKind::Comfy);
        let format = match probe_ext {
            "gguf" => "gguf",
            "safetensors" => "safetensors",
            _ => "other",
        };
        let detection = metadata::Detection::from_probe(metadata.as_ref(), probe_state, format);
        Self {
            slug: m.slug.clone(),
            kind: classify_kind(
                m.root,
                &m.category,
                &m.path,
                metadata.as_ref(),
                &tensors,
                sniff_hit.is_some(),
            ),
            category: m.category.clone(),
            path: m.path.clone(),
            bytes: m.bytes,
            metadata,
            detection: Some(detection),
            components: m.components.clone(),
        }
    }
}

/// Header-first classification ladder (cheap to expensive, first hit wins;
/// explicit operator aliases always win above this layer). Container KV and
/// tensor-name signals beat the folder; the root + category mapping below is
/// the fallback for unprobed headers, and probed-but-unrecognized files are
/// [`ModelKind::Unknown`], never misfiled.
fn classify_kind(
    root: RootKind,
    category: &str,
    path: &Path,
    metadata: Option<&ModelFileMetadata>,
    tensors: &[String],
    sniffed: bool,
) -> ModelKind {
    // `general.type == lora-adapter` is authoritative under any root: an
    // adapter riding along with chat weights is never the chat model itself.
    if let Some(ModelFileMetadata::Gguf(meta)) = metadata {
        if meta
            .general_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("lora-adapter"))
        {
            return ModelKind::Lora;
        }
        if root == RootKind::Llm
            && (is_draft_arch(meta.architecture.as_deref()) || is_draft_sidecar(meta))
        {
            return ModelKind::SpeculativeDecoder;
        }
    }
    // A projector file is never chat weights; the sibling text model keeps
    // its own entry and kind, linked by `sibling_mmproj`.
    if is_mmproj_file(path) {
        return ModelKind::VisionProjector;
    }
    // The tensor-name cascade only runs on `ComfyUI` image weights:
    // LLM-root safetensors carry `model.layers.*` decoder blocks, which are
    // chat weights, not text encoders. Tensor evidence also beats a
    // draft-looking file name.
    if root == RootKind::Comfy
        && let Some(kind) = safetensors_cascade(category, tensors)
    {
        return kind;
    }
    let declared_gguf_arch = matches!(
        metadata,
        Some(ModelFileMetadata::Gguf(meta))
            if meta.architecture.as_deref().is_some_and(|arch| !arch.trim().is_empty())
    );
    if root == RootKind::Llm && !declared_gguf_arch && is_draft_file_name(path) {
        return ModelKind::SpeculativeDecoder;
    }
    // A readable safetensors header with no recognized signature is not
    // evidence for the folder's usual kind. Name heuristic covers audio.cpp
    // STT packages placed in ComfyUI dirs (qwen3-asr safetensors, no GGUF).
    if root == RootKind::Comfy && matches!(metadata, Some(ModelFileMetadata::Safetensors(_))) {
        if is_qwen3_asr_path(path) {
            return ModelKind::Stt;
        }
        return ModelKind::Unknown;
    }
    // Sniffed containers whose header evidence stops here, and files that
    // could not be read at all (dangling symlink, unreadable), are Unknown
    // — never the folder's guessed kind. Readable-but-corrupt headers keep
    // the folder routing kind; the support verdict carries their honesty.
    if sniffed || probe_unreadable(path, metadata.is_none()) {
        return ModelKind::Unknown;
    }
    fallback_kind(root, category)
}

/// `true` when a probed file could not be read at all: missing (dangling
/// symlink) or, for probed containers, unopenable. Readable-but-corrupt
/// files are `false` — they keep their folder routing kind.
fn probe_unreadable(path: &Path, unprobed: bool) -> bool {
    unprobed
        && (!path.exists()
            || (matches!(ext_of(path).as_deref(), Some("gguf" | "safetensors"))
                && std::fs::File::open(path).is_err()))
}
/// Modality from root kind + `ComfyUI` category: the ladder fallback for
/// unprobed headers. Unrecognized `ComfyUI` slots are
/// [`ModelKind::Unknown`]; the previous catch-all `Sd` misfiled every
/// unknown file into the image pipeline.
fn fallback_kind(root: RootKind, category: &str) -> ModelKind {
    match root {
        RootKind::Llm => ModelKind::Llm,
        RootKind::Comfy => match category {
            "loras" => ModelKind::Lora,
            "controlnet" => ModelKind::ControlNet,
            "embeddings" => ModelKind::Embedding,
            "vae" => ModelKind::Vae,
            "vae_approx" => ModelKind::Tae,
            "upscale_models" => ModelKind::Upscaler,
            "clip" | "text_encoders" => ModelKind::TextEncoder,
            "checkpoints" | "diffusion_models" | "unet" => ModelKind::Sd,
            "stt" | "asr" | "speech" => ModelKind::Stt,
            _ => ModelKind::Unknown,
        },
        RootKind::Stt => ModelKind::Stt,
        RootKind::Tts => ModelKind::Tts,
        RootKind::Ocr => ModelKind::Ocr,
    }
}

/// Draft / speculative-decoder GGUF `general.architecture` values:
/// substring match, architectures are short ids.
fn is_draft_arch(architecture: Option<&str>) -> bool {
    architecture.is_some_and(|arch| {
        let arch = arch.to_ascii_lowercase();
        ["eagle", "medusa", "mtp", "dflash", "dspark"]
            .iter()
            .any(|marker| arch.contains(marker))
    })
}

/// A multi-token-prediction sidecar that reuses its target's architecture id:
/// the header reserves top blocks (`nextn_predict_layers > 0`) and carries no
/// trunk tensors (the first `blk.<n>.*` index is above zero). Published Qwen4
/// MTP sidecars do this with `qwen4exp`, so neither the arch string nor the
/// file name alone identifies them (see BUG-qwen4-mtp-sidecar-classification).
fn is_draft_sidecar(meta: &GgufMetadata) -> bool {
    let Some(arch) = meta.arch.as_ref() else {
        return false;
    };
    arch.nextn_predict_layers.is_some_and(|layers| layers > 0)
        && arch.first_tensor_block.is_some_and(|block| block > 0)
}

/// Draft file-name tokens (`LocalAI` sidecar idiom). Token, not substring,
/// match on separator-split stem pieces: `attempt.safetensors` is not a
/// draft model.
fn is_draft_file_name(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    stem.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|token| {
            matches!(
                token,
                "eagle" | "eagle3" | "medusa" | "mtp" | "dflash" | "dflash2" | "dspark"
            )
        })
}

/// LLM-root embedding file-name tokens, the last-resort fallback when no
/// GGUF header (or no declared architecture) is available. Token, not
/// substring, match on the same separator-split stem pieces as
/// `is_draft_file_name` (token rule): `greatest.safetensors` is not an
/// embedding model.
/// Family ids only (`bge`/`gte`/`e5`, plus `embed`); generic words are
/// excluded — false positives would flip a chat model's capability signal.
fn is_llm_embedding_file_name(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    stem.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .any(|token| matches!(token, "bge" | "gte" | "e5" | "embed"))
}

/// Additive detection signal for LLM embedding models (dense-vector
/// encoders served by `/v1/embeddings`): `true` only for [`ModelKind::Llm`]
/// entries, header-first. A probed GGUF whose declared `general.architecture`
/// is a known embedding arch (the registry's embedding-arch table, via
/// `GgufMetadata::is_embedding_arch`) decides on its own — a declared chat
/// arch always wins over a suggestive file name. Only when no declared arch
/// exists does the conservative file-name token fallback
/// (`is_llm_embedding_file_name`) apply, and only for `.gguf` files
/// (case-insensitive): non-GGUF weights such as an `Llm`-root
/// `.safetensors` encoder can never be served by the embedding path, so
/// they never match. This never changes the entry's
/// [`ModelKind`] (textual-inversion [`ModelKind::Embedding`] semantics are
/// untouched); it is the flag a capability derivation reads to advertise
/// `capabilities.embeddings` for an obvious embedding GGUF. Detection only:
/// no runtime execution claim.
#[must_use]
pub fn is_llm_embedding_candidate(
    kind: ModelKind,
    path: &Path,
    metadata: Option<&ModelFileMetadata>,
) -> bool {
    if kind != ModelKind::Llm {
        return false;
    }
    match metadata {
        Some(ModelFileMetadata::Gguf(meta)) => {
            let declared = meta
                .architecture
                .as_deref()
                .is_some_and(|arch| !arch.trim().is_empty());
            if declared {
                meta.is_embedding_arch()
            } else {
                is_llm_embedding_file_name(path)
            }
        }
        _ => {
            // The file-name fallback is GGUF-only (case-insensitive): a
            // non-GGUF file in an Llm root cannot be served as embeddings.
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                && is_llm_embedding_file_name(path)
        }
    }
}
/// Qwen3-ASR / QwenCleo-ASR package path (audio.cpp safetensors layout).
/// Matches directory/file names; used when tensor probing is unavailable.
fn is_qwen3_asr_path(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    s.contains("qwen3-asr") || s.contains("qwen3_asr") || s.contains("qwencleo")
}
/// Safetensors header-only tensor-name cascade (first hit wins). `tensors`
/// is empty for unprobed headers, which fall through to the folder
/// fallback; full checkpoints only match the SD-positive arm below.
fn safetensors_cascade(category: &str, tensors: &[String]) -> Option<ModelKind> {
    if tensors.is_empty() {
        return None;
    }
    let prefixed = |prefix: &str| tensors.iter().any(|name| name.starts_with(prefix));
    let contained = |needle: &str| tensors.iter().any(|name| name.contains(needle));
    // Tiny autoencoder before VAE: disjoint prefixes, cheapest arm first.
    if prefixed("taesd_decoder.") {
        return Some(ModelKind::Tae);
    }
    if prefixed("ip_adapter.") || prefixed("image_proj.") {
        return Some(ModelKind::IpAdapter);
    }
    let control = prefixed("control_model.")
        || prefixed("input_hint_block.")
        || prefixed("controlnet_mode_embedder");
    let lora = ["lora_down", "lora_up", "lora_A", "lora_B"]
        .iter()
        .any(|needle| contained(needle));
    if control && lora {
        return Some(ModelKind::ControlLora);
    }
    if control {
        return Some(ModelKind::ControlNet);
    }
    if lora {
        return Some(if category == "controlnet" {
            ModelKind::ControlLora
        } else {
            ModelKind::Lora
        });
    }
    if prefixed("text_model.encoder.layers.")
        || prefixed("encoder.block.")
        || prefixed("model.layers.")
    {
        return Some(ModelKind::TextEncoder);
    }
    if prefixed("decoder.conv_in") {
        return Some(ModelKind::Vae);
    }
    // ESRGAN / Real-ESRGAN upscaler triple.
    if prefixed("conv_first.") && prefixed("body.") && prefixed("conv_last.") {
        return Some(ModelKind::Upscaler);
    }
    // Qwen3-ASR / QwenCleo-ASR audio-encoder weights (vendored audio.cpp
    // loader: model.audio_tower / thinker.audio_tower). Detected here so
    // ComfyUI safetensors placements classify as STT, not Unknown.
    if prefixed("thinker.audio_tower.") || prefixed("model.audio_tower.") {
        return Some(ModelKind::Stt);
    }
    // SD-positive: UNet/DiT block markers. Anything else stays `None` for
    // the `Unknown` fallback, never a guessed `Sd`.
    if contained("diffusion_model.")
        || prefixed("double_blocks.")
        || prefixed("single_blocks.")
        || prefixed("joint_blocks.")
        || prefixed("down_blocks.")
        || prefixed("up_blocks.")
        || prefixed("mid_block.")
    {
        return Some(ModelKind::Sd);
    }
    None
}

/// Base extensions accepted everywhere under a `ComfyUI` root (lowercase, no dot).
const COMFY_BASE_EXTS: &[&str] = &["safetensors", "ckpt", "pt", "pth"];

/// Extensions accepted anywhere below an LLM root (lowercase, no dot).
const LLM_EXTS: &[&str] = &["gguf", "safetensors"];

/// Extensions accepted anywhere below an STT root (lowercase, no dot):
/// whisper ggml/gguf weights and audio.cpp Qwen3-ASR safetensors.
const STT_EXTS: &[&str] = &["bin", "gguf", "safetensors"];

/// Extensions accepted anywhere below a TTS root (lowercase, no dot):
/// kokoro safetensors, piper onnx, any-tts Kokoro `.pth` weights + `.pt` voices.
const TTS_EXTS: &[&str] = &["onnx", "safetensors", "pth", "pt"];

/// Extensions accepted anywhere below an OCR root (lowercase, no dot):
/// ocrs text-detection / text-recognition weights. User-downloaded only —
/// honkbox bundles none.
const OCR_EXTS: &[&str] = &["rten", "onnx"];

/// Maximum scan depth, relative to the root (root entries are depth 1).
const MAX_DEPTH: usize = 8;

fn ext_of(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
}

fn comfy_allowed(category: &str, ext: &str) -> bool {
    if COMFY_BASE_EXTS.contains(&ext) {
        return true;
    }
    match category {
        // ponytail: match arms instead of a table; table if more per-category exts appear
        "checkpoints" | "diffusion_models" => ext == "gguf",
        "embeddings" => ext == "bin",
        _ => false,
    }
}

/// `true` for a `mmproj` projector file: a `.gguf` whose file name carries
/// `mmproj` (case-insensitive, the HF multimodal-repo convention, e.g.
/// `mmproj-model-f16.gguf`). These files are vision projectors for a
/// sibling text model — never standalone chat weights (see
/// [`sibling_mmproj`]).
#[must_use]
pub fn is_mmproj_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    ext_of(path).as_deref() == Some("gguf") && name.to_ascii_lowercase().contains("mmproj")
}

/// Sibling mmproj projector for a chat model file (vision chat): an
/// [`is_mmproj_file`] `.gguf` in the same directory as `model_path`.
/// Deterministic when several match (lexicographically smallest file name
/// wins); `None` when the model has no parent dir, is itself an mmproj
/// file, or no sibling matches. A missing/unreadable directory is a quiet
/// `None` — a root gone between walk and lookup must not fail a catalog
/// build.
#[must_use]
pub fn sibling_mmproj(model_path: &Path) -> Option<PathBuf> {
    if is_mmproj_file(model_path) {
        return None;
    }
    let dir = model_path.parent()?;
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|candidate| candidate.as_path() != model_path && is_mmproj_file(candidate))
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn is_dot(name: &std::ffi::OsStr) -> bool {
    name.as_encoded_bytes().first() == Some(&b'.')
}

fn llm_category(path: &Path, rel: &str) -> String {
    if !rel.contains('/') {
        return "root".to_owned();
    }
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .map_or_else(|| "root".to_owned(), ToOwned::to_owned)
}

/// Category for a file in the `huggingface_hub` cache layout
/// `hub/models--<owner>--<name>/snapshots/<sha>/...`: the decoded repo id
/// (`<owner>/<name>`; only the first `--` after `models--` separates owner
/// from name, so a name that contains `--` stays intact). `None` for any
/// other layout.
fn hf_repo_category(rel: &str) -> Option<String> {
    let segs: Vec<&str> = rel.split('/').collect();
    let idx = segs.iter().position(|s| s.starts_with("models--"))?;
    if segs.get(idx + 1) != Some(&"snapshots") {
        return None;
    }
    // `snapshots/<sha>/<file>` — the sha dir and the file inside it.
    if segs.get(idx + 2).is_none() || segs.get(idx + 3).is_none() {
        return None;
    }
    let repo = segs[idx].strip_prefix("models--")?;
    // `owner--name`: only the first `--` separates owner from name, so a
    // name that contains `--` stays intact.
    let (owner, name) = repo.split_once("--")?;
    if owner.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!("{owner}/{name}"))
}

/// `true` for a cache-internal dir (`blobs`, `refs`) inside a `models--*`
/// repo dir. Ordinary user dirs with those names are never skipped.
fn is_hf_internal_dir(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name != "blobs" && name != "refs" {
        return false;
    }
    path.parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("models--"))
}

fn comfy_category(rel: &str) -> String {
    rel.split('/')
        .next()
        .filter(|_| rel.contains('/'))
        .map_or_else(|| "root".to_owned(), ToOwned::to_owned)
}

/// Slug + category for one file under `kind`, before any extension gate.
fn slug_category(kind: RootKind, path: &Path, rel: &str) -> (String, String) {
    match kind {
        // HF cache layout: the repo id (`<owner>/<name>`) is the category.
        RootKind::Llm => (
            format!("llm:{rel}"),
            hf_repo_category(rel).unwrap_or_else(|| llm_category(path, rel)),
        ),
        RootKind::Comfy => (format!("comfy:{rel}"), comfy_category(rel)),
        RootKind::Stt => (format!("stt:{rel}"), llm_category(path, rel)),
        RootKind::Tts => (format!("tts:{rel}"), llm_category(path, rel)),
        RootKind::Ocr => (format!("ocr:{rel}"), llm_category(path, rel)),
    }
}
/// Classify one file; returns (slug, category) if its extension is allowed.
fn classify(kind: RootKind, path: &Path, rel: &str, ext: &str) -> Option<(String, String)> {
    let allowed = match kind {
        RootKind::Llm => LLM_EXTS.contains(&ext),
        RootKind::Comfy => comfy_allowed(&comfy_category(rel), ext),
        RootKind::Stt => STT_EXTS.contains(&ext),
        RootKind::Tts => TTS_EXTS.contains(&ext),
        RootKind::Ocr => OCR_EXTS.contains(&ext),
    };
    allowed.then(|| slug_category(kind, path, rel))
}

/// POSIX-relative path of `path` under `root`, `/`-separated. `None` when
/// any component is not valid UTF-8: a lossy slug would collapse distinct
/// names onto U+FFFD and could collide, so the entry is skipped instead
/// (with a warning, matching the scan's other skip paths).
fn rel_posix(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    let mut parts = Vec::new();
    for component in rel.components() {
        let Some(part) = component.as_os_str().to_str() else {
            tracing::warn!(
                path = %path.display(),
                "skipping model file with a non-UTF-8 path component"
            );
            return None;
        };
        parts.push(part.to_owned());
    }
    Some(parts.join("/"))
}

/// Scan all configured roots, returning hits sorted by slug for determinism.
///
/// A missing root dir yields an empty result for that root, never an error.
#[must_use]
pub fn scan_roots(roots: &ModelRoots) -> Vec<FoundModel> {
    let mut out = Vec::new();
    // The cycle guard is keyed by (root kind, canonical dir): a nested root of
    // a different kind (e.g. `llm=/models`, `comfy=/models/comfy`) must still
    // be scanned, while a symlink cycle inside one root stays guarded and a
    // root repeated under the same kind is scanned once.
    let mut visited: HashSet<(RootKind, PathBuf)> = HashSet::new();
    for dir in &roots.llm_dirs {
        scan_one(dir, RootKind::Llm, &mut visited, &mut out);
    }
    for dir in &roots.comfyui_dirs {
        scan_one(dir, RootKind::Comfy, &mut visited, &mut out);
    }
    for dir in &roots.stt_dirs {
        scan_one(dir, RootKind::Stt, &mut visited, &mut out);
    }
    for dir in &roots.tts_dirs {
        scan_one(dir, RootKind::Tts, &mut visited, &mut out);
    }
    for dir in &roots.ocr_dirs {
        scan_one(dir, RootKind::Ocr, &mut visited, &mut out);
    }
    let mut out: Vec<FoundModel> = group_split_gguf(out)
        .into_iter()
        .map(|group| {
            let mut primary = group.primary;
            primary.components = group.components;
            primary
        })
        .collect();
    out.sort_by(|a, b| a.slug.cmp(&b.slug));
    dedupe_slugs(out)
}

/// Drop same-slug duplicates, keeping the first hit and warning once per
/// dropped row.
///
/// The slug is root-relative only (`slug_category`), so two same-kind roots
/// holding the same relative path produce equal slugs; `db::upsert_entries`
/// keys the catalog on `slug`, so the duplicates would collapse into one row
/// with last-write-wins semantics and no trace of the losing file. Roots are
/// scanned in configured order and the sort above is stable, so the kept hit
/// is always the first-configured root's file. Split-GGUF grouping runs
/// before this: each part of a set already has a distinct slug, so a group
/// can never straddle a slug collision here.
fn dedupe_slugs(out: Vec<FoundModel>) -> Vec<FoundModel> {
    let mut kept: HashMap<String, PathBuf> = HashMap::with_capacity(out.len());
    let mut deduped = Vec::with_capacity(out.len());
    for model in out {
        match kept.entry(model.slug.clone()) {
            Entry::Occupied(first) => {
                tracing::warn!(
                    slug = %model.slug,
                    kept = %first.get().display(),
                    dropped = %model.path.display(),
                    "duplicate model slug across roots; keeping the first-configured root's file"
                );
            }
            Entry::Vacant(slot) => {
                slot.insert(model.path.clone());
                deduped.push(model);
            }
        }
    }
    deduped
}

/// Scan all configured roots into the unified model catalog (sorted by slug;
/// see `scan_roots` for walk semantics). Missing roots yield empty results,
/// never an error.
///
/// Complete llama.cpp split-GGUF sets under an LLM root probe as ONE entry
/// whose `components` list every part (`group_split_gguf`); incomplete sets and
/// lone parts stay one entry per file.
#[must_use]
pub fn catalog(roots: &ModelRoots) -> Vec<CatalogEntry> {
    scan_roots(roots).iter().map(CatalogEntry::from).collect()
}

/// Background admission fill: hash+stamp every scanned file that is not
/// already `Verified`, deduping hardlinked blobs by file identity (one
/// hash per inode). Returns how many files this pass newly verified.
/// `Mismatch`-marked files are re-admitted too: a stamp-matching marker
/// resolves without hashing, a stale marker rehashes and reconciles —
/// exactly the old scan-time `admit` semantics, just off the serve path.
#[must_use]
pub fn admit_pending(roots: &ModelRoots) -> usize {
    let mut cache = std::collections::HashMap::new();
    let mut admitted = 0usize;
    for found in scan_roots(roots) {
        let mut paths = vec![found.path];
        paths.extend(found.components.into_iter().map(|c| c.path));
        for path in paths {
            if artifact_meta::checksum_state(&path) == artifact_meta::ChecksumState::Verified {
                continue;
            }
            match artifact_meta::admit_shared(&path, &mut cache) {
                Ok(admission) if admission.state == artifact_meta::ChecksumState::Verified => {
                    admitted += 1;
                }
                Ok(_) => {
                    tracing::warn!(path = %path.display(), "model checksum mismatch at admission");
                }
                Err(err @ artifact_meta::AdmissionError::PublisherDigestMismatch { .. }) => {
                    tracing::warn!(path = %path.display(), %err, "model checksum mismatch at admission");
                }
                Err(err) => {
                    tracing::debug!(path = %path.display(), %err, "model admission sidecar skipped");
                }
            }
        }
    }
    admitted
}

/// Handle one directory entry: push subdirs onto the stack, push model files
/// into `out`. Per-file IO failures never panic the walk: dangling
/// symlinks are listed honestly, other failures skip the entry.
fn visit(
    kind: RootKind,
    root: &Path,
    entry: &std::fs::DirEntry,
    depth: usize,
    stack: &mut Vec<(PathBuf, usize)>,
    out: &mut Vec<FoundModel>,
) {
    if is_dot(&entry.file_name()) {
        return;
    }
    let path = entry.path();
    let Ok(file_type) = entry.file_type() else {
        return;
    };
    // Symlinked dirs count as dirs; dangling links fail `is_dir` below and
    // fall through to the file path, where they are listed (see below).
    if file_type.is_dir() || (file_type.is_symlink() && path.is_dir()) {
        // HF cache internals (`blobs`, `refs` inside a `models--*` repo).
        if is_hf_internal_dir(&path) {
            return;
        }
        if depth < MAX_DEPTH {
            stack.push((path, depth + 1));
        }
        return;
    }
    if depth + 1 > MAX_DEPTH {
        return;
    }
    let Some(rel) = rel_posix(root, &path) else {
        return;
    };
    let ext = ext_of(&path).unwrap_or_default();
    let Some((slug, category)) = classify(kind, &path, &rel, &ext).or_else(|| {
        // Discovery widening: unknown-extension weights are listed when
        // their content sniff matches a known container (renamed or
        // wrong-root files), and dangling symlinks are listed honestly
        // instead of dropped. Everything else stays invisible.
        let dangling = file_type.is_symlink() && !path.exists();
        (dangling || metadata::sniff_format(&path).is_some())
            .then(|| slug_category(kind, &path, &rel))
    }) else {
        return;
    };
    // `bytes` is best-effort: a file vanishing mid-scan reports 0, not an error.
    let bytes = path.metadata().map_or(0, |m| m.len());
    // No admission hashing at scan time: stream-hashing every unstamped
    // weight here blocked startup for hours on large roots. A
    // mismatch-marked sidecar still warns (one tiny sidecar read, no file
    // hash); unstamped files honestly report `Unknown` until the server's
    // background admission fill (`admit_pending`, spawned after listen)
    // hashes and stamps them. The entry is surfaced either way so the
    // server inference paths can refuse marked mismatches.
    if artifact_meta::checksum_state(&path) == artifact_meta::ChecksumState::Mismatch {
        tracing::warn!(path = %path.display(), "model checksum mismatch at admission");
    }
    out.push(FoundModel {
        root: kind,
        category,
        path,
        slug,
        bytes,
        components: Vec::new(),
    });
}

fn scan_one(
    root: &Path,
    kind: RootKind,
    visited: &mut HashSet<(RootKind, PathBuf)>,
    out: &mut Vec<FoundModel>,
) {
    if !root.is_dir() {
        return;
    }
    // Stack of (dir, depth); root itself is depth 0, its entries depth 1.
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = stack.pop() {
        // Symlink-cycle guard: skip dirs already visited by canonical path
        // under the same root kind.
        let canon = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if !visited.insert((kind, canon)) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            visit(kind, root, &entry, depth, &mut stack, out);
        }
    }
}

pub mod artifact_meta;

#[cfg(test)]
mod landscape_tests;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
