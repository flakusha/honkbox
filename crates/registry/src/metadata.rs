// size-allow: 730 - probe parsers + sniff + quant transcription in one module
//! Weight-file header probing for catalog metadata (feature-survey NEW-6).
//!
//! GGUF: magic + version + tensor count, plus the `general.name` /
//! `general.architecture` / `general.type` KV strings and the training
//! context length (`<arch>.context_length`) when cheap. Safetensors: the 8-byte
//! length prefix + JSON header tensor count / dtype summary.
//!
//! Every parser is deliberately lenient: absent, invalid, or oversized
//! headers yield `None` (or a partially-filled summary once the prologue
//! parsed) — probing never fails a scan.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[path = "metadata/arch.rs"]
pub mod arch;
#[path = "metadata/geometry.rs"]
mod geometry;

pub use arch::ArchMetadata;
pub use geometry::Geometry;

/// GGUF header summary.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct GgufMetadata {
    /// GGUF spec version (1–3 today).
    pub version: u32,
    /// Tensor count declared in the header.
    pub tensor_count: u64,
    /// `general.name` KV string, when present and readable.
    pub name: Option<String>,
    /// `general.architecture` KV string, when present and readable.
    pub architecture: Option<String>,
    /// Training context length (`<arch>.context_length` KV); `None` when the
    /// header omits it or its architecture prefix is ambiguous.
    pub context_length: Option<u64>,
    /// `general.type` KV string, when present and readable (e.g.
    /// `lora-adapter` for `llama.cpp` `LoRA` adapters — the classifier
    /// reads this, never the file name). `None` (not `"null"`) when the header
    /// omits it, so previously probed files serialize byte-identically.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub general_type: Option<String>,
    /// `general.file_type` KV (llama.cpp weight quant number); `None` when
    /// absent or unreadable. Older GGUFs predate this key, so it is never
    /// required and is omitted from serialization when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_type: Option<u64>,
    /// `general.quantization_version` KV; `None` when absent, with the same
    /// byte-identical omission rule as `file_type`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quantization_version: Option<u32>,
    /// `<arch>.*` block facts and the first tensor block — what tells an MTP
    /// sidecar from a chat model. `None` when nothing was captured (no
    /// architecture, or only keys this probe ignores), so such headers
    /// serialize as before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<ArchMetadata>,
    /// `<arch>.*` attention geometry (KV heads and dimensions) used by
    /// KV-cache guidance. Absent when no scalar geometry key was captured,
    /// so existing headers serialize without a new field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry: Option<Geometry>,
    /// Distinct ggml tensor type ids from a complete tensor-info walk
    /// (probe-only, never serialized): the ash quant leg judges these, not
    /// the nominal `file_type` label. Empty = walk incomplete or unknown.
    #[serde(skip)]
    pub tensor_dtypes: Vec<u32>,
}

impl GgufMetadata {
    /// Canonical llama.cpp weight quant label from `general.file_type`,
    /// transcribed from the vendored `enum llama_ftype` (`llama.h`, pin
    /// 0.12.0; `ggml.h`'s `GGML_FTYPE_*` numbering differs from 11 on).
    /// `None` for absent keys, removed numbers (4-6, 33-35), or numbers
    /// beyond the vendored enum — never a guess from the file name.
    #[must_use]
    pub fn quant_label(&self) -> Option<&'static str> {
        match self.file_type? {
            0 => Some("F32"),
            1 => Some("F16"),
            2 => Some("Q4_0"),
            3 => Some("Q4_1"),
            7 => Some("Q8_0"),
            8 => Some("Q5_0"),
            9 => Some("Q5_1"),
            10 => Some("Q2_K"),
            11 => Some("Q3_K_S"),
            12 => Some("Q3_K_M"),
            13 => Some("Q3_K_L"),
            14 => Some("Q4_K_S"),
            15 => Some("Q4_K_M"),
            16 => Some("Q5_K_S"),
            17 => Some("Q5_K_M"),
            18 => Some("Q6_K"),
            19 => Some("IQ2_XXS"),
            20 => Some("IQ2_XS"),
            21 => Some("Q2_K_S"),
            22 => Some("IQ3_XS"),
            23 => Some("IQ3_XXS"),
            24 => Some("IQ1_S"),
            25 => Some("IQ4_NL"),
            26 => Some("IQ3_S"),
            27 => Some("IQ3_M"),
            28 => Some("IQ2_S"),
            29 => Some("IQ2_M"),
            30 => Some("IQ4_XS"),
            31 => Some("IQ1_M"),
            32 => Some("BF16"),
            36 => Some("TQ1_0"),
            37 => Some("TQ2_0"),
            38 => Some("MXFP4_MOE"),
            39 => Some("NVFP4"),
            40 => Some("Q1_0"),
            41 => Some("Q2_0"),
            42 => Some("F8_E4M3"),
            _ => None,
        }
    }

    /// `true` when `general.architecture` is one of the known embedding-model
    /// arches ([`EMBEDDING_ARCHES`]): a header-first signal that this GGUF is
    /// an embedding (dense-vector) model, never chat weights. `false` when the
    /// header omits the architecture or names anything else.
    #[must_use]
    pub fn is_embedding_arch(&self) -> bool {
        self.architecture
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .is_some_and(|arch| EMBEDDING_ARCHES.contains(&arch.as_str()))
    }
}

/// Probe the GGUF quant identity from a model path with one header read.
/// `None` for non-GGUF paths, absent `general.file_type`, or unknown numbers.
#[must_use]
pub fn probe_quant_label(path: &Path) -> Option<&str> {
    probe_gguf(path)?.quant_label()
}

/// Tensor count recorded in a GGUF header (`TASK-split-gguf-group-merge`: the
/// merged file re-probes with the union tensor count). `None` for non-GGUF
/// paths or unreadable headers.
#[must_use]
pub fn probe_tensor_count(path: &Path) -> Option<u64> {
    probe_gguf(path).map(|meta| meta.tensor_count)
}

/// Probe one weight file's container header (GGUF or safetensors) from its
/// own extension, without the classifier's tensor-name view. `None` for other
/// containers and for absent or invalid headers: the catalog probe's own
/// leniency, for callers that only record what the header says.
#[must_use]
pub fn probe_model_file(path: &Path) -> Option<ModelFileMetadata> {
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map_or_default(str::to_ascii_lowercase);
    probe_with_tensors(path, &ext, false).0
}

/// Safetensors header summary.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SafetensorsMetadata {
    /// Tensor entries in the JSON header (`__metadata__` excluded).
    pub tensor_count: u64,
    /// Unique dtype names, sorted (`F32`, `F16`, `BF16`, …).
    pub dtypes: Vec<String>,
    /// Per-dtype tensor counts, sorted by dtype — derived from the header,
    /// never from the file name.
    pub dtype_counts: Vec<(String, u64)>,
    /// Base-model tag from the safetensors `__metadata__` header, normalized
    /// to `sd15`/`sdxl`/`sd3` when recognized; raw text when unknown.
    pub base_model: Option<String>,
    /// Raw `general.name` identity value, preserved verbatim.
    pub identity_name: Option<String>,
    /// Raw `model_name` identity value, preserved verbatim.
    pub identity_model_name: Option<String>,
    /// Raw `model_id` identity value, preserved verbatim.
    pub identity_model_id: Option<String>,
    /// Every present raw identity key/value pair, sorted by key.
    pub raw_identity: Vec<(String, String)>,
}

/// Header-derived metadata for one weight file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "format", rename_all = "snake_case")]
pub enum ModelFileMetadata {
    /// `.gguf`: llama.cpp container header.
    Gguf(GgufMetadata),
    /// `.safetensors`: `HuggingFace` container header.
    Safetensors(SafetensorsMetadata),
}

/// GGUF `general.architecture` values that identify embedding (dense-vector)
/// models: exact match on the lowercased, trimmed arch id. These arches are
/// encoder-only embedding/reranker families in llama.cpp — a `bert`-family
/// GGUF is never chat weights. Deliberately short and exact: a filename
/// fallback exists for header-less files, but an unlisted arch (e.g. a chat
/// fine-tune of an embedding family) must stay undetected — false positives
/// are worse than false negatives.
const EMBEDDING_ARCHES: &[&str] = &["bert", "nomic-bert", "jina-bert-v2", "gemma-embedding"];

/// How much of a weight file's header the one probe pass could read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProbeState {
    /// Header read completely: every metadata KV walked.
    Ok,
    /// Container recognized but the KV walk stopped early (truncated or
    /// malformed value, or the KV cap): what was read is kept.
    Partial,
    /// Probeable extension but no usable header: unreadable file, bad magic,
    /// unsupported version, or a truncated prologue.
    Failed,
    /// Not a container this probe understands (e.g. `.onnx`, `.bin`).
    UnsupportedContainer,
}

/// Where a canonical family id came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilySource {
    /// GGUF `general.architecture`.
    Header,
    /// Safetensors tensor names.
    TensorKeys,
    /// Safetensors tensor shapes.
    TensorShapes,
    /// Safetensors `__metadata__` base-model tag.
    MetadataTag,
    /// File name (untrusted; never used for the data field).
    Filename,
}

/// Where a quant label came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantSource {
    /// GGUF `general.file_type` (nominal).
    FileType,
    /// Dominant safetensors tensor dtype.
    Dtypes,
    /// File-name suffix (untrusted; only when the header has no `file_type`).
    NameSuffix,
}

/// Deterministic detection summary derived from the existing one-probe pass:
/// every field is verbatim header truth or an honest `None`, never a guess.
/// Carried on [`crate::CatalogEntry`] beside the modality kind.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Detection {
    /// `"gguf"`, `"safetensors"`, or `"other"`: the container the probe
    /// attempted (from extension or content sniff), even when it failed.
    pub format: &'static str,
    /// Verbatim architecture string (GGUF `general.architecture`, or the
    /// safetensors base-model tag); never normalized away.
    pub arch_raw: Option<String>,
    /// Canonical lowercase family id; `None` = unknown honestly.
    pub family_id: Option<&'static str>,
    /// Evidence that produced `family_id`.
    pub family_source: Option<FamilySource>,
    /// Nominal quant label (GGUF `file_type` transcription, or dominant
    /// safetensors dtype); a label, never loadability proof.
    pub quant_label: Option<String>,
    /// Evidence that produced `quant_label`.
    pub quant_source: Option<QuantSource>,
    /// Distinct tensor dtype names (safetensors today; GGUF numeric ids stay
    /// on [`GgufMetadata::tensor_dtypes`] for the ash quant leg).
    pub tensor_dtypes: Vec<String>,
    /// How much of the header this probe read.
    pub probe_state: ProbeState,
    /// `<arch>.block_count`, when present.
    pub block_count: Option<u32>,
    /// `<arch>.context_length`, when present.
    pub context_length: Option<u64>,
    /// Parameter count in billions, only when honestly derivable from the
    /// header. No formula today (vocab/embedding keys are not captured), so
    /// it stays `None` rather than being estimated from bytes.
    pub params_b: Option<f64>,
}

impl Detection {
    /// Derive the detection summary from one probe result. `format` is the
    /// container the probe attempted (extension or sniff hit), so a failed
    /// header still reports what was tried.
    #[must_use]
    pub fn from_probe(
        metadata: Option<&ModelFileMetadata>,
        probe_state: ProbeState,
        format: &'static str,
    ) -> Self {
        let family_id = metadata.and_then(ModelFileMetadata::family_id);
        let family_source = family_id.and(match metadata {
            Some(ModelFileMetadata::Gguf(_)) => Some(FamilySource::Header),
            Some(ModelFileMetadata::Safetensors(_)) => Some(FamilySource::MetadataTag),
            None => None,
        });
        let quant_label = metadata.and_then(ModelFileMetadata::quant_label);
        let quant_source = quant_label.as_ref().and_then(|_| match metadata {
            Some(ModelFileMetadata::Gguf(gguf)) if gguf.file_type.is_some() => {
                Some(QuantSource::FileType)
            }
            Some(ModelFileMetadata::Safetensors(_)) => Some(QuantSource::Dtypes),
            _ => None,
        });
        let tensor_dtypes = match metadata {
            Some(ModelFileMetadata::Safetensors(st)) => st.dtypes.clone(),
            _ => Vec::new(),
        };
        let (block_count, context_length) = match metadata {
            Some(ModelFileMetadata::Gguf(gguf)) => (
                gguf.arch.as_ref().and_then(|arch| arch.block_count),
                gguf.context_length,
            ),
            _ => (None, None),
        };
        Self {
            format,
            arch_raw: metadata
                .and_then(ModelFileMetadata::arch_raw)
                .map(str::to_owned),
            family_id,
            family_source,
            quant_label,
            quant_source,
            tensor_dtypes,
            probe_state,
            block_count,
            context_length,
            params_b: None,
        }
    }
}

/// Canonical architecture family id for a raw `general.architecture`
/// string: lowercase + trim, then exact match against the known table
/// (Appendix B of the discovery plan). Unlisted values (e.g. a future
/// `mistral5`) yield `None`; the raw string stays available via
/// [`ModelFileMetadata::arch_raw`] and is never normalized away.
/// No fuzzy or prefix matching: `qwen35moe` must never collapse into
/// `qwen35`, and `granitehybrid` is not `granite`.
#[must_use]
pub fn canonical_family_id(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase();
    let id = match key.as_str() {
        "llama" => "llama",
        "llama4" => "llama4",
        "qwen" => "qwen",
        "qwen2" => "qwen2",
        "qwen2moe" => "qwen2moe",
        "qwen2vl" => "qwen2vl",
        "qwen3" => "qwen3",
        "qwen3moe" => "qwen3moe",
        "qwen3next" => "qwen3next",
        "qwen3vl" => "qwen3vl",
        "qwen35" => "qwen35",
        "qwen35moe" => "qwen35moe",
        "qwen4exp" => "qwen4exp",
        "gemma3" => "gemma3",
        "gemma4" => "gemma4",
        "mistral3" => "mistral3",
        "mistral4" => "mistral4",
        "granite" => "granite",
        "lfm2" => "lfm2",
        "lfm2moe" => "lfm2moe",
        "lfm3" => "lfm3",
        // Vendor `llama-arch.cpp` spells two of these `muse-glimmer` /
        // `inkling2-loop`; accept all spellings, canonical ids match the
        // Ash dispatch architectures (`muse_glimmer`, `inkling2_loop`).
        "muse_glimmer" | "muse-glimmer" => "muse_glimmer",
        "inkling2" => "inkling2",
        "inkling2-loop" | "inkling2_loop" => "inkling2_loop",
        "nemochonk" => "nemochonk",
        "deepseek2" => "deepseek2",
        "phi3" => "phi3",
        "bert" => "bert",
        "nomic-bert" => "nomic-bert",
        "gemma-embedding" => "gemma-embedding",
        _ => return None,
    };
    Some(id)
}

impl ModelFileMetadata {
    /// Verbatim architecture string from the header, when present:
    /// GGUF `general.architecture`, or the safetensors base-model tag.
    /// Never normalized away.
    #[must_use]
    pub fn arch_raw(&self) -> Option<&str> {
        match self {
            Self::Gguf(gguf) => gguf.architecture.as_deref(),
            Self::Safetensors(st) => st.base_model.as_deref(),
        }
    }

    /// Canonical family id (see [`canonical_family_id`]); `None` =
    /// unknown honestly (no arch in header, or an unlisted raw value).
    /// Safetensors families are the `__metadata__` base-model tag only
    /// (`sd15`/`sdxl`/`sd3` as normalized at probe time); shape-based
    /// inference is a later slice.
    #[must_use]
    pub fn family_id(&self) -> Option<&'static str> {
        match self {
            Self::Gguf(gguf) => gguf.architecture.as_deref().and_then(canonical_family_id),
            Self::Safetensors(st) => match st.base_model.as_deref() {
                Some("sd15") => Some("sd15"),
                Some("sdxl") => Some("sdxl"),
                Some("sd3") => Some("sd3"),
                _ => None,
            },
        }
    }

    /// Display quant label: the nominal GGUF label from
    /// `general.file_type` (never guessed from the file name;
    /// numbers outside the vendored `llama_ftype` enum stay `None`), or
    /// for safetensors the dominant tensor dtype (`None` on a tie or
    /// an empty header). Presence is a label, not loadability proof.
    #[must_use]
    pub fn quant_label(&self) -> Option<String> {
        match self {
            Self::Gguf(gguf) => gguf.quant_label().map(str::to_owned),
            Self::Safetensors(st) => {
                let mut best: Option<(&str, u64)> = None;
                let mut tied = false;
                for (dtype, count) in &st.dtype_counts {
                    match best {
                        Some((_, best_count)) if *count == best_count => tied = true,
                        Some((_, best_count)) if *count < best_count => {}
                        _ => {
                            best = Some((dtype.as_str(), *count));
                            tied = false;
                        }
                    }
                }
                if tied {
                    None
                } else {
                    best.map(|(dtype, _)| dtype.to_owned())
                }
            }
        }
    }
}

/// Probe one weight file header plus the optional classifier tensor-name view:
/// probed metadata and (safetensors only) names from the same header read.
/// One header read serves both so catalog builds never parse a header twice;
/// non-image roots skip the tensor-name allocations. The third value is how
/// complete the header read was (see [`ProbeState`]).
pub(crate) fn probe_with_tensors(
    path: &Path,
    ext: &str,
    with_tensors: bool,
) -> (Option<ModelFileMetadata>, Vec<String>, ProbeState) {
    match ext {
        "gguf" => {
            let (metadata, state) = probe_gguf_state(path);
            (metadata.map(ModelFileMetadata::Gguf), Vec::new(), state)
        }
        "safetensors" => match read_safetensors_header(path) {
            Some(header) => {
                let (metadata, tensors) = summarize_safetensors(&header, with_tensors);
                (
                    Some(ModelFileMetadata::Safetensors(metadata)),
                    tensors,
                    ProbeState::Ok,
                )
            }
            None => (None, Vec::new(), ProbeState::Failed),
        },
        _ => (None, Vec::new(), ProbeState::UnsupportedContainer),
    }
}

/// Cheap content sniff for a file whose extension honkbox does not trust:
/// GGUF magic, or a sane safetensors length prefix followed by `{`.
/// Bounded (at most 9 bytes) and never fails a scan: any IO error is `None`.
#[must_use]
pub(crate) fn sniff_format(path: &Path) -> Option<&'static str> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).ok()?;
    if prefix[..4] == GGUF_MAGIC {
        return Some("gguf");
    }
    let header_len = u64::from_le_bytes(prefix);
    if !(1..=SAFETENSORS_MAX_HEADER).contains(&header_len) {
        return None;
    }
    let mut first = [0u8; 1];
    file.read_exact(&mut first).ok()?;
    (first == *b"{").then_some("safetensors")
}

/// GGUF magic (`GGUF`).
const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Highest GGUF spec version recognized (3 today).
const GGUF_MAX_VERSION: u32 = 3;
/// KV-entry scan cap: bail out of the walk rather than scan a huge file.
const GGUF_MAX_KVS: u64 = 4096;
/// Strings longer than this are never buffered (keys and the `general.*`
/// values are short); oversized string values are skipped instead.
const GGUF_MAX_STRING: u64 = 64 * 1024;
/// Array element-count cap (tokenizer arrays are big; we skip, not read).
const GGUF_MAX_ARRAY_ELEMS: u64 = 1 << 24;
/// Safetensors header-size cap: larger prefixes are treated as invalid.
const SAFETENSORS_MAX_HEADER: u64 = 16 * 1024 * 1024;

fn read_u32(file: &mut std::fs::File) -> Option<u32> {
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn read_u64(file: &mut std::fs::File) -> Option<u64> {
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

/// Seek forward over `bytes` without reading them.
fn skip_bytes(file: &mut std::fs::File, bytes: u64) -> Option<()> {
    let offset = i64::try_from(bytes).ok()?;
    file.seek(SeekFrom::Current(offset)).ok().map(|_| ())
}

/// Fixed byte width of a scalar GGUF value type (the `gguf_type` numbering).
fn gguf_scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1), // u8 / i8 / bool
        2 | 3 => Some(2),     // u16 / i16
        4..=6 => Some(4),     // u32 / i32 / f32
        10..=12 => Some(8),   // u64 / i64 / f64
        _ => None,            // string (8) / array (9) / unknown
    }
}

/// Read one GGUF string (u64 length + bytes); over-long strings fail.
fn read_gguf_string(file: &mut std::fs::File) -> Option<String> {
    let len = read_u64(file)?;
    if len > GGUF_MAX_STRING {
        return None;
    }
    let mut buf = vec![0u8; usize::try_from(len).ok()?];
    file.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

/// Skip one GGUF value of `value_type` (recursing into arrays, depth-capped).
fn skip_gguf_value(file: &mut std::fs::File, value_type: u32, depth: u8) -> Option<()> {
    if let Some(size) = gguf_scalar_size(value_type) {
        return skip_bytes(file, size);
    }
    match value_type {
        8 => {
            let len = read_u64(file)?;
            skip_bytes(file, len)
        }
        9 if depth < 4 => {
            let elem_type = read_u32(file)?;
            let count = read_u64(file)?;
            if count > GGUF_MAX_ARRAY_ELEMS {
                return None;
            }
            if let Some(size) = gguf_scalar_size(elem_type) {
                skip_bytes(file, size.checked_mul(count)?)
            } else {
                for _ in 0..count {
                    skip_gguf_value(file, elem_type, depth + 1)?;
                }
                Some(())
            }
        }
        _ => None,
    }
}

/// Parse the GGUF prologue and walk metadata KVs until the wanted values are
/// captured, the KV cap is hit, or the walk breaks on malformed data.
/// Returns what was read plus how complete the read was: prologue failures
/// are `Failed`, an early walk stop is `Partial`, a full walk is `Ok`.
fn probe_gguf_state(path: &Path) -> (Option<GgufMetadata>, ProbeState) {
    let Some(mut file) = std::fs::File::open(path).ok() else {
        return (None, ProbeState::Failed);
    };
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_err() || magic != GGUF_MAGIC {
        return (None, ProbeState::Failed);
    }
    let Some(version) = read_u32(&mut file) else {
        return (None, ProbeState::Failed);
    };
    if version == 0 || version > GGUF_MAX_VERSION {
        return (None, ProbeState::Failed);
    }
    let (Some(tensor_count), Some(kv_total)) = (read_u64(&mut file), read_u64(&mut file)) else {
        return (None, ProbeState::Failed);
    };
    let mut arch = ArchMetadata::default();
    let mut geometry = Geometry::default();
    let kvs = read_gguf_kvs(&mut file, kv_total, &mut arch, &mut geometry);
    let context_length = resolve_context_length(kvs.architecture.as_deref(), &kvs.context_lengths);
    let (first_block, tensor_dtypes) = if kvs.tensor_infos_reachable {
        arch::walk_tensor_infos(&mut file, tensor_count)
    } else {
        (None, Vec::new())
    };
    let arch = ArchMetadata {
        first_tensor_block: first_block,
        ..arch
    };
    // A capped or broken KV walk leaves the cursor short of the tensor infos:
    // the header is partially read, and what was captured stays.
    let state = if kvs.tensor_infos_reachable {
        ProbeState::Ok
    } else {
        ProbeState::Partial
    };
    let metadata = GgufMetadata {
        version,
        tensor_count,
        name: kvs.name,
        architecture: kvs.architecture,
        context_length,
        general_type: kvs.general_type,
        file_type: kvs.file_type,
        quantization_version: kvs.quantization_version.and_then(|v| u32::try_from(v).ok()),
        arch: (arch != ArchMetadata::default()).then_some(arch),
        geometry: (geometry != Geometry::default()).then_some(geometry),
        tensor_dtypes,
    };
    (Some(metadata), state)
}

/// Header summary only (probe state dropped): callers that just want the
/// truth from one read.
fn probe_gguf(path: &Path) -> Option<GgufMetadata> {
    probe_gguf_state(path).0
}

#[derive(Default)]
struct GgufKvs {
    name: Option<String>,
    architecture: Option<String>,
    general_type: Option<String>,
    file_type: Option<u64>,
    quantization_version: Option<u64>,
    context_lengths: Vec<(String, u64)>,
    // Capping the walk, or any value that ends it early, leaves the cursor
    // short of the tensor infos, which are then not read.
    tensor_infos_reachable: bool,
}

fn read_gguf_uint(file: &mut std::fs::File, value_type: u32) -> Option<u64> {
    match value_type {
        4 => read_u32(file).map(u64::from),
        10 => read_u64(file),
        _ => None,
    }
}

fn read_gguf_kvs(
    file: &mut std::fs::File,
    kv_total: u64,
    arch: &mut ArchMetadata,
    geometry: &mut Geometry,
) -> GgufKvs {
    let mut out = GgufKvs {
        tensor_infos_reachable: kv_total <= GGUF_MAX_KVS,
        ..GgufKvs::default()
    };
    for _ in 0..kv_total.min(GGUF_MAX_KVS) {
        let Some(key) = read_gguf_string(file) else {
            out.tensor_infos_reachable = false;
            break;
        };
        let Some(value_type) = read_u32(file) else {
            out.tensor_infos_reachable = false;
            break;
        };
        if let Some(captured) = arch.take(out.architecture.as_deref(), &key, value_type, file) {
            if !captured {
                out.tensor_infos_reachable = false;
                break;
            }
            continue;
        }
        if let Some(captured) = geometry.take(out.architecture.as_deref(), &key, value_type, file) {
            if !captured {
                out.tensor_infos_reachable = false;
                break;
            }
            continue;
        }
        if let Some(prefix) = key
            .strip_suffix(".context_length")
            .filter(|_| out.context_lengths.len() < 8)
        {
            if let Some(value) = read_gguf_uint(file, value_type) {
                out.context_lengths.push((prefix.to_owned(), value));
            } else {
                out.tensor_infos_reachable = false;
                break;
            }
            continue;
        }
        let wanted = match key.as_str() {
            "general.name" if out.name.is_none() => Some(&mut out.name),
            "general.architecture" if out.architecture.is_none() => Some(&mut out.architecture),
            "general.type" if out.general_type.is_none() => Some(&mut out.general_type),
            _ => None,
        };
        let wanted_int = match key.as_str() {
            "general.file_type" if out.file_type.is_none() => Some(&mut out.file_type),
            "general.quantization_version" if out.quantization_version.is_none() => {
                Some(&mut out.quantization_version)
            }
            _ => None,
        };
        if let Some(slot) = wanted_int {
            if let Some(value) = read_gguf_uint(file, value_type) {
                *slot = Some(value);
            } else {
                out.tensor_infos_reachable = false;
                break;
            }
        } else if value_type == 8 {
            if let Some(slot) = wanted {
                if let Some(value) = read_gguf_string(file) {
                    *slot = Some(value);
                } else {
                    out.tensor_infos_reachable = false;
                    break;
                }
            } else if skip_gguf_value(file, 8, 0).is_none() {
                out.tensor_infos_reachable = false;
                break;
            }
        } else if skip_gguf_value(file, value_type, 0).is_none() {
            out.tensor_infos_reachable = false;
            break;
        }
    }
    out
}

/// Pick the training context length from the captured `<prefix>.context_length`
/// candidates: the entry whose prefix matches `architecture` exactly, or the
/// sole candidate when the header named no architecture. Several candidates
/// without an architecture stay unused rather than guessed.
fn resolve_context_length(architecture: Option<&str>, candidates: &[(String, u64)]) -> Option<u64> {
    match architecture {
        Some(arch) => candidates
            .iter()
            .find(|(prefix, _)| prefix == arch)
            .map(|(_, value)| *value),
        None => {
            if candidates.len() == 1 {
                Some(candidates[0].1)
            } else {
                None
            }
        }
    }
}

/// Read the 8-byte length prefix + JSON header. Malformed prefixes,
/// oversized headers, or non-JSON headers are `None`.
fn read_safetensors_header(path: &Path) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut len_bytes = [0u8; 8];
    file.read_exact(&mut len_bytes).ok()?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > SAFETENSORS_MAX_HEADER {
        return None;
    }
    let mut header_json = vec![0u8; usize::try_from(header_len).ok()?];
    file.read_exact(&mut header_json).ok()?;
    match serde_json::from_slice::<serde_json::Value>(&header_json) {
        Ok(serde_json::Value::Object(header)) => Some(header),
        _ => None,
    }
}

/// Summarize a parsed safetensors header: the tensor count / dtype summary
/// plus the names the tensor-name cascade classifies on. Entries without a
/// `dtype` are skipped by both, so the probe and classifier agree on what
/// counts as a tensor.
fn summarize_safetensors(
    header: &serde_json::Map<String, serde_json::Value>,
    with_tensors: bool,
) -> (SafetensorsMetadata, Vec<String>) {
    let mut tensor_count = 0u64;
    let mut dtype_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensors: Vec<String> = Vec::new();
    for (key, entry) in header {
        if key == "__metadata__" {
            continue;
        }
        let Some(dtype) = entry.get("dtype").and_then(serde_json::Value::as_str) else {
            continue;
        };
        tensor_count += 1;
        *dtype_counts.entry(dtype.to_owned()).or_insert(0) += 1;
        if with_tensors {
            tensors.push(key.clone());
        }
    }
    let dtypes: Vec<String> = dtype_counts.keys().cloned().collect();
    let dtype_counts: Vec<(String, u64)> = dtype_counts.into_iter().collect();
    let meta = header
        .get("__metadata__")
        .and_then(serde_json::Value::as_object);
    let base_model = meta.and_then(|meta| {
        [
            "ss_base_model",
            "base_model",
            "ss_base_model_version",
            "modelspec.base_model",
        ]
        .into_iter()
        .find_map(|key| {
            meta.get(key)
                .and_then(serde_json::Value::as_str)
                .and_then(normalize_base_model)
        })
    });
    let identity = |key: &str| -> Option<String> {
        meta.and_then(|meta| meta.get(key))
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(str::to_owned)
    };
    let identity_name = identity("general.name");
    let identity_model_name = identity("model_name");
    let identity_model_id = identity("model_id");
    // Raw identity pairs, emitted in key order (`general.name` < `model_id`
    // < `model_name`).
    let raw_identity: Vec<(String, String)> = [
        ("general.name", identity_name.as_deref()),
        ("model_id", identity_model_id.as_deref()),
        ("model_name", identity_model_name.as_deref()),
    ]
    .into_iter()
    .filter_map(|(key, value)| value.map(|value| (key.to_owned(), value.to_owned())))
    .collect();
    (
        SafetensorsMetadata {
            tensor_count,
            dtypes,
            dtype_counts,
            base_model,
            identity_name,
            identity_model_name,
            identity_model_id,
            raw_identity,
        },
        tensors,
    )
}

/// Canonicalize the common ComfyUI/diffusers base-model spellings. Unknown
/// text is preserved so the wire surface can warn instead of silently pass.
fn normalize_base_model(raw: &str) -> Option<String> {
    let value = raw.trim();
    if value.is_empty() {
        return None;
    }
    let lower = value.to_ascii_lowercase();
    let known = if lower.contains("sdxl") || lower.contains("sd_xl") || lower.contains("sd-xl") {
        Some("sdxl")
    } else if lower.contains("sd3") || lower.contains("sd 3") {
        Some("sd3")
    } else if lower.contains("1.5") || lower.contains("v1-5") || lower.contains("v1_5") {
        Some("sd15")
    } else {
        None
    };
    Some(known.unwrap_or(value).to_owned())
}

#[cfg(test)]
#[path = "metadata/tests.rs"]
mod tests;
