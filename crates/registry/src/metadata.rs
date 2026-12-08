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
}

impl GgufMetadata {
    /// Canonical llama.cpp weight quant label from `general.file_type`.
    /// `None` for absent keys or numbers outside the known llama.cpp file
    /// types — never a guess from the file name.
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
            19 => Some("Q8_K"),
            _ => None,
        }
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
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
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

/// Probe one weight file header plus the optional classifier tensor-name view:
/// probed metadata and (safetensors only) names from the same header read.
/// One header read serves both so catalog builds never parse a header twice;
/// non-image roots skip the tensor-name allocations.
pub(crate) fn probe_with_tensors(
    path: &Path,
    ext: &str,
    with_tensors: bool,
) -> (Option<ModelFileMetadata>, Vec<String>) {
    match ext {
        "gguf" => (probe_gguf(path).map(ModelFileMetadata::Gguf), Vec::new()),
        "safetensors" => match read_safetensors_header(path) {
            Some(header) => {
                let (metadata, tensors) = summarize_safetensors(&header, with_tensors);
                (Some(ModelFileMetadata::Safetensors(metadata)), tensors)
            }
            None => (None, Vec::new()),
        },
        _ => (None, Vec::new()),
    }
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
/// Prologue failures yield `None`; walk failures keep what was read.
fn probe_gguf(path: &Path) -> Option<GgufMetadata> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    if magic != GGUF_MAGIC {
        return None;
    }
    let version = read_u32(&mut file)?;
    if version == 0 || version > GGUF_MAX_VERSION {
        return None;
    }
    let tensor_count = read_u64(&mut file)?;
    let kv_total = read_u64(&mut file)?;
    // Capping the walk, or any value that ends it early, leaves the cursor
    // short of the tensor infos, which are then not read.
    let mut tensor_infos_reachable = kv_total <= GGUF_MAX_KVS;
    let mut name: Option<String> = None;
    let mut architecture: Option<String> = None;
    let mut general_type: Option<String> = None;
    let mut file_type: Option<u64> = None;
    let mut quantization_version: Option<u64> = None;
    let mut arch = ArchMetadata::default();
    let mut geometry = Geometry::default();
    // `<arch>.context_length` candidates: the architecture key usually
    // precedes its arch-specific keys, but the pairing is only decided after
    // the walk, so collect (prefix, value) and resolve below.
    let mut context_lengths: Vec<(String, u64)> = Vec::new();
    for _ in 0..kv_total.min(GGUF_MAX_KVS) {
        let Some(key) = read_gguf_string(&mut file) else {
            tensor_infos_reachable = false;
            break;
        };
        let Some(value_type) = read_u32(&mut file) else {
            tensor_infos_reachable = false;
            break;
        };
        if let Some(captured) = arch.take(architecture.as_deref(), &key, value_type, &mut file) {
            if !captured {
                tensor_infos_reachable = false;
                break;
            }
            continue;
        }
        if let Some(captured) = geometry.take(architecture.as_deref(), &key, value_type, &mut file)
        {
            if !captured {
                tensor_infos_reachable = false;
                break;
            }
            continue;
        }
        if let Some(prefix) = key
            .strip_suffix(".context_length")
            .filter(|_| context_lengths.len() < 8)
        {
            // GGUF integers are unsigned 32- or 64-bit in practice.
            let value = match value_type {
                4 => read_u32(&mut file).map(u64::from),
                10 => read_u64(&mut file),
                _ => None,
            };
            match value {
                Some(value) => context_lengths.push((prefix.to_owned(), value)),
                None => {
                    tensor_infos_reachable = false;
                    break;
                }
            }
            continue;
        }
        let wanted = match key.as_str() {
            "general.name" if name.is_none() => Some(&mut name),
            "general.architecture" if architecture.is_none() => Some(&mut architecture),
            "general.type" if general_type.is_none() => Some(&mut general_type),
            _ => None,
        };
        let wanted_int = match key.as_str() {
            "general.file_type" if file_type.is_none() => Some(&mut file_type),
            "general.quantization_version" if quantization_version.is_none() => {
                Some(&mut quantization_version)
            }
            _ => None,
        };
        if let Some(slot) = wanted_int {
            let value = match value_type {
                4 => read_u32(&mut file).map(u64::from),
                10 => read_u64(&mut file),
                _ => None,
            };
            match value {
                Some(value) => *slot = Some(value),
                None => {
                    tensor_infos_reachable = false;
                    break;
                }
            }
        } else if value_type == 8 {
            if let Some(slot) = wanted {
                match read_gguf_string(&mut file) {
                    Some(value) => *slot = Some(value),
                    None => {
                        tensor_infos_reachable = false;
                        break;
                    }
                }
            } else if skip_gguf_value(&mut file, 8, 0).is_none() {
                tensor_infos_reachable = false;
                break;
            }
        } else if skip_gguf_value(&mut file, value_type, 0).is_none() {
            tensor_infos_reachable = false;
            break;
        }
    }
    // Pair the captured candidates with the architecture: prefer the exact
    // `<arch>` prefix; without an architecture, a single candidate is still
    // unambiguous while several are not (they stay unused rather than
    // guessing).
    let context_length = resolve_context_length(architecture.as_deref(), &context_lengths);
    let arch = ArchMetadata {
        first_tensor_block: tensor_infos_reachable
            .then(|| arch::first_tensor_block(&mut file, tensor_count))
            .flatten(),
        ..arch
    };
    Some(GgufMetadata {
        version,
        tensor_count,
        name,
        architecture,
        context_length,
        general_type,
        file_type,
        quantization_version: quantization_version.and_then(|value| u32::try_from(value).ok()),
        arch: (arch != ArchMetadata::default()).then_some(arch),
        geometry: (geometry != Geometry::default()).then_some(geometry),
    })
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
