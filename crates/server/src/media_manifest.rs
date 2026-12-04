//! Deterministic `honkbox.media-manifest/1` bundle manifest and streaming
//! audio master persistence (FEAT-media-master-and-derived-artifacts).
//!
//! Every published manifest is written atomically AFTER all referenced files
//! exist on disk and omits volatile per-run state (ULIDs, wall clocks, elapsed
//! times, host paths, tokens, and raw data-URI payloads).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::write_atomic;

/// Schema identifier pinned on every `manifest.json` written by this module.
pub const MEDIA_MANIFEST_SCHEMA: &str = "honkbox.media-manifest/1";

/// Maximum top-level artifact entries admitted into one bundle manifest
/// (matches `job_content::MAX_ZIP_ENTRIES`).
pub const MAX_BUNDLE_ENTRIES: usize = 256;

/// Maximum aggregate unique-artifact bytes admitted into one bundle
/// (matches `job_content::MAX_UNCOMPRESSED_BYTES`, 512 MiB).
pub const MAX_BUNDLE_BYTES: u64 = 512 * 1024 * 1024;

/// Artifact role within a single job bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactRole {
    /// Lossless representation of the worker's exact RGBA8 or mono PCM16 output.
    Master,
    /// Delivery container requested by the caller (may share a file with `Master`).
    DerivedFinal,
}

/// Lineage link from a derived artifact back to its master file and digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedFrom {
    /// Top-level bundle filename of the source master.
    pub name: String,
    /// Lowercase SHA-256 hex digest of the master bytes.
    pub sha256: String,
}

/// One artifact role entry in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestArtifact {
    /// Safe top-level bundle filename (`job_content` allowlist key).
    pub name: String,
    /// Role of this entry (`master` or `derived_final`).
    pub role: ArtifactRole,
    /// Media kind (`"image"`, `"audio"`, `"archive"`).
    pub kind: String,
    /// Container/format wire name (`"png"`, `"jpeg"`, `"webp"`, `"wav"`, `"pcm"`, `"flac"`, `"opus"`, `"ora"`).
    pub format: String,
    /// Exact byte size on disk.
    pub bytes: u64,
    /// Lowercase SHA-256 hex digest of the exact file bytes.
    pub sha256: String,
    /// Content-addressed artifact id when promoted (`null` otherwise).
    pub artifact_id: Option<String>,
    /// Source master when this entry is derived (`null` for masters).
    pub derived_from: Option<DerivedFrom>,
    /// True iff this representation is lossless relative to the worker's RGBA8/PCM16 output.
    pub lossless: bool,
}

/// Logical input/source recorded in `manifest.json` without host paths or raw payloads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSource {
    /// Logical kind (`"prompt"`, `"model"`, `"init_image"`, `"mask_image"`, `"input_image"`, `"input_text"`, `"voice"`).
    pub kind: String,
    /// Logical name (never a host path or raw data URI).
    pub name: String,
    /// Lowercase SHA-256 hex digest when bytes/verified digest exist; explicit `null` otherwise.
    pub sha256: Option<String>,
    /// Content-addressed artifact id when the source came from the registry.
    pub artifact_id: Option<String>,
}

/// One operation actually applied while producing the bundle's artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestTransform {
    /// Closed operation name (`"encode_container"`, `"resize"`, `"crop"`, `"rotate"`, `"grayscale"`, `"format"`, `"matting"`, `"exr_tonemap_preview"`, `"resample"`).
    pub op: String,
    /// Tool/crate identifier that executed the transform.
    pub tool: String,
    /// Tool version string.
    pub tool_version: String,
    /// Closed, deterministically sorted parameter map.
    pub params: BTreeMap<String, serde_json::Value>,
}

/// Producer/encoder identity already known at the route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestTool {
    /// Honkbox crate version.
    pub honkbox_version: String,
    /// Backend/engine id (`"stub"`, `"sd-cpp-vulkan"`, `"honkbox-image-ops"`, `"stub-tts"`, `"kokoro-cpu"`, ...).
    pub backend_id: String,
    /// Optional pinned engine version (`null` when in-process).
    pub engine_version: Option<String>,
    /// Encoder identifier (`"honkbox-sd-core"`, `"honkbox-audio-worker"`, ...).
    pub encoder: String,
}

/// Truthful color representation metadata for image artifacts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestColor {
    /// Pixel encoding (`"rgba8"`).
    pub pixel_encoding: String,
    /// Alpha handling (`"straight"` or `"opaque_flattened"`).
    pub alpha: String,
    /// Always `false` for RGBA8 outputs (including tonemapped EXR previews).
    pub hdr: bool,
    /// Always `false` for RGBA8 outputs.
    pub scene_linear: bool,
    /// Transfer function only when explicitly known (`null` otherwise).
    pub transfer_function: Option<String>,
    /// ICC profile SHA-256 only when explicitly known (`null` otherwise).
    pub icc_sha256: Option<String>,
}

/// Audio stream metadata for speech/synthesis bundles (`null` for non-audio jobs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestAudio {
    /// Worker sample encoding (`"pcm_s16le"`).
    pub encoding: String,
    /// Channel count (`1`).
    pub channels: u16,
    /// Channel layout (`"mono"`).
    pub channel_layout: String,
    /// Actual sample rate in Hz emitted by the worker.
    pub sample_rate: u32,
    /// Requested sample rate in Hz (`null` when not requested).
    pub requested_sample_rate: Option<u32>,
    /// Total mono PCM16 sample count.
    pub sample_count: u64,
    /// Duration in milliseconds derived deterministically from sample count and rate.
    pub duration_ms: u64,
}

/// Measured signal metric (empty unless actually measured).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestMeasurement {
    /// Metric name (`"sample_peak"`, `"true_peak"`, `"loudness"`).
    pub metric: String,
    /// Measurement method/tool identifier.
    pub method: String,
    /// Measurement tool version.
    pub tool_version: String,
    /// Measured scope (artifact filename or channel scope).
    pub scope: String,
    /// Physical units (`"dBFS"`, `"dBTP"`, `"LUFS"`).
    pub units: String,
    /// Measured numeric value.
    pub value: f64,
}

/// Explicit processing entry (empty by default; never implicit).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestProcessing {
    /// Processing kind explicitly requested by the caller.
    pub kind: String,
    /// Index into `transforms[]`.
    pub transform_index: usize,
    /// Indices into `measurements[]` backing the before/after record.
    pub measurement_indices: Vec<usize>,
}

/// Canonical `honkbox.media-manifest/1` document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaManifest {
    /// Fixed schema identifier (`honkbox.media-manifest/1`).
    pub schema: String,
    /// Master and derived final entries (also the `job_content` allowlist).
    pub artifacts: Vec<ManifestArtifact>,
    /// Logical inputs/sources with exact digests or explicit `null`.
    pub sources: Vec<ManifestSource>,
    /// Operations actually applied, in semantic order.
    pub transforms: Vec<ManifestTransform>,
    /// Honkbox/backend/encoder provenance.
    pub tool: ManifestTool,
    /// Image color metadata (`null` for non-image bundles).
    pub color: Option<ManifestColor>,
    /// Audio stream metadata (`null` for non-audio bundles).
    pub audio: Option<ManifestAudio>,
    /// Signal measurements (empty unless measured).
    pub measurements: Vec<ManifestMeasurement>,
    /// Explicit enhancement/normalization links (empty by default).
    pub processing: Vec<ManifestProcessing>,
}

impl MediaManifest {
    /// Validate bundle name safety and caps, then serialize deterministically.
    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate(MAX_BUNDLE_BYTES)?;
        serde_json::to_vec_pretty(self).map_err(|err| format!("cannot encode manifest.json: {err}"))
    }

    /// Check filename safety, entry count cap, and unique-file byte cap.
    pub fn validate(&self, max_bytes: u64) -> Result<(), String> {
        if self.schema != MEDIA_MANIFEST_SCHEMA {
            return Err(format!(
                "unexpected media manifest schema {:?}",
                self.schema
            ));
        }
        let mut seen = BTreeSet::new();
        let mut unique_bytes = 0u64;
        for artifact in &self.artifacts {
            if !is_safe_bundle_name(&artifact.name) {
                return Err(format!("unsafe manifest artifact name {:?}", artifact.name));
            }
            if seen.insert(artifact.name.as_str()) {
                unique_bytes = unique_bytes
                    .checked_add(artifact.bytes)
                    .ok_or_else(|| "bundle byte total overflow".to_owned())?;
            }
        }
        if seen.len() > MAX_BUNDLE_ENTRIES {
            return Err(format!(
                "bundle entry count {} exceeds cap of {MAX_BUNDLE_ENTRIES}",
                seen.len()
            ));
        }
        if unique_bytes > max_bytes {
            return Err(format!(
                "bundle bytes ({unique_bytes}) exceed cap of {max_bytes} — rejected, not truncated"
            ));
        }
        Ok(())
    }
}

/// Lowercase SHA-256 hex digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    format_digest(&Sha256::digest(bytes))
}

fn format_digest(digest: &[u8]) -> String {
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Safe top-level bundle filename check (mirrors `job_content::validate_content_name`).
#[must_use]
pub fn is_safe_bundle_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('|')
}

/// Stream mono PCM16 directly to `dir/name` as a RIFF/WAVE file via `.part` +
/// fsync + rename, computing SHA-256 on the fly with zero full-WAV heap buffer.
pub fn write_wav_master_streaming(
    dir: &Path,
    name: &str,
    sample_rate: u32,
    pcm16: &[i16],
    max_bytes: u64,
) -> Result<(u64, String), String> {
    if !is_safe_bundle_name(name) {
        return Err(format!("unsafe bundle filename {name:?}"));
    }
    let data_bytes = u64::try_from(pcm16.len())
        .ok()
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| "wav master byte length overflow".to_owned())?;
    let total_bytes = data_bytes
        .checked_add(44)
        .ok_or_else(|| "wav master total size overflow".to_owned())?;
    if total_bytes > max_bytes {
        return Err(format!(
            "wav master ({total_bytes} bytes) exceeds cap of {max_bytes} bytes — rejected, not truncated"
        ));
    }
    let data_len_u32 = u32::try_from(data_bytes)
        .map_err(|_| "wav master exceeds 32-bit RIFF data chunk limit".to_owned())?;
    let riff_size = data_len_u32
        .checked_add(36)
        .ok_or_else(|| "wav master exceeds 32-bit RIFF container limit".to_owned())?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| "wav sample rate overflow".to_owned())?;
    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..16].copy_from_slice(b"WAVEfmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&1u16.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&2u16.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_len_u32.to_le_bytes());

    let tmp = dir.join(format!("{name}.part"));
    let file =
        fs::File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let mut writer = BufWriter::new(file);
    let mut hasher = Sha256::new();
    writer
        .write_all(&header)
        .map_err(|e| format!("cannot write wav header to {}: {e}", tmp.display()))?;
    hasher.update(header);

    let mut chunk_buf = [0u8; 4096];
    for samples in pcm16.chunks(chunk_buf.len() / 2) {
        let mut offset = 0usize;
        for &sample in samples {
            let bytes = sample.to_le_bytes();
            chunk_buf[offset] = bytes[0];
            chunk_buf[offset + 1] = bytes[1];
            offset += 2;
        }
        let slice = &chunk_buf[..offset];
        writer
            .write_all(slice)
            .map_err(|e| format!("cannot stream wav pcm to {}: {e}", tmp.display()))?;
        hasher.update(slice);
    }
    writer
        .flush()
        .map_err(|e| format!("cannot flush {}: {e}", tmp.display()))?;
    let file = writer
        .into_inner()
        .map_err(|e| format!("cannot finalize {}: {e}", tmp.display()))?;
    let _ = file.sync_all();
    drop(file);
    fs::rename(&tmp, dir.join(name)).map_err(|e| format!("cannot commit {name}: {e}"))?;
    Ok((total_bytes, format_digest(&hasher.finalize())))
}

/// Speech/synthesis metadata recorded in a durable audio bundle manifest.
#[derive(Debug, Clone)]
pub struct SpeechBundleSpec {
    /// Exact input text (hashed; raw text never written into `manifest.json`).
    pub input_text: String,
    /// Model slug or selector (empty when backend default).
    pub model: String,
    /// Verified model digest when known (`None` → explicit `null`).
    pub model_sha256: Option<String>,
    /// Selected voice preset when provided.
    pub voice: Option<String>,
    /// Backend id (`"stub-tts"`, `"kokoro-cpu"`, ...).
    pub backend_id: &'static str,
    /// Requested output sample rate (`None` when caller did not specify one).
    pub requested_sample_rate: Option<u32>,
    /// Worker-reported native rate BEFORE resampling, only when the worker
    /// actually resampled (never inferred from the request alone).
    pub resampled_from_rate: Option<u32>,
    /// Actual sample rate of `pcm16`.
    pub actual_sample_rate: u32,
    /// Delivery format wire name (`"wav"`, `"pcm"`, `"flac"`, `"opus"`).
    pub final_format: &'static str,
    /// File extension of the derived final when non-WAV (`"pcm"`, `"flac"`, `"ogg"`).
    pub final_extension: &'static str,
    /// True when the final container is lossless relative to PCM16.
    pub final_lossless: bool,
}

/// Write a durable speech bundle under `<data_dir>/jobs/<job_id>/` with a
/// streamed `master_00.wav`, optional derived final, and `manifest.json` LAST.
#[allow(clippy::too_many_lines)]
pub fn write_speech_bundle(
    data_dir: &Path,
    job_id: &str,
    spec: &SpeechBundleSpec,
    pcm16: &[i16],
    derived_final_bytes: Option<&[u8]>,
    max_bytes: u64,
) -> Result<PathBuf, String> {
    if !is_safe_bundle_name(job_id) {
        return Err(format!("unsafe speech bundle job_id {job_id:?}"));
    }
    let wav_bytes = u64::try_from(pcm16.len())
        .ok()
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(44))
        .ok_or_else(|| "speech master byte size overflow".to_owned())?;
    let derived_bytes = derived_final_bytes.map_or(0u64, |b| b.len() as u64);
    let total_bytes = wav_bytes
        .checked_add(derived_bytes)
        .ok_or_else(|| "speech bundle total size overflow".to_owned())?;
    if total_bytes > max_bytes {
        return Err(format!(
            "speech bundle ({total_bytes} bytes) exceeds cap of {max_bytes} bytes — rejected, not truncated"
        ));
    }

    let dir = data_dir.join("jobs").join(job_id);
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create speech bundle dir {}: {e}", dir.display()))?;
    let (master_bytes, master_sha256) = write_wav_master_streaming(
        &dir,
        "master_00.wav",
        spec.actual_sample_rate,
        pcm16,
        max_bytes,
    )?;

    let mut artifacts = vec![ManifestArtifact {
        name: "master_00.wav".to_owned(),
        role: ArtifactRole::Master,
        kind: "audio".to_owned(),
        format: "wav".to_owned(),
        bytes: master_bytes,
        sha256: master_sha256.clone(),
        artifact_id: None,
        derived_from: None,
        lossless: true,
    }];
    let mut transforms = Vec::new();
    if let Some(from_rate) = spec.resampled_from_rate
        && from_rate != spec.actual_sample_rate
    {
        let mut params = BTreeMap::new();
        params.insert("from_rate".to_owned(), serde_json::json!(from_rate));
        params.insert(
            "to_rate".to_owned(),
            serde_json::json!(spec.actual_sample_rate),
        );
        transforms.push(ManifestTransform {
            op: "resample".to_owned(),
            tool: "honkbox-audio-worker".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            params,
        });
    }
    if let Some(final_bytes) = derived_final_bytes {
        let final_name = format!("final_00.{}", spec.final_extension);
        write_atomic(&dir, &final_name, final_bytes)?;
        artifacts.push(ManifestArtifact {
            name: final_name,
            role: ArtifactRole::DerivedFinal,
            kind: "audio".to_owned(),
            format: spec.final_format.to_owned(),
            bytes: final_bytes.len() as u64,
            sha256: sha256_hex(final_bytes),
            artifact_id: None,
            derived_from: Some(DerivedFrom {
                name: "master_00.wav".to_owned(),
                sha256: master_sha256,
            }),
            lossless: spec.final_lossless,
        });
        let mut params = BTreeMap::new();
        params.insert("format".to_owned(), serde_json::json!(spec.final_format));
        params.insert(
            "lossless".to_owned(),
            serde_json::json!(spec.final_lossless),
        );
        transforms.push(ManifestTransform {
            op: "encode_container".to_owned(),
            tool: "honkbox-audio-worker".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            params,
        });
    } else {
        artifacts.push(ManifestArtifact {
            name: "master_00.wav".to_owned(),
            role: ArtifactRole::DerivedFinal,
            kind: "audio".to_owned(),
            format: "wav".to_owned(),
            bytes: master_bytes,
            sha256: master_sha256,
            artifact_id: None,
            derived_from: None,
            lossless: true,
        });
    }

    let mut sources = vec![ManifestSource {
        kind: "input_text".to_owned(),
        name: "text".to_owned(),
        sha256: Some(sha256_hex(spec.input_text.as_bytes())),
        artifact_id: None,
    }];
    if !spec.model.is_empty() {
        sources.push(ManifestSource {
            kind: "model".to_owned(),
            name: spec.model.clone(),
            sha256: spec.model_sha256.clone(),
            artifact_id: None,
        });
    }
    if let Some(voice) = &spec.voice {
        sources.push(ManifestSource {
            kind: "voice".to_owned(),
            name: voice.clone(),
            sha256: None,
            artifact_id: None,
        });
    }

    let sample_count = u64::try_from(pcm16.len()).unwrap_or(u64::MAX);
    let duration_ms = sample_count
        .saturating_mul(1000)
        .checked_div(u64::from(spec.actual_sample_rate))
        .unwrap_or(0);
    let manifest = MediaManifest {
        schema: MEDIA_MANIFEST_SCHEMA.to_owned(),
        artifacts,
        sources,
        transforms,
        tool: ManifestTool {
            honkbox_version: env!("CARGO_PKG_VERSION").to_owned(),
            backend_id: spec.backend_id.to_owned(),
            engine_version: None,
            encoder: "honkbox-audio-worker".to_owned(),
        },
        color: None,
        audio: Some(ManifestAudio {
            encoding: "pcm_s16le".to_owned(),
            channels: 1,
            channel_layout: "mono".to_owned(),
            sample_rate: spec.actual_sample_rate,
            requested_sample_rate: spec.requested_sample_rate,
            sample_count,
            duration_ms,
        }),
        measurements: Vec::new(),
        processing: Vec::new(),
    };
    let manifest_bytes = manifest.to_canonical_bytes()?;
    write_atomic(&dir, "manifest.json", &manifest_bytes)?;
    Ok(dir)
}
