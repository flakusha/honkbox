//! MOSS `Base`/`SFT` component manifest — admission before device or payload work.
//!
//! The manifest is internal admission data, not a public DTO. Every component
//! path, `SHA-256` and concrete license is supplied by the operator; missing,
//! unexpected, wrong-shape or unresolved entries fail closed before any device
//! is selected or tensor payload is read. Geometry keys are synthetic fixture
//! keys — real tensor names remain unknown and are never guessed.

// size-allow: 460
// Manifest admission plus its synthetic safetensors fixtures.

use crate::{VkError, checkpoint::CheckpointMap};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const DIT_PREFIX: &str = "moss.dit.blocks.";
const QKV_SUFFIX: &str = ".attn.qkv.weight";
const TEXT_KEY: &str = "moss.text.hidden.weight";
const FINAL_KEY: &str = "moss.dit.final.weight";
const ALLOWED_LICENSES: [&str; 3] = ["Apache-2.0", "MIT", "BSD-3-Clause"];

fn invalid(field: &str, message: &str) -> VkError {
    VkError::Device(format!("moss manifest: {field}: {message}"))
}

#[derive(Debug, Clone, Deserialize)]
struct ComponentDoc {
    path: PathBuf,
    sha256: String,
    license: String,
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestDoc {
    flavor: String,
    dit: ComponentDoc,
    qwen: ComponentDoc,
    vae: ComponentDoc,
    tokenizer: ComponentDoc,
}

/// One operator-supplied component with its verified digest and license.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Component {
    /// Path to the component file.
    pub path: PathBuf,
    /// Lowercase hex `SHA-256` actually read from the file.
    pub sha256: String,
    /// Concrete SPDX expression recorded for this component.
    pub license: String,
}

/// Operator-declared component flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MossFlavor {
    /// First `Base` component set.
    Base,
    /// Separate `SFT` component set.
    Sft,
}

impl MossFlavor {
    /// Short name used in evidence and errors.
    pub fn label(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Sft => "sft",
        }
    }
}

fn parse_flavor(value: &str) -> Result<MossFlavor, VkError> {
    match value {
        "base" => Ok(MossFlavor::Base),
        "sft" => Ok(MossFlavor::Sft),
        other => Err(invalid("flavor", &format!("unknown flavor '{other}'"))),
    }
}

/// Geometry inferred from sparse synthetic `safetensors` headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MossGeometry {
    /// Model width `W`.
    pub width: usize,
    /// Number of contiguous `DiT` blocks.
    pub depth: usize,
    /// Text hidden width used by the shared encoder.
    pub text_width: usize,
    /// Velocity channels produced by the final head.
    pub latent_channels: usize,
}

/// Validated component set plus geometry. Headers never imply runnable weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MossManifest {
    /// Declared flavor.
    pub flavor: MossFlavor,
    /// Geometry inferred from the `DiT` header.
    pub geometry: MossGeometry,
    /// `DiT` component.
    pub dit: Component,
    /// Shared `Qwen` hidden-state component.
    pub qwen: Component,
    /// `FLUX.2-small` VAE component.
    pub vae: Component,
    /// Official tokenizer component.
    pub tokenizer: Component,
}

impl MossManifest {
    /// Read, hash and validate a read-only manifest before any payload work.
    pub fn read(path: &Path) -> Result<Self, VkError> {
        let bytes = std::fs::read(path)
            .map_err(|error| invalid("manifest", &format!("read failed: {error}")))?;
        let doc: ManifestDoc = serde_json::from_slice(&bytes)
            .map_err(|error| invalid("manifest", &format!("JSON failed: {error}")))?;
        let flavor = parse_flavor(&doc.flavor)?;
        let dit = validate_component("dit", doc.dit)?;
        let qwen = validate_component("qwen", doc.qwen)?;
        let vae = validate_component("vae", doc.vae)?;
        let tokenizer = validate_component("tokenizer", doc.tokenizer)?;
        let map = CheckpointMap::read(&dit.path)
            .map_err(|error| invalid("dit", &format!("header failed: {error}")))?;
        let geometry = infer_geometry(&map)?;
        Ok(Self {
            flavor,
            geometry,
            dit,
            qwen,
            vae,
            tokenizer,
        })
    }
}

fn hex_lower(bytes: impl AsRef<[u8]>) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.as_ref().len() * 2);
    for byte in bytes.as_ref() {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sha256_file(path: &Path) -> Result<String, VkError> {
    let mut file =
        File::open(path).map_err(|error| invalid("hash", &format!("open failed: {error}")))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| invalid("hash", &format!("read failed: {error}")))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_lower(hasher.finalize()))
}

fn validate_component(name: &'static str, doc: ComponentDoc) -> Result<Component, VkError> {
    if doc.path.as_os_str().is_empty() {
        return Err(invalid(name, "path must be non-empty"));
    }
    let metadata = std::fs::metadata(&doc.path)
        .map_err(|error| invalid(name, &format!("stat failed: {error}")))?;
    if !metadata.is_file() {
        return Err(invalid(name, "path must be a regular file"));
    }
    let expected = doc.sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid(name, "sha256 must be 64 hex digits"));
    }
    if !ALLOWED_LICENSES.contains(&doc.license.as_str()) {
        return Err(invalid(name, "unresolved license expression"));
    }
    let actual = sha256_file(&doc.path)?;
    if actual != expected {
        return Err(invalid(name, &format!("sha256 mismatch: got {actual}")));
    }
    Ok(Component {
        path: doc.path,
        sha256: expected,
        license: doc.license,
    })
}

fn shape2<'a>(map: &'a CheckpointMap, key: &str, field: &str) -> Result<&'a [usize], VkError> {
    let shape = map
        .get(key)
        .ok_or_else(|| invalid(field, &format!("missing tensor '{key}'")))?
        .shape
        .as_slice();
    if shape.len() != 2 {
        return Err(invalid(field, &format!("'{key}' must be rank 2")));
    }
    Ok(shape)
}

fn infer_geometry(map: &CheckpointMap) -> Result<MossGeometry, VkError> {
    let mut expected = BTreeSet::new();
    let mut width = None;
    let mut depth = 0usize;
    loop {
        let key = format!("{DIT_PREFIX}{depth}{QKV_SUFFIX}");
        let Some(tensor) = map.get(&key) else {
            break;
        };
        if tensor.shape.len() != 2 || tensor.shape[1] == 0 || tensor.shape[0] != 3 * tensor.shape[1]
        {
            return Err(invalid("dit", &format!("'{key}' must be [3W, W]")));
        }
        match width {
            Some(previous) if previous != tensor.shape[1] => {
                return Err(invalid("dit", "all blocks must share one width"));
            }
            None => width = Some(tensor.shape[1]),
            _ => {}
        }
        expected.insert(key);
        depth += 1;
    }
    let width = width.ok_or_else(|| invalid("dit", "no block qkv tensors"))?;
    let text = shape2(map, TEXT_KEY, "text")?;
    if text[1] != width || text[0] == 0 {
        return Err(invalid("text", "hidden weight must be [T, W]"));
    }
    let final_shape = shape2(map, FINAL_KEY, "final")?;
    if final_shape[1] != width || final_shape[0] == 0 {
        return Err(invalid("final", "head weight must be [C, W]"));
    }
    expected.insert(TEXT_KEY.to_owned());
    expected.insert(FINAL_KEY.to_owned());
    for name in map.names() {
        if !expected.contains(name) {
            return Err(invalid("dit", &format!("unexpected tensor '{name}'")));
        }
    }
    Ok(MossGeometry {
        width,
        depth,
        text_width: text[0],
        latent_channels: final_shape[0],
    })
}

#[cfg(test)]
#[path = "moss_manifest/tests.rs"]
mod tests;
