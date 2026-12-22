#![allow(dead_code, unused_imports)]
//! Versioned engine-agnostic export bundles (`FEAT-game-engine-export-bundles`).
//!
//! honkbox emits bundles (GLB + PBR maps + splat payloads + `manifest.json`)
//! and stops there: no engine SDK, build command, or MCP concept enters this
//! module. Verification is pure Rust — the manifest schema, the per-profile
//! glTF extension allowlist, a bounded GLB header gate, and a SHA-256 re-hash
//! of every listed file. Deep structural validation stays with the
//! ingest-side model-formats gate and the external `gltf-transform validate`
//! step (an opt-in `#[ignore]` test below).
//!
//! Self-contained on purpose (std + `sha2` + `serde_json` +
//! `honkbox-api-types` only, no `crate::` paths): integration tests include
//! this file with `#[path]` on the binary crate, where sibling modules do
//! not exist. The atomic writer mirrors the `jobs::write_atomic`
//! `.part` + fsync + rename contract (manifest last) without depending on it.

use honkbox_api_types::{
    ENGINE_BUNDLE_SCHEMA_VERSION, EngineBundleAnimationReadiness, EngineBundleManifest,
    EngineBundleProfile, EngineBundleReport,
};
use sha2::{Digest as _, Sha256};
use std::{
    fmt,
    path::{Component, Path, PathBuf},
};

/// glTF extensions the Bevy profile hard-denies: mesh compression and the
/// animation-pointer / splatting extensions ride the web/Godot profiles only.
pub const BEVY_DENIED_EXTENSIONS: &[&str] = &[
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_animation_pointer",
    "KHR_gaussian_splatting",
];

/// Manifest file name, committed last on every bundle write.
const MANIFEST_NAME: &str = "manifest.json";

/// Hand-rolled bundle failure (workspace `unsafe_code = "forbid"`, no anyhow).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleError {
    /// Filesystem failure (create, write, read, rename).
    Io(String),
    /// `manifest.json` is missing or is not an engine-bundle manifest.
    Manifest(String),
    /// Schema version the verifier does not understand.
    Schema {
        /// Schema the verifier implements.
        expected: u32,
        /// Schema the manifest carries.
        got: u32,
    },
    /// A bundle-relative name that escapes the bundle directory.
    UnsafeName(String),
    /// A content file the manifest does not list, or a listed file with no
    /// supplied bytes, at write time.
    Unlisted(String),
    /// Profile-forbidden glTF extension.
    DeniedExtension {
        /// Profile that denies the extension.
        profile: EngineBundleProfile,
        /// Denied extension name.
        extension: String,
    },
    /// Splat payloads on the Bevy profile.
    SplatsDenied,
    /// GLB header-gate failure (magic, version, declared length, chunk table).
    Glb(String),
    /// A listed file is missing from the bundle directory.
    MissingFile(String),
    /// A listed file's bytes do not match its recorded SHA-256.
    ChecksumMismatch(String),
    /// Optional metadata ([`EngineBundleManifest::units`] and friends) that
    /// is present but unusable.
    Metadata(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(detail) => write!(f, "bundle io failed: {detail}"),
            Self::Manifest(detail) => write!(f, "bundle manifest invalid: {detail}"),
            Self::Schema { expected, got } => write!(
                f,
                "bundle schema {got} unsupported (this verifier reads {expected})"
            ),
            Self::UnsafeName(name) => {
                write!(f, "bundle file name {name:?} escapes the bundle directory")
            }
            Self::Unlisted(detail) => write!(f, "bundle content unlisted: {detail}"),
            Self::DeniedExtension { profile, extension } => write!(
                f,
                "glTF extension {extension:?} is denied for the {profile:?} profile"
            ),
            Self::SplatsDenied => {
                write!(f, "splat payloads are denied for the Bevy profile")
            }
            Self::Glb(detail) => write!(f, "bundle glb invalid: {detail}"),
            Self::MissingFile(name) => write!(f, "bundle file {name:?} is missing"),
            Self::ChecksumMismatch(name) => {
                write!(f, "bundle file {name:?} does not match its recorded sha256")
            }
            Self::Metadata(detail) => write!(f, "bundle metadata invalid: {detail}"),
        }
    }
}

impl std::error::Error for BundleError {}

/// Lowercase hex SHA-256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push(HEX[usize::from(byte >> 4)] as char);
        out.push(HEX[usize::from(byte & 0x0f)] as char);
    }
    out
}

/// `true` for a 64-character lowercase hex digest.
fn is_sha256_hex(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

/// Bundle-relative names are flat file names: nonempty, never the manifest
/// itself, no separators (no subdirectories, no traversal), no `.`/`..`
/// components, no null bytes.
fn check_name(name: &str) -> Result<(), BundleError> {
    if name.is_empty() || name == MANIFEST_NAME || name.contains('\0') {
        return Err(BundleError::UnsafeName(name.to_owned()));
    }
    let path = Path::new(name);
    let mut components = path.components();
    match components.next() {
        Some(Component::Normal(_)) => {}
        _ => return Err(BundleError::UnsafeName(name.to_owned())),
    }
    if components.next().is_some() {
        return Err(BundleError::UnsafeName(name.to_owned()));
    }
    Ok(())
}

/// Write `bytes` to `dir/name` via `<name>.part` + best-effort fsync +
/// rename (the `jobs::write_atomic` contract, restated for `#[path]` use).
fn write_file_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), BundleError> {
    let tmp = dir.join(format!("{name}.part"));
    std::fs::write(&tmp, bytes)
        .map_err(|err| BundleError::Io(format!("cannot write {}: {err}", tmp.display())))?;
    if let Ok(file) = std::fs::File::open(&tmp) {
        let _ = file.sync_all();
    }
    std::fs::rename(&tmp, dir.join(name))
        .map_err(|err| BundleError::Io(format!("cannot commit {name}: {err}")))?;
    Ok(())
}

/// Recorded SHA-256 for `name` in `manifest`, if the manifest lists it.
fn listed_sha<'a>(manifest: &'a EngineBundleManifest, name: &str) -> Option<&'a str> {
    if manifest.glb.name == name {
        return Some(manifest.glb.sha256.as_str());
    }
    if let Some(texture) = manifest.textures.iter().find(|entry| entry.name == name) {
        return Some(texture.sha256.as_str());
    }
    if let Some(splat) = manifest.splats.iter().find(|entry| entry.name == name) {
        return Some(splat.sha256.as_str());
    }
    if let Some(lod) = &manifest.lod_set
        && lod.name == name
    {
        return Some(lod.sha256.as_str());
    }
    None
}

/// Validate the optional metadata block: every present field must carry a
/// usable value (never an empty token or a malformed digest), and claims the
/// manifest can contradict itself on are refused. Absent fields are unknown,
/// not zero: an old manifest verifies unchanged.
fn validate_metadata(manifest: &EngineBundleManifest) -> Result<(), BundleError> {
    check_name(&manifest.glb.name)?;
    for texture in &manifest.textures {
        check_name(&texture.name)?;
    }
    for splat in &manifest.splats {
        check_name(&splat.name)?;
    }
    if let Some(units) = &manifest.units
        && units.trim().is_empty()
    {
        return Err(BundleError::Metadata("units is empty".to_owned()));
    }
    if let Some(origin) = &manifest.origin
        && !(origin.x.is_finite() && origin.y.is_finite() && origin.z.is_finite())
    {
        return Err(BundleError::Metadata(format!(
            "origin ({}, {}, {}) is not finite",
            origin.x, origin.y, origin.z
        )));
    }
    if let Some(lod) = &manifest.lod_set {
        check_name(&lod.name)?;
        if lod.manifest_version == 0 {
            return Err(BundleError::Metadata(
                "lod_set manifest_version is 0".to_owned(),
            ));
        }
        if !is_sha256_hex(&lod.sha256) {
            return Err(BundleError::Metadata(format!(
                "lod_set sha256 {:?} is not 64 lowercase hex digits",
                lod.sha256
            )));
        }
    }
    if let Some(provenance) = &manifest.provenance {
        if provenance.source_sha256.is_none() && provenance.toolchain.is_empty() {
            return Err(BundleError::Metadata(
                "provenance records neither a source digest nor a toolchain".to_owned(),
            ));
        }
        if let Some(source) = &provenance.source_sha256
            && !is_sha256_hex(source)
        {
            return Err(BundleError::Metadata(format!(
                "provenance source_sha256 {source:?} is not 64 lowercase hex digits"
            )));
        }
        if provenance
            .toolchain
            .iter()
            .any(|entry| entry.trim().is_empty())
        {
            return Err(BundleError::Metadata(
                "provenance toolchain holds an empty entry".to_owned(),
            ));
        }
    }
    if manifest.animation_readiness == Some(EngineBundleAnimationReadiness::Static)
        && manifest
            .glb
            .extensions
            .iter()
            .any(|extension| extension == "KHR_animation_pointer")
    {
        return Err(BundleError::Metadata(
            "animation_readiness is static but the glb uses KHR_animation_pointer".to_owned(),
        ));
    }
    Ok(())
}

/// Write one bundle: hash every supplied file against the manifest listing,
/// commit each file atomically, then commit `manifest.json` last. A bundle
/// whose manifest was not committed whole never verifies.
pub fn write_bundle(
    dir: &Path,
    manifest: &EngineBundleManifest,
    files: &[(&str, &[u8])],
) -> Result<(), BundleError> {
    validate_metadata(manifest)?;
    for (name, bytes) in files {
        check_name(name)?;
        let Some(want) = listed_sha(manifest, name) else {
            return Err(BundleError::Unlisted(format!(
                "file {name:?} is not listed in the manifest"
            )));
        };
        if sha256_hex(bytes) != want {
            return Err(BundleError::ChecksumMismatch((*name).to_owned()));
        }
    }
    let mut missing: Option<String> = None;
    for name in std::iter::once(manifest.glb.name.as_str())
        .chain(manifest.textures.iter().map(|entry| entry.name.as_str()))
        .chain(manifest.splats.iter().map(|entry| entry.name.as_str()))
        .chain(manifest.lod_set.iter().map(|lod| lod.name.as_str()))
    {
        if !files.iter().any(|(supplied, _)| *supplied == name) {
            missing = Some(name.to_owned());
            break;
        }
    }
    if let Some(name) = missing {
        return Err(BundleError::Unlisted(format!(
            "manifest lists {name:?} but no bytes were supplied"
        )));
    }
    std::fs::create_dir_all(dir)
        .map_err(|err| BundleError::Io(format!("cannot create {}: {err}", dir.display())))?;
    for (name, bytes) in files {
        write_file_atomic(dir, name, bytes)?;
    }
    let json = serde_json::to_string_pretty(manifest)
        .map_err(|err| BundleError::Manifest(format!("cannot encode manifest: {err}")))?;
    write_file_atomic(dir, MANIFEST_NAME, json.as_bytes())?;
    Ok(())
}

/// Bounded GLB header gate for bundle verification: magic, glTF 2.0, the
/// declared length against the bytes present, and a first-chunk-is-JSON
/// table check. The deep walk (chunk order beyond the first, budgets, the
/// external-buffer rule) is the ingest-side model-formats gate's contract,
/// not duplicated here.
fn gate_glb(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 12 {
        return Err("the 12-byte glb header is truncated".to_owned());
    }
    if bytes[0..4] != *b"glTF" {
        return Err("not a glb container (bad magic)".to_owned());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 header bytes"));
    if version != 2 {
        return Err(format!(
            "unsupported glb version {version} (bundles carry glTF 2.0)"
        ));
    }
    let total = u32::from_le_bytes(bytes[8..12].try_into().expect("4 header bytes"));
    if usize::try_from(total).is_ok_and(|declared| declared > bytes.len()) {
        return Err(format!(
            "the glb declares {total} bytes but only {} are present",
            bytes.len()
        ));
    }
    if bytes.len() < 20 {
        return Err("the glb has no room for a chunk table".to_owned());
    }
    let chunk_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4 chunk bytes"));
    if bytes[16..20] != *b"JSON" {
        return Err("the first glb chunk must be JSON".to_owned());
    }
    let end = 20usize.saturating_add(usize::try_from(chunk_len).unwrap_or(usize::MAX));
    if end > bytes.len() {
        return Err("the json chunk overruns the container".to_owned());
    }
    Ok(())
}

/// `extensionsUsed` of the GLB's first (JSON) chunk. `gate_glb` has already
/// validated the header and chunk table, so the slice is in bounds.
fn glb_extensions(bytes: &[u8]) -> Result<Vec<String>, String> {
    let chunk_len = u32::from_le_bytes(bytes[12..16].try_into().expect("4 chunk bytes"));
    let end = 20usize.saturating_add(usize::try_from(chunk_len).unwrap_or(usize::MAX));
    let value: serde_json::Value = serde_json::from_slice(&bytes[20..end])
        .map_err(|err| format!("the glb json chunk is not json: {err}"))?;
    let Some(entries) = value.get("extensionsUsed") else {
        return Ok(Vec::new());
    };
    let array = entries
        .as_array()
        .ok_or_else(|| "the glb extensionsUsed is not an array".to_owned())?;
    array
        .iter()
        .map(|entry| {
            entry
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| "the glb extensionsUsed holds a non-string".to_owned())
        })
        .collect()
}

/// Read one listed file or name the absence.
fn read_listed(dir: &Path, name: &str) -> Result<Vec<u8>, BundleError> {
    std::fs::read(dir.join(name)).map_err(|_| BundleError::MissingFile(name.to_owned()))
}

/// Verify one bundle directory against its `manifest.json`: schema, the
/// optional metadata block, the per-profile extension allowlist (Bevy denies compression/animation
/// extensions and every splat), the GLB header gate, and a SHA-256 re-hash
/// of every listed file.
pub fn verify_bundle(dir: &Path) -> Result<EngineBundleReport, BundleError> {
    let raw = std::fs::read(dir.join(MANIFEST_NAME))
        .map_err(|err| BundleError::Manifest(format!("cannot read {MANIFEST_NAME}: {err}")))?;
    let manifest: EngineBundleManifest = serde_json::from_slice(&raw)
        .map_err(|err| BundleError::Manifest(format!("cannot parse {MANIFEST_NAME}: {err}")))?;
    if manifest.schema_version != ENGINE_BUNDLE_SCHEMA_VERSION {
        return Err(BundleError::Schema {
            expected: ENGINE_BUNDLE_SCHEMA_VERSION,
            got: manifest.schema_version,
        });
    }
    validate_metadata(&manifest)?;
    if manifest.profile == EngineBundleProfile::Bevy {
        for extension in &manifest.glb.extensions {
            if BEVY_DENIED_EXTENSIONS.contains(&extension.as_str()) {
                return Err(BundleError::DeniedExtension {
                    profile: EngineBundleProfile::Bevy,
                    extension: extension.clone(),
                });
            }
        }
        if !manifest.splats.is_empty() {
            return Err(BundleError::SplatsDenied);
        }
    }
    let mut checked: u64 = 0;
    let glb_bytes = read_listed(dir, manifest.glb.name.as_str())?;
    if sha256_hex(&glb_bytes) != manifest.glb.sha256 {
        return Err(BundleError::ChecksumMismatch(manifest.glb.name.clone()));
    }
    gate_glb(&glb_bytes).map_err(BundleError::Glb)?;
    if manifest.animation_readiness == Some(EngineBundleAnimationReadiness::Static) {
        let extensions = glb_extensions(&glb_bytes).map_err(BundleError::Glb)?;
        if extensions
            .iter()
            .any(|extension| extension == "KHR_animation_pointer")
        {
            return Err(BundleError::Metadata(
                "animation_readiness is static but the glb uses KHR_animation_pointer".to_owned(),
            ));
        }
    }
    checked += 1;
    for texture in &manifest.textures {
        let bytes = read_listed(dir, texture.name.as_str())?;
        if sha256_hex(&bytes) != texture.sha256 {
            return Err(BundleError::ChecksumMismatch(texture.name.clone()));
        }
        checked += 1;
    }
    for splat in &manifest.splats {
        let bytes = read_listed(dir, splat.name.as_str())?;
        if sha256_hex(&bytes) != splat.sha256 {
            return Err(BundleError::ChecksumMismatch(splat.name.clone()));
        }
        checked += 1;
    }
    if let Some(lod) = &manifest.lod_set {
        let bytes = read_listed(dir, lod.name.as_str())?;
        if sha256_hex(&bytes) != lod.sha256 {
            return Err(BundleError::ChecksumMismatch(lod.name.clone()));
        }
        checked += 1;
    }
    Ok(EngineBundleReport {
        schema_version: manifest.schema_version,
        profile: manifest.profile,
        files_checked: checked,
    })
}

/// Headless import-shaped check (synthetic): the layout a
/// `godot --headless --path <project> --import` run needs — a `project.godot`
/// beside the bundle directory — before the manifest verification itself.
/// Missing project files and bundle failures keep their own names; no engine
/// binary runs here (the live import is the opt-in `#[ignore]` test).
#[allow(dead_code)]
pub fn check_import_layout(
    project_dir: &Path,
    bundle_dir_name: &str,
) -> Result<EngineBundleReport, BundleError> {
    check_name(bundle_dir_name)?;
    if !project_dir.join("project.godot").is_file() {
        return Err(BundleError::MissingFile("project.godot".to_owned()));
    }
    verify_bundle(&project_dir.join(bundle_dir_name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use honkbox_api_types::{
        EngineBundleGlb, EngineBundleTexture, EngineTextureColorspace as Colorspace,
        EngineTextureRole as Role,
    };
    fn scratch_dir() -> PathBuf {
        honkbox_residency::scratch_dir("engine-bundle").expect("scratch dir")
    }

    /// Minimal valid GLB: 12-byte header + one space-padded JSON chunk.
    fn minimal_glb() -> Vec<u8> {
        let mut chunk = br#"{"asset":{"version":"2.0"}}"#.to_vec();
        while !chunk.len().is_multiple_of(4) {
            chunk.push(b' ');
        }
        let total = u32::try_from(12 + 8 + chunk.len()).expect("tiny fixture");
        let mut glb = Vec::with_capacity(total as usize);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&total.to_le_bytes());
        glb.extend_from_slice(
            &u32::try_from(chunk.len())
                .expect("tiny chunk")
                .to_le_bytes(),
        );
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&chunk);
        glb
    }

    /// Synthetic bundle: one GLB + one placeholder texture (stand-in bytes
    /// for a real PBR map; verification re-hashes bytes, it never decodes).
    fn sample_bundle(
        profile: EngineBundleProfile,
        extensions: Vec<String>,
    ) -> (EngineBundleManifest, Vec<u8>, Vec<u8>) {
        let glb = minimal_glb();
        let albedo = b"placeholder-pbr-bytes".to_vec();
        let manifest = EngineBundleManifest {
            schema_version: ENGINE_BUNDLE_SCHEMA_VERSION,
            profile,
            glb: EngineBundleGlb {
                name: "scene.glb".to_owned(),
                sha256: sha256_hex(&glb),
                extensions,
            },
            textures: vec![EngineBundleTexture {
                name: "albedo.bin".to_owned(),
                sha256: sha256_hex(&albedo),
                role: Role::Albedo,
                colorspace: Colorspace::Srgb,
                width: 1,
                height: 1,
            }],
            splats: Vec::new(),
            honkbox_version: "test".to_owned(),
            producer: "honkbox-synthetic:1".to_owned(),
            units: None,
            up_axis: None,
            origin: None,
            lod_set: None,
            provenance: None,
            animation_readiness: None,
        };
        (manifest, glb, albedo)
    }

    fn contents(glb: &[u8], albedo: &[u8]) -> Vec<(&'static str, Vec<u8>)> {
        vec![("scene.glb", glb.to_vec()), ("albedo.bin", albedo.to_vec())]
    }

    #[test]
    fn bundle_round_trip_writes_manifest_last_and_verifies() {
        let dir = scratch_dir();
        let (manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Godot, Vec::new());
        let files = contents(&glb, &albedo);
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()))
            .collect();
        write_bundle(&dir, &manifest, &refs).expect("write bundle");
        let stored: EngineBundleManifest = serde_json::from_slice(
            &std::fs::read(dir.join("manifest.json")).expect("manifest.json"),
        )
        .expect("parse manifest.json");
        assert_eq!(stored, manifest);
        let report = verify_bundle(&dir).expect("verify bundle");
        assert_eq!(report.schema_version, ENGINE_BUNDLE_SCHEMA_VERSION);
        assert_eq!(report.profile, EngineBundleProfile::Godot);
        assert_eq!(report.files_checked, 2);
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }

    #[test]
    fn writer_hashes_bytes_and_lists_both_directions() {
        let dir = scratch_dir();
        let (mut manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Web, Vec::new());
        manifest.glb.sha256 = "0".repeat(64);
        let refs: Vec<(&str, &[u8])> = vec![
            ("scene.glb", glb.as_slice()),
            ("albedo.bin", albedo.as_slice()),
        ];
        assert!(matches!(
            write_bundle(&dir, &manifest, &refs),
            Err(BundleError::ChecksumMismatch(_))
        ));
        let (manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Web, Vec::new());
        let refs: Vec<(&str, &[u8])> = vec![
            ("scene.glb", glb.as_slice()),
            ("stray.bin", albedo.as_slice()),
        ];
        assert!(matches!(
            write_bundle(&dir, &manifest, &refs),
            Err(BundleError::Unlisted(_))
        ));
        let refs: Vec<(&str, &[u8])> = vec![("scene.glb", glb.as_slice())];
        assert!(matches!(
            write_bundle(&dir, &manifest, &refs),
            Err(BundleError::Unlisted(_))
        ));
    }

    #[test]
    fn tampered_bytes_fail_verification() {
        let dir = scratch_dir();
        let (manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Godot, Vec::new());
        let files = contents(&glb, &albedo);
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()))
            .collect();
        write_bundle(&dir, &manifest, &refs).expect("write bundle");
        std::fs::write(dir.join("albedo.bin"), b"tampered").expect("tamper");
        assert!(matches!(
            verify_bundle(&dir),
            Err(BundleError::ChecksumMismatch(_))
        ));
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }

    #[test]
    fn bevy_denies_compression_extensions_and_splats() {
        let dir = scratch_dir();
        let (manifest, glb, albedo) = sample_bundle(
            EngineBundleProfile::Bevy,
            vec!["KHR_draco_mesh_compression".to_owned()],
        );
        let files = contents(&glb, &albedo);
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()))
            .collect();
        write_bundle(&dir, &manifest, &refs).expect("write bundle");
        assert!(matches!(
            verify_bundle(&dir),
            Err(BundleError::DeniedExtension { .. })
        ));
        let (manifest, _glb, _albedo) = sample_bundle(
            EngineBundleProfile::Godot,
            vec!["KHR_draco_mesh_compression".to_owned()],
        );
        let encoded = serde_json::to_vec_pretty(&manifest).expect("encode");
        std::fs::write(dir.join("manifest.json"), encoded).expect("swap profile");
        assert!(verify_bundle(&dir).is_ok());
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }

    #[test]
    fn bevy_denies_splat_payloads() {
        let dir = scratch_dir();
        let (mut manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Bevy, Vec::new());
        let splat = b"placeholder-splat-bytes".to_vec();
        manifest.splats.push(honkbox_api_types::EngineBundleFile {
            name: "cloud.splat".to_owned(),
            sha256: sha256_hex(&splat),
        });
        let refs: Vec<(&str, &[u8])> = vec![
            ("scene.glb", glb.as_slice()),
            ("albedo.bin", albedo.as_slice()),
            ("cloud.splat", splat.as_slice()),
        ];
        write_bundle(&dir, &manifest, &refs).expect("write bundle");
        assert!(matches!(
            verify_bundle(&dir),
            Err(BundleError::SplatsDenied)
        ));
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }

    #[test]
    fn wrong_schema_and_bad_glb_are_refused() {
        let dir = scratch_dir();
        let (mut manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Web, Vec::new());
        manifest.schema_version = ENGINE_BUNDLE_SCHEMA_VERSION + 1;
        let files = contents(&glb, &albedo);
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()))
            .collect();
        // The writer hashes bytes, not versions: a newer schema still
        // writes, and the verifier is what refuses it.
        write_bundle(&dir, &manifest, &refs).expect("write newer-schema bundle");
        assert!(matches!(
            verify_bundle(&dir),
            Err(BundleError::Schema { .. })
        ));
        let (mut manifest, _, albedo) = sample_bundle(EngineBundleProfile::Web, Vec::new());
        let bad = b"not a glb".to_vec();
        manifest.glb.sha256 = sha256_hex(&bad);
        let refs: Vec<(&str, &[u8])> = vec![
            ("scene.glb", bad.as_slice()),
            ("albedo.bin", albedo.as_slice()),
        ];
        write_bundle(&dir, &manifest, &refs).expect("write bad-magic bundle");
        assert!(matches!(verify_bundle(&dir), Err(BundleError::Glb(_))));
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }

    #[test]
    fn unsafe_names_never_leave_the_bundle_dir() {
        let dir = scratch_dir();
        let (manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Godot, Vec::new());
        let refs: Vec<(&str, &[u8])> = vec![
            ("../evil.glb", glb.as_slice()),
            ("albedo.bin", albedo.as_slice()),
        ];
        assert!(matches!(
            write_bundle(&dir, &manifest, &refs),
            Err(BundleError::UnsafeName(_))
        ));
        let refs: Vec<(&str, &[u8])> = vec![
            ("/abs.glb", glb.as_slice()),
            ("albedo.bin", albedo.as_slice()),
        ];
        assert!(matches!(
            write_bundle(&dir, &manifest, &refs),
            Err(BundleError::UnsafeName(_))
        ));
    }

    /// Opt-in external validation: needs `gltf-transform` on `PATH`. Absent
    /// binary = documented skip, never a failure.
    #[test]
    #[ignore = "opt-in: needs the external gltf-transform binary on PATH"]
    fn external_gltf_transform_validates_bundle() {
        if std::process::Command::new("gltf-transform")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipping: gltf-transform not on PATH");
            return;
        }
        let dir = scratch_dir();
        let (manifest, glb, albedo) = sample_bundle(EngineBundleProfile::Godot, Vec::new());
        let files = contents(&glb, &albedo);
        let refs: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (*name, bytes.as_slice()))
            .collect();
        write_bundle(&dir, &manifest, &refs).expect("write bundle");
        let output = std::process::Command::new("gltf-transform")
            .arg("validate")
            .arg(dir.join("scene.glb"))
            .output()
            .expect("run gltf-transform validate");
        assert!(
            output.status.success(),
            "gltf-transform validate failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        std::fs::remove_dir_all(&dir).expect("scratch cleanup");
    }
}
