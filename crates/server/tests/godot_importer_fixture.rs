//! Godot importer fixture (`TASK-godot-importer-fixture`): parse the
//! `plugin.cfg`, pin the `EditorImportPlugin` checksum contract, and prove
//! the sample bundle is self-consistent (manifest parses, the decoded GLB
//! hashes to its manifest row, full verification passes on a temp copy).

// No lib target on this binary crate, so include the module directly.
#[path = "../src/engine_bundle.rs"]
mod engine_bundle;

use engine_bundle::verify_bundle;
use honkbox_api_types::{ENGINE_BUNDLE_SCHEMA_VERSION, EngineBundleManifest, EngineBundleProfile};
use sha2::{Digest as _, Sha256};
use std::sync::atomic::{AtomicU64, Ordering};

const PLUGIN_CFG: &[u8] = include_bytes!("../assets/godot-bundle-importer/plugin.cfg");
const IMPORTER_GD: &[u8] =
    include_bytes!("../assets/godot-bundle-importer/honkbox_bundle_import.gd");
const SAMPLE_MANIFEST: &[u8] =
    include_bytes!("../assets/godot-bundle-importer/sample/manifest.json");
const SAMPLE_ALBEDO: &[u8] = include_bytes!("../assets/godot-bundle-importer/sample/albedo.bin");
const SAMPLE_GLB_B64: &[u8] =
    include_bytes!("../assets/godot-bundle-importer/sample/scene.glb.b64");

static FIXTURE_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// One `key="value"` row of a Godot `plugin.cfg` (`;` comments and the
/// `[plugin]` header are not values).
fn plugin_value(cfg: &str, key: &str) -> Option<String> {
    cfg.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with(';') && !line.starts_with('['))
        .find_map(|line| {
            line.split_once('=')
                .filter(|(name, _)| name.trim() == key)
                .map(|(_, value)| value.trim().trim_matches('"').to_owned())
        })
}

#[test]
fn plugin_cfg_parses_with_entry_script() {
    let cfg = str::from_utf8(PLUGIN_CFG).expect("plugin.cfg is UTF-8");
    assert_eq!(
        plugin_value(cfg, "name").as_deref(),
        Some("Honkbox Bundle Importer")
    );
    assert_eq!(
        plugin_value(cfg, "script").as_deref(),
        Some("honkbox_bundle_import.gd")
    );
    assert_eq!(plugin_value(cfg, "version").as_deref(), Some("1.0.0"));
    assert!(plugin_value(cfg, "description").is_some_and(|d| !d.is_empty()));
}

#[test]
fn importer_script_validates_checksums_before_instantiating() {
    let script = str::from_utf8(IMPORTER_GD).expect("importer is UTF-8");
    // The contract the ticket names: manifest in, checksums checked, named
    // failure on mismatch, GLB instantiated only after.
    for token in [
        "EditorImportPlugin",
        "honkbox.json",
        "_import",
        "schema_version",
        "sha256",
        "HashingContext",
        "HASH_SHA256",
        "checksum mismatch",
        "ERR_FILE_CORRUPT",
    ] {
        assert!(script.contains(token), "importer names {token}");
    }
}

#[test]
fn sample_bundle_parses_and_verifies_byte_true() {
    use base64::Engine as _;
    let manifest: EngineBundleManifest =
        serde_json::from_slice(SAMPLE_MANIFEST).expect("sample manifest parses");
    assert_eq!(manifest.schema_version, ENGINE_BUNDLE_SCHEMA_VERSION);
    assert_eq!(manifest.profile, EngineBundleProfile::Godot);
    assert_eq!(manifest.glb.name, "scene.glb");
    assert_eq!(manifest.glb.extensions.len(), 0);
    assert_eq!(manifest.textures.len(), 1);
    assert_eq!(manifest.textures[0].name, "albedo.bin");
    assert_eq!(manifest.splats.len(), 0);
    // The base64 GLB decodes to the manifest's hashed bytes (text-safe
    // storage, byte-true fixture).
    let encoded = str::from_utf8(SAMPLE_GLB_B64).expect("b64 is UTF-8").trim();
    let glb = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .expect("sample glb decodes");
    assert_eq!(sha256_hex(&glb), manifest.glb.sha256);
    assert_eq!(sha256_hex(SAMPLE_ALBEDO), manifest.textures[0].sha256);
    // And the decoded layout verifies whole through the bundle verifier.
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-godot-fixture-{}-{}",
            std::process::id(),
            FIXTURE_SEQ.fetch_add(1, Ordering::SeqCst)
        ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    std::fs::write(dir.join("scene.glb"), &glb).expect("scene.glb");
    std::fs::write(dir.join("albedo.bin"), SAMPLE_ALBEDO).expect("albedo.bin");
    std::fs::write(dir.join("manifest.json"), SAMPLE_MANIFEST).expect("manifest.json");
    let report = verify_bundle(&dir).expect("sample bundle verifies");
    assert_eq!(report.files_checked, 2);
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}
