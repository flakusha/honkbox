//! Engine-bundle verification (`TASK-engine-bundle-verification`): one
//! exported bundle verified against the Bevy extension allowlist, plus the
//! headless import-shaped check.
//!
//! Everything here is synthetic: a fake project layout stands in for the
//! engine, and the live `godot --headless --path <project> --import` run is
//! an opt-in `#[ignore]` test that skips (never fails) when no Godot binary
//! is on `PATH`.

// No lib target on this binary crate, so include the module directly.
#[path = "../src/engine_bundle.rs"]
mod engine_bundle;

use engine_bundle::{
    BEVY_DENIED_EXTENSIONS, BundleError, check_import_layout, verify_bundle, write_bundle,
};
use honkbox_api_types::{
    ENGINE_BUNDLE_SCHEMA_VERSION, EngineBundleFile, EngineBundleGlb, EngineBundleManifest,
    EngineBundleProfile, EngineBundleTexture, EngineTextureColorspace as Colorspace,
    EngineTextureRole as Role,
};
use sha2::{Digest as _, Sha256};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static VERIFY_SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch_dir() -> PathBuf {
    let id = VERIFY_SEQ.fetch_add(1, Ordering::SeqCst);
    honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-bundle-verify-{}-{id}", std::process::id()))
}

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

/// Minimal Godot 4 project stub: what the import-shaped check looks for.
const PROJECT_GODOT: &str = "; honkbox engine-bundle verification fixture (synthetic)\nconfig_version=5\n\n[application]\n\nconfig/name=\"honkbox-bundle-fixture\"\n";

/// Write one bundle directory; returns the manifest plus the file bytes.
fn write_bundle_dir(
    dir: &Path,
    profile: EngineBundleProfile,
    extensions: Vec<String>,
    with_splat: bool,
) -> EngineBundleManifest {
    let glb = minimal_glb();
    let albedo = b"placeholder-pbr-bytes".to_vec();
    let splat_bytes = b"placeholder-splat-bytes".to_vec();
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
        splats: with_splat
            .then(|| EngineBundleFile {
                name: "cloud.splat".to_owned(),
                sha256: sha256_hex(&splat_bytes),
            })
            .into_iter()
            .collect(),
        honkbox_version: "test".to_owned(),
        producer: "honkbox-synthetic:1".to_owned(),
    };
    let mut files: Vec<(&str, &[u8])> = vec![
        ("scene.glb", glb.as_slice()),
        ("albedo.bin", albedo.as_slice()),
    ];
    if with_splat {
        files.push(("cloud.splat", splat_bytes.as_slice()));
    }
    write_bundle(dir, &manifest, &files).expect("write bundle");
    manifest
}

#[test]
fn exported_bundle_verifies_against_bevy_allowlist() {
    // The ticket's deny list, pinned by name.
    assert_eq!(
        BEVY_DENIED_EXTENSIONS,
        [
            "KHR_draco_mesh_compression",
            "EXT_meshopt_compression",
            "KHR_animation_pointer",
            "KHR_gaussian_splatting",
        ]
    );
    let dir = scratch_dir();
    write_bundle_dir(
        &dir,
        EngineBundleProfile::Bevy,
        vec!["KHR_materials_clearcoat".to_owned()],
        false,
    );
    let report = verify_bundle(&dir).expect("bevy bundle verifies");
    assert_eq!(report.profile, EngineBundleProfile::Bevy);
    assert_eq!(report.schema_version, ENGINE_BUNDLE_SCHEMA_VERSION);
    assert_eq!(report.files_checked, 2);
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn denied_extension_fails_bevy_verification() {
    let dir = scratch_dir();
    write_bundle_dir(
        &dir,
        EngineBundleProfile::Bevy,
        vec!["EXT_meshopt_compression".to_owned()],
        false,
    );
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::DeniedExtension { .. })
    ));
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn import_shaped_check_accepts_a_complete_project() {
    let project = scratch_dir();
    std::fs::create_dir_all(&project).expect("project dir");
    std::fs::write(project.join("project.godot"), PROJECT_GODOT).expect("project.godot");
    // Web profile: splats ride along, unlike Bevy.
    write_bundle_dir(
        &project.join("bundle"),
        EngineBundleProfile::Web,
        vec!["KHR_materials_clearcoat".to_owned()],
        true,
    );
    let report = check_import_layout(&project, "bundle").expect("import layout ok");
    assert_eq!(report.files_checked, 3);
    std::fs::remove_dir_all(&project).expect("scratch cleanup");
}

#[test]
fn import_shaped_check_names_a_missing_project_file() {
    let project = scratch_dir();
    write_bundle_dir(
        &project.join("bundle"),
        EngineBundleProfile::Godot,
        Vec::new(),
        false,
    );
    assert!(matches!(
        check_import_layout(&project, "bundle"),
        Err(BundleError::MissingFile(_))
    ));
    std::fs::remove_dir_all(&project).expect("scratch cleanup");
}

/// Opt-in live verification: needs a `godot` editor binary on `PATH`.
/// Absent binary = documented skip, never a failure.
#[test]
#[ignore = "opt-in: needs a godot editor binary on PATH"]
fn live_godot_headless_import() {
    if std::process::Command::new("godot")
        .arg("--version")
        .output()
        .is_err()
    {
        eprintln!("skipping: godot not on PATH");
        return;
    }
    let project = scratch_dir();
    std::fs::create_dir_all(&project).expect("project dir");
    std::fs::write(project.join("project.godot"), PROJECT_GODOT).expect("project.godot");
    write_bundle_dir(
        &project.join("bundle"),
        EngineBundleProfile::Godot,
        Vec::new(),
        false,
    );
    let output = std::process::Command::new("godot")
        .arg("--headless")
        .arg("--path")
        .arg(&project)
        .arg("--import")
        .output()
        .expect("run godot --headless --import");
    assert!(
        output.status.success(),
        "godot --headless --import failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::remove_dir_all(&project).expect("scratch cleanup");
}
