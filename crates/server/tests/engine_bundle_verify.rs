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
    ENGINE_BUNDLE_SCHEMA_VERSION, EngineBundleAnimationReadiness, EngineBundleFile,
    EngineBundleGlb, EngineBundleLodSetRef, EngineBundleManifest, EngineBundleOrigin,
    EngineBundleProfile, EngineBundleProvenance, EngineBundleTexture, EngineBundleUpAxis,
    EngineTextureColorspace as Colorspace, EngineTextureRole as Role,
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

/// One-chunk GLB around `json`: 12-byte header + a space-padded JSON chunk.
fn glb_with_json(json: &[u8]) -> Vec<u8> {
    let mut chunk = json.to_vec();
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

/// Minimal valid GLB: 12-byte header + one space-padded JSON chunk.
fn minimal_glb() -> Vec<u8> {
    glb_with_json(br#"{"asset":{"version":"2.0"}}"#)
}

/// Minimal Godot 4 project stub: what the import-shaped check looks for.
const PROJECT_GODOT: &str = "; honkbox engine-bundle verification fixture (synthetic)\nconfig_version=5\n\n[application]\n\nconfig/name=\"honkbox-bundle-fixture\"\n";

/// One synthetic bundle: the manifest plus the bytes it lists.
struct SampleBundle {
    manifest: EngineBundleManifest,
    glb: Vec<u8>,
    albedo: Vec<u8>,
    splat: Option<Vec<u8>>,
    /// Extra listed files (e.g. the LOD fragment), by bundle-relative name.
    extras: Vec<(String, Vec<u8>)>,
}

impl SampleBundle {
    fn files(&self) -> Vec<(&str, &[u8])> {
        let mut files: Vec<(&str, &[u8])> = vec![
            ("scene.glb", self.glb.as_slice()),
            ("albedo.bin", self.albedo.as_slice()),
        ];
        if let Some(splat) = &self.splat {
            files.push(("cloud.splat", splat.as_slice()));
        }
        files.extend(
            self.extras
                .iter()
                .map(|(name, bytes)| (name.as_str(), bytes.as_slice())),
        );
        files
    }

    fn write(&self, dir: &Path) {
        write_bundle(dir, &self.manifest, &self.files()).expect("write bundle");
    }
}

/// Build one synthetic bundle (not yet written).
fn sample_bundle(
    profile: EngineBundleProfile,
    extensions: Vec<String>,
    with_splat: bool,
) -> SampleBundle {
    let glb = minimal_glb();
    let albedo = b"placeholder-pbr-bytes".to_vec();
    let splat = with_splat.then(|| b"placeholder-splat-bytes".to_vec());
    SampleBundle {
        manifest: EngineBundleManifest {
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
            splats: splat
                .as_ref()
                .map(|bytes| EngineBundleFile {
                    name: "cloud.splat".to_owned(),
                    sha256: sha256_hex(bytes),
                })
                .into_iter()
                .collect(),
            honkbox_version: "test".to_owned(),
            producer: "honkbox-synthetic:1".to_owned(),
            units: None,
            up_axis: None,
            origin: None,
            lod_set: None,
            provenance: None,
            animation_readiness: None,
        },
        glb,
        albedo,
        splat,
        extras: Vec::new(),
    }
}

/// Write one bundle directory; returns the manifest plus the file bytes.
fn write_bundle_dir(
    dir: &Path,
    profile: EngineBundleProfile,
    extensions: Vec<String>,
    with_splat: bool,
) -> EngineBundleManifest {
    let bundle = sample_bundle(profile, extensions, with_splat);
    bundle.write(dir);
    bundle.manifest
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

#[test]
fn manifest_with_engine_metadata_verifies() {
    let dir = scratch_dir();
    let lod = br#"{"version":1,"base":"prop","levels":[]}"#.to_vec();
    let mut bundle = sample_bundle(EngineBundleProfile::Godot, Vec::new(), false);
    bundle.manifest.units = Some("meters".to_owned());
    bundle.manifest.up_axis = Some(EngineBundleUpAxis::YUp);
    bundle.manifest.origin = Some(EngineBundleOrigin {
        x: 1.5,
        y: -2.0,
        z: 0.25,
    });
    bundle.manifest.lod_set = Some(EngineBundleLodSetRef {
        manifest_version: 1,
        name: "lod.json".to_owned(),
        sha256: sha256_hex(&lod),
    });
    bundle.manifest.provenance = Some(EngineBundleProvenance {
        source_sha256: Some("ab".repeat(32)),
        toolchain: vec!["blender:4.2".to_owned(), "oiiotool:3.0".to_owned()],
    });
    bundle.manifest.animation_readiness = Some(EngineBundleAnimationReadiness::Rigged);
    bundle.extras.push(("lod.json".to_owned(), lod));
    bundle.write(&dir);
    let stored: EngineBundleManifest =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).expect("manifest.json"))
            .expect("parse manifest.json");
    assert_eq!(stored, bundle.manifest);
    let report = verify_bundle(&dir).expect("metadata bundle verifies");
    assert_eq!(report.profile, EngineBundleProfile::Godot);
    // glb + texture + the re-hashed LOD fragment.
    assert_eq!(report.files_checked, 3);
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn manifest_written_before_metadata_fields_still_verifies() {
    let dir = scratch_dir();
    let glb = minimal_glb();
    let albedo = b"placeholder-pbr-bytes".to_vec();
    let old = serde_json::json!({
        "schema_version": ENGINE_BUNDLE_SCHEMA_VERSION,
        "profile": "godot",
        "glb": {
            "name": "scene.glb",
            "sha256": sha256_hex(&glb),
            "extensions": [],
        },
        "textures": [{
            "name": "albedo.bin",
            "sha256": sha256_hex(&albedo),
            "role": "albedo",
            "colorspace": "srgb",
            "width": 1,
            "height": 1,
        }],
        "splats": [],
        "honkbox_version": "test",
        "producer": "honkbox-synthetic:1",
    });
    std::fs::create_dir_all(&dir).expect("bundle dir");
    std::fs::write(dir.join("scene.glb"), &glb).expect("glb");
    std::fs::write(dir.join("albedo.bin"), &albedo).expect("albedo");
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec(&old).expect("encode manifest"),
    )
    .expect("manifest.json");
    let report = verify_bundle(&dir).expect("pre-metadata bundle verifies");
    assert_eq!(report.files_checked, 2);
    // Absent keys read as unknown, never as a zero-filled default.
    let parsed: EngineBundleManifest = serde_json::from_value(old).expect("parse old manifest");
    assert_eq!(parsed.units, None);
    assert_eq!(parsed.up_axis, None);
    assert_eq!(parsed.origin, None);
    assert_eq!(parsed.lod_set, None);
    assert_eq!(parsed.provenance, None);
    assert_eq!(parsed.animation_readiness, None);
    // And a writer does not invent them on the way out.
    let reserialized = serde_json::to_value(&parsed).expect("serialize old manifest");
    for key in [
        "units",
        "up_axis",
        "origin",
        "lod_set",
        "provenance",
        "animation_readiness",
    ] {
        assert!(reserialized.get(key).is_none(), "{key} must stay absent");
    }
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn bad_metadata_value_fails_verification_whole() {
    let dir = scratch_dir();
    // An empty `units` token is present but unusable.
    let bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.write(&dir);
    let mut bad = bundle.manifest.clone();
    bad.units = Some("   ".to_owned());
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("units")
    ));
    // An up-axis outside the closed set is refused at parse time.
    let mut raw = serde_json::to_value(&bundle.manifest).expect("encode manifest");
    raw["up_axis"] = serde_json::json!("x_up");
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec(&raw).expect("encode manifest"),
    )
    .expect("manifest.json");
    assert!(matches!(verify_bundle(&dir), Err(BundleError::Manifest(_))));
    // A LOD fragment digest that does not match the shipped bytes.
    let lod = b"lod-fragment".to_vec();
    let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.manifest.lod_set = Some(EngineBundleLodSetRef {
        manifest_version: 1,
        name: "lod.json".to_owned(),
        sha256: sha256_hex(&lod),
    });
    // Listed but no bytes supplied: the writer's bijection catches it.
    assert!(matches!(
        write_bundle(&dir, &bundle.manifest, &bundle.files()),
        Err(BundleError::Unlisted(_))
    ));
    bundle.extras.push(("lod.json".to_owned(), lod));
    bundle.write(&dir);
    let mut tampered = bundle.manifest.clone();
    tampered.lod_set = Some(EngineBundleLodSetRef {
        manifest_version: 1,
        name: "lod.json".to_owned(),
        sha256: "0".repeat(64),
    });
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec(&tampered).expect("encode manifest"),
    )
    .expect("manifest.json");
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::ChecksumMismatch(name)) if name == "lod.json"
    ));
    // A provenance digest that is not a sha256.
    let bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.write(&dir);
    let mut bad = bundle.manifest.clone();
    bad.provenance = Some(EngineBundleProvenance {
        source_sha256: Some("not-a-digest".to_owned()),
        toolchain: Vec::new(),
    });
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("source_sha256")
    ));
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

/// Replace `manifest.json` in place, leaving the listed files untouched.
fn rewrite_manifest(dir: &Path, manifest: &EngineBundleManifest) {
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(manifest).expect("encode manifest"),
    )
    .expect("manifest.json");
}

#[test]
fn writer_refuses_invalid_metadata() {
    let dir = scratch_dir();
    for component in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
        bundle.manifest.origin = Some(EngineBundleOrigin {
            x: component,
            y: 0.0,
            z: 0.0,
        });
        assert!(matches!(
            write_bundle(&dir, &bundle.manifest, &bundle.files()),
            Err(BundleError::Metadata(detail)) if detail.contains("origin")
        ));
    }
    let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.manifest.provenance = Some(EngineBundleProvenance {
        source_sha256: None,
        toolchain: Vec::new(),
    });
    assert!(matches!(
        write_bundle(&dir, &bundle.manifest, &bundle.files()),
        Err(BundleError::Metadata(_))
    ));
    assert!(!dir.exists(), "a refused write creates nothing");
}

#[test]
fn metadata_field_edges_are_refused() {
    let dir = scratch_dir();
    let lod = b"lod-fragment".to_vec();
    let lod_ref = |version: u32, name: &str, sha256: String| EngineBundleLodSetRef {
        manifest_version: version,
        name: name.to_owned(),
        sha256,
    };
    let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.manifest.lod_set = Some(lod_ref(1, "lod.json", sha256_hex(&lod)));
    bundle.extras.push(("lod.json".to_owned(), lod.clone()));
    bundle.write(&dir);
    let good = bundle.manifest.clone();

    let mut bad = good.clone();
    bad.lod_set = Some(lod_ref(0, "lod.json", sha256_hex(&lod)));
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("manifest_version")
    ));

    let mut bad = good.clone();
    bad.lod_set = Some(lod_ref(1, "../lod.json", sha256_hex(&lod)));
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::UnsafeName(_))
    ));

    let mut bad = good.clone();
    bad.lod_set = Some(lod_ref(1, "lod.json", "not-a-digest".to_owned()));
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("sha256")
    ));

    let mut bad = good.clone();
    bad.lod_set = Some(lod_ref(1, "absent.json", sha256_hex(&lod)));
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::MissingFile(name)) if name == "absent.json"
    ));

    let mut bad = good.clone();
    bad.provenance = Some(EngineBundleProvenance {
        source_sha256: None,
        toolchain: vec![String::new()],
    });
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("toolchain")
    ));

    let mut raw = serde_json::to_value(&good).expect("encode manifest");
    raw["animation_readiness"] = serde_json::json!("bogus");
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec(&raw).expect("encode manifest"),
    )
    .expect("manifest.json");
    assert!(matches!(verify_bundle(&dir), Err(BundleError::Manifest(_))));
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn static_readiness_contradicts_animation_pointer() {
    let dir = scratch_dir();
    // Declared in the manifest: refused at write time already.
    let mut bundle = sample_bundle(
        EngineBundleProfile::Web,
        vec!["KHR_animation_pointer".to_owned()],
        false,
    );
    bundle.manifest.animation_readiness = Some(EngineBundleAnimationReadiness::Static);
    assert!(matches!(
        write_bundle(&dir, &bundle.manifest, &bundle.files()),
        Err(BundleError::Metadata(detail)) if detail.contains("animation_readiness")
    ));
    // Present only inside the GLB JSON: the verifier reads the chunk itself.
    let glb =
        glb_with_json(br#"{"asset":{"version":"2.0"},"extensionsUsed":["KHR_animation_pointer"]}"#);
    let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.manifest.animation_readiness = Some(EngineBundleAnimationReadiness::Static);
    bundle.manifest.glb.sha256 = sha256_hex(&glb);
    bundle.glb = glb;
    bundle.write(&dir);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::Metadata(detail)) if detail.contains("animation_readiness")
    ));
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}

#[test]
fn unsafe_manifest_listed_name_is_rejected_before_read() {
    // glb.name: write_bundle rejects, verify_bundle rejects (not MissingFile).
    let dir = scratch_dir();
    let mut bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.manifest.glb.name = "../escape.glb".to_owned();
    assert!(matches!(
        write_bundle(&dir, &bundle.manifest, &bundle.files()),
        Err(BundleError::UnsafeName(name)) if name == "../escape.glb"
    ));
    assert!(!dir.exists(), "a refused write creates nothing");

    let dir = scratch_dir();
    let bundle = sample_bundle(EngineBundleProfile::Web, Vec::new(), false);
    bundle.write(&dir);
    let mut bad = bundle.manifest.clone();
    bad.glb.name = "../escape.glb".to_owned();
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::UnsafeName(name)) if name == "../escape.glb"
    ));

    // texture name: rejected before read.
    let mut bad = bundle.manifest.clone();
    bad.textures[0].name = "nested/albedo.bin".to_owned();
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::UnsafeName(name)) if name == "nested/albedo.bin"
    ));

    // splat name: rejected before read.
    let mut bad = bundle.manifest.clone();
    bad.splats.push(EngineBundleFile {
        name: "bad/cloud.splat".to_owned(),
        sha256: "0".repeat(64),
    });
    rewrite_manifest(&dir, &bad);
    assert!(matches!(
        verify_bundle(&dir),
        Err(BundleError::UnsafeName(name)) if name == "bad/cloud.splat"
    ));
    std::fs::remove_dir_all(&dir).expect("scratch cleanup");
}
