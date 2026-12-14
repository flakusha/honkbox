use super::*;
use serde_json::json;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("model-bundle-{tag}")).expect("scratch dir");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake_validator(tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("gltf-transform");
    std::fs::write(
        &bin,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'gltf-transform 4.2.0'; exit 0; fi\necho '{\"issues\":[]}'\n",
    )
    .expect("fake validator");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

/// A minimal binary glTF with one JSON chunk.
fn glb(extensions: &[&str]) -> Vec<u8> {
    let value = json!({
        "asset": { "version": "2.0" },
        "extensionsUsed": extensions,
        "extensionsRequired": [],
        "meshes": [],
    });
    let raw = serde_json::to_vec(&value).expect("json");
    let padded_len = raw.len().div_ceil(4) * 4;
    let mut body = raw;
    body.resize(padded_len, b' ');
    let total = 12 + 8 + body.len();
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(b"glTF");
    bytes.extend_from_slice(&2_u32.to_le_bytes());
    bytes.extend_from_slice(&u32::try_from(total).expect("glb size").to_le_bytes());
    bytes.extend_from_slice(&u32::try_from(padded_len).expect("chunk size").to_le_bytes());
    bytes.extend_from_slice(b"JSON");
    bytes.extend_from_slice(&body);
    bytes
}

fn bundle(tag: &str, extensions: &[&str], binary: PathBuf) -> ValidationJob {
    let root = dir(tag);
    let glb_bytes = glb(extensions);
    std::fs::write(root.join("output.glb"), &glb_bytes).expect("glb");
    std::fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&json!({
            "schema": "bundle/v1",
            "files": [{
                "name": "output.glb", "bytes": glb_bytes.len(),
                "sha256": crate::recipe::sha256_hex(&glb_bytes), "role": "glb",
            }],
        }))
        .expect("manifest"),
    )
    .expect("write manifest");
    ValidationJob {
        bundle_dir: root,
        validator: binary,
        allowlist: bevy_allowlist(),
        glb: "output.glb".to_owned(),
    }
}

#[test]
fn a_baseline_bundle_validates_and_records_the_sidecar() {
    let binary = fake_validator("ok");
    let job = bundle("ok", &[], binary);
    let sidecar = validate(&job, &AtomicBool::new(false)).expect("valid bundle");
    assert_eq!(sidecar["schema"], VALIDATION_SCHEMA);
    assert_eq!(sidecar["ready"], true);
    assert_eq!(sidecar["validator"]["license"], VALIDATOR_LICENSE);
    assert_eq!(sidecar["validator"]["version"], "gltf-transform 4.2.0");
    assert_eq!(sidecar["validator"]["determinism_class"], "contract");
    assert_eq!(
        sidecar["validator"]["binary_sha256"],
        crate::sidecar_pin::hash_binary_streaming(&job.validator).expect("hash")
    );
    assert!(
        sidecar["validator"]["commands"]
            .as_array()
            .is_some_and(|a| a.len() == 2)
    );
    assert!(job.bundle_dir.join("validation.json").is_file());
}

#[cfg(unix)]
#[test]
fn a_floating_validator_pin_is_refused_with_a_named_reject() {
    use std::os::unix::fs::PermissionsExt;
    let binary = {
        let root = dir("floating");
        let bin = root.join("gltf-transform-nightly");
        std::fs::write(
            &bin,
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo latest; exit 0; fi\necho []\n",
        )
        .expect("fake validator");
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        bin
    };
    let job = bundle("floating", &[], binary);
    let error = validate(&job, &AtomicBool::new(false)).expect_err("floating pin");
    assert!(
        matches!(error, ValidationError::Validator(_)),
        "floating pin must land on the existing validator reject, got {error}"
    );
}

#[test]
fn draco_meshopt_and_splats_are_rejected_unless_explicitly_allowlisted() {
    let binary = fake_validator("denied");
    let mut job = bundle("denied", &["KHR_draco_mesh_compression"], binary);
    let error = validate(&job, &AtomicBool::new(false)).expect_err("draco denied");
    assert!(matches!(error, ValidationError::Extension(_)), "{error}");
    assert!(error.to_string().contains("KHR_draco_mesh_compression"));
    job.allowlist.push("KHR_draco_mesh_compression".to_owned());
    assert!(validate(&job, &AtomicBool::new(false)).is_ok());

    let binary = fake_validator("splat");
    let job = bundle("splat", &["KHR_gaussian_splatting"], binary);
    assert!(matches!(
        validate(&job, &AtomicBool::new(false)),
        Err(ValidationError::Extension(_))
    ));
}

#[test]
fn bad_digests_and_malformed_glbs_fail_before_the_validator_runs() {
    let binary = fake_validator("bad-hash");
    let mut job = bundle("bad-hash", &[], binary);
    let path = job.bundle_dir.join("manifest.json");
    let mut value: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("manifest")).expect("json");
    value["files"][0]["sha256"] = json!("0".repeat(64));
    std::fs::write(&path, serde_json::to_vec(&value).expect("json")).expect("rewrite");
    assert!(matches!(
        validate(&job, &AtomicBool::new(false)),
        Err(ValidationError::Bundle(_))
    ));

    let binary = fake_validator("bad-glb");
    job = bundle("bad-glb", &[], binary);
    std::fs::write(job.bundle_dir.join("output.glb"), b"not glb").expect("bad glb");
    assert!(matches!(
        validate(&job, &AtomicBool::new(false)),
        Err(ValidationError::Bundle(_))
    ));
}

#[test]
fn an_absent_validator_is_named() {
    let root = dir("absent-validator");
    std::fs::write(root.join("output.glb"), glb(&[])).expect("glb");
    let job = ValidationJob {
        bundle_dir: root,
        validator: PathBuf::from("gltf-transform"),
        allowlist: bevy_allowlist(),
        glb: "output.glb".to_owned(),
    };
    let error = validate(&job, &AtomicBool::new(false)).expect_err("missing tool");
    assert!(matches!(error, ValidationError::Unavailable(_)), "{error}");
    assert!(error.to_string().contains("gltf-transform"), "{error}");
}

#[test]
#[ignore = "opt-in local gltf-transform; no CI install or network fetch"]
fn live_validator() {
    let job = bundle("live", &[], PathBuf::from("gltf-transform"));
    let sidecar = validate(&job, &AtomicBool::new(false)).expect("live validation");
    assert_eq!(sidecar["ready"], true);
}
