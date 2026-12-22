use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::{
    BlenderJobCompletion, BlenderJobCompletionArtifact, BlenderJobCompletionInput,
    BlenderJobCompletionJob, BlenderJobCompletionProgress, BlenderStage, JobEventType,
};
use honkbox_external_tools::{
    AssetArtifact, AssetJob, AssetSource, AssetStage, BakeMap, MeshFormat, Primitive,
    ProgressEvent, RecipeFiles,
};

use super::super::errors::structured_exit_outcome;
use super::*;

/// The typed completion DTO and the bundle manifest are ONE shape:
/// the DTO serialized over the same inputs must equal, value for
/// value, the record the writer emits. A field the writer gains or
/// drops breaks this test instead of silently diverging from the
/// documented API contract.
#[test]
fn the_completion_dto_mirrors_the_bundle_manifest() {
    let plan = JobPlan {
        stages: Vec::new(),
        echo: vec![BlenderStage::ExportGlb],
        input: PathBuf::from("unused-mesh.glb"),
        format: MeshFormat::Glb,
        input_id: "a".repeat(64),
        prefix: "output".to_owned(),
        seed: 7,
        timeout: Duration::from_secs(600),
        max_output_bytes: 1024,
        artifacts: Arc::new(crate::artifacts::Registry::new(None, 1024)),
        job_id: "01J00000000000000000000000".to_owned(),
    };
    let manifest = AssetManifest {
        manifest: 1,
        blender_version: "4.5.15".to_owned(),
        recipe_version: "0.3.0".to_owned(),
        recipe_sha256: "b".repeat(64),
        job: AssetJob {
            source: AssetSource::Primitive {
                primitive: Primitive::Cube,
                size: 2.0,
            },
            stages: Vec::new(),
            output_dir: PathBuf::from("unused-output"),
            prefix: "output".to_owned(),
            seed: 7,
        },
        artifacts: vec![AssetArtifact {
            path: PathBuf::from("unused/output.glb"),
            kind: "model".to_owned(),
            bytes: 3,
            sha256: "c".repeat(64),
        }],
        warnings: vec!["the recipe had a note".to_owned()],
        progress: vec![ProgressEvent {
            stage: "export_glb".to_owned(),
            event: "done".to_owned(),
        }],
        sidecar: None,
    };
    // The artifact row exactly as stage_and_publish() emits it:
    // the bundle name, the byte count, the bundle digest.
    let artifacts = vec![json!({
        "name": "output.glb",
        "kind": "model",
        "bytes": 3,
        "sha256": "c".repeat(64),
        "artifact_id": "d".repeat(64),
    })];

    let dto = BlenderJobCompletion {
        manifest: manifest.manifest,
        blender_version: manifest.blender_version.clone(),
        recipe_version: manifest.recipe_version.clone(),
        recipe_sha256: manifest.recipe_sha256.clone(),
        job: BlenderJobCompletionJob {
            input: BlenderJobCompletionInput {
                artifact_id: plan.input_id.clone(),
                // The writer serializes the mesh format through the
                // same snake_case serde as the request enum.
                format: "glb".to_owned(),
            },
            stages: plan.echo.clone(),
            prefix: plan.prefix.clone(),
            seed: plan.seed,
        },
        artifacts: vec![BlenderJobCompletionArtifact {
            name: "output.glb".to_owned(),
            kind: "model".to_owned(),
            bytes: 3,
            sha256: "c".repeat(64),
            artifact_id: "d".repeat(64),
        }],
        warnings: manifest.warnings.clone(),
        progress: manifest
            .progress
            .iter()
            .map(|event| BlenderJobCompletionProgress {
                stage: event.stage.clone(),
                event: event.event.clone(),
            })
            .collect(),
    };
    assert_eq!(
        serde_json::to_value(&dto).expect("the completion DTO serializes"),
        manifest_record(&plan, &manifest, &artifacts)
    );
}

/// Reclaims a unique test root even when an assertion panics.
struct TempRoot(PathBuf);

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_manifest(artifacts: Vec<AssetArtifact>) -> AssetManifest {
    AssetManifest {
        manifest: 1,
        blender_version: "4.5.15".to_owned(),
        recipe_version: "0.3.0".to_owned(),
        recipe_sha256: "b".repeat(64),
        job: AssetJob {
            source: AssetSource::Primitive {
                primitive: Primitive::Cube,
                size: 2.0,
            },
            stages: Vec::new(),
            output_dir: PathBuf::from("unused-output"),
            prefix: "output".to_owned(),
            seed: 7,
        },
        artifacts,
        warnings: Vec::new(),
        progress: Vec::new(),
        sidecar: None,
    }
}

/// A real multi-artifact bundle: each committed output emits one
/// result frame AFTER the whole bundle is durable, the first
/// `model` is the only primary, and the live snapshot agrees with
/// the published manifest and terminal record.
#[test]
fn multi_artifact_commit_emits_one_primary_matching_manifest() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blender-meta-{}", ulid::Ulid::new()));
    let _root_cleanup = TempRoot(root.clone());
    let staging = root.join("staging");
    let bundle = root.join("bundle");
    std::fs::create_dir_all(&staging).expect("staging dir");
    std::fs::create_dir_all(&bundle).expect("bundle dir");

    let rows = [
        ("map_diffuse.png", "map", &b"map-bytes"[..]),
        ("output.glb", "model", &b"glb-bytes"[..]),
        ("map_normal.png", "map", &b"normal-bytes"[..]),
    ];
    let artifacts: Vec<AssetArtifact> = rows
        .iter()
        .map(|(name, kind, bytes)| {
            std::fs::write(staging.join(name), bytes).expect("staged artifact");
            AssetArtifact {
                path: staging.join(name),
                kind: (*kind).to_owned(),
                bytes: bytes.len(),
                sha256: "c".repeat(64),
            }
        })
        .collect();
    let manifest = test_manifest(artifacts);

    let registry = crate::jobs_registry::global();
    let mut receiver = registry.subscribe();
    let guard = registry.register(crate::jobs_registry::JobKind::Blender, None, false);
    let plan = JobPlan {
        stages: Vec::new(),
        echo: vec![BlenderStage::ExportGlb],
        input: PathBuf::from("unused-mesh.glb"),
        format: MeshFormat::Glb,
        input_id: "a".repeat(64),
        prefix: "output".to_owned(),
        seed: 7,
        timeout: Duration::from_secs(600),
        max_output_bytes: 1024,
        artifacts: Arc::new(crate::artifacts::Registry::new(Some(root.clone()), 10_000)),
        job_id: guard.id().to_owned(),
    };
    publish(&plan, &bundle, Outcome::Done(manifest), |_| Ok(())).expect("publish bundle");

    let terminal: serde_json::Value = serde_json::from_slice(
        &std::fs::read(bundle.join("status.json")).expect("terminal record"),
    )
    .expect("terminal json");
    assert_eq!(terminal["status"], "done");

    let mut frames: Vec<_> = std::iter::from_fn(|| receiver.try_recv().ok())
        .filter(|event| event.event == JobEventType::Result && event.id == guard.id())
        .collect();
    frames.sort_by_key(|frame| frame.artifact_index.unwrap_or(u32::MAX));
    assert_eq!(frames.len(), 3, "one frame per manifest artifact");
    let expected = [
        ("map_diffuse.png", "map", 0, false),
        ("output.glb", "model", 1, true),
        ("map_normal.png", "map", 2, false),
    ];
    for (frame, (name, kind, index, primary)) in frames.iter().zip(expected) {
        assert_eq!(frame.artifact_name.as_deref(), Some(name));
        assert_eq!(frame.artifact_kind.as_deref(), Some(kind));
        assert_eq!(frame.artifact_index, Some(index));
        assert_eq!(frame.artifact_primary, Some(primary));
    }
    assert_eq!(
        frames
            .iter()
            .filter(|f| f.artifact_primary == Some(true))
            .count(),
        1,
        "exactly one primary"
    );

    let recorded: serde_json::Value = serde_json::from_slice(
        &std::fs::read(bundle.join("manifest.json")).expect("manifest.json"),
    )
    .expect("manifest json");
    let manifest_rows = recorded["artifacts"].as_array().expect("artifacts");
    for (frame, row) in frames.iter().zip(manifest_rows) {
        assert_eq!(frame.artifact_id.as_deref(), row["artifact_id"].as_str());
        assert_eq!(frame.artifact_name.as_deref(), row["name"].as_str());
        assert_eq!(frame.artifact_kind.as_deref(), row["kind"].as_str());
    }
    let refs = registry
        .list()
        .into_iter()
        .find(|row| row.id == guard.id())
        .and_then(|row| row.artifacts)
        .expect("live snapshot");
    assert_eq!(refs.len(), 3);
    assert_eq!(refs.iter().filter(|row| row.primary).count(), 1);
    assert_eq!(refs[1].name, "output.glb");
    assert_eq!(
        refs[1].artifact_id,
        frames[1].artifact_id.as_deref().unwrap()
    );

    drop(guard);
}

#[test]
fn nonzero_exit_preserves_the_structured_failed_stage() {
    let dir = honkbox_external_tools::scratch_dir("blender-exec-failure").expect("scratch dir");
    let result_path = dir.join("result.json");
    std::fs::write(
        &result_path,
        serde_json::json!({
            "artifacts": [],
            "warnings": [],
            "cancelled": false,
            "blender_version": "fake 4.5",
            "failed_stage": "quadriflow",
            "error": "quadriflow_remesh failed",
        })
        .to_string(),
    )
    .expect("failed result");
    let reason = match structured_exit_outcome(&result_path, 1, "fallback", false) {
        Outcome::Failed(reason) => reason,
        other => panic!("unexpected outcome: {other:?}"),
    };
    std::fs::remove_dir_all(&dir).expect("clean scratch");
    assert_eq!(reason, "stage quadriflow failed: quadriflow_remesh failed");
}

/// A minimal PNG: signature + IHDR header — the 24 leading bytes the
/// bake-manifest builder probes for dimensions and nothing more.
fn png_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(24);
    bytes.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    bytes.extend_from_slice(&[0, 0, 0, 13]); // IHDR chunk length
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 6, 0, 0, 0]); // bit depth, RGBA, palette flags
    bytes
}

/// One fake recipe result the manifest builders read back.
fn write_result(staging: &Path, artifacts: &serde_json::Value) {
    std::fs::write(
        staging.join("result.json"),
        serde_json::json!({
            "artifacts": artifacts,
            "warnings": [],
            "cancelled": false,
            "blender_version": "fake 4.5",
        })
        .to_string(),
    )
    .expect("result json");
}

/// A bake job carries `bake-manifest.json` — roles and colorspaces —
/// from the staging dir into the published bundle, the same record the
/// built-in runner writes beside `manifest.json`.
#[test]
fn a_bake_job_publishes_the_bake_sidecar_with_roles_and_colorspaces() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blender-bake-{}", ulid::Ulid::new()));
    let _cleanup = TempRoot(root.clone());
    let bundle = root.join("bundle");
    let staging = bundle.join(".staging");
    std::fs::create_dir_all(&staging).expect("staging dir");

    let mesh = staging.join("mesh.glb");
    std::fs::write(&mesh, b"mesh-bytes").expect("mesh");
    let map = staging.join("output_color.png");
    std::fs::write(&map, png_bytes(4, 4)).expect("map png");
    let model = staging.join("output.glb");
    std::fs::write(&model, b"glb-bytes").expect("model");
    write_result(
        &staging,
        &serde_json::json!([
            {"path": map.clone(), "kind": "map"},
            {"path": model.clone(), "kind": "model"},
        ]),
    );

    let job = AssetJob {
        source: AssetSource::File {
            path: mesh,
            format: MeshFormat::Glb,
        },
        stages: vec![
            AssetStage::UvUnpack { margin: 0.01 },
            AssetStage::Bake {
                maps: vec![BakeMap::Color],
                resolution: 64,
            },
        ],
        output_dir: staging.clone(),
        prefix: "output".to_owned(),
        seed: 7,
    };
    let files = RecipeFiles {
        script: staging.join("blender_asset.py"),
        job: staging.join("job.json"),
        result: staging.join("result.json"),
        cancel: staging.join("cancel"),
    };
    super::super::run::emit_bake_manifest(&job, Path::new("blender-fake"), &files, &staging)
        .expect("bake manifest");
    let sidecar: serde_json::Value = serde_json::from_slice(
        &std::fs::read(staging.join("bake-manifest.json")).expect("staged bake manifest"),
    )
    .expect("bake manifest json");
    let rows = sidecar["artifacts"].as_array().expect("artifacts");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["role"], "albedo");
    assert_eq!(rows[0]["colorspace"], "srgb");
    assert_eq!(rows[0]["width"], 4);
    assert_eq!(rows[0]["height"], 4);
    assert_eq!(rows[1]["role"], "model");
    assert_eq!(rows[1]["colorspace"], "linear");

    let manifest = test_manifest(vec![AssetArtifact {
        path: model,
        kind: "model".to_owned(),
        bytes: 8,
        sha256: "c".repeat(64),
    }]);
    let plan = JobPlan {
        stages: job.stages.clone(),
        echo: vec![BlenderStage::ExportGlb],
        input: PathBuf::from("mesh.glb"),
        format: MeshFormat::Glb,
        input_id: "a".repeat(64),
        prefix: "output".to_owned(),
        seed: 7,
        timeout: Duration::from_secs(600),
        max_output_bytes: 1024,
        artifacts: Arc::new(crate::artifacts::Registry::new(Some(root.clone()), 10_000)),
        job_id: "01J00000000000000000000000".to_owned(),
    };
    publish(&plan, &bundle, Outcome::Done(manifest), |_| Ok(())).expect("publish bundle");
    let published: serde_json::Value = serde_json::from_slice(
        &std::fs::read(bundle.join("bake-manifest.json")).expect("published bake manifest"),
    )
    .expect("published json");
    assert_eq!(published, sidecar);
    assert!(
        bundle.join("manifest.json").exists(),
        "manifest still written"
    );
}

/// A decodable PNG: the webp conversion decodes pixels, so a header stub is
/// not enough for it.
fn real_png(width: u32, height: u32) -> Vec<u8> {
    use image::ImageEncoder;
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(
            &vec![0_u8; (width * height * 4) as usize],
            width,
            height,
            image::ExtendedColorType::Rgba8,
        )
        .expect("encode png");
    bytes
}

/// Consumer-facing images leave the bundle in one container: the turntable
/// preview and every thumbnail are lossless webp, while bake data maps keep
/// Blender's PNG (Godot imports them as data) and models keep their format.
#[test]
fn consumer_images_are_published_as_webp_and_data_maps_stay_png() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blender-container-{}", ulid::Ulid::new()));
    let _cleanup = TempRoot(root.clone());
    let bundle = root.join("bundle");
    let staging = bundle.join(".staging");
    std::fs::create_dir_all(&staging).expect("staging dir");
    let map = staging.join("output_color.png");
    std::fs::write(&map, real_png(4, 4)).expect("map png");
    let preview = staging.join("output_turntable.png");
    std::fs::write(&preview, real_png(4, 4)).expect("preview png");
    let still = staging.join("output_thumbnail.png");
    std::fs::write(&still, real_png(4, 4)).expect("thumbnail still");
    let frame = staging.join("output_thumbnail_00.png");
    std::fs::write(&frame, real_png(4, 4)).expect("thumbnail frame");
    let model = staging.join("output.glb");
    std::fs::write(&model, b"glb-bytes").expect("model");
    let manifest = test_manifest(vec![
        AssetArtifact {
            path: map,
            kind: "map".to_owned(),
            bytes: 4,
            sha256: "a".repeat(64),
        },
        AssetArtifact {
            path: preview,
            kind: "preview".to_owned(),
            bytes: 4,
            sha256: "b".repeat(64),
        },
        AssetArtifact {
            path: still,
            kind: "thumbnail".to_owned(),
            bytes: 4,
            sha256: "c".repeat(64),
        },
        AssetArtifact {
            path: frame,
            kind: "thumbnail".to_owned(),
            bytes: 4,
            sha256: "d".repeat(64),
        },
        AssetArtifact {
            path: model,
            kind: "model".to_owned(),
            bytes: 8,
            sha256: "e".repeat(64),
        },
    ]);
    let plan = JobPlan {
        stages: Vec::new(),
        echo: vec![BlenderStage::Thumbnail {
            frames: 1,
            resolution: 4,
        }],
        input: PathBuf::from("mesh.glb"),
        format: MeshFormat::Glb,
        input_id: "a".repeat(64),
        prefix: "output".to_owned(),
        seed: 7,
        timeout: Duration::from_secs(600),
        max_output_bytes: 4096,
        artifacts: Arc::new(crate::artifacts::Registry::new(Some(root.clone()), 10_000)),
        job_id: "01J00000000000000000000000".to_owned(),
    };
    publish(&plan, &bundle, Outcome::Done(manifest), |_| Ok(())).expect("publish bundle");
    for name in [
        "output_turntable.webp",
        "output_thumbnail.webp",
        "output_thumbnail_00.webp",
    ] {
        let bytes = std::fs::read(bundle.join(name)).unwrap_or_else(|_| panic!("{name} missing"));
        assert_eq!(&bytes[..4], b"RIFF", "{name} is not a RIFF container");
        assert_eq!(&bytes[8..12], b"WEBP", "{name} is not webp");
        assert!(
            !bundle.join(name.replace(".webp", ".png")).exists(),
            "{name}: the PNG must not be published beside it"
        );
    }
    assert!(
        bundle.join("output_color.png").exists(),
        "data maps stay PNG"
    );
    assert!(
        bundle.join("output.glb").exists(),
        "models keep their format"
    );
}

/// An export-only job resolves no image targets: no sidecar is written
/// and the published bundle is unchanged from the pre-sidecar shape.
#[test]
fn an_export_only_job_publishes_no_bake_sidecar() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-blender-no-bake-{}", ulid::Ulid::new()));
    let _cleanup = TempRoot(root.clone());
    let bundle = root.join("bundle");
    let staging = bundle.join(".staging");
    std::fs::create_dir_all(&staging).expect("staging dir");

    let mesh = staging.join("mesh.glb");
    std::fs::write(&mesh, b"mesh-bytes").expect("mesh");
    let model = staging.join("output.glb");
    std::fs::write(&model, b"glb-bytes").expect("model");
    write_result(
        &staging,
        &serde_json::json!([{"path": model.clone(), "kind": "model"}]),
    );

    let job = AssetJob {
        source: AssetSource::File {
            path: mesh,
            format: MeshFormat::Glb,
        },
        stages: vec![AssetStage::ExportGlb],
        output_dir: staging.clone(),
        prefix: "output".to_owned(),
        seed: 7,
    };
    let files = RecipeFiles {
        script: staging.join("blender_asset.py"),
        job: staging.join("job.json"),
        result: staging.join("result.json"),
        cancel: staging.join("cancel"),
    };
    super::super::run::emit_bake_manifest(&job, Path::new("blender-fake"), &files, &staging)
        .expect("no sidecar for an export-only job");
    assert!(!staging.join("bake-manifest.json").exists());

    let manifest = test_manifest(vec![AssetArtifact {
        path: model,
        kind: "model".to_owned(),
        bytes: 8,
        sha256: "c".repeat(64),
    }]);
    let plan = JobPlan {
        stages: job.stages.clone(),
        echo: vec![BlenderStage::ExportGlb],
        input: PathBuf::from("mesh.glb"),
        format: MeshFormat::Glb,
        input_id: "a".repeat(64),
        prefix: "output".to_owned(),
        seed: 7,
        timeout: Duration::from_secs(600),
        max_output_bytes: 1024,
        artifacts: Arc::new(crate::artifacts::Registry::new(Some(root.clone()), 10_000)),
        job_id: "01J00000000000000000000000".to_owned(),
    };
    publish(&plan, &bundle, Outcome::Done(manifest), |_| Ok(())).expect("publish bundle");
    assert!(!bundle.join("bake-manifest.json").exists());
}

#[test]
fn nonzero_exit_without_a_result_keeps_process_diagnostics() {
    let dir = honkbox_external_tools::scratch_dir("blender-exec-fallback").expect("scratch dir");
    let reason = match structured_exit_outcome(&dir.join("missing.json"), 7, "first\nboom", false) {
        Outcome::Failed(reason) => reason,
        other => panic!("unexpected outcome: {other:?}"),
    };
    std::fs::remove_dir_all(&dir).expect("clean scratch");
    assert_eq!(reason, "blender exited with code 7: first\nboom");
}
