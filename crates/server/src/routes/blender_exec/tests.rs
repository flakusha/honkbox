use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::{
    BlenderJobCompletion, BlenderJobCompletionArtifact, BlenderJobCompletionInput,
    BlenderJobCompletionJob, BlenderJobCompletionProgress, BlenderStage, JobEventType,
};
use honkbox_external_tools::{
    AssetArtifact, AssetJob, AssetSource, MeshFormat, Primitive, ProgressEvent,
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
