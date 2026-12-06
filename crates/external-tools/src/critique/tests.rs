#![allow(clippy::shadow_unrelated)] // each case starts from a fresh fixture

use super::*;
use serde_json::json;

fn digest(fill: char) -> String {
    std::iter::repeat_n(fill, 64).collect()
}

fn scene() -> ValidatedScene {
    let mesh = digest('a');
    scene_spec::validate(&json!({
        "schema_version": scene_spec::SCHEMA_ID,
        "seed": 7_u64,
        "engine_target": "blender_cycles_cpu",
        "assets": [{ "asset_id": mesh, "sha256": mesh, "role": "mesh" }],
        "objects": [{
            "id": "cube", "asset_id": mesh, "parent_id": Value::Null,
            "material_id": "mat", "translation": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0],
        }],
        "materials": [{
            "id": "mat", "base_color": [1.0, 1.0, 1.0], "metallic": 0.0,
            "roughness": 0.5, "texture_slots": [],
        }],
        "cameras": [{
            "id": "cam", "position": [0.0, 0.0, 5.0], "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0], "projection": "perspective", "lens": 50.0,
            "clip_near": 0.1, "clip_far": 100.0,
        }],
        "views": [{
            "id": "front", "camera_id": "cam", "targets": ["front_00.png"],
            "width": 16, "height": 16,
        }],
        "lights": [{
            "id": "key", "light_type": "sun", "position": [0.0, 0.0, 0.0],
            "direction": [0.0, 0.0, -1.0], "color": [1.0, 1.0, 1.0],
            "energy": 1.0, "attenuation": 0.0,
        }],
    }))
    .expect("positive scene")
}

fn set(scene: &ValidatedScene) -> RenderSet {
    RenderSet {
        scene_spec_sha256: scene.digest.clone(),
        engine: EnginePins {
            target: "blender_cycles_cpu".to_owned(),
            recipe_version: "1".to_owned(),
            recipe_sha256: digest('c'),
            blender_version: "blender 4.5".to_owned(),
        },
        renders: vec![RenderRef {
            view_id: "front".to_owned(),
            path: "i000/front_00.png".to_owned(),
            width: 16,
            height: 16,
            artifact_id: digest('d'),
            sha256: digest('d'),
            seed: 1,
        }],
    }
}

fn sidecar(scene: &ValidatedScene) -> Value {
    let set = set(scene);
    let render = &set.renders[0];
    json!({
        "schema": CRITIQUE_SCHEMA,
        "scene_spec_sha256": scene.digest,
        "engine": {
            "target": set.engine.target,
            "recipe_version": set.engine.recipe_version,
            "recipe_sha256": set.engine.recipe_sha256,
            "blender_version": set.engine.blender_version,
        },
        "renders": [{
            "view_id": render.view_id, "path": render.path, "width": render.width,
            "height": render.height, "artifact_id": render.artifact_id,
            "sha256": render.sha256, "seed": render.seed,
        }],
        "findings": [{
            "id": "f1", "severity": "warn", "category": "composition",
            "message": "move the cube to the right",
            "view_ids": ["front"], "object_ids": ["cube"],
        }],
        "edits": [{
            "id": "e1", "op": OP_SET_TRANSFORM, "target_id": "cube",
            "value": { "translation": [1.0, 0.0, 0.0] },
        }],
    })
}

#[test]
fn valid_sidecar_applies_one_closed_edit() {
    let scene = scene();
    let bytes = serde_json::to_vec(&sidecar(&scene)).expect("serialize");
    let parsed = validate_sidecar(&bytes, &set(&scene), &scene).expect("valid sidecar");
    assert_eq!(parsed.findings.len(), 1);
    let edited = apply_edits(&scene, &parsed.edits).expect("edit applies");
    assert!(
        edited.spec.objects[0]
            .translation
            .iter()
            .zip([1.0, 0.0, 0.0])
            .all(|(found, expected)| (found - expected).abs() < f64::EPSILON)
    );
    assert_ne!(edited.digest, scene.digest);
}

#[test]
fn unknown_fields_duplicate_ids_and_bad_refs_are_named() {
    let scene = scene();
    let mut value = sidecar(&scene);
    value["surprise"] = json!(1);
    let error = validate_sidecar(
        &serde_json::to_vec(&value).expect("serialize"),
        &set(&scene),
        &scene,
    )
    .expect_err("unknown field");
    assert!(matches!(error, CritiqueError::UnknownField(_)), "{error}");

    let mut value = sidecar(&scene);
    value["edits"][0]["id"] = json!("f1");
    let error = validate_sidecar(
        &serde_json::to_vec(&value).expect("serialize"),
        &set(&scene),
        &scene,
    )
    .expect_err("duplicate id");
    assert!(matches!(error, CritiqueError::DuplicateId(_)), "{error}");

    let mut value = sidecar(&scene);
    value["findings"][0]["view_ids"] = json!(["back"]);
    let error = validate_sidecar(
        &serde_json::to_vec(&value).expect("serialize"),
        &set(&scene),
        &scene,
    )
    .expect_err("unknown view");
    assert!(matches!(error, CritiqueError::UnknownView(_)), "{error}");

    let mut value = sidecar(&scene);
    value["scene_spec_sha256"] = json!(digest('e'));
    let error = validate_sidecar(
        &serde_json::to_vec(&value).expect("serialize"),
        &set(&scene),
        &scene,
    )
    .expect_err("hash mismatch");
    assert!(
        matches!(error, CritiqueError::SceneHashMismatch { .. }),
        "{error}"
    );
}

#[test]
fn unsafe_edits_and_wrong_pins_are_refused() {
    let scene = scene();
    let mut value = sidecar(&scene);
    value["edits"][0]["value"] = json!({ "translation": [f64::INFINITY, 0.0, 0.0] });
    let bytes = serde_json::to_vec(&value).expect("serialize");
    let error = validate_sidecar(&bytes, &set(&scene), &scene).expect_err("unsafe value");
    assert!(matches!(error, CritiqueError::UnsafeValue(_)), "{error}");

    let mut value = sidecar(&scene);
    value["engine"]["recipe_version"] = json!("2");
    let error = validate_sidecar(
        &serde_json::to_vec(&value).expect("serialize"),
        &set(&scene),
        &scene,
    )
    .expect_err("pin mismatch");
    assert!(
        matches!(error, CritiqueError::EnginePinMismatch("recipe_version")),
        "{error}"
    );
}
