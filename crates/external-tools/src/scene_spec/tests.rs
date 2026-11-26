#![allow(clippy::shadow_unrelated)] // each case starts from a fresh fixture

use super::*;
use serde_json::json;

/// A lowercase hex digest of `fill` repeated 64 times.
fn digest(fill: char) -> String {
    std::iter::repeat_n(fill, 64).collect()
}

/// One cube, one material, one camera, one light and three views.
fn valid_spec_value() -> Value {
    let mesh = digest('a');
    let albedo = digest('b');
    json!({
        "schema_version": SCHEMA_ID,
        "seed": 42_u64,
        "engine_target": ENGINE_TARGET_V1,
        "assets": [
            { "asset_id": mesh.clone(), "sha256": mesh.clone(), "role": "mesh" },
            { "asset_id": albedo.clone(), "sha256": albedo.clone(), "role": "albedo" },
        ],
        "objects": [{
            "id": "cube",
            "asset_id": mesh,
            "parent_id": Value::Null,
            "material_id": "mat",
            "translation": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0],
            "scale": [1.0, 1.0, 1.0],
        }],
        "materials": [{
            "id": "mat",
            "base_color": [0.8, 0.8, 0.8],
            "metallic": 0.0,
            "roughness": 0.5,
            "texture_slots": [{ "role": "albedo", "asset_id": albedo }],
        }],
        "cameras": [{
            "id": "cam",
            "position": [0.0, 0.0, 5.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "projection": "perspective",
            "lens": 50.0,
            "clip_near": 0.1,
            "clip_far": 100.0,
        }],
        "views": [
            { "id": "front", "camera_id": "cam", "targets": ["front_00.png"], "width": 512, "height": 512 },
            { "id": "side", "camera_id": "cam", "targets": ["side_00.png"], "width": 512, "height": 512 },
            { "id": "top", "camera_id": "cam", "targets": ["top_00.png"], "width": 512, "height": 512 },
        ],
        "lights": [{
            "id": "key",
            "light_type": "area",
            "position": [2.0, 3.0, 4.0],
            "direction": [0.0, 0.0, -1.0],
            "color": [1.0, 1.0, 1.0],
            "energy": 100.0,
            "attenuation": 0.0,
        }],
    })
}

/// Assert that validation fails with one named code.
fn assert_code(value: &Value, expected: &'static str) {
    let error = validate(value).expect_err("expected a validation failure");
    assert_eq!(error.code, expected, "field was {}", error.field);
}

#[test]
fn positive_fixture_validates() {
    let validated = validate(&valid_spec_value()).expect("positive fixture must validate");
    assert_eq!(validated.spec.schema_version, SCHEMA_ID);
    assert_eq!(validated.spec.seed, 42);
    assert_eq!(validated.spec.views.len(), 3);
    assert_eq!(validated.digest.len(), 64);
    assert_eq!(validated.canonical, canonical_json(&validated.spec));
    assert_eq!(validated.view_plan.len(), 3);
    assert_eq!(validated.view_plan[0].view_id, "front");
    assert_eq!(validated.view_plan[0].seeds.len(), 3);
}

#[test]
fn canonical_and_digest_are_stable_across_calls() {
    let value = valid_spec_value();
    let first = validate(&value).expect("first validation");
    let second = validate(&value).expect("second validation");
    assert_eq!(first.canonical, second.canonical);
    assert_eq!(first.digest, second.digest);
    assert_eq!(first.view_plan, second.view_plan);
    assert_eq!(first.digest, sha256_hex(first.canonical.as_bytes()));
    assert_eq!(canonical_json(&first.spec), first.canonical);
}

#[test]
fn view_seed_plan_matches_independent_constants() {
    // Values pinned from an independent SHA-256 computation, not from
    // stage_seed itself: rows are views (front, side, top), columns are
    // stages (setup, render, post), root seed 42.
    let expected = [
        [
            7_366_411_686_369_306_787,
            3_085_301_732_685_394_913,
            16_844_505_829_992_170_166,
        ],
        [
            7_958_119_777_050_355_179,
            9_994_731_610_443_526_223,
            12_813_418_754_949_853_527,
        ],
        [
            3_025_430_085_169_004_684,
            4_790_290_300_609_109_471,
            3_403_621_640_268_555_316,
        ],
    ];
    let validated = validate(&valid_spec_value()).expect("positive fixture");
    for (view_index, plan) in validated.view_plan.iter().enumerate() {
        assert_eq!(plan.seeds.len(), STAGES.len());
        for (stage_index, (stage, seed)) in plan.seeds.iter().enumerate() {
            assert_eq!(stage, STAGES[stage_index]);
            assert_eq!(
                *seed, expected[view_index][stage_index],
                "view {view_index} stage {stage_index}"
            );
        }
    }
}

#[test]
fn malformed_values_are_parse_errors() {
    assert_code(&json!("not an object"), "parse_error");
    let mut value = valid_spec_value();
    value["seed"] = json!("forty-two");
    assert_code(&value, "parse_error");
}

#[test]
fn unsupported_schema_and_target_are_rejected() {
    let mut value = valid_spec_value();
    value["schema_version"] = json!("scene-spec/v2");
    assert_code(&value, "schema_version_unsupported");

    let mut value = valid_spec_value();
    value["engine_target"] = json!("cycles_gpu");
    assert_code(&value, "engine_target_unsupported");
}

#[test]
fn unknown_fields_are_rejected_at_every_level() {
    let mut value = valid_spec_value();
    value["unexpected"] = json!(1);
    assert_code(&value, "unknown_field");

    let mut value = valid_spec_value();
    value["objects"][0]["unexpected"] = json!(1);
    assert_code(&value, "unknown_field");

    let mut value = valid_spec_value();
    value["materials"][0]["texture_slots"][0]["unexpected"] = json!(1);
    assert_code(&value, "unknown_field");
}

#[test]
fn duplicate_ids_are_rejected_within_and_across_collections() {
    let mut value = valid_spec_value();
    let asset = value["assets"][0].clone();
    value["assets"]
        .as_array_mut()
        .expect("asset array")
        .push(asset);
    assert_code(&value, "duplicate_id");

    let mut value = valid_spec_value();
    value["objects"][0]["id"] = json!(digest('a'));
    assert_code(&value, "duplicate_id");
}

#[test]
fn bad_sha_and_digest_mismatch_are_rejected() {
    let mut value = valid_spec_value();
    value["assets"][0]["sha256"] = json!(digest('c'));
    assert_code(&value, "asset_id_digest_mismatch");

    let mut value = valid_spec_value();
    value["assets"][0]["sha256"] = json!("not-hex");
    assert_code(&value, "invalid_sha256");

    let mut value = valid_spec_value();
    value["assets"][0]["asset_id"] = json!(digest('A'));
    assert_code(&value, "invalid_sha256");
}

#[test]
fn unknown_references_are_rejected() {
    let mut value = valid_spec_value();
    value["objects"][0]["asset_id"] = json!(digest('f'));
    assert_code(&value, "unknown_asset");

    let mut value = valid_spec_value();
    value["objects"][0]["material_id"] = json!("missing");
    assert_code(&value, "unknown_material");

    let mut value = valid_spec_value();
    value["objects"][0]["parent_id"] = json!("missing");
    assert_code(&value, "unknown_parent");

    let mut value = valid_spec_value();
    value["views"][0]["camera_id"] = json!("missing");
    assert_code(&value, "unknown_camera");

    let mut value = valid_spec_value();
    value["materials"][0]["texture_slots"][0]["asset_id"] = json!(digest('f'));
    assert_code(&value, "unknown_asset");
}

#[test]
fn a_mesh_texture_role_is_rejected() {
    let mut value = valid_spec_value();
    value["materials"][0]["texture_slots"][0]["role"] = json!("mesh");
    assert_code(&value, "invalid_role");
}

#[test]
fn parenting_cycles_are_rejected() {
    let mut value = valid_spec_value();
    let object = value["objects"][0].clone();
    let mut other = object.clone();
    other["id"] = json!("cube-two");
    value["objects"]
        .as_array_mut()
        .expect("object array")
        .push(other);
    value["objects"][0]["parent_id"] = json!("cube-two");
    value["objects"][1]["parent_id"] = json!("cube");
    assert_code(&value, "parent_cycle");
}

#[test]
fn non_finite_numbers_are_rejected() {
    let mut spec: SceneSpec = serde_json::from_value(valid_spec_value()).expect("parse fixture");
    spec.objects[0].translation[0] = f64::INFINITY;
    assert_eq!(
        validate_spec(spec).expect_err("infinite transform").code,
        "non_finite_number"
    );

    let mut spec: SceneSpec = serde_json::from_value(valid_spec_value()).expect("parse fixture");
    spec.lights[0].energy = f64::NAN;
    assert_eq!(
        validate_spec(spec).expect_err("NaN light energy").code,
        "non_finite_number"
    );
}

#[test]
fn non_positive_scale_is_rejected() {
    for scale in [[0.0, 1.0, 1.0], [-1.0, 1.0, 1.0]] {
        let mut value = valid_spec_value();
        value["objects"][0]["scale"] = json!(scale);
        assert_code(&value, "non_positive_scale");
    }
}

#[test]
fn invalid_camera_and_light_values_are_rejected() {
    let mut value = valid_spec_value();
    value["cameras"][0]["clip_far"] = json!(0.05);
    assert_code(&value, "invalid_camera");

    let mut value = valid_spec_value();
    value["lights"][0]["energy"] = json!(-1.0);
    assert_code(&value, "invalid_light");
}

#[test]
fn invalid_dimensions_are_rejected() {
    for (width, height) in [(0_u64, 512_u64), (512, 8193)] {
        let mut value = valid_spec_value();
        value["views"][0]["width"] = json!(width);
        value["views"][0]["height"] = json!(height);
        assert_code(&value, "invalid_dimensions");
    }
}

#[test]
fn unsafe_targets_are_rejected() {
    for target in [
        "",
        ".",
        "..",
        "/abs.png",
        "a/b.png",
        "a\\b.png",
        "%2f.png",
        "a\u{0001}b",
    ] {
        let mut value = valid_spec_value();
        value["views"][0]["targets"] = json!([target]);
        assert_code(&value, "unsafe_path");
    }
    let mut value = valid_spec_value();
    value["views"][0]["targets"] = json!([]);
    assert_code(&value, "unsafe_path");
}

#[test]
fn collection_limits_are_enforced() {
    let mut value = valid_spec_value();
    let asset = value["assets"][0].clone();
    for _ in 0..256 {
        value["assets"]
            .as_array_mut()
            .expect("asset array")
            .push(asset.clone());
    }
    assert_code(&value, "limit_exceeded");

    let mut value = valid_spec_value();
    let slot = value["materials"][0]["texture_slots"][0].clone();
    for _ in 0..16 {
        value["materials"][0]["texture_slots"]
            .as_array_mut()
            .expect("slot array")
            .push(slot.clone());
    }
    assert_code(&value, "limit_exceeded");

    let targets: Vec<String> = (0..33).map(|index| format!("target-{index}.png")).collect();
    let mut value = valid_spec_value();
    value["views"][0]["targets"] = json!(targets);
    assert_code(&value, "limit_exceeded");

    let mut value = valid_spec_value();
    let view = value["views"][0].clone();
    for index in 0..64 {
        let mut extra = view.clone();
        extra["id"] = json!(format!("view-{index}"));
        value["views"]
            .as_array_mut()
            .expect("view array")
            .push(extra);
    }
    assert_code(&value, "limit_exceeded");
}

#[test]
fn canonical_byte_limit_is_enforced() {
    let mut value = valid_spec_value();
    let object = value["objects"][0].clone();
    let objects: Vec<Value> = (0..300)
        .map(|index| {
            let mut item = object.clone();
            item["id"] = json!("x".repeat(3_900) + &index.to_string());
            item
        })
        .collect();
    value["objects"] = json!(objects);
    assert_code(&value, "limit_exceeded");
}
