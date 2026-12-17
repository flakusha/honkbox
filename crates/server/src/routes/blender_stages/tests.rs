use super::*;
use serde_json::json;

fn test_artifacts() -> (crate::artifacts::Registry, std::path::PathBuf) {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-stage-map-{}", ulid::Ulid::new()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let registry = crate::artifacts::Registry::new(
        Some(dir.clone()),
        crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
    );
    (registry, dir)
}

/// Every public tagged op is a wire object, round-trips as the same
/// tagged record, and converts to the internal recipe stage at the
/// adapter boundary — without exposing an internal stage name.
#[test]
fn every_public_tagged_op_converts() {
    let (artifacts, dir) = test_artifacts();
    let texture = artifacts
        .put_bytes(b"texture", "image/png")
        .expect("store texture");
    let texture_path = artifacts
        .stored_blob(&texture.id)
        .expect("stored texture")
        .0;
    let cases = [
        (
            json!({"op": "uv_unpack", "margin": 0.5}),
            AssetStage::UvUnpack { margin: 0.5 },
        ),
        (json!({"op": "uv_pack"}), AssetStage::UvPack),
        (
            json!({"op": "voxel_remesh", "voxel_size": 0.5}),
            AssetStage::VoxelRemesh { voxel_size: 0.5 },
        ),
        (
            json!({"op": "quadriflow", "target_faces": 100}),
            AssetStage::Quadriflow { target_faces: 100 },
        ),
        (
            json!({"op": "attach_texture", "image_id": texture.id, "node": "Image"}),
            AssetStage::AttachTexture {
                image: texture_path,
                node: "Image".to_owned(),
            },
        ),
        (
            json!({"op": "bake", "maps": ["color", "normal", "roughness", "metallic", "ao", "height"], "resolution": 64}),
            AssetStage::Bake {
                maps: vec![
                    BakeMap::Color,
                    BakeMap::Normal,
                    BakeMap::Roughness,
                    BakeMap::Metallic,
                    BakeMap::Ao,
                    BakeMap::Height,
                ],
                resolution: 64,
            },
        ),
        (json!({"op": "export_glb"}), AssetStage::ExportGlb),
        (
            json!({"op": "turntable", "frames": 4, "resolution": 64}),
            AssetStage::Turntable {
                frames: 4,
                resolution: 64,
            },
        ),
        (
            json!({"op": "thumbnail", "frames": 2, "resolution": 32}),
            AssetStage::Thumbnail {
                frames: 2,
                resolution: 32,
            },
        ),
    ];
    for (wire, expected) in cases {
        assert!(wire.is_object(), "public stages are tagged objects: {wire}");
        let stage: BlenderStage = serde_json::from_value(wire.clone()).expect("tagged op");
        assert_eq!(serde_json::to_value(&stage).expect("echo"), wire);
        assert_eq!(map_stage(&stage, &artifacts).expect("converts"), expected);
    }
    std::fs::remove_dir_all(dir).ok();
}

/// Unknown ops and stale array/tuple stage shapes are rejected at the
/// public boundary; the route turns that serde rejection into the named
/// `blender_request_invalid` 400.
#[test]
fn unknown_op_and_legacy_stage_shapes_are_rejected() {
    let err = serde_json::from_value::<BlenderStage>(json!({"op": "not_a_public_op"}))
        .expect_err("unknown op");
    assert!(err.to_string().contains("unknown variant"), "{err}");
    assert!(
        serde_json::from_value::<BlenderStage>(json!([{"op": "uv_unpack", "margin": 0.5}]))
            .is_err(),
        "array/tuple stages are not public"
    );
}
