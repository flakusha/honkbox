use super::*;
use crate::critique::{CRITIQUE_SCHEMA, OP_SET_TRANSFORM};
use serde_json::json;

/// A fake "Blender": a Python recipe that writes deterministic PNGs, a
/// render manifest and a result document without bpy or a GPU.
#[cfg(unix)]
const FAKE_BLENDER: &str = r#"#!/usr/bin/env python3
import hashlib, json, struct, sys, zlib
from pathlib import Path

job_path, result_path, out_dir = sys.argv[-3:]
job = json.loads(Path(job_path).read_text())
out = Path(out_dir)

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

rows = []
prefix = "i%03d" % job["round"]
views = job["scene"]["views"]
for view in views:
    w, h = view["width"], view["height"]
    raw = b"".join(b"\x00" + bytes([y % 256, x % 256, 128]) * w for y in range(h) for x in [0])
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw))
           + chunk(b"IEND", b""))
    name = view["targets"][0]
    target = out / name
    target.write_bytes(png)
    rows.append({"view_id": view["id"], "path": prefix + "/" + name, "width": w, "height": h,
                 "sha256": hashlib.sha256(png).hexdigest()})
    print("HONKBOX_PROGRESS=" + json.dumps({"stage": "render", "event": "done"}), flush=True)

manifest = out / "renders.json"
manifest.write_text(json.dumps({"scene_spec_sha256": job["scene_spec_sha256"], "renders": rows}))
Path(result_path).write_text(json.dumps({
    "artifacts": [{"path": str(out / row["path"].split("/", 1)[1]), "kind": "render"} for row in rows]
                 + [{"path": str(manifest), "kind": "render_manifest"}],
    "warnings": [], "tool_version": "fake 1.0",
}))
"#;

#[cfg(unix)]
fn fake_blender(tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = test_dir(&format!("fake-{tag}"));
    let path = dir.join("blender");
    std::fs::write(&path, FAKE_BLENDER).expect("fake recipe");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

fn digest(fill: char) -> String {
    std::iter::repeat_n(fill, 64).collect()
}

fn spec(edge: u32) -> Value {
    let mesh = digest('a');
    json!({
        "schema_version": scene_spec::SCHEMA_ID,
        "seed": 42_u64,
        "engine_target": ENGINE_TARGET,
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
        "views": [
            { "id": "front", "camera_id": "cam", "targets": ["front.png"], "width": edge, "height": edge },
            { "id": "side", "camera_id": "cam", "targets": ["side.png"], "width": edge, "height": edge },
            { "id": "top", "camera_id": "cam", "targets": ["top.png"], "width": edge, "height": edge },
        ],
        "lights": [{
            "id": "key", "light_type": "sun", "position": [0.0, 0.0, 0.0],
            "direction": [0.0, 0.0, -1.0], "color": [1.0, 1.0, 1.0],
            "energy": 1.0, "attenuation": 0.0,
        }],
    })
}

fn job(tag: &str, edge: u32) -> (RenderJob, PathBuf) {
    let dir = test_dir(tag);
    let asset = dir.join("mesh.bin");
    std::fs::write(&asset, b"mesh bytes").expect("staged mesh");
    let mut assets = BTreeMap::new();
    assets.insert(digest('a'), asset);
    (
        RenderJob {
            scene: spec(edge),
            asset_paths: assets,
            output_dir: dir.join("out"),
            threads: 2,
        },
        dir,
    )
}

fn sidecar_for(renders: &[RenderRef], edits: &Value) -> Vec<u8> {
    let engine = json!({
        "target": ENGINE_TARGET,
        "recipe_version": RECIPE_VERSION,
        "recipe_sha256": sha256_hex(RECIPE.as_bytes()),
        "blender_version": "fake 1.0",
    });
    let rows: Vec<Value> = renders
        .iter()
        .map(|r| {
            json!({
                "view_id": r.view_id, "path": r.path, "width": r.width, "height": r.height,
                "artifact_id": r.artifact_id, "sha256": r.sha256, "seed": r.seed,
            })
        })
        .collect();
    serde_json::to_vec(&json!({
        "schema": CRITIQUE_SCHEMA,
        "scene_spec_sha256": renders.first().map(|_| digest_scene()).unwrap_or_default(),
        "engine": engine,
        "renders": rows,
        "findings": [],
        "edits": edits,
    }))
    .expect("sidecar bytes")
}

/// The digest of the small scene fixture, derived once from its canonical
/// bytes (the same value the render loop writes into its manifest).
fn digest_scene() -> String {
    let scene = scene_spec::validate(&spec(1)).expect("valid scene");
    scene.digest
}

#[cfg(unix)]
#[test]
fn no_critic_renders_the_view_plan_and_replay_is_stable() {
    let bin = fake_blender("single");
    let (render_job, dir) = job("single", 1);
    let cancel = AtomicBool::new(false);
    let mut render = RenderLoop::new(render_job, Box::new(NoCritic)).expect("valid job");
    render
        .run(&bin, Duration::from_secs(20), &cancel)
        .expect("fake render");
    let ids: Vec<&str> = render.rounds()[0]
        .renders
        .iter()
        .map(|r| r.view_id.as_str())
        .collect();
    assert_eq!(ids, ["front", "side", "top"]);
    assert_eq!(render.progress().len(), 3);
    assert_eq!(render.artifacts().len(), 4);
    for name in ["front.png", "side.png", "top.png"] {
        assert!(dir.join("out").join("i000").join(name).is_file(), "{name}");
    }
    let first = render.replay().expect("replay");
    assert_eq!(first["iterations"].as_array().map(Vec::len), Some(1));
    assert_eq!(first["iterations"][0]["iteration"], 0);

    let (again, _) = job("single-repeat", 1);
    let mut second = RenderLoop::new(again, Box::new(NoCritic)).expect("valid job");
    second
        .run(&bin, Duration::from_secs(20), &cancel)
        .expect("fake render");
    assert_eq!(first, second.replay().expect("repeatable replay"));
}

#[cfg(unix)]
#[test]
fn recorded_critic_applies_an_edit_and_rerenders_the_same_plan() {
    let bin = fake_blender("critique");
    let (first_job, _) = job("critique-first", 1);
    let cancel = AtomicBool::new(false);
    let mut first = RenderLoop::new(first_job, Box::new(NoCritic)).expect("valid job");
    first
        .run(&bin, Duration::from_secs(20), &cancel)
        .expect("first round");
    let sidecar = sidecar_for(
        &first.rounds()[0].renders,
        &json!([{
            "id": "e1", "op": OP_SET_TRANSFORM, "target_id": "cube",
            "value": { "translation": [1.0, 0.0, 0.0] },
        }]),
    );

    let (job, dir) = job("critique-second", 1);
    let mut render =
        RenderLoop::new(job, Box::new(RecordedCritic(vec![sidecar]))).expect("valid job");
    render
        .run(&bin, Duration::from_secs(20), &cancel)
        .expect("two rounds");
    assert_eq!(render.rounds().len(), 2);
    assert_eq!(render.rounds()[0].renders.len(), 3);
    assert_eq!(render.rounds()[1].renders.len(), 3);
    assert!(dir.join("out").join("i001").join("front.png").is_file());
    let trace = render.replay().expect("replay");
    let iterations = trace["iterations"].as_array().expect("iterations");
    assert_eq!(iterations.len(), 2);
    assert_eq!(iterations[0]["edits_applied"][0], "e1");
    assert_ne!(
        iterations[0]["scene_spec_sha256"],
        iterations[1]["scene_spec_sha256"]
    );
}

#[cfg(unix)]
#[test]
fn invalid_sidecar_fails_before_the_critique_is_promoted() {
    let bin = fake_blender("bad-critique");
    let (job, dir) = job("bad-critique", 1);
    let cancel = AtomicBool::new(false);
    let mut first = RenderLoop::new(job.clone(), Box::new(NoCritic)).expect("valid job");
    first
        .run(&bin, Duration::from_secs(20), &cancel)
        .expect("first round");
    let sidecar = sidecar_for(
        &first.rounds()[0].renders,
        &json!([{ "id": "e1", "op": "shell", "target_id": "cube", "value": 1 }]),
    );
    let mut render =
        RenderLoop::new(job, Box::new(RecordedCritic(vec![sidecar]))).expect("valid job");
    assert!(matches!(
        render.run(&bin, Duration::from_secs(20), &cancel),
        Err(RenderError::Critique(_))
    ));
    assert!(!dir.join("out").join("i000").join(CRITIQUE_FILE).exists());
}

#[cfg(unix)]
#[test]
fn an_absent_binary_names_the_missing_tool() {
    let (job, dir) = job("absent-bin", 1);
    let missing = dir.join("no-such-blender");
    let error = RenderLoop::new(job, Box::new(NoCritic))
        .expect("valid job")
        .run(&missing, Duration::from_secs(2), &AtomicBool::new(false))
        .expect_err("no binary");
    assert_eq!(error, RenderError::Recipe(RecipeError::NotInstalled));
    assert!(error.to_string().contains("not installed"), "{error}");
}

#[test]
fn bounds_reject_a_missing_required_view() {
    let (mut job, _) = job("bounds", 1);
    job.scene["views"] = json!([{
        "id": "front", "camera_id": "cam", "targets": ["front.png"],
        "width": 1, "height": 1,
    }]);
    assert!(matches!(
        RenderLoop::new(job, Box::new(NoCritic)),
        Err(RenderError::MissingOutput(id)) if id == "side"
    ));
}

#[test]
#[ignore = "opt-in local Blender; no CI binary or model download"]
fn live_blender_fixed_views() {
    let bin = PathBuf::from(std::env::var("HONKBOX_BLENDER").unwrap_or_else(|_| "blender".into()));
    let (job, dir) = job("live", 64);
    let cancel = AtomicBool::new(false);
    let mut render = RenderLoop::new(job, Box::new(NoCritic)).expect("valid job");
    render
        .run(&bin, Duration::from_secs(300), &cancel)
        .expect("live render");
    assert_eq!(render.rounds()[0].renders.len(), 3);
    for name in ["front.png", "side.png", "top.png"] {
        let bytes = std::fs::read(dir.join("out").join("i000").join(name)).expect("live PNG");
        assert_eq!(crate::recipe::png_dimensions(&bytes), Some((64, 64)));
    }
}
