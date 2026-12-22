use super::*;
use std::collections::HashSet;

/// One test's temp dir: unique by pid and tag, removed even on panic.
struct BakeTemp(PathBuf);

impl BakeTemp {
    fn new(_tag: &str) -> Self {
        Self(scratch_dir("bake").expect("scratch dir"))
    }
}

impl std::ops::Deref for BakeTemp {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for BakeTemp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A scratch directory for one test.
fn scratch(name: &str) -> BakeTemp {
    BakeTemp::new(name)
}

/// A minimal PNG: valid magic and IHDR, with the requested dimensions.
fn png(width: u32, height: u32) -> Vec<u8> {
    let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
    bytes.extend_from_slice(&13u32.to_be_bytes());
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[8, 6, 0, 0, 0]);
    bytes.extend_from_slice(&0u32.to_be_bytes());
    bytes
}

/// Where a bake map lands for a job.
fn map_path(job: &AssetJob, map: BakeMap) -> PathBuf {
    job.output_dir
        .join(format!("{}_{}.png", job.prefix, map.name()))
}

/// The result JSON a fake recipe writes for the given files. Map artifacts
/// carry the view record the real recipe attaches to every baked map.
fn result(files: &[(&Path, &str)], cancelled: bool) -> String {
    let artifacts: Vec<_> = files
        .iter()
        .map(|(path, kind)| {
            let mut artifact = serde_json::json!({
                "path": path.display().to_string(),
                "kind": kind,
            });
            if *kind == "map" {
                artifact["view_transform"] = serde_json::json!("Standard");
                artifact["display_device"] = serde_json::json!("sRGB");
                artifact["use_cage"] = serde_json::json!(false);
                artifact["ray_distance"] = serde_json::json!(0.0);
            }
            artifact
        })
        .collect();
    serde_json::json!({
        "artifacts": artifacts,
        "warnings": [],
        "cancelled": cancelled,
        "blender_version": "fake 4.5",
    })
    .to_string()
}

/// A fake Blender that writes the given result JSON to its last argument.
fn writing_blender(dir: &Path, body: &str) -> PathBuf {
    fake_blender(
        dir,
        &format!(
            "#!/bin/sh\nresult=\"\"\nfor arg in \"$@\"; do result=\"$arg\"; done\n\
             cat > \"$result\" <<'JSON'\n{body}\nJSON\n"
        ),
    )
}

/// A fake Blender that runs the given shell body.
fn fake_blender(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join("fake-blender.sh");
    std::fs::write(&path, body).expect("fake blender");
    // btrfs keeps a write reference until the writeback lands; exec'ing the
    // script right away would fail with ETXTBSY. Flush it first.
    std::fs::File::open(&path)
        .and_then(|file| file.sync_all())
        .expect("flush");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

/// A job that writes into the given directory.
fn job_for(dir: &Path) -> AssetJob {
    AssetJob {
        source: AssetSource::Primitive {
            primitive: Primitive::Cube,
            size: 2.0,
        },
        stages: vec![AssetStage::Bake {
            maps: vec![BakeMap::Color],
            resolution: 32,
        }],
        output_dir: dir.join("out"),
        prefix: "honkbox_asset".to_string(),
        seed: 7,
    }
}

#[test]
fn a_missing_blender_is_reported_as_not_installed() {
    let dir = scratch("missing");
    let job = job_for(&dir);
    let err = run(
        &job,
        Path::new("/nonexistent/blender"),
        Duration::from_secs(5),
        &AtomicBool::new(false),
    )
    .expect_err("must fail");
    assert_eq!(err, AssetError::NotInstalled);
}

#[test]
fn a_failing_recipe_reports_blenders_own_message() {
    let dir = scratch("failing");
    let bin = fake_blender(
        &dir,
        "#!/bin/sh\necho 'boom: the mesh is broken' >&2\nexit 1\n",
    );
    let job = job_for(&dir);
    let err =
        run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect_err("must fail");
    match &err {
        AssetError::Failed(reason) => {
            assert!(reason.contains("boom: the mesh is broken"), "{reason}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_successful_job_writes_a_manifest_with_hashes() {
    let dir = scratch("ok");
    let artifact = dir.join("map.png");
    std::fs::write(&artifact, png(32, 32)).expect("artifact");
    let bin = fake_blender(
        &dir,
        &format!(
            "#!/bin/sh\nresult=\"\"\nfor arg in \"$@\"; do result=\"$arg\"; done\n\
             cat > \"$result\" <<'JSON'\n\
             {{\"artifacts\": [{{\"path\": \"{}\", \"kind\": \"map\"}}], \
             \"warnings\": [], \"cancelled\": false, \"blender_version\": \"fake 1.0\"}}\n\
             JSON\n\
             echo 'HONKBOX_PROGRESS={{\"stage\": \"bake\", \"event\": \"done\"}}'\n",
            artifact.display()
        ),
    );
    let job = job_for(&dir);
    let manifest =
        run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect("manifest");
    assert_eq!(manifest.blender_version, "fake 1.0");
    assert_eq!(manifest.recipe_version, RECIPE_VERSION);
    assert_eq!(manifest.recipe_sha256.len(), 64);
    assert_eq!(manifest.artifacts.len(), 1);
    assert_eq!(manifest.artifacts[0].bytes, 33);
    assert_eq!(manifest.artifacts[0].sha256, sha256_hex(&png(32, 32)));
    assert_eq!(manifest.progress.len(), 1);
    assert_eq!(manifest.progress[0].stage, "bake");
    assert!(dir.join("out/manifest.json").exists(), "manifest on disk");
    let pin = manifest.sidecar.as_ref().expect("blender pin recorded");
    assert_eq!(pin.tool, "blender");
    assert_eq!(pin.version, "fake 1.0");
    assert_eq!(pin.determinism_class, "contract");
    assert_eq!(
        pin.binary_sha256,
        crate::sidecar_pin::hash_binary_streaming(&bin).expect("hash")
    );
}

#[test]
fn a_floating_blender_pin_is_refused_with_a_named_reject() {
    let dir = scratch("floating-pin");
    let artifact = dir.join("map.png");
    std::fs::write(&artifact, png(32, 32)).expect("artifact");
    let bin = fake_blender(
        &dir,
        &format!(
            "#!/bin/sh\nresult=\"\"\nfor arg in \"$@\"; do result=\"$arg\"; done\n\
             cat > \"$result\" <<JSON\n\
             {{\"artifacts\": [{{\"path\": \"{}\", \"kind\": \"map\"}}], \
             \"warnings\": [], \"cancelled\": false, \"blender_version\": \"nightly\"}}\n\
             JSON\n",
            artifact.display()
        ),
    );
    let job = job_for(&dir);
    let error =
        run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect_err("floating");
    assert!(
        matches!(error, AssetError::Failed(ref reason) if reason.contains("floating blender pin")),
        "{error}"
    );
}

#[test]
fn a_cancel_stops_the_job_at_a_stage_boundary() {
    let dir = scratch("cancel");
    let bin = fake_blender(
        &dir,
        "#!/bin/sh\nprev=\"\"\nlast=\"\"\nfor arg in \"$@\"; do prev=\"$last\"; last=\"$arg\"; done\n\
         job=\"$prev\"\nresult=\"$last\"\nscratch=$(dirname \"$job\")\n\
         while [ ! -f \"$scratch/cancel\" ]; do sleep 0.02; done\n\
         cat > \"$result\" <<'JSON'\n\
         {\"artifacts\": [], \"warnings\": [], \"cancelled\": true, \"blender_version\": \"fake 1.0\"}\n\
         JSON\n",
    );
    let job = job_for(&dir);
    let err =
        run(&job, &bin, Duration::from_secs(10), &AtomicBool::new(true)).expect_err("must fail");
    assert_eq!(err, AssetError::Cancelled);
}

#[test]
fn a_job_that_outlives_its_deadline_is_killed() {
    let dir = scratch("timeout");
    let bin = fake_blender(&dir, "#!/bin/sh\nexec sleep 30\n");
    let job = job_for(&dir);
    let err = run(
        &job,
        &bin,
        Duration::from_millis(200),
        &AtomicBool::new(false),
    )
    .expect_err("must fail");
    assert_eq!(err, AssetError::Timeout(Duration::from_millis(200)));
}

#[test]
fn a_missing_input_mesh_is_reported_before_blender_starts() {
    let dir = scratch("input");
    let mut job = job_for(&dir);
    job.source = AssetSource::File {
        path: dir.join("nope.glb"),
        format: MeshFormat::Glb,
    };
    let err = run(
        &job,
        Path::new("/nonexistent/blender"),
        Duration::from_secs(5),
        &AtomicBool::new(false),
    )
    .expect_err("must fail");
    assert!(matches!(err, AssetError::InputMissing(_)), "{err:?}");
}

#[test]
#[ignore = "needs a local Blender install"]
fn a_real_turntable_renders_one_preview() {
    let dir = scratch("turntable");
    let bin = std::env::var("HONKBOX_BLENDER").unwrap_or_else(|_| "blender".to_string());
    let job = AssetJob {
        source: AssetSource::Primitive {
            primitive: Primitive::Cube,
            size: 2.0,
        },
        stages: vec![AssetStage::Turntable {
            frames: 3,
            resolution: 64,
        }],
        output_dir: dir.join("out"),
        prefix: "honkbox_asset".to_string(),
        seed: 1,
    };
    let manifest = run(
        &job,
        Path::new(&bin),
        Duration::from_secs(600),
        &AtomicBool::new(false),
    )
    .expect("manifest");
    assert_eq!(manifest.artifacts.len(), 1);
    let artifact = &manifest.artifacts[0];
    assert_eq!(artifact.kind, "preview");
    assert!(artifact.path.exists(), "the preview is on disk");
    assert!(artifact.bytes > 0);
    assert_eq!(artifact.sha256.len(), 64);
}

#[test]
#[ignore = "needs a local Blender install"]
fn a_real_bake_produces_maps_and_a_manifest() {
    let dir = scratch("real");
    let bin = std::env::var("HONKBOX_BLENDER").unwrap_or_else(|_| "blender".to_string());
    let job = AssetJob {
        source: AssetSource::Primitive {
            primitive: Primitive::Cube,
            size: 2.0,
        },
        stages: vec![
            AssetStage::UvUnpack { margin: 0.02 },
            AssetStage::Bake {
                maps: vec![BakeMap::Color, BakeMap::Normal],
                resolution: 64,
            },
        ],
        output_dir: dir.join("out"),
        prefix: "honkbox_asset".to_string(),
        seed: 1,
    };
    let manifest = run(
        &job,
        Path::new(&bin),
        Duration::from_secs(600),
        &AtomicBool::new(false),
    )
    .expect("manifest");
    assert_eq!(manifest.artifacts.len(), 2);
    for artifact in &manifest.artifacts {
        assert!(
            artifact.path.exists(),
            "{} missing",
            artifact.path.display()
        );
        assert_eq!(artifact.sha256.len(), 64);
    }
    assert!(dir.join("out/manifest.json").exists(), "manifest on disk");
}

#[test]
fn emitted_pngs_have_valid_magic_and_exact_dimensions() {
    let dir = scratch("dims");
    let job = job_for(&dir);
    std::fs::create_dir_all(&job.output_dir).expect("out dir");
    let map = map_path(&job, BakeMap::Color);
    let bytes = png(8, 12);
    std::fs::write(&map, &bytes).expect("map");
    let result_path = dir.join("result.json");
    std::fs::write(&result_path, result(&[(&map, "map")], false)).expect("result");
    let files = RecipeFiles {
        script: dir.join("blender_asset.py"),
        job: dir.join("job.json"),
        result: result_path.clone(),
        cancel: dir.join("cancel"),
    };
    let contract = plan_bake(&job, Path::new("/usr/bin/blender"), &files).expect("contract");
    let bake = build_bake_manifest(&contract, &result_path).expect("bake manifest");
    assert_eq!(png_dimensions(&bytes).expect("png"), (8, 12));
    assert_eq!(bake.artifacts.len(), 1);
    assert_eq!(bake.artifacts[0].width, 8);
    assert_eq!(bake.artifacts[0].height, 12);

    let mut bad = bytes;
    bad[1] = 0;
    assert!(png_dimensions(&bad).is_err(), "bad magic must be rejected");
}

#[test]
fn the_bake_manifest_chains_hashes_versions_and_argv() {
    let dir = scratch("chain");
    let job = job_for(&dir);
    std::fs::create_dir_all(&job.output_dir).expect("out dir");
    let map = map_path(&job, BakeMap::Color);
    let bytes = png(16, 16);
    std::fs::write(&map, &bytes).expect("map");
    let bin = writing_blender(&dir, &result(&[(&map, "map")], false));
    run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect("run");

    let raw = std::fs::read_to_string(job.output_dir.join("bake-manifest.json"))
        .expect("bake sidecar on disk");
    let bake: BakeManifest = serde_json::from_str(&raw).expect("decode sidecar");
    assert_eq!(bake.manifest, MANIFEST_VERSION);
    assert_eq!(bake.blender_version, "fake 4.5");
    assert_eq!(bake.artifacts.len(), 1);
    let artifact = &bake.artifacts[0];
    assert_eq!(artifact.sha256, sha256_hex(&bytes));
    assert_eq!(artifact.tool_version, "fake 4.5");
    assert_eq!(artifact.role, "albedo");
    assert_eq!(artifact.colorspace, "srgb");
    assert_eq!(
        bake.contract.source_hash,
        sha256_hex(&serde_json::to_vec(&job.source).expect("source json"))
    );
    assert_eq!(bake.contract.uv_map, "UVMap");
    assert_eq!(bake.contract.bake_type, BakeType::CpuCycles);
    assert_eq!(bake.contract.settings, BakeSettings::default());
    assert_eq!(bake.contract.recipe_version, RECIPE_VERSION);
    assert_eq!(bake.contract.recipe_sha256, recipe_sha256());
    assert_eq!(bake.contract.argv[0], bin.display().to_string());
    assert!(
        bake.contract
            .argv
            .iter()
            .any(|arg| arg == "--python-exit-code")
    );
}

#[test]
fn every_extended_map_and_thumbnail_has_a_role() {
    let dir = scratch("roles");
    let mut job = job_for(&dir);
    let baked = [
        BakeMap::Color,
        BakeMap::Normal,
        BakeMap::Roughness,
        BakeMap::Ao,
    ];
    // Metallic and height have no bake pass; a result an external driver
    // produced anyway still gets its role from the artifact file name.
    let maps = [
        BakeMap::Color,
        BakeMap::Normal,
        BakeMap::Roughness,
        BakeMap::Metallic,
        BakeMap::Ao,
        BakeMap::Height,
    ];
    job.stages = vec![
        AssetStage::UvUnpack { margin: 0.01 },
        AssetStage::Bake {
            maps: baked.to_vec(),
            resolution: 8,
        },
        AssetStage::Thumbnail {
            frames: 2,
            resolution: 8,
        },
    ];
    std::fs::create_dir_all(&job.output_dir).expect("out dir");
    let mut files: Vec<(PathBuf, &str)> = Vec::new();
    for map in maps {
        let path = map_path(&job, map);
        std::fs::write(&path, png(8, 8)).expect("map");
        files.push((path, "map"));
    }
    let still = job.output_dir.join(format!("{}_thumbnail.png", job.prefix));
    std::fs::write(&still, png(8, 8)).expect("still");
    files.push((still, "preview"));
    for frame in 0..2 {
        let path = job
            .output_dir
            .join(format!("{}_thumbnail_{frame:02}.png", job.prefix));
        std::fs::write(&path, png(8, 8)).expect("frame");
        files.push((path, "preview"));
    }
    let refs: Vec<(&Path, &str)> = files
        .iter()
        .map(|(path, kind)| (path.as_path(), *kind))
        .collect();
    let bin = writing_blender(&dir, &result(&refs, false));
    run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect("run");

    let raw = std::fs::read_to_string(job.output_dir.join("bake-manifest.json"))
        .expect("bake sidecar on disk");
    let bake: BakeManifest = serde_json::from_str(&raw).expect("decode sidecar");
    let roles: HashSet<_> = bake
        .artifacts
        .iter()
        .map(|item| item.role.as_str())
        .collect();
    assert_eq!(
        roles,
        HashSet::from([
            "albedo",
            "normal",
            "rough",
            "metal",
            "ao",
            "height",
            "thumbnail"
        ])
    );
    assert_eq!(bake.artifacts.len(), 9);
    assert!(
        bake.artifacts
            .iter()
            .all(|item| item.width == 8 && item.height == 8)
    );
}

#[test]
fn the_bake_manifest_records_the_view_settings_per_map() {
    let dir = scratch("view");
    let job = job_for(&dir);
    std::fs::create_dir_all(&job.output_dir).expect("out dir");
    let map = map_path(&job, BakeMap::Color);
    std::fs::write(&map, png(16, 16)).expect("map");
    let bin = writing_blender(&dir, &result(&[(&map, "map")], false));
    run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect("run");

    let raw = std::fs::read_to_string(job.output_dir.join("bake-manifest.json"))
        .expect("bake sidecar on disk");
    let bake: BakeManifest = serde_json::from_str(&raw).expect("decode sidecar");
    let artifact = &bake.artifacts[0];
    assert_eq!(artifact.view.view_transform, "Standard");
    assert_eq!(artifact.view.display_device, "sRGB");
    assert!(!artifact.view.use_cage);
    assert_eq!(artifact.view.ray_distance, 0.0);
    assert!(
        raw.contains("\"view_transform\": \"Standard\""),
        "recorded on disk"
    );
}

#[test]
fn a_result_without_a_view_record_keeps_the_pinned_lineage() {
    let dir = scratch("view-default");
    let job = job_for(&dir);
    std::fs::create_dir_all(&job.output_dir).expect("out dir");
    let map = map_path(&job, BakeMap::Color);
    std::fs::write(&map, png(16, 16)).expect("map");
    let body = serde_json::json!({
        "artifacts": [{"path": map.display().to_string(), "kind": "map"}],
        "warnings": [],
        "cancelled": false,
        "blender_version": "fake 4.5",
    })
    .to_string();
    let bin = writing_blender(&dir, &body);
    run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect("run");

    let bake: BakeManifest = serde_json::from_str(
        &std::fs::read_to_string(job.output_dir.join("bake-manifest.json")).expect("sidecar"),
    )
    .expect("decode sidecar");
    assert_eq!(bake.artifacts[0].view.view_transform, BAKE_VIEW_TRANSFORM);
    assert_eq!(bake.artifacts[0].view.display_device, BAKE_DISPLAY_DEVICE);
    assert!(!bake.artifacts[0].view.use_cage);
}

/// The pinned pass table: each supported map is exactly the documented
/// Blender bake pass, every one of them is a member of the bake pass enum the
/// supported builds (2.83/3.6/4.5) expose, and the two DTO maps no build can
/// bake have no mapping at all.
#[test]
fn the_bake_pass_table_matches_the_pinned_blender_enum() {
    // bpy_types_enum_items/bake_pass_type_items.
    const BLENDER_PASSES: &[&str] = &[
        "COMBINED",
        "AO",
        "SHADOW",
        "POSITION",
        "NORMAL",
        "UV",
        "ROUGHNESS",
        "EMIT",
        "ENVIRONMENT",
        "DIFFUSE",
        "GLOSSY",
        "TRANSMISSION",
    ];
    let pinned = [
        (BakeMap::Color, "DIFFUSE"),
        (BakeMap::Normal, "NORMAL"),
        (BakeMap::Roughness, "ROUGHNESS"),
        (BakeMap::Ao, "AO"),
    ];
    for (map, pass) in pinned {
        assert_eq!(recipe_bake_pass(map), Some(pass), "{}", map.name());
        assert!(
            BLENDER_PASSES.contains(&pass),
            "{pass} is not a Blender bake pass"
        );
    }
    for map in [BakeMap::Metallic, BakeMap::Height] {
        assert_eq!(
            recipe_bake_pass(map),
            None,
            "{} must not be mapped onto a pass",
            map.name()
        );
    }
}

/// A stub-`bpy` harness that drives the embedded recipe's bake dispatch
/// without Blender: it records every `bpy.ops.object.bake(type=...)`, proves
/// each supported map runs its pinned pass, and proves an unbakeable map is
/// refused by name BEFORE any bake is recorded.
const BAKE_DISPATCH_HARNESS: &str = r#"
"""Drive the embedded recipe's bake dispatch without Blender."""
import importlib.util
import os
import sys
import types

calls = []


class Nodes:
    def __init__(self):
        self.active = None

    def new(self, kind):
        return types.SimpleNamespace(image=None, location=None)


class Image:
    def __init__(self, name=None, width=None, height=None):
        self.name = name
        self.filepath_raw = None
        self.file_format = None

    def save(self):
        with open(self.filepath_raw, "wb") as handle:
            handle.write(b"png")


class Scene:
    def __init__(self):
        self.render = types.SimpleNamespace(engine=None)
        self.cycles = types.SimpleNamespace(device=None, samples=None, use_denoising=None)
        self.view_settings = types.SimpleNamespace(view_transform=None, display_device=None)


bpy = types.ModuleType("bpy")
bpy.context = types.SimpleNamespace(
    scene=Scene(),
    view_layer=types.SimpleNamespace(objects=types.SimpleNamespace(active=None)),
)
bpy.data = types.SimpleNamespace(images=types.SimpleNamespace(new=Image))
bpy.ops = types.SimpleNamespace(
    object=types.SimpleNamespace(
        select_all=lambda **kwargs: None,
        bake=lambda **kwargs: calls.append(kwargs["type"]),
    )
)
sys.modules["bpy"] = bpy
mathutils = types.ModuleType("mathutils")
mathutils.Vector = object
sys.modules["mathutils"] = mathutils


def load(path):
    spec = importlib.util.spec_from_file_location("honkbox_blender_asset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def target():
    tree = types.SimpleNamespace(nodes=Nodes())
    material = types.SimpleNamespace(node_tree=tree)
    data = types.SimpleNamespace(uv_layers=[object()], materials=[material])
    return types.SimpleNamespace(data=data, select_set=lambda selected: None)


def main():
    recipe = load(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    expected = {"color": "DIFFUSE", "normal": "NORMAL", "roughness": "ROUGHNESS", "ao": "AO"}
    assert recipe.BAKE_TYPES == expected, recipe.BAKE_TYPES
    assert tuple(recipe.BAKE_SUPPORTED) == tuple(expected), recipe.BAKE_SUPPORTED
    assert set(recipe.BAKE_UNSUPPORTED) == {"metallic", "height"}, recipe.BAKE_UNSUPPORTED
    assert not set(recipe.BAKE_UNSUPPORTED) & set(recipe.BAKE_TYPES)
    for name, pass_type in expected.items():
        del calls[:]
        recipe.bake_maps(target(), [name], 8, out, "asset")
        assert calls == [pass_type], (name, calls)
    del calls[:]
    recipe.bake_maps(target(), list(expected), 8, out, "asset")
    assert calls == list(expected.values()), calls
    for name in ("metallic", "height"):
        del calls[:]
        try:
            recipe.bake_maps(target(), ["color", name], 8, out, "asset")
        except recipe.RecipeError as error:
            assert name in str(error) and "unsupported bake map" in str(error), error
        else:
            raise AssertionError("an unbakeable map must be refused: " + name)
        assert calls == [], (name, calls)
    print("bake dispatch proof ok")


if __name__ == "__main__":
    main()
"#;

#[test]
fn every_supported_bake_map_executes_its_pinned_pass() {
    let dir = scratch("bake-dispatch");
    let recipe = dir.join("blender_asset.py");
    std::fs::write(&recipe, RECIPE).expect("recipe source");
    let harness = dir.join("bake_dispatch.py");
    std::fs::write(&harness, BAKE_DISPATCH_HARNESS).expect("harness source");
    let output = std::process::Command::new("python3")
        .arg(&harness)
        .arg(&recipe)
        .arg(dir.join("out"))
        .output()
        .expect("run the bake dispatch proof");
    assert!(
        output.status.success(),
        "bake dispatch proof failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn a_map_without_a_pinned_bake_pass_is_refused_before_blender_starts() {
    let dir = scratch("no-pass");
    for map in [BakeMap::Metallic, BakeMap::Height] {
        let mut job = job_for(&dir);
        job.stages = vec![
            AssetStage::UvUnpack { margin: 0.01 },
            AssetStage::Bake {
                maps: vec![BakeMap::Color, map],
                resolution: 8,
            },
        ];
        let err = run(
            &job,
            Path::new("/nonexistent/blender"),
            Duration::from_secs(5),
            &AtomicBool::new(false),
        )
        .expect_err("must fail");
        assert!(
            matches!(&err, AssetError::InvalidJob(reason)
                if reason.contains(map.name()) && reason.contains("no bake pass")),
            "{err:?}"
        );
    }
}

#[test]
fn a_bake_without_a_uv_source_is_rejected_before_blender_starts() {
    let dir = scratch("no-uv");
    let mesh = dir.join("mesh.glb");
    std::fs::write(&mesh, b"glb").expect("mesh");
    let mut job = job_for(&dir);
    job.source = AssetSource::File {
        path: mesh,
        format: MeshFormat::Glb,
    };
    let err = run(
        &job,
        Path::new("/nonexistent/blender"),
        Duration::from_secs(5),
        &AtomicBool::new(false),
    )
    .expect_err("must fail");
    assert!(
        matches!(&err, AssetError::InvalidJob(reason) if reason.contains("UV")),
        "{err:?}"
    );
}

#[test]
fn overlapping_bake_targets_are_rejected_before_blender_starts() {
    let dir = scratch("overlap");
    let mut job = job_for(&dir);
    job.stages = vec![
        AssetStage::Bake {
            maps: vec![BakeMap::Color],
            resolution: 32,
        },
        AssetStage::Bake {
            maps: vec![BakeMap::Color],
            resolution: 32,
        },
    ];
    let err = run(
        &job,
        Path::new("/nonexistent/blender"),
        Duration::from_secs(5),
        &AtomicBool::new(false),
    )
    .expect_err("must fail");
    assert!(
        matches!(&err, AssetError::InvalidJob(reason) if reason.contains("overlapping")),
        "{err:?}"
    );
}

#[test]
fn unsafe_artifact_prefix_is_rejected_before_blender_starts() {
    let dir = scratch("unsafe-prefix");
    let mut job = job_for(&dir);
    for prefix in ["../evil", "foo/bar", ".", "..", "foo\\bar"] {
        job.prefix = prefix.to_owned();
        let err = run(
            &job,
            Path::new("/nonexistent/blender"),
            Duration::from_secs(5),
            &AtomicBool::new(false),
        )
        .expect_err(prefix);
        assert!(
            matches!(&err, AssetError::InvalidJob(reason) if reason.contains("prefix")),
            "{prefix}: {err:?}"
        );
    }
}
#[test]
fn quadriflow_failure_cannot_be_published_as_manifest_success() {
    let dir = scratch("quadriflow-failure");
    let mut job = job_for(&dir);
    job.stages = vec![AssetStage::Quadriflow { target_faces: 1000 }];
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
    let err = build_manifest(&job, &result_path, "").expect_err("must fail");
    assert!(
        matches!(
            &err,
            AssetError::Failed(reason)
                if reason == "stage quadriflow failed: quadriflow_remesh failed"
        ),
        "{err:?}"
    );
}

#[test]
fn a_nonzero_exit_prefers_the_structured_stage_error() {
    let dir = scratch("quadriflow-structured-exit");
    let mut job = job_for(&dir);
    job.stages = vec![AssetStage::Quadriflow { target_faces: 1000 }];
    let bin = fake_blender(
        &dir,
        "#!/bin/sh\nresult=\"\"\nfor arg in \"$@\"; do result=\"$arg\"; done\ncat > \"$result\" <<JSON\n{\"artifacts\": [], \"warnings\": [], \"cancelled\": false, \"blender_version\": \"fake 4.5\", \"failed_stage\": \"quadriflow\", \"error\": \"quadriflow_remesh failed\"}\nJSON\necho TAIL-MARKER-stderr-tail >&2\nexit 1\n",
    );
    let err =
        run(&job, &bin, Duration::from_secs(5), &AtomicBool::new(false)).expect_err("must fail");
    match &err {
        AssetError::Failed(reason) => {
            assert_eq!(reason, "stage quadriflow failed: quadriflow_remesh failed");
            assert!(!reason.contains("TAIL-MARKER"), "{reason}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn embedded_recipe_reports_quadriflow_failures_with_stage_progress() {
    let dir = scratch("quadriflow-recipe");
    let recipe = dir.join("blender_asset.py");
    std::fs::write(&recipe, RECIPE).expect("recipe source");
    let harness = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/blender_recipe_quadriflow.py");
    let output = std::process::Command::new("python3")
        .arg(harness)
        .arg(&recipe)
        .output()
        .expect("run Python recipe regression");
    std::fs::remove_dir_all(&*dir).expect("clean scratch");
    assert!(
        output.status.success(),
        "recipe regression failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn the_cancel_marker_is_part_of_the_recipe_protocol() {
    let dir = scratch("marker");
    let job = job_for(&dir);
    let files = prepare(&job, &dir).expect("recipe files");
    assert_eq!(files.cancel, dir.join("cancel"));
    let encoded = std::fs::read_to_string(&files.job).expect("job json");
    let value: serde_json::Value = serde_json::from_str(&encoded).expect("decode job json");
    assert_eq!(value["cancel_path"], files.cancel.display().to_string());
}
