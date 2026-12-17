//! Quadriflow recipe regression: a stubbed `bpy` harness drives
//! `stage_quadriflow` through its success, missing-operator, and
//! poll-false paths.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = honkbox_residency::bucket_dir("external-tools-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-quadriflow-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        std::fs::create_dir_all(&path).expect("scratch directory");
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const HARNESS: &str = r#"
import importlib.util
import sys
import types

mode, recipe_path = sys.argv[1:3]
calls = []
selected = []

class Operator:
    def poll(self):
        return mode != "poll_false"
    def __call__(self, **kwargs):
        calls.append(kwargs)

class ObjectOps:
    def select_all(self, action):
        assert action == "DESELECT"

object_ops = ObjectOps()
if mode != "missing":
    object_ops.quadriflow_remesh = Operator()

class Obj:
    def select_set(self, selected_now):
        selected.append(selected_now)

obj = Obj()
bpy = types.ModuleType("bpy")
bpy.ops = types.SimpleNamespace(object=object_ops)
bpy.context = types.SimpleNamespace(
    view_layer=types.SimpleNamespace(objects=types.SimpleNamespace(active=None))
)
sys.modules["bpy"] = bpy
mathutils = types.ModuleType("mathutils")
mathutils.Vector = object
sys.modules["mathutils"] = mathutils

spec = importlib.util.spec_from_file_location("blender_asset", recipe_path)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)
warnings = []
try:
    recipe.stage_quadriflow(obj, {"target_faces": 321, "seed": 7}, warnings)
except recipe.RecipeError as error:
    assert mode in {"missing", "poll_false"}, str(error)
    assert "quadriflow_remesh is unavailable" in str(error)
else:
    assert mode == "success", "missing operator did not fail"
    assert calls == [{"target_faces": 321, "seed": 7, "mode": "FACES"}], calls
    assert selected == [True], selected
    assert bpy.context.view_layer.objects.active is obj
    assert warnings and "base mesh" in warnings[0]
"#;

#[test]
fn quadriflow_uses_the_current_operator_and_hard_fails_when_unavailable() {
    let Some(python) = std::env::var_os("PYTHON").map(PathBuf::from).or_else(|| {
        ["python3", "python"]
            .into_iter()
            .find_map(|name| which(name).map(PathBuf::from))
    }) else {
        eprintln!("python interpreter unavailable; recipe regression skipped");
        return;
    };
    let scratch = Scratch::new();
    let harness = scratch.0.join("quadriflow_harness.py");
    std::fs::write(&harness, HARNESS).expect("write Python harness");
    let recipe = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src/blender_asset.py")
        .canonicalize()
        .expect("recipe path");
    for mode in ["success", "missing", "poll_false"] {
        let output = Command::new(&python)
            .arg(&harness)
            .arg(mode)
            .arg(&recipe)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .unwrap_or_else(|error| panic!("cannot run {mode} recipe case: {error}"));
        assert!(
            output.status.success(),
            "{mode} case failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

fn which(name: &str) -> Option<std::ffi::OsString> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).find_map(|dir| {
        let candidate = dir.join(name);
        candidate.is_file().then(|| candidate.into_os_string())
    })
}
