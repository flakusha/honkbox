//! Quadriflow recipe contract: a stubbed `bpy` harness pins `stage_quadriflow`
//! to the operator call, its default target, and the fail-closed error texts
//! that ship.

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


class Operator:
    def __call__(self, **kwargs):
        calls.append(kwargs)
        if mode == "raises":
            raise RuntimeError("boom")
        outcomes = {
            "success": {"FINISHED"},
            "default": {"FINISHED"},
            "cancelled": {"CANCELLED"},
            "none": None,
        }
        return outcomes.get(mode)


object_ops = types.SimpleNamespace()
if mode != "missing":
    object_ops.quadriflow_remesh = Operator()

bpy = types.ModuleType("bpy")
bpy.ops = types.SimpleNamespace(object=object_ops)
sys.modules["bpy"] = bpy
mathutils = types.ModuleType("mathutils")
mathutils.Vector = object
sys.modules["mathutils"] = mathutils

spec = importlib.util.spec_from_file_location("blender_asset", recipe_path)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)
warnings = []
op = {} if mode == "default" else {"target_faces": 321, "seed": 7}
try:
    result = recipe.stage_quadriflow(object(), op, warnings)
except recipe.RecipeError as error:
    text = str(error)
    expected = {
        "missing": "Blender does not provide bpy.ops.object.quadriflow_remesh",
        "raises": "quadriflow_remesh failed: boom",
        "cancelled": "quadriflow_remesh did not finish",
        "none": "quadriflow_remesh returned no result",
    }
    assert mode in expected, "stage did not fail: %r" % (result,)
    assert expected[mode] in text, text
    if mode == "missing":
        assert calls == [], calls
    assert warnings == [], warnings
else:
    assert mode in {"success", "default"}, "stage did not fail: %r" % (result,)
    target = 1000 if mode == "default" else 321
    assert calls == [{"target_faces": target}], calls
    assert result == [], result
    assert warnings and "base mesh" in warnings[0], warnings

for kwargs in calls:
    assert "seed" not in kwargs and "mode" not in kwargs, kwargs
"#;

#[test]
fn quadriflow_pins_the_shipped_operator_contract() {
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
    for mode in [
        "success",
        "default",
        "missing",
        "raises",
        "cancelled",
        "none",
    ] {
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
