"""Exercise the embedded Blender recipe without a Blender installation."""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types


class Mesh:
    type = "MESH"

    def __init__(self):
        self.name = ""


class ViewObjects:
    active = None


class ViewLayer:
    def __init__(self):
        self.objects = ViewObjects()


class Context:
    def __init__(self):
        self.view_layer = ViewLayer()


MISSING = object()
bpy = types.ModuleType("bpy")
bpy.app = types.SimpleNamespace(version_string="fake 4.5")
bpy.context = Context()
bpy.data = types.SimpleNamespace(objects=[])
bpy.ops = types.SimpleNamespace()
sys.modules["bpy"] = bpy
mathutils = types.ModuleType("mathutils")
mathutils.Vector = object
sys.modules["mathutils"] = mathutils


def make_cube(size):
    mesh = Mesh()
    bpy.data.objects.append(mesh)
    bpy.context.view_layer.objects.active = mesh


def configure(operator):
    bpy.data.objects = []
    bpy.context.view_layer.objects.active = None
    object_ops = types.SimpleNamespace()
    if operator is not MISSING:
        object_ops.quadriflow_remesh = operator
    bpy.ops = types.SimpleNamespace(
        mesh=types.SimpleNamespace(primitive_cube_add=make_cube),
        object=object_ops,
    )


def load_recipe(path):
    spec = importlib.util.spec_from_file_location("honkbox_blender_asset", path)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    return recipe


def progress_events(recipe, output):
    events = []
    for line in output.splitlines():
        if line.startswith(recipe.PROGRESS_PREFIX):
            events.append(json.loads(line[len(recipe.PROGRESS_PREFIX) :]))
    return events


def run_case(recipe, name, operator, expected_error=None):
    configure(operator)
    with tempfile.TemporaryDirectory() as output_dir:
        job_path = os.path.join(output_dir, "job.json")
        result_path = os.path.join(output_dir, "result.json")
        with open(job_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "source": {"kind": "primitive", "primitive": "cube", "size": 2.0},
                    "stages": [{"op": "quadriflow", "target_faces": 1000}],
                    "output_dir": output_dir,
                    "prefix": "asset",
                },
                handle,
            )
        old_argv = sys.argv
        sys.argv = ["blender_asset.py", "--", job_path, result_path]
        captured = io.StringIO()
        raised = None
        try:
            with contextlib.redirect_stdout(captured):
                recipe.main()
        except Exception as exc:
            raised = exc
        finally:
            sys.argv = old_argv
        with open(result_path, "r", encoding="utf-8") as handle:
            result = json.load(handle)
        events = progress_events(recipe, captured.getvalue())
        pairs = [(event["stage"], event["event"]) for event in events]
        if expected_error is None:
            assert raised is None, (name, raised)
            assert "failed_stage" not in result, (name, result)
            assert recipe.BASE_MESH_WARNING in result["warnings"], (name, result)
            assert pairs == [
                ("source", "start"),
                ("source", "done"),
                ("quadriflow", "start"),
                ("quadriflow", "done"),
                ("done", "done"),
            ], (name, pairs)
            return
        assert raised is not None, (name, "failure was swallowed")
        assert result["failed_stage"] == "quadriflow", (name, result)
        assert expected_error in result["error"], (name, result)
        assert pairs == [
            ("source", "start"),
            ("source", "done"),
            ("quadriflow", "start"),
            ("quadriflow", "failed"),
        ], (name, pairs)
        assert events[-1]["message"] == result["error"], (name, events)


def fail_operator(**_kwargs):
    raise RuntimeError("bad topology")


def main():
    recipe = load_recipe(sys.argv[1])
    run_case(
        recipe,
        "missing operator",
        MISSING,
        "Blender does not provide bpy.ops.object.quadriflow_remesh",
    )
    run_case(recipe, "operator exception", fail_operator, "quadriflow_remesh failed: bad topology")
    run_case(
        recipe,
        "cancelled operator",
        lambda **_kwargs: ["CANCELLED"],
        "quadriflow_remesh did not finish",
    )
    run_case(recipe, "success control", lambda **_kwargs: {"FINISHED"})


if __name__ == "__main__":
    main()
