"""Fixed-view scene render recipe (TASK-render-critique-loop).

Run headless:

    blender --background --factory-startup -noaudio --python scene_render.py \
        --python-exit-code 1 -- <job.json> <result.json> <round_dir>

The job carries a canonical `scene-spec/v1` value, the stored asset paths,
the engine pins and the view plan. The recipe renders the declared views in
order, writes one PNG per view and a `renders.json` manifest, and prints
`HONKBOX_PROGRESS={json}` between views. Cancel is checked at view boundaries.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aim(camera, target, up):
    direction = Vector(target) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    if up != [0.0, 1.0, 0.0]:
        camera.rotation_euler.rotate_axis("Z", math.atan2(up[0], up[1]))


def build_scene(spec, asset_paths, threads, samples):
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"

    warnings = []
    materials = {}
    for material in spec["materials"]:
        mat = bpy.data.materials.new(material["id"])
        mat.use_nodes = True
        principled = mat.node_tree.nodes.get("Principled BSDF")
        principled.inputs["Base Color"].default_value = (*material["base_color"], 1.0)
        principled.inputs["Metallic"].default_value = material["metallic"]
        principled.inputs["Roughness"].default_value = material["roughness"]
        for slot in material["texture_slots"]:
            path = asset_paths.get(slot["asset_id"])
            if not path or not Path(path).is_file():
                warnings.append("texture asset not staged: " + slot["asset_id"])
                continue
            node = mat.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(path, check_existing=True)
            if slot["role"] == "normal":
                normal = mat.node_tree.nodes.new("ShaderNodeNormalMap")
                mat.node_tree.links.new(node.outputs["Color"], normal.inputs["Color"])
                mat.node_tree.links.new(normal.outputs["Normal"], principled.inputs["Normal"])
            elif slot["role"] in ("roughness", "metalness", "ao", "height"):
                mat.node_tree.links.new(node.outputs["Color"], principled.inputs["Roughness"])
        materials[material["id"]] = mat

    for obj in spec["objects"]:
        path = asset_paths.get(obj["asset_id"])
        imported = False
        if path and Path(path).is_file():
            suffix = Path(path).suffix.lower()
            before = set(bpy.data.objects)
            try:
                if suffix in (".glb", ".gltf"):
                    bpy.ops.import_scene.gltf(filepath=path)
                elif suffix == ".obj":
                    bpy.ops.import_scene.obj(filepath=path)
                elif suffix == ".ply":
                    bpy.ops.wm.ply_import(filepath=path)
                imported = True
            except (RuntimeError, TypeError) as error:
                warnings.append("asset import failed: " + str(error))
            for item in set(bpy.data.objects) - before:
                item.name = obj["id"]
        if not imported:
            warnings.append("mesh asset not staged: " + obj["asset_id"])
            bpy.ops.mesh.primitive_cube_add()
            bpy.context.object.name = obj["id"]
        placed = bpy.data.objects[obj["id"]]
        placed.location = obj["translation"]
        placed.rotation_euler = obj["rotation"]
        placed.scale = obj["scale"]
        material = materials.get(obj.get("material_id"))
        if material and placed.data and hasattr(placed.data, "materials"):
            placed.data.materials.clear()
            placed.data.materials.append(material)
        parent = bpy.data.objects.get(obj.get("parent_id"))
        if parent:
            placed.parent = parent

    for light in spec["lights"]:
        kind = light["light_type"].upper()
        kind = kind if kind in ("POINT", "SUN", "AREA") else "POINT"
        data = bpy.data.lights.new(light["id"], type=kind)
        data.energy = light["energy"]
        data.color = light["color"]
        lamp = bpy.data.objects.new(light["id"], data)
        scene.collection.objects.link(lamp)
        lamp.location = light["position"]
        lamp.rotation_euler = Vector(light["direction"]).to_track_quat("-Z", "Y").to_euler()

    cameras = {}
    for camera in spec["cameras"]:
        data = bpy.data.cameras.new(camera["id"])
        data.type = camera["projection"].upper()
        data.lens = camera["lens"]
        data.clip_start = camera["clip_near"]
        data.clip_end = camera["clip_far"]
        item = bpy.data.objects.new(camera["id"], data)
        scene.collection.objects.link(item)
        item.location = camera["position"]
        aim(item, camera["target"], camera["up"])
        cameras[camera["id"]] = item

    return scene, cameras, warnings


def main():
    job_path, result_path, round_dir = sys.argv[-3:]
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    spec = job["scene"]
    out = Path(round_dir)
    out.mkdir(parents=True, exist_ok=True)
    scene, cameras, warnings = build_scene(spec, job["asset_paths"], job["threads"], job["samples"])
    renders = []
    cancelled = False
    for view in spec["views"]:
        if (out / "cancel").exists():
            cancelled = True
            warnings.append("cancelled at view boundary: " + view["id"])
            break
        camera = cameras.get(view["camera_id"])
        if camera is None:
            raise RuntimeError("unknown camera: " + view["camera_id"])
        scene.camera = camera
        scene.render.resolution_x = view["width"]
        scene.render.resolution_y = view["height"]
        name = view["targets"][0]
        if Path(name).name != name or ".." in Path(name).parts:
            raise RuntimeError("unsafe view target: " + name)
        target = out / name
        scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        print("HONKBOX_PROGRESS=" + json.dumps({
            "stage": "render", "event": "done",
        }), flush=True)
        renders.append({
            "view_id": view["id"], "path": out.name + "/" + name,
            "width": view["width"],
            "height": view["height"], "sha256": digest(target),
        })

    manifest = out / "renders.json"
    manifest.write_text(json.dumps({
        "scene_spec_sha256": job["scene_spec_sha256"], "renders": renders,
    }, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    result = {
        "artifacts": (
            [{"path": str(out / row["path"]), "kind": "render"} for row in renders]
            + [{"path": str(manifest), "kind": "render_manifest"}]
        ),
        "warnings": warnings,
        "cancelled": cancelled,
        "tool_version": "blender " + bpy.app.version_string,
    }
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
