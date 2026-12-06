"""Headless Blender rigging recipe (FEAT-blender-rigging).

    blender --background --factory-startup -noaudio --python blender_rigging.py \
        --python-exit-code 1 -- <job.json> <result.json>

Stages are closed: metarig, auto_weights, transfer_weights. The result is a
structural report; no raw float weights or pixel claims are exported.
"""

import json
import sys
from pathlib import Path

import bpy


def import_mesh(path):
    suffix = Path(path).suffix.lower()
    before = set(bpy.data.objects)
    if suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif suffix == ".obj":
        bpy.ops.import_scene.obj(filepath=path)
    elif suffix == ".ply":
        bpy.ops.wm.ply_import(filepath=path)
    else:
        raise RuntimeError("unsupported mesh: " + suffix)
    return [obj for obj in set(bpy.data.objects) - before if obj.type == "MESH"]


def build_rig(job, meshes):
    warnings = ["base mesh rig only: shoulder, neck and face need artist hand-tweaking"]
    rig = None
    for stage in job["stages"]:
        op = stage["op"]
        if op == "metarig":
            if not job["rigify"]:
                raise RuntimeError("rigify addon not probed")
            bpy.ops.object.armature_human_metarig_add()
            bpy.ops.object.mode_set(mode="POSE")
            bpy.ops.pose.rigify_generate()
            bpy.ops.object.mode_set(mode="OBJECT")
            rig = bpy.context.object
        elif op == "auto_weights":
            if rig is None:
                rig = bpy.data.objects.new("base_rig", bpy.data.armatures.new("base_rig"))
                bpy.context.scene.collection.objects.link(rig)
            for mesh in meshes:
                bpy.ops.object.select_all(action="DESELECT")
                mesh.select_set(True)
                rig.select_set(True)
                bpy.context.view_layer.objects.active = rig
                bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        elif op == "transfer_weights":
            source = import_mesh(stage["source"])
            for target in meshes:
                bpy.ops.object.select_all(action="DESELECT")
                for obj in source:
                    obj.select_set(True)
                target.select_set(True)
                bpy.context.view_layer.objects.active = target
                bpy.ops.object.data_transfer(
                    data_type="VGROUP_WEIGHTS", vert_mapping="POLYINTERP_NEAREST"
                )
            warnings.append("weight transfer completed: verify deform alongside the artist")
        else:
            raise RuntimeError("unknown stage: " + op)
        print("HONKBOX_PROGRESS=" + json.dumps({"stage": op, "event": "done"}), flush=True)
        if (Path(job["output_dir"]) / "cancel").exists():
            raise RuntimeError("cancelled at stage boundary: " + op)

    if rig is None:
        raise RuntimeError("no rig was generated")
    bones = [bone.name for bone in rig.data.bones]
    groups = sorted({group.name for mesh in meshes for group in mesh.vertex_groups})
    unweighted = 0
    for mesh in meshes:
        for vertex in mesh.data.vertices:
            if not vertex.groups:
                unweighted += 1
    target = Path(job["output_dir"]) / "output_rig.glb"
    bpy.ops.export_scene.gltf(filepath=str(target), export_format="GLB")
    return {
        "schema": "blender-rigging/v1",
        "recipe_version": job["recipe_version"],
        "tool_version": "blender " + bpy.app.version_string,
        "bones": bones,
        "weight_groups": groups,
        "unweighted_vertices": unweighted,
        "warnings": warnings,
        "output_rig": "output_rig.glb",
    }


def main():
    job_path, result_path = sys.argv[-2:]
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    meshes = import_mesh(str(job["mesh"]))
    Path(result_path).write_text(json.dumps(build_rig(job, meshes)), encoding="utf-8")


if __name__ == "__main__":
    main()
