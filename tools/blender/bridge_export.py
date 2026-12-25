"""
CraftPrep Headless Blender Bridge Script (Blender 3.x / 4.x)
=============================================================

Invoked automatically by ``craftprep`` for ``.blend``, ``.fbx``, ``.dae``,
``.abc``, and ``.usd/.usda/.usdc`` inputs, or directly from the command line:

    blender --background model.blend --python tools/blender/bridge_export.py -- \\
        --output out/model.obj --angle 0 --merge 0.0001

    blender --background --factory-startup --python tools/blender/bridge_export.py -- \\
        --import model.fbx --output out/model.obj --bake-procedural --bake-ao

Exports a clean, quad-preserving ``.obj`` + ``.mtl`` + PNG bundle WITHOUT
modifying original objects in the Blender scene.
"""

from __future__ import annotations

import math
import os
import sys

import bpy  # type: ignore[import-not-found]


def parse_args() -> dict:
    cfg = {
        "import_path": None,
        "output_path": "craftprep_bridge_out.obj",
        "planar_angle_deg": 0.0,
        "collapse_ratio": 1.0,
        "planar_iterations": 0,
        "merge_distance": 1e-4,
        "delimit_uv": True,
        "bake_procedural": False,
        "bake_ao": False,
        "bake_size": 1024,
    }
    if "--" not in sys.argv:
        return cfg
    args = sys.argv[sys.argv.index("--") + 1 :]
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--import" and i + 1 < len(args):
            cfg["import_path"] = args[i + 1]
            i += 2
        elif tok == "--output" and i + 1 < len(args):
            cfg["output_path"] = args[i + 1]
            i += 2
        elif tok == "--angle" and i + 1 < len(args):
            cfg["planar_angle_deg"] = float(args[i + 1])
            i += 2
        elif tok == "--ratio" and i + 1 < len(args):
            cfg["collapse_ratio"] = float(args[i + 1])
            i += 2
        elif tok == "--planar-iters" and i + 1 < len(args):
            cfg["planar_iterations"] = int(args[i + 1])
            i += 2
        elif tok == "--merge" and i + 1 < len(args):
            cfg["merge_distance"] = float(args[i + 1])
            i += 2
        elif tok == "--bake-size" and i + 1 < len(args):
            cfg["bake_size"] = max(128, int(args[i + 1]))
            i += 2
        elif tok == "--bake-procedural":
            cfg["bake_procedural"] = True
            i += 1
        elif tok == "--bake-ao":
            cfg["bake_ao"] = True
            i += 1
        else:
            i += 1
    return cfg


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_external(path: str) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".dae":
        bpy.ops.wm.collada_import(filepath=path)
    elif ext == ".abc":
        bpy.ops.wm.alembic_import(filepath=path)
    elif ext in {".usd", ".usda", ".usdc"}:
        bpy.ops.wm.usd_import(filepath=path)
    else:
        raise RuntimeError(f"Unsupported Blender bridge import extension: {ext}")


def select_only(objs: list) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]


def has_image_base_color(mat) -> bool:
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            return True
    return False


def ensure_uv_layer(obj) -> None:
    if not obj.data.uv_layers:
        select_only([obj])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")


def bake_obj_albedo(obj, out_dir: str, size: int, blend_ao: bool) -> None:
    """Optional Cycles CPU diffuse color (+ subtle AO) bake for procedural materials."""
    scene = bpy.context.scene
    if "CYCLES" not in [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]:
        print("[CraftPrep] Cycles unavailable; skipping texture bake.")
        return

    needs_bake = any(
        slot.material and not has_image_base_color(slot.material)
        for slot in obj.material_slots
    )
    if not needs_bake and not blend_ao:
        return

    ensure_uv_layer(obj)
    prev_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in obj.name)
    albedo_path = os.path.join(out_dir, f"{safe_name}_baked.png")
    img = bpy.data.images.new(name=f"{safe_name}_baked", width=size, height=size, alpha=True)

    # Wire temporary active image texture node on each material slot.
    temp_nodes = []
    for slot in obj.material_slots:
        mat = slot.material
        if not mat:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        for n in nt.nodes:
            n.select = False
        tex_node.select = True
        nt.nodes.active = tex_node
        temp_nodes.append((nt, tex_node))

    select_only([obj])
    scene.render.bake.margin = 4
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE")

    if blend_ao:
        ao_img = bpy.data.images.new(name=f"{safe_name}_ao", width=size, height=size, alpha=False)
        for _, tex_node in temp_nodes:
            tex_node.image = ao_img
        bpy.ops.object.bake(type="AO")
        alb_px = list(img.pixels)
        ao_px = list(ao_img.pixels)
        # Blend subtle AO (35% strength) so matte cardstock keeps crisp corner depth.
        for k in range(0, len(alb_px), 4):
            ao_factor = 0.65 + 0.35 * ao_px[k]
            alb_px[k] = min(1.0, alb_px[k] * ao_factor)
            alb_px[k + 1] = min(1.0, alb_px[k + 1] * ao_factor)
            alb_px[k + 2] = min(1.0, alb_px[k + 2] * ao_factor)
        img.pixels[:] = alb_px
        bpy.data.images.remove(ao_img)

    img.filepath_raw = albedo_path
    img.file_format = "PNG"
    img.save()

    # Replace materials with a clean image-backed Principled BSDF for OBJ/MTL export.
    for nt, tex_node in temp_nodes:
        nt.nodes.remove(tex_node)

    baked_mat = bpy.data.materials.new(name=f"{safe_name}_mat")
    baked_mat.use_nodes = True
    nt = baked_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("Principled BSDF")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(baked_mat)

    scene.render.engine = prev_engine


def prepare_copy(src_obj, cfg: dict, tex_dir: str):
    orig_name = src_obj.name
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    src_obj.name = f"__craftprep_orig_{orig_name}"
    dup.name = orig_name
    bpy.context.collection.objects.link(dup)

    select_only([dup])
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    for mod in list(dup.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except RuntimeError:
            dup.modifiers.remove(mod)

    if cfg["planar_angle_deg"] > 0.0:
        mod = dup.modifiers.new(name="CP_Planar", type="DECIMATE")
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = math.radians(float(cfg["planar_angle_deg"]))
        mod.use_dissolve_boundaries = False
        if cfg["delimit_uv"]:
            mod.delimit = {"UV", "MATERIAL", "SHARP"}
        bpy.ops.object.modifier_apply(modifier=mod.name)

    ratio = float(cfg["collapse_ratio"])
    if 0.0 < ratio < 0.999:
        mod = dup.modifiers.new(name="CP_Collapse", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(1.0, ratio))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if cfg["merge_distance"] > 0.0:
        bpy.ops.mesh.remove_doubles(threshold=float(cfg["merge_distance"]))
    if int(cfg["planar_iterations"]) > 0:
        bpy.ops.mesh.face_make_planar(factor=1.0, repeat=int(cfg["planar_iterations"]))
    bpy.ops.object.mode_set(mode="OBJECT")

    if cfg["bake_procedural"] or cfg["bake_ao"]:
        os.makedirs(tex_dir, exist_ok=True)
        bake_obj_albedo(dup, tex_dir, int(cfg["bake_size"]), bool(cfg["bake_ao"]))

    return dup, orig_name


def export_obj(objs: list, out_path: str) -> None:
    select_only(objs)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=out_path,
            export_selected_objects=True,
            export_triangulated_mesh=False,
            export_materials=True,
            export_uv=True,
            export_normals=True,
            export_object_groups=True,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=out_path,
            use_selection=True,
            use_triangles=False,
            use_materials=True,
            use_uvs=True,
            use_normals=True,
            use_mesh_modifiers=False,
            use_blen_objects=True,
            axis_forward="-Z",
            axis_up="Y",
        )


def main() -> None:
    cfg = parse_args()
    out_path = os.path.abspath(cfg["output_path"])
    tex_dir = os.path.join(os.path.dirname(out_path) or ".", "textures")

    if cfg["import_path"]:
        clear_scene()
        import_external(os.path.abspath(cfg["import_path"]))

    targets = [obj for obj in bpy.context.visible_objects if obj.type == "MESH"]
    if not targets:
        raise RuntimeError("No visible mesh objects found to export.")

    copies = []
    try:
        for src in targets:
            dup, orig_name = prepare_copy(src, cfg, tex_dir)
            copies.append((src, dup, orig_name))

        dup_objs = [dup for _, dup, _ in copies]
        export_obj(dup_objs, out_path)
        total_polys = sum(len(obj.data.polygons) for obj in dup_objs)
        print(f"[CraftPrep] Exported {len(dup_objs)} component(s), {total_polys} polygon(s) -> {out_path}")
    finally:
        for src, dup, orig_name in copies:
            mesh_data = dup.data
            bpy.data.objects.remove(dup, do_unlink=True)
            if mesh_data and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)
            src.name = orig_name


if __name__ == "__main__":
    main()
