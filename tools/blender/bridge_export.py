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

import array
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


def has_direct_albedo_image(mat) -> bool:
    """Returns True only if Principled BSDF Base Color is directly driven by an image texture."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False
    inp = bsdf.inputs.get("Base Color")
    if inp is None or not inp.is_linked:
        return False
    from_node = inp.links[0].from_node
    return from_node.type == "TEX_IMAGE" and from_node.image is not None


def ensure_uv_layer(obj) -> None:
    if not obj.data.uv_layers:
        select_only([obj])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")
    uv_layers = obj.data.uv_layers
    if uv_layers.active is None and len(uv_layers) > 0:
        uv_layers.active_index = 0
    if uv_layers.active is not None:
        uv_layers.active.active_render = True


def enable_cycles(scene) -> tuple[bool, str]:
    """Switches render engine to Cycles directly instead of trusting bl_rna enum introspection."""
    try:
        scene.render.engine = "CYCLES"
    except TypeError as exc:
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
            scene.render.engine = "CYCLES"
        except Exception:
            return False, f"Cycles render engine is unavailable: {exc}"
    if scene.render.engine != "CYCLES":
        return False, f"Could not switch render engine to CYCLES (stuck on {scene.render.engine})."
    return True, ""


def zero_metallic_on_copy(mat) -> None:
    if not mat or not mat.use_nodes or not mat.node_tree:
        return
    nt = mat.node_tree
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            metal_inp = node.inputs.get("Metallic")
            if metal_inp is not None:
                for link in list(metal_inp.links):
                    nt.links.remove(link)
                metal_inp.default_value = 0.0


def bake_obj_albedo(
    obj,
    out_dir: str,
    size: int,
    bake_procedural: bool,
    blend_ao: bool,
    cleanup_mats: list,
    cleanup_imgs: list,
) -> None:
    """Optional Cycles CPU diffuse color (+ subtle AO) bake on cloned materials."""
    scene = bpy.context.scene

    valid_slots = [slot for slot in obj.material_slots if slot.material is not None]
    if not valid_slots:
        if blend_ao:
            neutral = bpy.data.materials.new(name=f"__cp_neutral_{obj.name}")
            neutral.use_nodes = True
            obj.data.materials.append(neutral)
            cleanup_mats.append(neutral)
        else:
            print(f"[CraftPrep] {obj.name}: no material assigned; skipping bake.")
            return

    needs_bake = any(
        slot.material and not has_direct_albedo_image(slot.material)
        for slot in obj.material_slots
    )
    if not (bake_procedural and needs_bake) and not blend_ao:
        return

    prev_engine = scene.render.engine
    ok, err = enable_cycles(scene)
    if not ok:
        print(f"[CraftPrep] {err}")
        return

    prev_device = scene.cycles.device
    prev_samples = scene.cycles.samples
    prev_denoising = scene.cycles.use_denoising
    prev_bake_target = scene.render.bake.target
    prev_sel_to_active = scene.render.bake.use_selected_to_active
    prev_clear = scene.render.bake.use_clear
    prev_margin = scene.render.bake.margin
    prev_pass_direct = scene.render.bake.use_pass_direct
    prev_pass_indirect = scene.render.bake.use_pass_indirect
    prev_pass_color = scene.render.bake.use_pass_color

    cloned_mats: dict = {}
    img = None
    ao_img = None
    try:
        os.makedirs(out_dir, exist_ok=True)
        ensure_uv_layer(obj)

        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = False

        safe_name = "".join(c if c.isalnum() or c in "_-" else "_" for c in obj.name)
        albedo_path = os.path.abspath(os.path.join(out_dir, f"{safe_name}_baked.png"))
        img = bpy.data.images.new(
            name=f"__cp_{safe_name}_baked",
            width=size,
            height=size,
            alpha=True,
            float_buffer=False,
        )
        img.colorspace_settings.name = "sRGB"

        temp_nodes = []
        for slot in obj.material_slots:
            orig_mat = slot.material
            if orig_mat is None:
                continue
            if orig_mat.name in cloned_mats:
                slot.material = cloned_mats[orig_mat.name]
                continue
            mat_copy = orig_mat.copy()
            mat_copy.use_nodes = True
            cloned_mats[orig_mat.name] = mat_copy
            cleanup_mats.append(mat_copy)
            slot.material = mat_copy

            zero_metallic_on_copy(mat_copy)
            nt = mat_copy.node_tree
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.image = img
            for n in nt.nodes:
                n.select = False
            tex_node.select = True
            nt.nodes.active = tex_node
            temp_nodes.append((nt, tex_node))

        select_only([obj])
        scene.render.bake.target = "IMAGE_TEXTURES"
        scene.render.bake.use_selected_to_active = False
        scene.render.bake.use_clear = True
        scene.render.bake.margin = 4
        if hasattr(scene.render.bake, "margin_type"):
            scene.render.bake.margin_type = "EXTEND"
        scene.render.bake.use_pass_direct = False
        scene.render.bake.use_pass_indirect = False
        scene.render.bake.use_pass_color = True

        bpy.ops.object.bake(
            type="DIFFUSE",
            pass_filter={"COLOR"},
            use_clear=True,
            margin=4,
        )

        if blend_ao:
            ao_img = bpy.data.images.new(
                name=f"__cp_{safe_name}_ao",
                width=size,
                height=size,
                alpha=False,
                float_buffer=False,
            )
            ao_img.colorspace_settings.name = "Non-Color"
            for nt, tex_node in temp_nodes:
                tex_node.image = ao_img
                for n in nt.nodes:
                    n.select = False
                tex_node.select = True
                nt.nodes.active = tex_node
            bpy.ops.object.bake(type="AO", use_clear=True, margin=4)

            pixel_count = size * size * 4
            alb_px = array.array("f", [0.0]) * pixel_count
            ao_px = array.array("f", [0.0]) * pixel_count
            img.pixels.foreach_get(alb_px)
            ao_img.pixels.foreach_get(ao_px)
            for k in range(0, pixel_count, 4):
                ao_factor = 0.65 + 0.35 * ao_px[k]
                alb_px[k] = min(1.0, alb_px[k] * ao_factor)
                alb_px[k + 1] = min(1.0, alb_px[k + 1] * ao_factor)
                alb_px[k + 2] = min(1.0, alb_px[k + 2] * ao_factor)
            img.pixels.foreach_set(alb_px)
            bpy.data.images.remove(ao_img)
            ao_img = None

        img.filepath_raw = albedo_path
        img.filepath = albedo_path
        img.file_format = "PNG"
        img.save()
        cleanup_imgs.append(img)

        baked_mat = bpy.data.materials.new(name=f"{safe_name}_mat")
        baked_mat.use_nodes = True
        cleanup_mats.append(baked_mat)
        nt = baked_mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = img
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        obj.data.materials.clear()
        obj.data.materials.append(baked_mat)
        print(f"[CraftPrep] Baked texture -> {albedo_path}")
    except Exception as exc:
        if ao_img is not None:
            bpy.data.images.remove(ao_img)
        if img is not None and img not in cleanup_imgs:
            bpy.data.images.remove(img)
        print(f"[CraftPrep] Bake failed on '{obj.name}': {exc}")
    finally:
        scene.render.engine = prev_engine
        if prev_engine == "CYCLES" or scene.render.engine == "CYCLES":
            scene.cycles.device = prev_device
            scene.cycles.samples = prev_samples
            scene.cycles.use_denoising = prev_denoising
        scene.render.bake.target = prev_bake_target
        scene.render.bake.use_selected_to_active = prev_sel_to_active
        scene.render.bake.use_clear = prev_clear
        scene.render.bake.margin = prev_margin
        scene.render.bake.use_pass_direct = prev_pass_direct
        scene.render.bake.use_pass_indirect = prev_pass_indirect
        scene.render.bake.use_pass_color = prev_pass_color


def prepare_copy(src_obj, cfg: dict, tex_dir: str, cleanup_mats: list, cleanup_imgs: list):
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
        bake_obj_albedo(
            dup,
            tex_dir,
            int(cfg["bake_size"]),
            bool(cfg["bake_procedural"]),
            bool(cfg["bake_ao"]),
            cleanup_mats,
            cleanup_imgs,
        )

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
    cleanup_mats = []
    cleanup_imgs = []
    try:
        for src in targets:
            dup, orig_name = prepare_copy(src, cfg, tex_dir, cleanup_mats, cleanup_imgs)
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
        for mat in cleanup_mats:
            if mat and mat.users == 0:
                bpy.data.materials.remove(mat)
        for img in cleanup_imgs:
            if img and img.users == 0:
                bpy.data.images.remove(img)


if __name__ == "__main__":
    main()
