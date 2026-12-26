"""
CraftPrep Blender Add-on (Blender 3.x / 4.x)
============================================

Evolved from FoldCraft's ``foldcraft_prep.py`` into a full non-destructive N-Panel
add-on (View3D -> Sidebar -> CraftPrep) for both **FoldCraft** and **PopCraft**.

Features:
- Non-destructive preparation on temporary copies (original scene stays untouched).
- Planar Decimate (preserving UV / Material / Sharp seams), optional Collapse Decimate,
  optional Voxel Remesh (for messy AI/scan meshes), Merge Doubles, and Make Planar Faces.
- Optional Cycles CPU baking of procedural shaders to PNG albedo maps, with optional
  subtle Ambient Occlusion blending for crisp matte-cardstock depth.
- 1-click export for FoldCraft (`.obj` + `.mtl` + PNG, real quads + `o` components)
  and PopCraft (`.glb`, Y-up, Front +Z, embedded PNGs).
- Optional automatic post-processing via the `craftprep` CLI binary.
"""

bl_info = {
    "name": "CraftPrep (FoldCraft & PopCraft Bridge)",
    "author": "CraftPrep Contributors",
    "version": (0, 2, 1),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > CraftPrep",
    "description": "Prepares and optimizes 3D meshes & textures for FoldCraft and PopCraft",
    "category": "Import-Export",
}

import array
import math
import os
import shutil
import subprocess

import bpy  # type: ignore[import-not-found]
from bpy.props import (  # type: ignore[import-not-found]
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup  # type: ignore[import-not-found]


def _select_only(objs: list) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]


def _has_direct_albedo_image(mat) -> bool:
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


def _ensure_uv(obj) -> None:
    if not obj.data.uv_layers:
        _select_only([obj])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")
    uv_layers = obj.data.uv_layers
    if uv_layers.active is None and len(uv_layers) > 0:
        uv_layers.active_index = 0
    if uv_layers.active is not None:
        uv_layers.active.active_render = True


def _enable_cycles(scene) -> tuple[bool, str]:
    """Switches scene render engine to Cycles directly instead of trusting bl_rna enum introspection."""
    try:
        scene.render.engine = "CYCLES"
    except TypeError as exc:
        # Try enabling bundled Cycles add-on once if disabled.
        try:
            bpy.ops.preferences.addon_enable(module="cycles")
            scene.render.engine = "CYCLES"
        except Exception:
            return False, f"Cycles render engine is unavailable: {exc}"
    if scene.render.engine != "CYCLES":
        return False, f"Could not switch render engine to CYCLES (stuck on {scene.render.engine})."
    return True, ""


def _zero_metallic_on_copy(mat) -> None:
    """Temporarily sets Metallic to 0 on a cloned material so Cycles DIFFUSE COLOR does not bake black."""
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


def _bake_albedo_and_ao(
    obj,
    tex_dir: str,
    size: int,
    bake_procedural: bool,
    blend_ao: bool,
    cleanup_mats: list,
    cleanup_imgs: list,
) -> tuple[bool, str]:
    """Bakes Diffuse Color (+ optional subtle AO) on a temporary copy with cloned materials."""
    scene = bpy.context.scene

    valid_slots = [slot for slot in obj.material_slots if slot.material is not None]
    if not valid_slots:
        if blend_ao:
            # Create a neutral white temporary material so AO can still bake cleanly.
            neutral = bpy.data.materials.new(name=f"__cp_neutral_{obj.name}")
            neutral.use_nodes = True
            obj.data.materials.append(neutral)
            cleanup_mats.append(neutral)
            valid_slots = [obj.material_slots[0]]
        else:
            return False, f"{obj.name}: no material assigned (skipped bake)."

    needs_bake = any(not _has_direct_albedo_image(slot.material) for slot in valid_slots)
    if not (bake_procedural and needs_bake) and not blend_ao:
        return False, f"{obj.name}: already has direct Base Color image texture (no bake needed)."

    prev_engine = scene.render.engine
    ok, err = _enable_cycles(scene)
    if not ok:
        return False, err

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
        os.makedirs(tex_dir, exist_ok=True)
        _ensure_uv(obj)

        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = False

        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in obj.name)
        out_png = os.path.abspath(os.path.join(tex_dir, f"{safe}_baked.png"))
        img = bpy.data.images.new(
            name=f"__cp_{safe}_baked",
            width=size,
            height=size,
            alpha=True,
            float_buffer=False,
        )
        img.colorspace_settings.name = "sRGB"

        # Clone materials so the user's original scene materials are NEVER mutated.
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

            _zero_metallic_on_copy(mat_copy)
            nt = mat_copy.node_tree
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = img
            for n in nt.nodes:
                n.select = False
            node.select = True
            nt.nodes.active = node
            temp_nodes.append((nt, node))

        _select_only([obj])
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
                name=f"__cp_{safe}_ao",
                width=size,
                height=size,
                alpha=False,
                float_buffer=False,
            )
            ao_img.colorspace_settings.name = "Non-Color"
            for nt, node in temp_nodes:
                node.image = ao_img
                for n in nt.nodes:
                    n.select = False
                node.select = True
                nt.nodes.active = node
            bpy.ops.object.bake(type="AO", use_clear=True, margin=4)

            pixel_count = size * size * 4
            alb_px = array.array("f", [0.0]) * pixel_count
            ao_px = array.array("f", [0.0]) * pixel_count
            img.pixels.foreach_get(alb_px)
            ao_img.pixels.foreach_get(ao_px)
            for k in range(0, pixel_count, 4):
                factor = 0.65 + 0.35 * ao_px[k]
                alb_px[k] = min(1.0, alb_px[k] * factor)
                alb_px[k + 1] = min(1.0, alb_px[k + 1] * factor)
                alb_px[k + 2] = min(1.0, alb_px[k + 2] * factor)
            img.pixels.foreach_set(alb_px)
            bpy.data.images.remove(ao_img)
            ao_img = None

        img.filepath_raw = out_png
        img.filepath = out_png
        img.file_format = "PNG"
        img.save()
        cleanup_imgs.append(img)

        # Build a fresh file-backed image material for clean OBJ/MTL + GLB export.
        baked_mat = bpy.data.materials.new(name=f"{safe}_mat")
        baked_mat.use_nodes = True
        cleanup_mats.append(baked_mat)
        nt = baked_mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        obj.data.materials.clear()
        obj.data.materials.append(baked_mat)

        return True, out_png
    except Exception as exc:
        if ao_img is not None:
            bpy.data.images.remove(ao_img)
        if img is not None and img not in cleanup_imgs:
            bpy.data.images.remove(img)
        return False, f"Bake failed on '{obj.name}': {exc}"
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


def _prepare_copy(src_obj, props, tex_dir: str, cleanup_mats: list, cleanup_imgs: list):
    orig_name = src_obj.name
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    src_obj.name = f"__craftprep_orig_{orig_name}"
    dup.name = orig_name
    bpy.context.collection.objects.link(dup)

    _select_only([dup])
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    for mod in list(dup.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except RuntimeError:
            dup.modifiers.remove(mod)

    if props.voxel_remesh_size > 0.0:
        mod = dup.modifiers.new(name="CP_VoxelRemesh", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = float(props.voxel_remesh_size)
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if props.planar_angle_deg > 0.0:
        mod = dup.modifiers.new(name="CP_Planar", type="DECIMATE")
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = math.radians(float(props.planar_angle_deg))
        mod.use_dissolve_boundaries = False
        if props.delimit_uv:
            mod.delimit = {"UV", "MATERIAL", "SHARP"}
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if 0.0 < props.collapse_ratio < 0.999:
        mod = dup.modifiers.new(name="CP_Collapse", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(1.0, float(props.collapse_ratio)))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if props.merge_distance > 0.0:
        bpy.ops.mesh.remove_doubles(threshold=float(props.merge_distance))
    if props.planar_iterations > 0:
        bpy.ops.mesh.face_make_planar(factor=1.0, repeat=int(props.planar_iterations))
    bpy.ops.object.mode_set(mode="OBJECT")

    bake_result = (False, "")
    if props.bake_procedural or props.bake_ao:
        bake_result = _bake_albedo_and_ao(
            dup,
            tex_dir,
            int(props.bake_size),
            bool(props.bake_procedural),
            bool(props.bake_ao),
            cleanup_mats,
            cleanup_imgs,
        )

    return dup, orig_name, bake_result


def _resolve_output_dir(props) -> str:
    raw = bpy.path.abspath(props.output_dir) if props.output_dir else ""
    if raw:
        return raw
    if bpy.data.filepath:
        return os.path.join(os.path.dirname(bpy.data.filepath), "craftprep_export")
    return os.path.join(os.path.expanduser("~"), "craftprep_export")


def _find_craftprep_cli(props) -> str | None:
    if props.craftprep_bin and os.path.isfile(props.craftprep_bin):
        return props.craftprep_bin
    return shutil.which("craftprep")


def _run_craftprep_post(cli_bin: str, in_path: str, out_path: str, preset: str, props) -> tuple[bool, str]:
    cmd = [cli_bin, "optimize", in_path, "--preset", preset, "-o", out_path]
    if props.target_height_mm > 0.0:
        cmd += ["--height-mm", f"{props.target_height_mm:.2f}"]
    if props.vivid_cardstock:
        cmd += ["--vivid"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    msg = (proc.stdout or proc.stderr).strip()
    return proc.returncode == 0, msg


def _export_targets(context, mode: str, operator: Operator) -> set[str]:
    props = context.scene.craftprep_props
    targets = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not targets:
        targets = [obj for obj in context.visible_objects if obj.type == "MESH"]
    if not targets:
        operator.report({"ERROR"}, "No mesh objects selected or visible.")
        return {"CANCELLED"}

    out_dir = _resolve_output_dir(props)
    os.makedirs(out_dir, exist_ok=True)
    tex_dir = os.path.join(out_dir, "textures")
    base_name = os.path.splitext(os.path.basename(bpy.data.filepath))[0] if bpy.data.filepath else "craft_model"

    copies = []
    cleanup_mats = []
    cleanup_imgs = []
    baked_count = 0
    bake_warnings = []
    try:
        for src in targets:
            dup, orig_name, (did_bake, bake_msg) = _prepare_copy(
                src, props, tex_dir, cleanup_mats, cleanup_imgs
            )
            copies.append((src, dup, orig_name))
            if props.bake_procedural or props.bake_ao:
                if did_bake:
                    baked_count += 1
                elif bake_msg:
                    bake_warnings.append(bake_msg)
        dup_objs = [dup for _, dup, _ in copies]
        _select_only(dup_objs)

        if mode == "foldcraft":
            raw_path = os.path.join(out_dir, f"{base_name}.obj")
            if hasattr(bpy.ops.wm, "obj_export"):
                bpy.ops.wm.obj_export(
                    filepath=raw_path,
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
                    filepath=raw_path,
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
            final_path = raw_path
            preset = props.foldcraft_preset
        else:
            raw_path = os.path.join(out_dir, f"{base_name}.glb")
            bpy.ops.export_scene.gltf(
                filepath=raw_path,
                export_format="GLB",
                use_selection=True,
                export_yup=True,
                export_apply=True,
                export_materials="EXPORT",
                export_texcoords=True,
                export_normals=True,
            )
            final_path = raw_path
            preset = props.popcraft_preset

        cli_bin = _find_craftprep_cli(props) if props.run_cli else None
        if cli_bin:
            opt_path = (
                os.path.join(out_dir, f"{base_name}_opt", f"{base_name}.obj")
                if mode == "foldcraft"
                else os.path.join(out_dir, f"{base_name}_popcraft.glb")
            )
            ok, msg = _run_craftprep_post(cli_bin, raw_path, opt_path, preset, props)
            if ok:
                final_path = opt_path
            else:
                operator.report({"WARNING"}, f"CraftPrep CLI warning: {msg[:180]}")

        if bake_warnings:
            operator.report({"WARNING"}, f"Bake-Hinweis: {bake_warnings[0][:180]}")

        suffix = f" | Baked: {baked_count}" if (props.bake_procedural or props.bake_ao) else ""
        operator.report({"INFO"}, f"CraftPrep exported ({mode}): {final_path}{suffix}")
        return {"FINISHED"}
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
        _select_only(targets)


class CraftPrepProperties(PropertyGroup):
    output_dir: StringProperty(
        name="Ausgabeordner",
        subtype="DIR_PATH",
        default="",
        description="Leave empty to export next to the .blend file (./craftprep_export/)",
    )
    planar_angle_deg: FloatProperty(
        name="Planar-Winkel (°)",
        default=10.0,
        min=0.0,
        max=45.0,
        description="Angle limit for Planar Decimate (merges nearly-flat triangulation)",
    )
    collapse_ratio: FloatProperty(
        name="Collapse Ratio",
        default=1.0,
        min=0.02,
        max=1.0,
        description="1.0 disables Collapse Decimate; lower values simplify further",
    )
    voxel_remesh_size: FloatProperty(
        name="Voxel Remesh",
        default=0.0,
        min=0.0,
        max=1.0,
        description="0.0 disables Voxel Remesh; >0 helps clean messy AI/scan meshes",
    )
    planar_iterations: IntProperty(
        name="Planar-Iterationen",
        default=4,
        min=0,
        max=20,
        description="Iterations for Make Planar Faces so quads stay flat",
    )
    merge_distance: FloatProperty(
        name="Merge-Distanz",
        default=1e-4,
        min=0.0,
        max=0.1,
        precision=5,
    )
    delimit_uv: BoolProperty(
        name="UV/Material/Sharp schützen",
        default=True,
    )
    bake_procedural: BoolProperty(
        name="Prozedurale Shader → PNG",
        default=False,
    )
    bake_ao: BoolProperty(
        name="Dezent AO einmischen",
        default=False,
    )
    bake_size: IntProperty(
        name="Bake-Auflösung",
        default=1024,
        min=256,
        max=4096,
    )
    run_cli: BoolProperty(
        name="Mit craftprep CLI nachoptimieren",
        default=True,
    )
    craftprep_bin: StringProperty(
        name="craftprep Binary",
        subtype="FILE_PATH",
        default="",
        description="Optional path to craftprep executable (auto-detected on PATH)",
    )
    target_height_mm: FloatProperty(
        name="Zielhöhe (mm)",
        default=120.0,
        min=0.0,
        max=2000.0,
    )
    vivid_cardstock: BoolProperty(
        name="Karton-Vivid Tonemapping",
        default=False,
    )
    foldcraft_preset: EnumProperty(
        name="FoldCraft-Preset",
        items=[
            ("foldcraft-arch", "Architektur (Quads)", "Architectural models with component preservation"),
            ("foldcraft-organic", "Organisch / Low-Poly", "Characters and animals"),
        ],
        default="foldcraft-arch",
    )
    popcraft_preset: EnumProperty(
        name="PopCraft-Preset",
        items=[
            ("popcraft-multistyle", "Multi-Style 3D", "Box/Tent/V-Fold with ground-skirt removal"),
            ("popcraft-layers", "Layers / Slices", "DepthSlices / CrossSlices"),
            ("ai-cleanup", "KI- / Scan-Cleanup", "Strip PBR maps, orient, repair"),
        ],
        default="popcraft-multistyle",
    )


class CRAFTPREP_OT_export_foldcraft(Operator):
    bl_idname = "craftprep.export_foldcraft"
    bl_label = "Für FoldCraft exportieren"
    bl_description = "Export quad-preserving .obj + .mtl + PNG (and optionally run craftprep CLI)"

    def execute(self, context):
        return _export_targets(context, "foldcraft", self)


class CRAFTPREP_OT_export_popcraft(Operator):
    bl_idname = "craftprep.export_popcraft"
    bl_label = "Für PopCraft exportieren"
    bl_description = "Export Y-up .glb with embedded PNG textures (and optionally run craftprep CLI)"

    def execute(self, context):
        return _export_targets(context, "popcraft", self)


class CRAFTPREP_PT_panel(Panel):
    bl_label = "CraftPrep"
    bl_idname = "CRAFTPREP_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CraftPrep"

    def draw(self, context):
        layout = self.layout
        props = context.scene.craftprep_props

        box = layout.box()
        box.label(text="Geometrie (nicht-destruktiv)")
        box.prop(props, "planar_angle_deg")
        box.prop(props, "collapse_ratio")
        box.prop(props, "planar_iterations")
        box.prop(props, "merge_distance")
        box.prop(props, "voxel_remesh_size")
        box.prop(props, "delimit_uv")

        tex = layout.box()
        tex.label(text="Texturen & Bake (Cycles CPU)")
        tex.prop(props, "bake_procedural")
        tex.prop(props, "bake_ao")
        if props.bake_procedural or props.bake_ao:
            tex.prop(props, "bake_size")
            tex.label(text="Hinweis: nutzt temporäre Material-Kopien", icon="INFO")

        cli = layout.box()
        cli.label(text="CraftPrep CLI Nachbearbeitung")
        cli.prop(props, "run_cli")
        if props.run_cli:
            cli.prop(props, "target_height_mm")
            cli.prop(props, "vivid_cardstock")
            cli.prop(props, "foldcraft_preset")
            cli.prop(props, "popcraft_preset")
            cli.prop(props, "craftprep_bin")

        layout.prop(props, "output_dir")
        col = layout.column(align=True)
        col.scale_y = 1.3
        col.operator("craftprep.export_foldcraft", icon="EXPORT")
        col.operator("craftprep.export_popcraft", icon="MESH_CUBE")


CLASSES = (
    CraftPrepProperties,
    CRAFTPREP_OT_export_foldcraft,
    CRAFTPREP_OT_export_popcraft,
    CRAFTPREP_PT_panel,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.craftprep_props = bpy.props.PointerProperty(type=CraftPrepProperties)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "craftprep_props"):
        del bpy.types.Scene.craftprep_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
