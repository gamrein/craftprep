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
    "version": (0, 2, 0),
    "blender": (3, 6, 0),
    "location": "View3D > Sidebar > CraftPrep",
    "description": "Prepares and optimizes 3D meshes & textures for FoldCraft and PopCraft",
    "category": "Import-Export",
}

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


def _has_image_texture(mat) -> bool:
    if not mat or not mat.use_nodes or not mat.node_tree:
        return False
    return any(n.type == "TEX_IMAGE" and n.image is not None for n in mat.node_tree.nodes)


def _ensure_uv(obj) -> None:
    if not obj.data.uv_layers:
        _select_only([obj])
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.02)
        bpy.ops.object.mode_set(mode="OBJECT")


def _bake_albedo_and_ao(obj, tex_dir: str, size: int, blend_ao: bool) -> None:
    scene = bpy.context.scene
    engines = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    if "CYCLES" not in engines:
        return

    needs_bake = any(slot.material and not _has_image_texture(slot.material) for slot in obj.material_slots)
    if not needs_bake and not blend_ao:
        return

    os.makedirs(tex_dir, exist_ok=True)
    _ensure_uv(obj)
    prev_engine = scene.render.engine
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in obj.name)
    out_png = os.path.join(tex_dir, f"{safe}_baked.png")
    img = bpy.data.images.new(name=f"{safe}_baked", width=size, height=size, alpha=True)

    temp_nodes = []
    for slot in obj.material_slots:
        mat = slot.material
        if not mat:
            continue
        mat.use_nodes = True
        nt = mat.node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.image = img
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
        temp_nodes.append((nt, node))

    _select_only([obj])
    scene.render.bake.margin = 4
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE")

    if blend_ao:
        ao_img = bpy.data.images.new(name=f"{safe}_ao", width=size, height=size, alpha=False)
        for _, node in temp_nodes:
            node.image = ao_img
        bpy.ops.object.bake(type="AO")
        alb_px = list(img.pixels)
        ao_px = list(ao_img.pixels)
        for k in range(0, len(alb_px), 4):
            factor = 0.65 + 0.35 * ao_px[k]
            alb_px[k] = min(1.0, alb_px[k] * factor)
            alb_px[k + 1] = min(1.0, alb_px[k + 1] * factor)
            alb_px[k + 2] = min(1.0, alb_px[k + 2] * factor)
        img.pixels[:] = alb_px
        bpy.data.images.remove(ao_img)

    img.filepath_raw = out_png
    img.file_format = "PNG"
    img.save()

    for nt, node in temp_nodes:
        nt.nodes.remove(node)

    mat = bpy.data.materials.new(name=f"{safe}_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    scene.render.engine = prev_engine


def _prepare_copy(src_obj, props, tex_dir: str):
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

    if props.bake_procedural or props.bake_ao:
        _bake_albedo_and_ao(dup, tex_dir, int(props.bake_size), bool(props.bake_ao))

    return dup, orig_name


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
    try:
        for src in targets:
            dup, orig_name = _prepare_copy(src, props, tex_dir)
            copies.append((src, dup, orig_name))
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

        operator.report({"INFO"}, f"CraftPrep exported ({mode}): {final_path}")
        return {"FINISHED"}
    finally:
        for src, dup, orig_name in copies:
            mesh_data = dup.data
            bpy.data.objects.remove(dup, do_unlink=True)
            if mesh_data and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)
            src.name = orig_name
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
