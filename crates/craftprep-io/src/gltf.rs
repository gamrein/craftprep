//! Pure-Rust binary `.glb` and `.gltf` 2.0 importer and PopCraft-compatible `.glb` exporter.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;
use craftprep_core::{Component, ComponentRole, Face, Material, RawScene};
use craftprep_math::{Mat4, Vec2, Vec3};
use serde_json::{Value, json};

use crate::{IoError, decode_texture_bytes, encode_png_bytes};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

type GltfPrimBuffers = (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);

/// Parses `.glb` binary or `.gltf` JSON bytes into a [`RawScene`].
pub fn parse_gltf_bytes(
    bytes: &[u8],
    base_dir: Option<&Path>,
    scene_name: &str,
) -> Result<RawScene, IoError> {
    let (json_bytes, bin_chunk) = if bytes.len() >= 12
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == GLB_MAGIC
    {
        split_glb_chunks(bytes)?
    } else {
        (bytes, None)
    };

    let root: Value = serde_json::from_slice(json_bytes)?;
    let buffers = load_buffers(&root, bin_chunk, base_dir);
    let mut scene = RawScene::new(scene_name);

    load_materials(&root, &buffers, base_dir, &mut scene);

    let meshes = root.get("meshes").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let nodes = root.get("nodes").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let mut comp_lookup: HashMap<String, usize> = HashMap::new();

    let mut visited_any = false;
    if let Some(scenes) = root.get("scenes").and_then(Value::as_array)
        && !scenes.is_empty()
    {
        let idx = root
            .get("scene")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let active = scenes.get(idx).unwrap_or(&scenes[0]);
        if let Some(scene_nodes) = active.get("nodes").and_then(Value::as_array) {
            for nv in scene_nodes {
                if let Some(ni) = nv.as_u64().map(|x| x as usize) {
                    visited_any = true;
                    visit_node(
                        ni,
                        nodes,
                        meshes,
                        &root,
                        &buffers,
                        Mat4::IDENTITY,
                        &mut scene,
                        &mut comp_lookup,
                    );
                }
            }
        }
    }

    if !visited_any {
        for (mi, mesh) in meshes.iter().enumerate() {
            let fallback = format!("mesh_{mi}");
            let name = mesh.get("name").and_then(Value::as_str).unwrap_or(&fallback);
            append_mesh_primitives(mesh, &root, &buffers, Mat4::IDENTITY, name, &mut scene, &mut comp_lookup);
        }
    }

    if scene.vertices.is_empty() || scene.faces.is_empty() {
        return Err(parse_err("glTF/GLB contains no triangle geometry".to_string()));
    }

    Ok(scene)
}

/// Exports `scene` to a compact, PopCraft-compatible binary `.glb` file (Y-up, embedded PNG textures).
pub fn export_glb(scene: &RawScene, out_path: &Path) -> Result<(), IoError> {
    let bytes = build_glb_bytes(scene)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, bytes)?;
    Ok(())
}

/// Serializes `scene` into binary glTF 2.0 `.glb` bytes.
pub fn build_glb_bytes(scene: &RawScene) -> Result<Vec<u8>, IoError> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut materials_json: Vec<Value> = Vec::new();
    let mut meshes_json: Vec<Value> = Vec::new();
    let mut nodes_json: Vec<Value> = Vec::new();

    // Helper: append bytes with 4-byte alignment padding.
    let push_bytes = |bin: &mut Vec<u8>, buffer_views: &mut Vec<Value>, data: &[u8]| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(data);
        let idx = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": data.len()
        }));
        idx
    };

    // Embed active albedo textures as image/png.
    let mut tex_to_gltf: HashMap<usize, usize> = HashMap::new();
    for mat in &scene.materials {
        if let Some(ti) = mat.albedo_texture
            && !tex_to_gltf.contains_key(&ti)
            && let Some(tex) = scene.textures.get(ti)
            && !tex.role.is_data_map()
        {
            let png = encode_png_bytes(tex)?;
            let bv = push_bytes(&mut bin, &mut buffer_views, &png);
            let img_idx = images.len();
            images.push(json!({
                "name": tex.name,
                "bufferView": bv,
                "mimeType": "image/png"
            }));
            let tex_idx = textures.len();
            textures.push(json!({ "source": img_idx }));
            tex_to_gltf.insert(ti, tex_idx);
        }
    }

    for mat in &scene.materials {
        let mut pbr = json!({
            "baseColorFactor": mat.base_color,
            "metallicFactor": 0.0,
            "roughnessFactor": 0.9
        });
        if let Some(ti) = mat.albedo_texture
            && let Some(&gt) = tex_to_gltf.get(&ti)
        {
            pbr["baseColorTexture"] = json!({ "index": gt });
        }
        materials_json.push(json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr
        }));
    }

    if materials_json.is_empty() {
        materials_json.push(json!({
            "name": "default",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.85, 0.85, 0.85, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9
            }
        }));
    }

    // Group faces by (component) so each component becomes a named glTF node.
    let mut comp_order: Vec<Option<usize>> = Vec::new();
    let mut seen_comp: HashSet<Option<usize>> = HashSet::new();
    for f in &scene.faces {
        if seen_comp.insert(f.component) {
            comp_order.push(f.component);
        }
    }

    for comp_opt in comp_order {
        // Partition triangles by material within this component.
        let mut by_mat: HashMap<usize, GltfPrimBuffers> = HashMap::new();
        for face in &scene.faces {
            if face.component != comp_opt || face.verts.len() < 3 {
                continue;
            }
            let mat_idx = face.material.unwrap_or(0).min(materials_json.len() - 1);
            let entry = by_mat.entry(mat_idx).or_default();
            let has_uv = face.uvs.len() == face.verts.len();
            // Fan-triangulate quads/N-gons for glTF 2.0 compatibility.
            for i in 1..(face.verts.len() - 1) {
                for corner in [0, i, i + 1] {
                    let p = scene.vertices[face.verts[corner]];
                    let uv = if has_uv { face.uvs[corner] } else { Vec2::ZERO };
                    let vidx = entry.0.len() as u32;
                    entry.0.push([p.x as f32, p.y as f32, p.z as f32]);
                    // glTF UV origin is top-left while OBJ is bottom-left; flip V consistently.
                    entry.1.push([uv.x as f32, (1.0 - uv.y) as f32]);
                    entry.2.push(vidx);
                }
            }
        }

        let mut primitives = Vec::new();
        let mut mat_keys: Vec<usize> = by_mat.keys().copied().collect();
        mat_keys.sort_unstable();
        for mat_idx in mat_keys {
            let (positions, uvs, indices) = &by_mat[&mat_idx];
            if positions.is_empty() {
                continue;
            }

            let mut min_p = [f32::INFINITY; 3];
            let mut max_p = [f32::NEG_INFINITY; 3];
            let mut pos_bytes = Vec::with_capacity(positions.len() * 12);
            for p in positions {
                for k in 0..3 {
                    min_p[k] = min_p[k].min(p[k]);
                    max_p[k] = max_p[k].max(p[k]);
                    pos_bytes.extend_from_slice(&p[k].to_le_bytes());
                }
            }
            let pos_bv = push_bytes(&mut bin, &mut buffer_views, &pos_bytes);
            let pos_acc = accessors.len();
            accessors.push(json!({
                "bufferView": pos_bv,
                "componentType": 5126, // FLOAT
                "count": positions.len(),
                "type": "VEC3",
                "min": min_p,
                "max": max_p
            }));

            let mut uv_bytes = Vec::with_capacity(uvs.len() * 8);
            for uv in uvs {
                uv_bytes.extend_from_slice(&uv[0].to_le_bytes());
                uv_bytes.extend_from_slice(&uv[1].to_le_bytes());
            }
            let uv_bv = push_bytes(&mut bin, &mut buffer_views, &uv_bytes);
            let uv_acc = accessors.len();
            accessors.push(json!({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": uvs.len(),
                "type": "VEC2"
            }));

            let mut idx_bytes = Vec::with_capacity(indices.len() * 4);
            for &ix in indices {
                idx_bytes.extend_from_slice(&ix.to_le_bytes());
            }
            let idx_bv = push_bytes(&mut bin, &mut buffer_views, &idx_bytes);
            let idx_acc = accessors.len();
            accessors.push(json!({
                "bufferView": idx_bv,
                "componentType": 5125, // UNSIGNED_INT
                "count": indices.len(),
                "type": "SCALAR"
            }));

            primitives.push(json!({
                "attributes": {
                    "POSITION": pos_acc,
                    "TEXCOORD_0": uv_acc
                },
                "indices": idx_acc,
                "material": mat_idx
            }));
        }

        if primitives.is_empty() {
            continue;
        }
        let node_name = comp_opt
            .and_then(|cid| scene.components.get(cid))
            .map_or_else(|| scene.name.clone(), |c| c.name.clone());
        let mesh_idx = meshes_json.len();
        meshes_json.push(json!({
            "name": node_name,
            "primitives": primitives
        }));
        nodes_json.push(json!({
            "name": node_name,
            "mesh": mesh_idx
        }));
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let scene_node_indices: Vec<usize> = (0..nodes_json.len()).collect();
    let mut doc = json!({
        "asset": {
            "version": "2.0",
            "generator": "CraftPrep"
        },
        "scene": 0,
        "scenes": [{ "nodes": scene_node_indices }],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }]
    });
    if !images.is_empty() {
        doc["images"] = Value::Array(images);
        doc["textures"] = Value::Array(textures);
    }

    let mut json_bytes = serde_json::to_vec(&doc)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);

    Ok(out)
}

fn split_glb_chunks(bytes: &[u8]) -> Result<(&[u8], Option<&[u8]>), IoError> {
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != 2 {
        return Err(parse_err(format!("unsupported GLB version {version} (expected 2)")));
    }
    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while offset + 8 <= bytes.len() {
        let len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let ctype = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;
        if offset + len > bytes.len() {
            return Err(parse_err("truncated GLB chunk".to_string()));
        }
        let slice = &bytes[offset..offset + len];
        if ctype == GLB_CHUNK_JSON {
            json_chunk = Some(slice);
        } else if ctype == GLB_CHUNK_BIN {
            bin_chunk = Some(slice);
        }
        offset += len;
    }

    Ok((
        json_chunk.ok_or_else(|| parse_err("GLB missing JSON chunk".to_string()))?,
        bin_chunk,
    ))
}

fn load_buffers(root: &Value, bin_chunk: Option<&[u8]>, base_dir: Option<&Path>) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let Some(buffers) = root.get("buffers").and_then(Value::as_array) else {
        if let Some(b) = bin_chunk {
            out.push(b.to_vec());
        }
        return out;
    };
    for (i, buf) in buffers.iter().enumerate() {
        if let Some(uri) = buf.get("uri").and_then(Value::as_str) {
            if let Some((_, rest)) = uri.split_once(";base64,") {
                out.push(B64.decode(rest).unwrap_or_default());
            } else if let Some(dir) = base_dir {
                out.push(fs::read(dir.join(uri)).unwrap_or_default());
            } else {
                out.push(Vec::new());
            }
        } else if i == 0
            && let Some(b) = bin_chunk
        {
            out.push(b.to_vec());
        } else {
            out.push(Vec::new());
        }
    }
    out
}

fn load_materials(root: &Value, buffers: &[Vec<u8>], base_dir: Option<&Path>, scene: &mut RawScene) {
    let Some(mats) = root.get("materials").and_then(Value::as_array) else {
        return;
    };
    let textures_arr = root.get("textures").and_then(Value::as_array);
    let images_arr = root.get("images").and_then(Value::as_array);
    let views_arr = root.get("bufferViews").and_then(Value::as_array);

    let mut image_cache: HashMap<usize, usize> = HashMap::new();

    for (mi, mv) in mats.iter().enumerate() {
        let name = mv
            .get("name")
            .and_then(Value::as_str)
            .map_or_else(|| format!("material_{mi}"), ToString::to_string);
        let mut mat = Material {
            name,
            ..Material::default()
        };

        let pbr = mv.get("pbrMetallicRoughness");
        let spec_gloss = mv
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"));

        if let Some(arr) = pbr
            .and_then(|p| p.get("baseColorFactor"))
            .or_else(|| spec_gloss.and_then(|s| s.get("diffuseFactor")))
            .and_then(Value::as_array)
            && arr.len() >= 4
        {
            for k in 0..4 {
                mat.base_color[k] = arr[k].as_f64().unwrap_or(1.0) as f32;
            }
        }

        let tex_info = pbr
            .and_then(|p| p.get("baseColorTexture"))
            .or_else(|| spec_gloss.and_then(|s| s.get("diffuseTexture")));

        if let Some(tex_idx) = tex_info
            .and_then(|t| t.get("index"))
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            && let Some(t_arr) = textures_arr
            && let Some(tv) = t_arr.get(tex_idx)
            && let Some(img_idx) = tv
                .get("source")
                .or_else(|| {
                    tv.get("extensions")
                        .and_then(|e| e.get("KHR_texture_basisu"))
                        .and_then(|b| b.get("source"))
                })
                .and_then(Value::as_u64)
                .map(|x| x as usize)
        {
            let loaded_idx = if let Some(&cached) = image_cache.get(&img_idx) {
                Some(cached)
            } else if let Some(i_arr) = images_arr
                && let Some(iv) = i_arr.get(img_idx)
            {
                let img_name = iv
                    .get("name")
                    .or_else(|| iv.get("uri").filter(|u| u.as_str().is_some_and(|s| !s.starts_with("data:"))))
                    .and_then(Value::as_str)
                    .map_or_else(|| format!("tex_{img_idx}"), ToString::to_string);

                let img_bytes = if let Some(bv_idx) = iv
                    .get("bufferView")
                    .and_then(Value::as_u64)
                    .map(|x| x as usize)
                {
                    views_arr
                        .and_then(|va| va.get(bv_idx))
                        .and_then(|bv| slice_buffer_view(bv, buffers))
                        .map(<[u8]>::to_vec)
                } else if let Some(uri) = iv.get("uri").and_then(Value::as_str) {
                    if let Some((_, rest)) = uri.split_once(";base64,") {
                        B64.decode(rest).ok()
                    } else {
                        base_dir.and_then(|d| fs::read(d.join(uri)).ok())
                    }
                } else {
                    None
                };

                if let Some(raw_bytes) = img_bytes
                    && let Ok(tex) = decode_texture_bytes(&img_name, &raw_bytes)
                {
                    let tid = scene.textures.len();
                    scene.textures.push(tex);
                    image_cache.insert(img_idx, tid);
                    Some(tid)
                } else {
                    None
                }
            } else {
                None
            };
            mat.albedo_texture = loaded_idx;
        }

        // Record explicit normal/occlusion/emissive maps as stripped.
        for key in ["normalTexture", "occlusionTexture"] {
            if mv.get(key).is_some() {
                mat.stripped_maps.push(key.to_string());
            }
        }

        scene.materials.push(mat);
    }
}

#[allow(clippy::too_many_arguments)]
fn visit_node(
    node_idx: usize,
    nodes: &[Value],
    meshes: &[Value],
    root: &Value,
    buffers: &[Vec<u8>],
    parent_xform: Mat4,
    scene: &mut RawScene,
    comp_lookup: &mut HashMap<String, usize>,
) {
    let Some(node) = nodes.get(node_idx) else {
        return;
    };
    let local = node_transform(node);
    let world = parent_xform * local;

    if let Some(mesh_idx) = node.get("mesh").and_then(Value::as_u64).map(|x| x as usize)
        && let Some(mesh) = meshes.get(mesh_idx)
    {
        let fallback = format!("node_{node_idx}");
        let name = node
            .get("name")
            .or_else(|| mesh.get("name"))
            .and_then(Value::as_str)
            .unwrap_or(&fallback);
        append_mesh_primitives(mesh, root, buffers, world, name, scene, comp_lookup);
    }

    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for cv in children {
            if let Some(ci) = cv.as_u64().map(|x| x as usize) {
                visit_node(ci, nodes, meshes, root, buffers, world, scene, comp_lookup);
            }
        }
    }
}

fn node_transform(node: &Value) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(Value::as_array)
        && m.len() == 16
    {
        let mut arr = [0.0; 16];
        for i in 0..16 {
            arr[i] = m[i].as_f64().unwrap_or(0.0);
        }
        return Mat4::from_cols_array(arr);
    }
    let read3 = |key: &str, default: [f64; 3]| -> [f64; 3] {
        node.get(key)
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .map_or(default, |a| {
                [
                    a[0].as_f64().unwrap_or(default[0]),
                    a[1].as_f64().unwrap_or(default[1]),
                    a[2].as_f64().unwrap_or(default[2]),
                ]
            })
    };
    let read4 = |key: &str, default: [f64; 4]| -> [f64; 4] {
        node.get(key)
            .and_then(Value::as_array)
            .filter(|a| a.len() == 4)
            .map_or(default, |a| {
                [
                    a[0].as_f64().unwrap_or(default[0]),
                    a[1].as_f64().unwrap_or(default[1]),
                    a[2].as_f64().unwrap_or(default[2]),
                    a[3].as_f64().unwrap_or(default[3]),
                ]
            })
    };
    Mat4::from_trs(
        read3("translation", [0.0, 0.0, 0.0]),
        read4("rotation", [0.0, 0.0, 0.0, 1.0]),
        read3("scale", [1.0, 1.0, 1.0]),
    )
}

fn append_mesh_primitives(
    mesh: &Value,
    root: &Value,
    buffers: &[Vec<u8>],
    world: Mat4,
    comp_name: &str,
    scene: &mut RawScene,
    comp_lookup: &mut HashMap<String, usize>,
) {
    let Some(primitives) = mesh.get("primitives").and_then(Value::as_array) else {
        return;
    };
    let cid = *comp_lookup.entry(comp_name.to_string()).or_insert_with(|| {
        let id = scene.components.len();
        scene.components.push(Component {
            name: comp_name.to_string(),
            role: ComponentRole::Structure,
        });
        id
    });

    for prim in primitives {
        let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
        if mode != 4 {
            continue; // only TRIANGLES
        }
        let Some(attrs) = prim.get("attributes") else {
            continue;
        };
        let Some(pos_acc) = attrs.get("POSITION").and_then(Value::as_u64).map(|x| x as usize) else {
            continue;
        };
        let positions = read_vec3_accessor(root, buffers, pos_acc);
        if positions.is_empty() {
            continue;
        }
        let uvs = attrs
            .get("TEXCOORD_0")
            .and_then(Value::as_u64)
            .map_or_default(|x| read_vec2_accessor(root, buffers, x as usize));

        let base_v = scene.vertices.len();
        for p in positions {
            scene.vertices.push(world.transform_point(p));
        }

        let indices = prim.get("indices").and_then(Value::as_u64).map_or_else(
            || (0..scene.vertices.len() - base_v).collect(),
            |x| read_index_accessor(root, buffers, x as usize),
        );

        let mat_idx = prim
            .get("material")
            .and_then(Value::as_u64)
            .map(|x| x as usize)
            .filter(|&i| i < scene.materials.len());

        let (tris, _) = indices.as_chunks::<3>();
        for tri in tris {
            let face_uvs = if uvs.len() > tri[0].max(tri[1]).max(tri[2]) {
                // Convert glTF top-left UV origin to OBJ bottom-left convention internally.
                vec![
                    Vec2::new(uvs[tri[0]].x, 1.0 - uvs[tri[0]].y),
                    Vec2::new(uvs[tri[1]].x, 1.0 - uvs[tri[1]].y),
                    Vec2::new(uvs[tri[2]].x, 1.0 - uvs[tri[2]].y),
                ]
            } else {
                Vec::new()
            };
            scene.faces.push(Face {
                verts: vec![base_v + tri[0], base_v + tri[1], base_v + tri[2]],
                uvs: face_uvs,
                material: mat_idx,
                component: Some(cid),
            });
        }
    }
}

fn accessor_slice<'a>(root: &Value, buffers: &'a [Vec<u8>], idx: usize) -> Option<(&'a [u8], usize, u64, usize)> {
    let acc = root.get("accessors")?.as_array()?.get(idx)?;
    let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
    let bv = root.get("bufferViews")?.as_array()?.get(bv_idx)?;
    let raw = slice_buffer_view(bv, buffers)?;
    let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let count = acc.get("count")?.as_u64()? as usize;
    let comp_type = acc.get("componentType")?.as_u64()?;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
    raw.get(acc_off..).map(|s| (s, count, comp_type, stride))
}

fn slice_buffer_view<'a>(bv: &Value, buffers: &'a [Vec<u8>]) -> Option<&'a [u8]> {
    let bi = bv.get("buffer")?.as_u64()? as usize;
    let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let len = bv.get("byteLength")?.as_u64()? as usize;
    buffers.get(bi)?.get(off..off + len)
}

fn read_vec3_accessor(root: &Value, buffers: &[Vec<u8>], idx: usize) -> Vec<Vec3> {
    let Some((bytes, count, 5126, stride)) = accessor_slice(root, buffers, idx) else {
        return Vec::new();
    };
    let step = if stride >= 12 { stride } else { 12 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * step;
        if off + 12 > bytes.len() {
            break;
        }
        let x = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let y = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        let z = f32::from_le_bytes([bytes[off + 8], bytes[off + 9], bytes[off + 10], bytes[off + 11]]);
        out.push(Vec3::new(f64::from(x), f64::from(y), f64::from(z)));
    }
    out
}

fn read_vec2_accessor(root: &Value, buffers: &[Vec<u8>], idx: usize) -> Vec<Vec2> {
    let Some((bytes, count, 5126, stride)) = accessor_slice(root, buffers, idx) else {
        return Vec::new();
    };
    let step = if stride >= 8 { stride } else { 8 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * step;
        if off + 8 > bytes.len() {
            break;
        }
        let u = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        let v = f32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]);
        out.push(Vec2::new(f64::from(u), f64::from(v)));
    }
    out
}

fn read_index_accessor(root: &Value, buffers: &[Vec<u8>], idx: usize) -> Vec<usize> {
    let Some((bytes, count, comp_type, _)) = accessor_slice(root, buffers, idx) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(count);
    match comp_type {
        5121 => {
            for &b in bytes.iter().take(count) {
                out.push(usize::from(b));
            }
        }
        5123 => {
            for i in 0..count {
                let o = i * 2;
                if o + 2 > bytes.len() {
                    break;
                }
                out.push(usize::from(u16::from_le_bytes([bytes[o], bytes[o + 1]])));
            }
        }
        5125 => {
            for i in 0..count {
                let o = i * 4;
                if o + 4 > bytes.len() {
                    break;
                }
                out.push(u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as usize);
            }
        }
        _ => {}
    }
    out
}

fn parse_err(message: String) -> IoError {
    IoError::Parse {
        format: "GLTF",
        message,
    }
}
