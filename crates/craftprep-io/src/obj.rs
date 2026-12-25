//! Wavefront `.obj` + `.mtl` importer (preserving real quads, N-gons, named `o` components,
//! and multi-material textures) and FoldCraft-compatible exporter.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::Path;

use craftprep_core::{Component, ComponentRole, Face, Material, RawScene};
use craftprep_math::{Vec2, Vec3};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use crate::{IoError, decode_texture_bytes, encode_png_bytes, sanitize_stem};

type RawObjFace = (Vec<usize>, Vec<Vec2>, Option<String>, Option<usize>);
type ObjBundle = (String, String, Vec<(String, Vec<u8>)>);

/// Parses OBJ text using `resolve_file` to look up `.mtl` libraries and texture files.
pub fn parse_obj_with_resolver<F>(
    obj_text: &str,
    scene_name: &str,
    mut resolve_file: F,
) -> Result<RawScene, IoError>
where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let mut scene = RawScene::new(scene_name);
    let mut texcoords: Vec<Vec2> = Vec::new();
    let mut mtl_files: Vec<String> = Vec::new();
    let mut raw_faces: Vec<RawObjFace> = Vec::new();

    let mut active_mtl: Option<String> = None;
    let mut active_comp: Option<usize> = None;
    let mut comp_lookup: HashMap<String, usize> = HashMap::new();

    for raw_line in obj_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };

        match keyword {
            "mtllib" => {
                if let Some(name) = line.strip_prefix("mtllib").map(str::trim)
                    && !name.is_empty()
                {
                    mtl_files.push(name.to_string());
                }
            }
            "usemtl" => {
                if let Some(name) = line.strip_prefix("usemtl").map(str::trim)
                    && !name.is_empty()
                {
                    active_mtl = Some(name.to_string());
                }
            }
            "o" | "g" => {
                if let Some(raw_name) = line[1..].split_whitespace().next() {
                    let name = raw_name.to_string();
                    let cid = *comp_lookup.entry(name.clone()).or_insert_with(|| {
                        let id = scene.components.len();
                        scene.components.push(Component {
                            name,
                            role: ComponentRole::Structure,
                        });
                        id
                    });
                    active_comp = Some(cid);
                }
            }
            "v" => {
                let x = parse_next_f64(&mut parts)?;
                let y = parse_next_f64(&mut parts)?;
                let z = parse_next_f64(&mut parts)?;
                scene.vertices.push(Vec3::new(x, y, z));
            }
            "vt" => {
                let u = parse_next_f64(&mut parts)?;
                let v = parse_next_f64(&mut parts).unwrap_or(0.0);
                texcoords.push(Vec2::new(u, v));
            }
            "f" => {
                let mut f_verts = Vec::new();
                let mut f_uvs = Vec::new();
                let mut has_any_uv = false;

                for tok in parts {
                    let mut segs = tok.split('/');
                    let vi_raw: isize = segs
                        .next()
                        .ok_or_else(|| parse_err(format!("missing vertex index in '{tok}'")))?
                        .parse()
                        .map_err(|_| parse_err(format!("invalid vertex index in '{tok}'")))?;
                    let vi = resolve_obj_index(vi_raw, scene.vertices.len())?;
                    f_verts.push(vi);

                    let uv = segs
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| s.parse::<isize>().ok())
                        .and_then(|raw| resolve_obj_index(raw, texcoords.len()).ok())
                        .map_or(Vec2::ZERO, |ti| {
                            has_any_uv = true;
                            texcoords[ti]
                        });
                    f_uvs.push(uv);
                }

                if f_verts.len() >= 3 {
                    raw_faces.push((
                        f_verts,
                        if has_any_uv { f_uvs } else { Vec::new() },
                        active_mtl.clone(),
                        active_comp,
                    ));
                }
            }
            _ => {}
        }
    }

    if scene.vertices.is_empty() || raw_faces.is_empty() {
        return Err(parse_err("OBJ contains no geometry".to_string()));
    }

    // Parse referenced MTL libraries.
    let mut mat_lookup: HashMap<String, usize> = HashMap::new();
    let mut tex_cache: HashMap<String, usize> = HashMap::new();

    for mtl_name in &mtl_files {
        let Some(mtl_bytes) = resolve_file(mtl_name) else {
            continue;
        };
        let Ok(mtl_text) = String::from_utf8(mtl_bytes) else {
            continue;
        };
        parse_mtl_into_scene(
            &mtl_text,
            &mut scene,
            &mut mat_lookup,
            &mut tex_cache,
            &mut resolve_file,
        );
    }

    // Attach faces with resolved material indices.
    for (verts, uvs, mat_name, comp) in raw_faces {
        let mat_idx = mat_name.as_deref().and_then(|name| {
            mat_lookup
                .get(&name.to_ascii_lowercase())
                .copied()
                .or_else(|| {
                    // Create placeholder solid material if OBJ referenced an undefined material name.
                    let idx = scene.materials.len();
                    scene.materials.push(Material {
                        name: name.to_string(),
                        ..Material::default()
                    });
                    mat_lookup.insert(name.to_ascii_lowercase(), idx);
                    Some(idx)
                })
        });
        scene.faces.push(Face {
            verts,
            uvs,
            material: mat_idx,
            component: comp,
        });
    }

    Ok(scene)
}

fn parse_mtl_into_scene<F>(
    mtl_text: &str,
    scene: &mut RawScene,
    mat_lookup: &mut HashMap<String, usize>,
    tex_cache: &mut HashMap<String, usize>,
    resolve_file: &mut F,
) where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let mut current: Option<Material> = None;

    let flush = |mat: &mut Option<Material>,
                 scene: &mut RawScene,
                 mat_lookup: &mut HashMap<String, usize>| {
        if let Some(m) = mat.take() {
            let key = m.name.to_ascii_lowercase();
            if let std::collections::hash_map::Entry::Vacant(e) = mat_lookup.entry(key) {
                let idx = scene.materials.len();
                scene.materials.push(m);
                e.insert(idx);
            }
        }
    };

    for raw_line in mtl_text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(keyword) = parts.next() else {
            continue;
        };
        let kw_lower = keyword.to_ascii_lowercase();

        match kw_lower.as_str() {
            "newmtl" => {
                flush(&mut current, scene, mat_lookup);
                let name = line[keyword.len()..].trim();
                if !name.is_empty() {
                    current = Some(Material {
                        name: name.to_string(),
                        ..Material::default()
                    });
                }
            }
            "kd" => {
                if let Some(m) = current.as_mut()
                    && let (Some(r), Some(g), Some(b)) = (
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                        parts.next().and_then(|s| s.parse::<f32>().ok()),
                    )
                {
                    m.base_color[0] = r.clamp(0.0, 1.0);
                    m.base_color[1] = g.clamp(0.0, 1.0);
                    m.base_color[2] = b.clamp(0.0, 1.0);
                }
            }
            "d" => {
                if let Some(m) = current.as_mut()
                    && let Some(a) = parts.next().and_then(|s| s.parse::<f32>().ok())
                {
                    m.base_color[3] = a.clamp(0.0, 1.0);
                }
            }
            "map_kd" => {
                if let Some(m) = current.as_mut()
                    && let Some(tex_path) = strip_mtl_texture_flags(line[keyword.len()..].trim())
                {
                    let cache_key = tex_path.to_ascii_lowercase();
                    let tex_idx = if let Some(&existing) = tex_cache.get(&cache_key) {
                        Some(existing)
                    } else if let Some(bytes) = resolve_file(&tex_path) {
                        match decode_texture_bytes(&tex_path, &bytes) {
                            Ok(tex) => {
                                let idx = scene.textures.len();
                                scene.textures.push(tex);
                                tex_cache.insert(cache_key, idx);
                                Some(idx)
                            }
                            Err(_) => None,
                        }
                    } else {
                        None
                    };
                    if let Some(idx) = tex_idx {
                        m.albedo_texture = Some(idx);
                    }
                }
            }
            "map_bump" | "bump" | "norm" | "map_ns" | "map_ks" | "map_d" | "map_ka" => {
                if let Some(m) = current.as_mut()
                    && let Some(tex_path) = strip_mtl_texture_flags(line[keyword.len()..].trim())
                {
                    m.stripped_maps.push(tex_path);
                }
            }
            _ => {}
        }
    }
    flush(&mut current, scene, mat_lookup);
}

/// Strips optional MTL map flags (e.g. `-bm 1.0`, `-s 1 1 1`, `-o 0 0 0`) and surrounding quotes.
fn strip_mtl_texture_flags(rest: &str) -> Option<String> {
    let mut s = rest.trim();
    while s.starts_with('-') {
        let mut iter = s.split_whitespace();
        let flag = iter.next()?;
        let skip = match flag {
            "-o" | "-s" | "-t" => 3,
            "-blendu" | "-blendv" | "-boost" | "-clamp" | "-imfchan" | "-texres" | "-bm" => 1,
            "-mm" => 2,
            _ => 0,
        };
        let mut consumed = flag.len();
        for _ in 0..skip {
            let tok = iter.next()?;
            let pos = s[consumed..].find(tok)?;
            consumed += pos + tok.len();
        }
        s = s[consumed..].trim();
    }
    let cleaned = s.trim_matches('"').trim_matches('\'').trim();
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_string())
    }
}

/// Exports `scene` to a FoldCraft-compatible `.obj` + `.mtl` + `textures/*.png` bundle on disk.
///
/// Preserves real quads (`f v1 v2 v3 v4`), named `o <component>` objects, per-corner UVs,
/// and strictly emits PNG `map_Kd` textures.
pub fn export_obj_mtl_png(scene: &RawScene, obj_path: &Path) -> Result<(), IoError> {
    let (obj_text, mtl_text, tex_files) = build_obj_mtl_png_bundle(scene, obj_path)?;

    if let Some(parent) = obj_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let parent = obj_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = obj_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");

    fs::write(obj_path, obj_text)?;
    fs::write(parent.join(format!("{stem}.mtl")), mtl_text)?;

    if !tex_files.is_empty() {
        let tex_dir = parent.join("textures");
        fs::create_dir_all(&tex_dir)?;
        for (fname, bytes) in tex_files {
            fs::write(tex_dir.join(fname), bytes)?;
        }
    }

    Ok(())
}

/// Exports `scene` as a single self-contained `.zip` archive containing `.obj`, `.mtl`, and `textures/*.png`.
pub fn export_zip_obj_mtl_png(scene: &RawScene, zip_path: &Path) -> Result<(), IoError> {
    let stem = zip_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let fake_obj = Path::new(stem).with_extension("obj");
    let (obj_text, mtl_text, tex_files) = build_obj_mtl_png_bundle(scene, &fake_obj)?;

    if let Some(parent) = zip_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = fs::File::create(zip_path)?;
    let mut zip = ZipWriter::new(file);
    let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);

    zip.start_file(format!("{stem}.obj"), opts)?;
    zip.write_all(obj_text.as_bytes())?;

    zip.start_file(format!("{stem}.mtl"), opts)?;
    zip.write_all(mtl_text.as_bytes())?;

    for (fname, bytes) in tex_files {
        zip.start_file(format!("textures/{fname}"), opts)?;
        zip.write_all(&bytes)?;
    }
    zip.finish()?;
    Ok(())
}

fn build_obj_mtl_png_bundle(
    scene: &RawScene,
    obj_path: &Path,
) -> Result<ObjBundle, IoError> {
    let stem = obj_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mtl_file = format!("{stem}.mtl");

    // Assign deterministic unique PNG filenames to textures used by materials.
    let mut tex_filenames: HashMap<usize, String> = HashMap::new();
    let mut used_names: HashMap<String, usize> = HashMap::new();
    let mut tex_files: Vec<(String, Vec<u8>)> = Vec::new();

    for mat in &scene.materials {
        if let Some(ti) = mat.albedo_texture
            && !tex_filenames.contains_key(&ti)
            && let Some(tex) = scene.textures.get(ti)
            && !tex.role.is_data_map()
        {
            let base = sanitize_stem(&tex.name);
            let count = used_names.entry(base.clone()).or_insert(0);
            let fname = if *count == 0 {
                format!("{base}.png")
            } else {
                format!("{base}_{count}.png")
            };
            *count += 1;
            let png_bytes = encode_png_bytes(tex)?;
            tex_files.push((fname.clone(), png_bytes));
            tex_filenames.insert(ti, fname);
        }
    }

    // Write MTL.
    let mut mtl = String::from("# Exported by CraftPrep\n\n");
    for mat in &scene.materials {
        let mname = sanitize_stem(&mat.name);
        let _ = writeln!(mtl, "newmtl {mname}");
        let _ = writeln!(
            mtl,
            "Kd {:.6} {:.6} {:.6}",
            mat.base_color[0], mat.base_color[1], mat.base_color[2]
        );
        let _ = writeln!(mtl, "d {:.6}", mat.base_color[3]);
        if let Some(ti) = mat.albedo_texture
            && let Some(fname) = tex_filenames.get(&ti)
        {
            let _ = writeln!(mtl, "map_Kd textures/{fname}");
        }
        mtl.push('\n');
    }

    // Write OBJ (preserving real quads, named components, and exact corner UVs).
    let mut obj = String::from("# Exported by CraftPrep (quads and components preserved)\n");
    if !scene.materials.is_empty() {
        let _ = writeln!(obj, "mtllib {mtl_file}");
    }
    obj.push('\n');

    for v in &scene.vertices {
        let _ = writeln!(obj, "v {:.6} {:.6} {:.6}", v.x, v.y, v.z);
    }
    obj.push('\n');

    // Collect deduplicated per-face-corner UVs.
    let mut uv_out: Vec<Vec2> = Vec::new();
    let mut face_uv_indices: Vec<Vec<usize>> = Vec::with_capacity(scene.faces.len());
    for face in &scene.faces {
        if face.uvs.len() == face.verts.len() {
            let mut idxs = Vec::with_capacity(face.uvs.len());
            for &uv in &face.uvs {
                uv_out.push(uv);
                idxs.push(uv_out.len()); // 1-based OBJ index
            }
            face_uv_indices.push(idxs);
        } else {
            face_uv_indices.push(Vec::new());
        }
    }
    for uv in &uv_out {
        let _ = writeln!(obj, "vt {:.6} {:.6}", uv.x, uv.y);
    }
    if !uv_out.is_empty() {
        obj.push('\n');
    }

    // Group face writes by component for clean `o <name>` blocks.
    let mut order: Vec<Option<usize>> = Vec::new();
    let mut seen_comp: HashSet<Option<usize>> = HashSet::new();
    for f in &scene.faces {
        if seen_comp.insert(f.component) {
            order.push(f.component);
        }
    }

    for comp_opt in order {
        if let Some(cid) = comp_opt {
            let cname = scene
                .components
                .get(cid)
                .map_or("object", |c| c.name.as_str());
            let _ = writeln!(obj, "o {}", sanitize_stem(cname));
        } else if scene.components.is_empty() {
            let _ = writeln!(obj, "o {}", sanitize_stem(&scene.name));
        } else {
            obj.push_str("o default\n");
        }

        let mut last_mat: Option<usize> = None;
        for (fi, face) in scene.faces.iter().enumerate() {
            if face.component != comp_opt {
                continue;
            }
            if face.material != last_mat
                && let Some(mi) = face.material
                && let Some(m) = scene.materials.get(mi)
            {
                let _ = writeln!(obj, "usemtl {}", sanitize_stem(&m.name));
                last_mat = Some(mi);
            }
            obj.push('f');
            let uvs = &face_uv_indices[fi];
            for (k, &vi) in face.verts.iter().enumerate() {
                if uvs.is_empty() {
                    let _ = write!(obj, " {}", vi + 1);
                } else {
                    let _ = write!(obj, " {}/{}", vi + 1, uvs[k]);
                }
            }
            obj.push('\n');
        }
        obj.push('\n');
    }

    Ok((obj, mtl, tex_files))
}

fn parse_next_f64<'a>(parts: &mut impl Iterator<Item = &'a str>) -> Result<f64, IoError> {
    parts
        .next()
        .ok_or_else(|| parse_err("missing numeric coordinate".to_string()))?
        .parse::<f64>()
        .map_err(|e| parse_err(format!("invalid float: {e}")))
}

fn resolve_obj_index(raw: isize, len: usize) -> Result<usize, IoError> {
    if raw > 0 {
        let idx = (raw - 1) as usize;
        if idx < len {
            return Ok(idx);
        }
    } else if raw < 0 {
        let back = raw.unsigned_abs();
        if back <= len {
            return Ok(len - back);
        }
    }
    Err(parse_err(format!(
        "OBJ index {raw} out of bounds for length {len}"
    )))
}

fn parse_err(message: String) -> IoError {
    IoError::Parse {
        format: "OBJ",
        message,
    }
}
