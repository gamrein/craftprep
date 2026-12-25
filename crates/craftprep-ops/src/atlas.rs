//! UV-safe shelf-packing texture atlas generator.
//!
//! Combines eligible non-tiled `[0, 1]` albedo textures into a single RGBA8 PNG atlas
//! with edge-extruded gutter padding to prevent bilinear seam bleed.
//! Repeating/tiled textures (with UVs outside `[-0.01, 1.01]`) are automatically skipped
//! so repeating brickwork/ground patterns stay intact.

use std::collections::{HashMap, HashSet};

use craftprep_core::{RawScene, TextureData, TextureRole};
use image::{RgbaImage, imageops::FilterType};

/// Result summary of an atlas-packing pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct AtlasSummary {
    pub packed_textures: usize,
    pub skipped_tiled: usize,
    pub atlas_width: u32,
    pub atlas_height: u32,
}

#[derive(Debug, Clone)]
struct Placement {
    tex_idx: usize,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Shelf-packs eligible non-tiled albedo textures in `scene` into a single RGBA8 atlas.
pub fn pack_texture_atlas(
    scene: &mut RawScene,
    max_atlas_px: u32,
    padding_px: u32,
) -> AtlasSummary {
    let max_px = max_atlas_px.max(256);
    let pad = padding_px.min(32);

    // Collect textures actively used by materials and check UV bounds per texture.
    let mut active_tex_ids: HashSet<usize> = HashSet::new();
    for mat in &scene.materials {
        if let Some(ti) = mat.albedo_texture
            && let Some(tex) = scene.textures.get(ti)
            && !tex.role.is_data_map()
            && tex.rgba.len() == (tex.width * tex.height * 4) as usize
        {
            active_tex_ids.insert(ti);
        }
    }
    if active_tex_ids.len() < 2 {
        return AtlasSummary::default();
    }

    let mut is_tiled: HashMap<usize, bool> = HashMap::new();
    let mut has_uv_face: HashSet<usize> = HashSet::new();
    for face in &scene.faces {
        let Some(mi) = face.material else { continue };
        let Some(mat) = scene.materials.get(mi) else { continue };
        let Some(ti) = mat.albedo_texture else { continue };
        if !active_tex_ids.contains(&ti) {
            continue;
        }
        if face.uvs.len() != face.verts.len() {
            continue;
        }
        has_uv_face.insert(ti);
        for uv in &face.uvs {
            if uv.x < -0.01 || uv.x > 1.01 || uv.y < -0.01 || uv.y > 1.01 {
                is_tiled.insert(ti, true);
            }
        }
    }

    let mut eligible: Vec<usize> = active_tex_ids
        .into_iter()
        .filter(|ti| has_uv_face.contains(ti) && !is_tiled.get(ti).copied().unwrap_or(false))
        .collect();
    let skipped_tiled = is_tiled.values().filter(|&&b| b).count();

    if eligible.len() < 2 {
        return AtlasSummary {
            skipped_tiled,
            ..AtlasSummary::default()
        };
    }

    // Sort tallest first for compact shelf packing.
    eligible.sort_by(|&a, &b| {
        let ta = &scene.textures[a];
        let tb = &scene.textures[b];
        tb.height.cmp(&ta.height).then_with(|| tb.width.cmp(&ta.width))
    });

    // Try decreasing uniform tile scale factors until everything fits inside max_px x max_px.
    let mut chosen: Option<(u32, u32, Vec<Placement>, f64)> = None;
    for attempt in 0..8 {
        let scale = 1.0 / f64::from(1u32 << attempt);
        let sizes: Vec<(usize, u32, u32)> = eligible
            .iter()
            .map(|&ti| {
                let t = &scene.textures[ti];
                let w = ((f64::from(t.width) * scale).round() as u32).clamp(16, max_px - pad * 2);
                let h = ((f64::from(t.height) * scale).round() as u32).clamp(16, max_px - pad * 2);
                (ti, w, h)
            })
            .collect();

        if let Some((aw, ah, placements)) = try_shelf_pack(&sizes, max_px, pad) {
            chosen = Some((aw, ah, placements, scale));
            break;
        }
    }

    let Some((atlas_w, atlas_h, placements, _scale)) = chosen else {
        return AtlasSummary {
            skipped_tiled,
            ..AtlasSummary::default()
        };
    };

    // Compose RGBA8 atlas image with edge-extruded gutter padding to stop bilinear bleed.
    let mut atlas_rgba = vec![0u8; (atlas_w * atlas_h * 4) as usize];
    let mut placement_map: HashMap<usize, &Placement> = HashMap::new();

    for pl in &placements {
        let src_tex = &scene.textures[pl.tex_idx];
        let tile_rgba = if src_tex.width == pl.w && src_tex.height == pl.h {
            src_tex.rgba.clone()
        } else if let Some(img) =
            RgbaImage::from_raw(src_tex.width, src_tex.height, src_tex.rgba.clone())
        {
            image::imageops::resize(&img, pl.w, pl.h, FilterType::Lanczos3).into_raw()
        } else {
            continue;
        };

        blit_with_extruded_pad(&mut atlas_rgba, atlas_w, atlas_h, &tile_rgba, pl, pad);
        placement_map.insert(pl.tex_idx, pl);
    }

    // Add new atlas texture to scene.
    let atlas_tex_idx = scene.textures.len();
    scene.textures.push(TextureData {
        name: "craftprep_atlas".to_string(),
        width: atlas_w,
        height: atlas_h,
        rgba: atlas_rgba,
        source_format: "png".to_string(),
        role: TextureRole::Albedo,
    });

    // Remap face UVs (OBJ bottom-left origin) into atlas sub-rectangles.
    let atlas_width_f = f64::from(atlas_w);
    let atlas_height_f = f64::from(atlas_h);
    for face in &mut scene.faces {
        let Some(mi) = face.material else { continue };
        let Some(mat) = scene.materials.get(mi) else { continue };
        let Some(old_ti) = mat.albedo_texture else { continue };
        let Some(pl) = placement_map.get(&old_ti) else { continue };
        if face.uvs.len() != face.verts.len() {
            continue;
        }
        let px = f64::from(pl.x);
        let py = f64::from(pl.y);
        let pw = f64::from(pl.w);
        let ph = f64::from(pl.h);
        for uv in &mut face.uvs {
            let cu = uv.x.clamp(0.0, 1.0);
            let cv = uv.y.clamp(0.0, 1.0);
            uv.x = (px + cu * pw) / atlas_width_f;
            // Top-down pixel row of placed bottom-left V is py + (1 - cv) * ph; convert back to bottom-left V.
            uv.y = (atlas_height_f - (py + ph) + cv * ph) / atlas_height_f;
        }
    }

    // Point all packed materials to the shared atlas texture.
    for mat in &mut scene.materials {
        if let Some(old_ti) = mat.albedo_texture
            && placement_map.contains_key(&old_ti)
        {
            mat.albedo_texture = Some(atlas_tex_idx);
        }
    }

    // Compact unreferenced textures and remap Material::albedo_texture indices.
    let used_final: HashSet<usize> = scene
        .materials
        .iter()
        .filter_map(|m| m.albedo_texture)
        .collect();
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    let mut new_textures = Vec::with_capacity(used_final.len());
    for (old_i, tex) in scene.textures.drain(..).enumerate() {
        if used_final.contains(&old_i) {
            let next = new_textures.len();
            old_to_new.insert(old_i, next);
            new_textures.push(tex);
        }
    }
    scene.textures = new_textures;
    for mat in &mut scene.materials {
        if let Some(old_ti) = mat.albedo_texture {
            mat.albedo_texture = old_to_new.get(&old_ti).copied();
        }
    }

    AtlasSummary {
        packed_textures: placement_map.len(),
        skipped_tiled,
        atlas_width: atlas_w,
        atlas_height: atlas_h,
    }
}

fn try_shelf_pack(
    items: &[(usize, u32, u32)],
    max_px: u32,
    pad: u32,
) -> Option<(u32, u32, Vec<Placement>)> {
    let mut cur_x = pad;
    let mut cur_y = pad;
    let mut row_h = 0u32;
    let mut used_w = 0u32;
    let mut placements = Vec::with_capacity(items.len());

    for &(tex_idx, w, h) in items {
        if cur_x + w + pad > max_px {
            cur_x = pad;
            cur_y = cur_y.checked_add(row_h + pad)?;
            row_h = 0;
        }
        if cur_y + h + pad > max_px || cur_x + w + pad > max_px {
            return None;
        }
        placements.push(Placement {
            tex_idx,
            x: cur_x,
            y: cur_y,
            w,
            h,
        });
        cur_x += w + pad;
        used_w = used_w.max(cur_x);
        row_h = row_h.max(h);
    }

    let used_h = cur_y + row_h + pad;
    let atlas_w = used_w.next_power_of_two().min(max_px);
    let atlas_h = used_h.next_power_of_two().min(max_px);
    Some((atlas_w, atlas_h, placements))
}

fn blit_with_extruded_pad(
    atlas: &mut [u8],
    atlas_w: u32,
    atlas_h: u32,
    tile: &[u8],
    pl: &Placement,
    pad: u32,
) {
    let x_start = pl.x.saturating_sub(pad);
    let x_end = (pl.x + pl.w + pad).min(atlas_w);
    let y_start = pl.y.saturating_sub(pad);
    let y_end = (pl.y + pl.h + pad).min(atlas_h);

    for dy in y_start..y_end {
        let sy = dy.saturating_sub(pl.y).min(pl.h.saturating_sub(1));
        for dx in x_start..x_end {
            let sx = dx.saturating_sub(pl.x).min(pl.w.saturating_sub(1));
            let sidx = ((sy * pl.w + sx) * 4) as usize;
            let didx = ((dy * atlas_w + dx) * 4) as usize;
            atlas[didx..didx + 4].copy_from_slice(&tile[sidx..sidx + 4]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftprep_core::{Face, Material};
    use craftprep_math::{Vec2, Vec3};

    fn solid_tex(name: &str, size: u32, rgba: [u8; 4]) -> TextureData {
        let mut buf = Vec::with_capacity((size * size * 4) as usize);
        for _ in 0..(size * size) {
            buf.extend_from_slice(&rgba);
        }
        TextureData {
            name: name.to_string(),
            width: size,
            height: size,
            rgba: buf,
            source_format: "png".to_string(),
            role: TextureRole::Albedo,
        }
    }

    #[test]
    fn packs_non_tiled_textures_and_skips_tiled() {
        let mut scene = RawScene::new("atlas_test");
        scene.vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        scene.textures = vec![
            solid_tex("a", 32, [255, 0, 0, 255]),
            solid_tex("b", 32, [0, 255, 0, 255]),
            solid_tex("tiled", 32, [0, 0, 255, 255]),
        ];
        scene.materials = vec![
            Material {
                name: "m0".to_string(),
                albedo_texture: Some(0),
                ..Material::default()
            },
            Material {
                name: "m1".to_string(),
                albedo_texture: Some(1),
                ..Material::default()
            },
            Material {
                name: "m2".to_string(),
                albedo_texture: Some(2),
                ..Material::default()
            },
        ];
        scene.faces = vec![
            Face {
                verts: vec![0, 1, 2],
                uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0)],
                material: Some(0),
                component: None,
            },
            Face {
                verts: vec![0, 2, 3],
                uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)],
                material: Some(1),
                component: None,
            },
            Face {
                verts: vec![0, 1, 3],
                uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(2.5, 0.0), Vec2::new(0.0, 2.5)],
                material: Some(2),
                component: None,
            },
        ];

        let summary = pack_texture_atlas(&mut scene, 512, 4);
        assert_eq!(summary.packed_textures, 2);
        assert_eq!(summary.skipped_tiled, 1);
        // 1 atlas + 1 untouched tiled texture = 2 textures total.
        assert_eq!(scene.textures.len(), 2);
        assert_eq!(scene.materials[0].albedo_texture, scene.materials[1].albedo_texture);
        assert_ne!(scene.materials[0].albedo_texture, scene.materials[2].albedo_texture);
    }
}
