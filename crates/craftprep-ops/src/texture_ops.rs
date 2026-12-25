//! Texture role cleanup, DPI-aware resizing, and matte cardstock print tone-mapping.

use craftprep_core::{PrepConfig, RawScene};
use image::{RgbaImage, imageops::FilterType};

/// Detaches any non-albedo data maps (normal, roughness, metallic, AO, bump, opacity)
/// from material albedo slots and records them in `Material::stripped_maps`.
pub fn strip_data_maps(scene: &mut RawScene) -> usize {
    let mut stripped_total = 0usize;

    for mat in &mut scene.materials {
        if let Some(tex_idx) = mat.albedo_texture
            && let Some(tex) = scene.textures.get(tex_idx)
            && (tex.role.is_data_map() || tex.looks_like_normal_map())
        {
            mat.stripped_maps.push(tex.name.clone());
            mat.albedo_texture = None;
            stripped_total += 1;
        }
    }

    // Re-tag any texture detected purely via pixel analysis as Normal.
    for tex in &mut scene.textures {
        if !tex.role.is_data_map() && tex.looks_like_normal_map() {
            tex.role = craftprep_core::TextureRole::Normal;
        }
    }

    stripped_total
}

/// Resizes oversized textures (via Lanczos3) and applies cardstock brightness/saturation/contrast adjustments.
/// Returns `(textures_resized, textures_tone_mapped)`.
pub fn optimize_textures(scene: &mut RawScene, cfg: &PrepConfig) -> (usize, usize) {
    let do_tone = (cfg.cardstock_brightness - 1.0).abs() > 1e-3
        || (cfg.cardstock_saturation - 1.0).abs() > 1e-3
        || (cfg.cardstock_contrast - 1.0).abs() > 1e-3;

    let mut resized_count = 0usize;
    let mut toned_count = 0usize;

    // Collect only textures actually referenced as albedo by a material.
    let active_indices: Vec<usize> = scene
        .materials
        .iter()
        .filter_map(|m| m.albedo_texture)
        .collect();

    for (idx, tex) in scene.textures.iter_mut().enumerate() {
        if tex.role.is_data_map() || !active_indices.contains(&idx) {
            continue;
        }
        if tex.rgba.len() != (tex.width * tex.height * 4) as usize {
            continue;
        }

        // 1. Resize down to max_texture_px while preserving aspect ratio.
        if cfg.max_texture_px > 0 && (tex.width > cfg.max_texture_px || tex.height > cfg.max_texture_px) {
            let max_dim = f64::from(tex.width.max(tex.height));
            let scale = f64::from(cfg.max_texture_px) / max_dim;
            let new_w = ((f64::from(tex.width) * scale).round() as u32).max(1);
            let new_h = ((f64::from(tex.height) * scale).round() as u32).max(1);
            if let Some(img) = RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone()) {
                let resized = image::imageops::resize(&img, new_w, new_h, FilterType::Lanczos3);
                tex.width = new_w;
                tex.height = new_h;
                tex.rgba = resized.into_raw();
                resized_count += 1;
            }
        }

        // 2. Matte cardstock print tone-mapping (brightness, contrast, saturation).
        if do_tone {
            apply_tone_map(
                &mut tex.rgba,
                cfg.cardstock_brightness,
                cfg.cardstock_saturation,
                cfg.cardstock_contrast,
            );
            toned_count += 1;
        }

        // Output format normalized to PNG on export.
        tex.source_format = "png".to_string();
    }

    (resized_count, toned_count)
}

fn apply_tone_map(rgba: &mut [u8], brightness: f32, saturation: f32, contrast: f32) {
    let (pixels, _) = rgba.as_chunks_mut::<4>();
    for px in pixels {
        let mut r = f32::from(px[0]) / 255.0;
        let mut g = f32::from(px[1]) / 255.0;
        let mut b = f32::from(px[2]) / 255.0;

        // Brightness + contrast centered on mid-gray 0.5.
        r = (r * brightness - 0.5) * contrast + 0.5;
        g = (g * brightness - 0.5) * contrast + 0.5;
        b = (b * brightness - 0.5) * contrast + 0.5;

        // Saturation around Rec.709 luminance.
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        r = luma + (r - luma) * saturation;
        g = luma + (g - luma) * saturation;
        b = luma + (b - luma) * saturation;

        px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
        px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
}
