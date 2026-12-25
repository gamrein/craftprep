//! Pure-Rust importers and exporters for CraftPrep.
//!
//! Import formats: `.obj` (+ `.mtl`), `.glb`, `.gltf`, `.stl` (ASCII/Binary), `.zip` (in-memory).
//! Image codecs (via `image` crate): PNG, JPEG, WebP, BMP, TGA, TIFF -> normalized RGBA8 PNG.
//! Export formats:
//! - FoldCraft-ready `.obj` + `.mtl` + `textures/*.png` (preserves real quads & `o` components)
//! - PopCraft-ready binary `.glb` (Y-up, Front `+Z`, embedded `image/png` albedo textures)
//! - Optional `.zip` bundle wrapping `.obj` + `.mtl` + `textures/*.png`

pub mod blender;
pub mod gltf;
pub mod obj;
pub mod stl;

use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;

use craftprep_core::{RawScene, TextureData, TextureRole, classify_texture_name};
use image::{ImageFormat, RgbaImage};
use thiserror::Error;
use zip::ZipArchive;

/// Errors returned by IO, parsing, image decoding, or export routines.
#[derive(Debug, Error)]
pub enum IoError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{format} parse error: {message}")]
    Parse { format: &'static str, message: String },
    #[error("image codec error: {0}")]
    Image(#[from] image::ImageError),
    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported file format: {0}")]
    UnsupportedFormat(String),
}

/// Loads any supported 3D asset (`.obj`, `.glb`, `.gltf`, `.stl`, or `.zip`) into a [`RawScene`].
pub fn load_scene(path: &Path) -> Result<RawScene, IoError> {
    let bytes = fs::read(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();

    if bytes.starts_with(b"PK\x03\x04") || bytes.starts_with(b"PK\x05\x06") {
        return load_zip_bytes(&bytes, &stem);
    }
    if bytes.len() >= 12 && &bytes[..4] == b"glTF" {
        return gltf::parse_gltf_bytes(&bytes, path.parent(), &stem);
    }

    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    match ext.as_str() {
        "obj" => {
            let text = String::from_utf8(bytes).map_err(|_| IoError::Parse {
                format: "OBJ",
                message: "file is not valid UTF-8".to_string(),
            })?;
            let base = path.parent().unwrap_or_else(|| Path::new("."));
            obj::parse_obj_with_resolver(&text, &stem, |rel| read_relative_or_basename(base, rel))
        }
        "gltf" | "glb" => gltf::parse_gltf_bytes(&bytes, path.parent(), &stem),
        "stl" => stl::parse_stl_bytes(&bytes, &stem),
        "zip" => load_zip_bytes(&bytes, &stem),
        other => Err(IoError::UnsupportedFormat(other.to_string())),
    }
}

/// Loads a `.zip` archive fully in memory, ignoring `__MACOSX` entries.
/// Prefers `.glb`, then `.gltf`, then `.obj` + `.mtl` + textures, then `.stl`.
pub fn load_zip_bytes(bytes: &[u8], fallback_name: &str) -> Result<RawScene, IoError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut entries: Vec<(String, Vec<u8>)> = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name().replace('\\', "/");
        if name.to_ascii_lowercase().contains("__macosx") {
            continue;
        }
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut buf)?;
        entries.push((name, buf));
    }

    // Prefer GLB.
    if let Some((name, data)) = find_by_ext(&entries, "glb") {
        let stem = stem_from_entry(name, fallback_name);
        return gltf::parse_gltf_bytes(data, None, &stem);
    }

    // Then OBJ (+ MTL + textures inside ZIP).
    if let Some((obj_name, obj_bytes)) = find_by_ext(&entries, "obj") {
        let stem = stem_from_entry(obj_name, fallback_name);
        let obj_dir = obj_name.rsplit_once('/').map_or("", |(d, _)| d);
        let obj_text = String::from_utf8(obj_bytes.clone()).map_err(|_| IoError::Parse {
            format: "OBJ",
            message: "OBJ inside ZIP is not valid UTF-8".to_string(),
        })?;
        return obj::parse_obj_with_resolver(&obj_text, &stem, |rel| {
            find_in_zip_entries(&entries, obj_dir, rel)
        });
    }

    // Then STL.
    if let Some((stl_name, stl_bytes)) = find_by_ext(&entries, "stl") {
        let stem = stem_from_entry(stl_name, fallback_name);
        return stl::parse_stl_bytes(stl_bytes, &stem);
    }

    Err(IoError::Parse {
        format: "ZIP",
        message: "ZIP archive contains no .glb, .obj, or .stl model".to_string(),
    })
}

/// Decodes PNG, JPEG, WebP, BMP, TGA, or TIFF image bytes into an RGBA8 [`TextureData`].
pub fn decode_texture_bytes(name: &str, bytes: &[u8]) -> Result<TextureData, IoError> {
    let format = image::guess_format(bytes)?;
    let img = image::load_from_memory_with_format(bytes, format)?;
    let rgba_img = img.to_rgba8();
    let (width, height) = rgba_img.dimensions();
    let source_format = match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpeg",
        ImageFormat::WebP => "webp",
        ImageFormat::Bmp => "bmp",
        ImageFormat::Tga => "tga",
        ImageFormat::Tiff => "tiff",
        _ => "other",
    }
    .to_string();

    let mut role = classify_texture_name(name);
    let data = TextureData {
        name: sanitize_stem(name),
        width,
        height,
        rgba: rgba_img.into_raw(),
        source_format,
        role,
    };
    if role == TextureRole::Albedo && data.looks_like_normal_map() {
        role = TextureRole::Normal;
    }
    Ok(TextureData { role, ..data })
}

/// Encodes an RGBA8 [`TextureData`] to standard PNG bytes.
pub fn encode_png_bytes(tex: &TextureData) -> Result<Vec<u8>, IoError> {
    let img = RgbaImage::from_raw(tex.width, tex.height, tex.rgba.clone()).ok_or_else(|| {
        IoError::Parse {
            format: "PNG",
            message: format!(
                "invalid RGBA buffer length {} for {}x{} texture '{}'",
                tex.rgba.len(),
                tex.width,
                tex.height,
                tex.name
            ),
        }
    })?;
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::Png)?;
    Ok(cursor.into_inner())
}

/// Sanitizes a material/texture/component identifier to safe ASCII filename characters.
pub fn sanitize_stem(raw: &str) -> String {
    let base = raw
        .rsplit('/')
        .next()
        .unwrap_or(raw)
        .rsplit('\\')
        .next()
        .unwrap_or(raw);
    let no_ext = base.rsplit_once('.').map_or(base, |(s, _)| s);
    let mut out = String::with_capacity(no_ext.len());
    for ch in no_ext.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else if ch.is_whitespace() || ch == '.' {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "texture".to_string()
    } else {
        trimmed.to_string()
    }
}

fn read_relative_or_basename(base_dir: &Path, rel: &str) -> Option<Vec<u8>> {
    let norm = rel.replace('\\', "/");
    let candidate = base_dir.join(&norm);
    if let Ok(bytes) = fs::read(&candidate) {
        return Some(bytes);
    }
    let fname = Path::new(&norm).file_name()?;
    fs::read(base_dir.join(fname)).ok()
}

fn find_by_ext<'a>(entries: &'a [(String, Vec<u8>)], ext: &str) -> Option<(&'a str, &'a Vec<u8>)> {
    entries.iter().find_map(|(n, b)| {
        Path::new(n)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(ext))
            .then_some((n.as_str(), b))
    })
}

fn stem_from_entry(entry_name: &str, fallback: &str) -> String {
    Path::new(entry_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

fn find_in_zip_entries(entries: &[(String, Vec<u8>)], obj_dir: &str, rel: &str) -> Option<Vec<u8>> {
    let norm_rel = rel.replace('\\', "/");
    let joined = if obj_dir.is_empty() {
        norm_rel.clone()
    } else {
        format!("{obj_dir}/{norm_rel}")
    };
    let joined_lower = joined.to_ascii_lowercase();
    let rel_lower = norm_rel.to_ascii_lowercase();
    let base_lower = norm_rel
        .rsplit('/')
        .next()
        .unwrap_or(&norm_rel)
        .to_ascii_lowercase();

    entries
        .iter()
        .find(|(n, _)| n.to_ascii_lowercase() == joined_lower)
        .or_else(|| {
            entries
                .iter()
                .find(|(n, _)| n.to_ascii_lowercase().ends_with(&rel_lower))
        })
        .or_else(|| {
            entries.iter().find(|(n, _)| {
                n.rsplit('/')
                    .next()
                    .unwrap_or(n)
                    .to_ascii_lowercase()
                    == base_lower
            })
        })
        .map(|(_, b)| b.clone())
}
