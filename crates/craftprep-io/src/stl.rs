//! ASCII and Binary `.stl` mesh importer.

use craftprep_core::{Component, ComponentRole, Face, RawScene};
use craftprep_math::Vec3;

use crate::IoError;

/// Parses either binary or ASCII STL bytes into a [`RawScene`].
pub fn parse_stl_bytes(bytes: &[u8], scene_name: &str) -> Result<RawScene, IoError> {
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected) = tri_count.checked_mul(50).and_then(|n| n.checked_add(84))
            && expected == bytes.len()
        {
            return parse_binary_stl(bytes, tri_count, scene_name);
        }
    }
    let text = std::str::from_utf8(bytes).map_err(|_| IoError::Parse {
        format: "STL",
        message: "invalid binary/ASCII STL data".to_string(),
    })?;
    parse_ascii_stl(text, scene_name)
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize, scene_name: &str) -> Result<RawScene, IoError> {
    let mut scene = RawScene::new(scene_name);
    scene.components.push(Component {
        name: scene_name.to_string(),
        role: ComponentRole::Structure,
    });
    scene.vertices.reserve(tri_count * 3);
    scene.faces.reserve(tri_count);

    for i in 0..tri_count {
        let base = 84 + i * 50 + 12; // skip facet normal
        let mut verts = Vec::with_capacity(3);
        for k in 0..3 {
            let o = base + k * 12;
            let x = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
            let y = f32::from_le_bytes([bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7]]);
            let z = f32::from_le_bytes([bytes[o + 8], bytes[o + 9], bytes[o + 10], bytes[o + 11]]);
            verts.push(scene.vertices.len());
            scene.vertices.push(Vec3::new(f64::from(x), f64::from(y), f64::from(z)));
        }
        scene.faces.push(Face {
            verts,
            uvs: Vec::new(),
            material: None,
            component: Some(0),
        });
    }

    if scene.faces.is_empty() {
        return Err(IoError::Parse {
            format: "STL",
            message: "binary STL contains no triangles".to_string(),
        });
    }
    Ok(scene)
}

fn parse_ascii_stl(text: &str, scene_name: &str) -> Result<RawScene, IoError> {
    let mut scene = RawScene::new(scene_name);
    scene.components.push(Component {
        name: scene_name.to_string(),
        role: ComponentRole::Structure,
    });
    let mut tri_verts = Vec::with_capacity(3);

    for raw in text.lines() {
        let line = raw.trim();
        let mut parts = line.split_whitespace();
        if parts.next() == Some("vertex") {
            let x = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let y = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let z = parts.next().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            tri_verts.push(scene.vertices.len());
            scene.vertices.push(Vec3::new(x, y, z));
            if tri_verts.len() == 3 {
                scene.faces.push(Face {
                    verts: std::mem::take(&mut tri_verts),
                    uvs: Vec::new(),
                    material: None,
                    component: Some(0),
                });
            }
        }
    }

    if scene.faces.is_empty() {
        return Err(IoError::Parse {
            format: "STL",
            message: "ASCII STL contains no triangles".to_string(),
        });
    }
    Ok(scene)
}
