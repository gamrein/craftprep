//! Comprehensive paper-readiness diagnostics and scoring for FoldCraft and PopCraft.

use std::collections::{HashMap, HashSet};

use craftprep_core::{
    DiagnosticIssue, DiagnosticsReport, IssueSeverity, PrepConfig, RawScene, TargetApp,
};
use craftprep_math::{Vec3, is_sliver_triangle, quad_twist_deg};

use crate::detect_is_z_up;

/// Analyzes a [`RawScene`] against the target configuration and produces a scored report.
pub fn diagnose(scene: &RawScene, cfg: &PrepConfig) -> DiagnosticsReport {
    let bbox = scene.bbox();
    let (bbox_min, bbox_max, size) = match bbox {
        Some(b) => (b.min.to_array_f64(), b.max.to_array_f64(), b.size().to_array_f64()),
        None => ([0.0; 3], [0.0; 3], [0.0; 3]),
    };

    let mut tri_count = 0usize;
    let mut quad_count = 0usize;
    let mut ngon_count = 0usize;
    let mut degenerate_faces = 0usize;
    let mut sliver_triangles = 0usize;
    let mut non_planar_quads = 0usize;
    let mut max_quad_twist_deg = 0.0_f64;

    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edge_lengths: HashMap<(usize, usize), f64> = HashMap::new();
    let mut seen_faces: HashSet<Vec<usize>> = HashSet::new();
    let mut duplicate_faces = 0usize;

    let mut total_area = 0.0_f64;
    let mut ground_skirt_area = 0.0_f64;
    let min_y = bbox_min[1];
    let height_y = size[1].max(1e-9);

    for face in &scene.faces {
        match face.verts.len() {
            3 => tri_count += 1,
            4 => quad_count += 1,
            _ => ngon_count += 1,
        }

        // Duplicate check (order-insensitive vertex set).
        if face.verts.len() >= 3 {
            let mut key = face.verts.clone();
            key.sort_unstable();
            if !seen_faces.insert(key) {
                duplicate_faces += 1;
            }
        }

        let area = face.area(&scene.vertices);
        if area <= 1e-12 || face.verts.len() < 3 {
            degenerate_faces += 1;
            continue;
        }
        total_area += area;

        // Track ground-skirt ratio: near-horizontal faces sitting within bottom 5% of model height.
        if let Some(n) = face.normal(&scene.vertices)
            && n.y.abs() > 0.92
        {
            let max_fy = face
                .verts
                .iter()
                .map(|&vi| scene.vertices[vi].y)
                .fold(f64::NEG_INFINITY, f64::max);
            if (max_fy - min_y) <= height_y * 0.05 {
                ground_skirt_area += area;
            }
        }

        if face.is_tri() {
            let a = scene.vertices[face.verts[0]];
            let b = scene.vertices[face.verts[1]];
            let c = scene.vertices[face.verts[2]];
            if is_sliver_triangle(a, b, c) {
                sliver_triangles += 1;
            }
        } else if face.is_quad() {
            let a = scene.vertices[face.verts[0]];
            let b = scene.vertices[face.verts[1]];
            let c = scene.vertices[face.verts[2]];
            let d = scene.vertices[face.verts[3]];
            let twist = quad_twist_deg(a, b, c, d);
            max_quad_twist_deg = max_quad_twist_deg.max(twist);
            if twist > 1.5 {
                non_planar_quads += 1;
            }
        }

        for i in 0..face.verts.len() {
            let v0 = face.verts[i];
            let v1 = face.verts[(i + 1) % face.verts.len()];
            let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
            *edge_counts.entry(key).or_insert(0) += 1;
            edge_lengths
                .entry(key)
                .or_insert_with(|| scene.vertices[v0].distance(scene.vertices[v1]));
        }
    }

    let mut non_manifold_edges = 0usize;
    let mut boundary_edges = 0usize;
    let mut short_edges = 0usize;

    let min_edge_thresh = if cfg.target_height_mm.is_some() || cfg.target_width_mm.is_some() {
        cfg.min_edge_mm
    } else {
        // Without a physical target size, only flag near-zero micro edges relative to bbox diagonal.
        bbox.map_or(0.0, |b| b.diagonal() * 0.002)
    };

    for (key, count) in &edge_counts {
        if *count == 1 {
            boundary_edges += 1;
        } else if *count > 2 {
            non_manifold_edges += 1;
        }
        if edge_lengths[key] < min_edge_thresh {
            short_edges += 1;
        }
    }

    let data_map_textures = scene.textures.iter().filter(|t| t.role.is_data_map()).count();
    let non_png_textures = scene
        .textures
        .iter()
        .filter(|t| !t.source_format.eq_ignore_ascii_case("png"))
        .count();

    let (effective_dpi_min, effective_dpi_max) = estimate_effective_dpi(scene, cfg, &size);
    let ground_skirt_ratio = if total_area > 1e-12 {
        ground_skirt_area / total_area
    } else {
        0.0
    };
    let detected_z_up = detect_is_z_up(scene);

    let mut issues = Vec::new();
    let mut score: i32 = 100;

    if detected_z_up {
        score -= 10;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "z_up".to_string(),
            message: "Model appears to be Z-up (common Blender/CAD export); Y-up recommended."
                .to_string(),
        });
    }
    if non_manifold_edges > 0 {
        score -= i32::from(non_manifold_edges.min(20) as u8) * 2;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Error,
            code: "non_manifold".to_string(),
            message: format!("{non_manifold_edges} non-manifold edge(s) shared by >2 faces."),
        });
    }
    if duplicate_faces > 0 {
        score -= i32::from(duplicate_faces.min(10) as u8) * 2;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "duplicate_faces".to_string(),
            message: format!("{duplicate_faces} duplicate face(s) detected."),
        });
    }
    if degenerate_faces > 0 {
        score -= 5;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "degenerate_faces".to_string(),
            message: format!("{degenerate_faces} degenerate zero-area face(s) detected."),
        });
    }
    if non_planar_quads > 0 && cfg.target == TargetApp::Foldcraft {
        score -= i32::from(non_planar_quads.min(15) as u8).max(3);
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "non_planar_quads".to_string(),
            message: format!(
                "{non_planar_quads} non-planar quad(s) (max twist {max_quad_twist_deg:.1} deg)."
            ),
        });
    }
    if sliver_triangles > 0 {
        score -= i32::from(sliver_triangles.min(10) as u8).max(2);
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "sliver_triangles".to_string(),
            message: format!("{sliver_triangles} thin sliver triangle(s) detected."),
        });
    }
    if short_edges > 0 && (cfg.target_height_mm.is_some() || cfg.target_width_mm.is_some()) {
        score -= 5;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Info,
            code: "short_edges".to_string(),
            message: format!(
                "{short_edges} edge(s) are shorter than {:.1} mm at target scale.",
                cfg.min_edge_mm
            ),
        });
    }
    if data_map_textures > 0 {
        score -= 8;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "data_maps".to_string(),
            message: format!(
                "{data_map_textures} non-albedo PBR data map(s) found (normal/roughness/metallic/AO)."
            ),
        });
    }
    if non_png_textures > 0 {
        score -= 8;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Warning,
            code: "non_png_textures".to_string(),
            message: format!(
                "{non_png_textures} texture(s) are not PNG (FoldCraft/PopCraft require PNG/BMP/PPM)."
            ),
        });
    }
    if cfg.target == TargetApp::Popcraft && ground_skirt_ratio > 0.15 {
        score -= 6;
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Info,
            code: "ground_skirt".to_string(),
            message: format!(
                "Flat bottom ground-skirt makes up {:.0}% of surface area.",
                ground_skirt_ratio * 100.0
            ),
        });
    }
    if cfg.target == TargetApp::Foldcraft && tri_count > 0 && quad_count == 0 && ngon_count == 0 {
        issues.push(DiagnosticIssue {
            severity: IssueSeverity::Info,
            code: "all_triangles".to_string(),
            message: "Mesh is fully triangulated; quad recovery can improve FoldCraft strip unfolding."
                .to_string(),
        });
    }

    let clamped_score = score.clamp(0, 100) as u8;

    DiagnosticsReport {
        score: clamped_score,
        vertex_count: scene.vertices.len(),
        face_count: scene.faces.len(),
        tri_count,
        quad_count,
        ngon_count,
        component_count: scene.components.len(),
        material_count: scene.materials.len(),
        texture_count: scene.textures.len(),
        non_manifold_edges,
        boundary_edges,
        duplicate_faces,
        degenerate_faces,
        sliver_triangles,
        non_planar_quads,
        max_quad_twist_deg,
        short_edges,
        ground_skirt_ratio,
        detected_z_up,
        bbox_min,
        bbox_max,
        size,
        data_map_textures,
        non_png_textures,
        effective_dpi_min,
        effective_dpi_max,
        issues,
    }
}

fn estimate_effective_dpi(
    scene: &RawScene,
    cfg: &PrepConfig,
    size: &[f64; 3],
) -> (Option<f64>, Option<f64>) {
    if scene.textures.is_empty() || scene.faces.is_empty() {
        return (None, None);
    }

    // Determine effective scale to mm.
    let scale_mm = if let Some(h) = cfg.target_height_mm {
        if size[1] > 1e-6 { h / size[1] } else { 1.0 }
    } else if let Some(w) = cfg.target_width_mm {
        if size[0] > 1e-6 { w / size[0] } else { 1.0 }
    } else {
        1.0
    };

    let mut min_dpi = f64::INFINITY;
    let mut max_dpi = 0.0_f64;

    for face in &scene.faces {
        let Some(mat_idx) = face.material else {
            continue;
        };
        let Some(mat) = scene.materials.get(mat_idx) else {
            continue;
        };
        let Some(tex_idx) = mat.albedo_texture else {
            continue;
        };
        let Some(tex) = scene.textures.get(tex_idx) else {
            continue;
        };
        if face.verts.len() < 3 || face.uvs.len() < face.verts.len() {
            continue;
        }
        let area_3d_mm2 = face.area(&scene.vertices) * scale_mm * scale_mm;
        if area_3d_mm2 <= 1e-6 {
            continue;
        }
        // Approximate UV area in pixel^2 via fan triangulation.
        let mut uv_area = 0.0_f64;
        let u0 = face.uvs[0];
        for i in 1..(face.uvs.len() - 1) {
            let e1 = face.uvs[i] - u0;
            let e2 = face.uvs[i + 1] - u0;
            uv_area += 0.5 * (e1.x * e2.y - e1.y * e2.x).abs();
        }
        let px_area = uv_area * f64::from(tex.width) * f64::from(tex.height);
        if px_area <= 1e-3 {
            continue;
        }
        let area_in2 = area_3d_mm2 / (25.4 * 25.4);
        let dpi = (px_area / area_in2).sqrt();
        if dpi.is_finite() && dpi > 0.0 {
            min_dpi = min_dpi.min(dpi);
            max_dpi = max_dpi.max(dpi);
        }
    }

    if min_dpi.is_finite() && max_dpi > 0.0 {
        (Some(min_dpi), Some(max_dpi))
    } else {
        (None, None)
    }
}

/// Ensures outward winding sign helper re-exported for tests/ops.
#[allow(dead_code)]
pub fn face_centroid(verts: &[Vec3], indices: &[usize]) -> Vec3 {
    if indices.is_empty() {
        return Vec3::ZERO;
    }
    let mut sum = Vec3::ZERO;
    for &i in indices {
        sum += verts[i];
    }
    sum / indices.len() as f64
}
