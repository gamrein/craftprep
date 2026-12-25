//! Diagnostics and non-destructive mesh/texture optimization pipeline for CraftPrep.

pub mod atlas;
pub mod decimate;
pub mod diagnose;
pub mod mesh_ops;
pub mod texture_ops;

use craftprep_core::{OptimizationReport, PrepConfig, RawScene};

pub use diagnose::diagnose;

/// Detects whether a scene is Z-up (common in Blender/CAD exports) rather than Y-up
/// by comparing area-weighted normal projections onto Z and Y.
pub fn detect_is_z_up(scene: &RawScene) -> bool {
    let mut sum_z = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for face in &scene.faces {
        if face.verts.len() < 3 {
            continue;
        }
        let a = scene.vertices[face.verts[0]];
        for i in 1..(face.verts.len() - 1) {
            let b = scene.vertices[face.verts[i]];
            let c = scene.vertices[face.verts[i + 1]];
            let n = (b - a).cross(c - a);
            sum_z += n.z.abs();
            sum_y += n.y.abs();
        }
    }
    sum_z > 1e-6 && sum_z > sum_y * 1.4
}

/// Runs the full CraftPrep optimization pipeline on `scene`, returning a before/after report.
pub fn optimize(scene: &mut RawScene, cfg: &PrepConfig) -> OptimizationReport {
    let before = diagnose(scene, cfg);
    let mut steps_applied = Vec::new();
    let mut warnings = Vec::new();

    // 1. Strip / reclassify non-albedo data maps (normal, roughness, metallic, AO, bump).
    if cfg.strip_data_maps {
        let stripped = texture_ops::strip_data_maps(scene);
        if stripped > 0 {
            steps_applied.push(format!("Stripped {stripped} non-albedo PBR data map(s)"));
        }
    }

    // 2. Orientation: Z-up -> Y-up + optional yaw around Y.
    let should_swap = cfg.force_swap_yz || (cfg.auto_up && before.detected_z_up);
    if should_swap {
        mesh_ops::swap_y_z(scene);
        steps_applied.push("Converted orientation from Z-up to Y-up".to_string());
    }
    let yaw = cfg.yaw_quarters % 4;
    if yaw != 0 {
        mesh_ops::rotate_y_90(scene, yaw);
        steps_applied.push(format!("Rotated {} deg around Y axis", u32::from(yaw) * 90));
    }

    // 3. Scale to physical millimeters & sit on ground plane Y = 0.
    if let Some(scale_applied) = mesh_ops::scale_and_ground(scene, cfg) {
        steps_applied.push(scale_applied);
    }

    // 4. Remove duplicate & degenerate faces before topology welding/repair.
    if cfg.remove_duplicates {
        let (deg, dup) = mesh_ops::remove_degenerate_and_duplicate_faces(scene);
        if deg > 0 || dup > 0 {
            steps_applied.push(format!(
                "Removed {deg} degenerate and {dup} duplicate face(s)"
            ));
        }
    }

    // 5. Component-isolated vertex welding (keeps named parts separate, preserves per-corner UVs).
    if cfg.weld_epsilon_rel > 0.0 {
        let merged = mesh_ops::weld_vertices_by_component(scene, cfg.weld_epsilon_rel);
        if merged > 0 {
            steps_applied.push(format!(
                "Welded {merged} coincident vertex/vertices (per component, UVs preserved)"
            ));
        }
    }

    // Re-check degenerate faces that may collapse after welding.
    if cfg.remove_duplicates {
        let (deg, dup) = mesh_ops::remove_degenerate_and_duplicate_faces(scene);
        if deg > 0 || dup > 0 {
            steps_applied.push(format!(
                "Post-weld cleanup: removed {deg} degenerate and {dup} duplicate face(s)"
            ));
        }
    }

    // 6. Optional flat ground-skirt removal (useful for PopCraft Multi-Style).
    if cfg.remove_ground_skirt {
        let removed = mesh_ops::remove_ground_skirt(scene);
        if removed > 0 {
            steps_applied.push(format!("Removed {removed} flat ground-skirt face(s)"));
        }
    }

    // 7. Consistent winding / outward normals across connected manifold shells.
    if cfg.fix_normals {
        let flipped = mesh_ops::harmonize_and_orient_normals(scene);
        if flipped > 0 {
            steps_applied.push(format!("Flipped {flipped} face(s) for consistent outward normals"));
        }
    }

    // 8. Optional QEM edge-collapse decimation (protects boundaries, UV seams, materials, components).
    let needs_decimate = (0.01..0.999).contains(&cfg.decimate_ratio)
        || cfg.target_max_faces.is_some_and(|cap| scene.faces.len() > cap);
    if needs_decimate {
        let collapsed = decimate::decimate_qem(scene, cfg.decimate_ratio, cfg.target_max_faces);
        if collapsed > 0 {
            steps_applied.push(format!(
                "Decimated mesh by {collapsed} face(s) via seam-preserving QEM collapse"
            ));
        }
    }

    // 9. Quad recovery (preserves UV seams, material boundaries, component boundaries, and convexity).
    if cfg.recover_quads_deg > 0.0 {
        let merged_quads = mesh_ops::recover_quads(scene, cfg.recover_quads_deg);
        if merged_quads > 0 {
            steps_applied.push(format!(
                "Recovered {merged_quads} planar quad(s) (angle limit {:.1} deg)",
                cfg.recover_quads_deg
            ));
        }
    }

    // 10. Iterative plane projection to flatten twisted quads toward 0 deg.
    if cfg.make_planar_iters > 0 {
        let flattened = mesh_ops::make_quads_planar(scene, cfg.make_planar_iters);
        if flattened > 0 {
            steps_applied.push(format!(
                "Planarized {flattened} quad(s) ({} iteration(s))",
                cfg.make_planar_iters
            ));
        }
    }

    // 11. Prune unreferenced vertices for clean output files.
    let pruned = mesh_ops::remove_unused_vertices(scene);
    if pruned > 0 {
        steps_applied.push(format!("Pruned {pruned} unused vertex/vertices"));
    }

    // 12. Texture resizing & matte cardstock tone-mapping.
    let (resized, toned) = texture_ops::optimize_textures(scene, cfg);
    if resized > 0 {
        steps_applied.push(format!("Resized {resized} texture(s) to fit max size / DPI cap"));
    }
    if toned > 0 {
        steps_applied.push(format!(
            "Applied cardstock print tone-mapping to {toned} texture(s)"
        ));
    }

    // 13. Optional UV-safe shelf-packing texture atlas (skips tiled UVs automatically).
    if cfg.pack_atlas {
        let summary = atlas::pack_texture_atlas(scene, cfg.atlas_max_px, cfg.atlas_padding_px);
        if summary.packed_textures >= 2 {
            steps_applied.push(format!(
                "Packed {} albedo texture(s) into {}x{} atlas ({} tiled skipped)",
                summary.packed_textures,
                summary.atlas_width,
                summary.atlas_height,
                summary.skipped_tiled
            ));
        } else if summary.skipped_tiled > 0 {
            warnings.push(format!(
                "Atlas packing skipped: {} texture(s) use repeating/tiled UVs outside [0, 1]",
                summary.skipped_tiled
            ));
        }
    }

    let after = diagnose(scene, cfg);
    if after.non_manifold_edges > 0 {
        warnings.push(format!(
            "{} non-manifold edge(s) remain (inspect in Blender before unfolding)",
            after.non_manifold_edges
        ));
    }
    if after.non_planar_quads > 0 {
        warnings.push(format!(
            "{} quad(s) still exceed 1.5 deg twist (max {:.1} deg)",
            after.non_planar_quads, after.max_quad_twist_deg
        ));
    }

    OptimizationReport {
        target: cfg.target,
        preset: cfg.preset,
        before,
        after,
        steps_applied,
        warnings,
    }
}
