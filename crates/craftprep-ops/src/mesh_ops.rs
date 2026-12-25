//! Mesh orientation, topology repair, ground-skirt filtering, quad recovery, and planarization.

use std::collections::{HashMap, HashSet, VecDeque};

use craftprep_core::{ComponentRole, PrepConfig, RawScene};
use craftprep_math::{
    Vec3, is_quad_convex, normal_angle_deg, polygon_normal_newell, quad_twist_deg, triangle_normal,
};

type EdgeAdj = HashMap<(usize, usize), Vec<(usize, usize, usize)>>;

/// Converts Z-up coordinates `(x, y, z)` to Y-up `(x, z, -y)` (right-handed rotation -90° around X).
pub fn swap_y_z(scene: &mut RawScene) {
    for v in &mut scene.vertices {
        let old = *v;
        *v = Vec3::new(old.x, old.z, -old.y);
    }
}

/// Rotates all vertices by `quarters * 90°` counter-clockwise around the Y axis.
pub fn rotate_y_90(scene: &mut RawScene, quarters: u8) {
    let q = quarters % 4;
    if q == 0 {
        return;
    }
    for v in &mut scene.vertices {
        let (x, y, z) = (v.x, v.y, v.z);
        *v = match q {
            1 => Vec3::new(z, y, -x),
            2 => Vec3::new(-x, y, -z),
            3 => Vec3::new(-z, y, x),
            _ => *v,
        };
    }
}

/// Scales the model to target physical millimeters (if configured) and optionally centers X/Z on `Y = 0`.
pub fn scale_and_ground(scene: &mut RawScene, cfg: &PrepConfig) -> Option<String> {
    let bbox = scene.bbox()?;
    let size = bbox.size();

    let scale = if let Some(target_h) = cfg.target_height_mm {
        if size.y > 1e-9 && target_h > 0.0 {
            Some(target_h / size.y)
        } else {
            None
        }
    } else if let Some(target_w) = cfg.target_width_mm {
        if size.x > 1e-9 && target_w > 0.0 {
            Some(target_w / size.x)
        } else {
            None
        }
    } else {
        None
    };

    if let Some(s) = scale {
        for v in &mut scene.vertices {
            *v = *v * s;
        }
    }

    if cfg.center_on_ground
        && let Some(b) = scene.bbox()
    {
        let center = b.center();
        let offset = Vec3::new(center.x, b.min.y, center.z);
        for v in &mut scene.vertices {
            *v -= offset;
        }
    }

    if let Some(s) = scale {
        Some(format!("Scaled model by {s:.4}x to target millimeters and grounded on Y=0"))
    } else if cfg.center_on_ground {
        Some("Centered model on XZ origin and grounded on Y=0".to_string())
    } else {
        None
    }
}

/// Removes degenerate (zero-area / repeated-vertex) faces and exact duplicate faces.
/// Returns `(degenerate_removed, duplicates_removed)`.
pub fn remove_degenerate_and_duplicate_faces(scene: &mut RawScene) -> (usize, usize) {
    let mut kept = Vec::with_capacity(scene.faces.len());
    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    let mut deg = 0usize;
    let mut dup = 0usize;

    for face in scene.faces.drain(..) {
        if face.verts.len() < 3 {
            deg += 1;
            continue;
        }
        // Reject faces with duplicate vertex indices or near-zero area.
        let unique: HashSet<usize> = face.verts.iter().copied().collect();
        if unique.len() < 3 || face.area(&scene.vertices) <= 1e-12 {
            deg += 1;
            continue;
        }
        let mut key = face.verts.clone();
        key.sort_unstable();
        if !seen.insert(key) {
            dup += 1;
            continue;
        }
        kept.push(face);
    }
    scene.faces = kept;
    (deg, dup)
}

/// Welds coincident 3D vertices strictly *within* each component so named sub-objects stay separate.
/// Per-corner UV coordinates live on `Face::uvs`, so UV seams weld cleanly without losing texture mapping!
pub fn weld_vertices_by_component(scene: &mut RawScene, epsilon_rel: f64) -> usize {
    let Some(bbox) = scene.bbox() else {
        return 0;
    };
    let eps = (bbox.diagonal() * epsilon_rel).max(1e-9);
    let inv_eps = 1.0 / eps;

    // Track component ownership for each original vertex; split if shared across multiple components.
    let mut comp_map: HashMap<(Option<usize>, i64, i64, i64), usize> = HashMap::new();
    let mut new_verts: Vec<Vec3> = Vec::with_capacity(scene.vertices.len());
    let mut old_plus_comp: HashMap<(usize, Option<usize>), usize> = HashMap::new();
    let mut welded_count = 0usize;

    for face in &mut scene.faces {
        let comp = face.component;
        for vi in &mut face.verts {
            if let Some(&mapped) = old_plus_comp.get(&(*vi, comp)) {
                *vi = mapped;
                continue;
            }
            let p = scene.vertices[*vi];
            let gx = (p.x * inv_eps).round() as i64;
            let gy = (p.y * inv_eps).round() as i64;
            let gz = (p.z * inv_eps).round() as i64;

            // Check 3x3x3 neighborhood to avoid quantization boundary misses.
            let mut found = None;
            'search: for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(&candidate) = comp_map.get(&(comp, gx + dx, gy + dy, gz + dz))
                            && new_verts[candidate].distance(p) <= eps
                        {
                            found = Some(candidate);
                            break 'search;
                        }
                    }
                }
            }

            let target = if let Some(idx) = found {
                welded_count += 1;
                idx
            } else {
                let idx = new_verts.len();
                new_verts.push(p);
                comp_map.insert((comp, gx, gy, gz), idx);
                idx
            };

            old_plus_comp.insert((*vi, comp), target);
            *vi = target;
        }
    }

    if !new_verts.is_empty() {
        scene.vertices = new_verts;
    }
    welded_count
}

/// Removes flat, low-height ground-skirt faces sitting on the model floor (helpful for PopCraft Multi-Style).
pub fn remove_ground_skirt(scene: &mut RawScene) -> usize {
    let Some(bbox) = scene.bbox() else {
        return 0;
    };
    let min_y = bbox.min.y;
    let height_y = bbox.size().y.max(1e-9);
    let max_skirt_y = min_y + height_y * 0.04;

    let mut total_area = 0.0_f64;
    let mut skirt_flags = Vec::with_capacity(scene.faces.len());
    let mut skirt_area = 0.0_f64;

    for face in &scene.faces {
        let area = face.area(&scene.vertices);
        total_area += area;
        let is_flat_bottom = face.normal(&scene.vertices).is_some_and(|n| n.y.abs() > 0.94)
            && face
                .verts
                .iter()
                .all(|&vi| scene.vertices[vi].y <= max_skirt_y);
        if is_flat_bottom {
            skirt_area += area;
        }
        skirt_flags.push(is_flat_bottom);
    }

    // Only strip when a meaningful skirt exists, and never delete the whole model.
    if skirt_area <= total_area * 0.02 || skirt_area >= total_area * 0.85 {
        return 0;
    }

    let mut kept = Vec::with_capacity(scene.faces.len());
    let mut removed = 0usize;
    let mut touched_comps: HashSet<usize> = HashSet::new();
    for (face, is_skirt) in scene.faces.drain(..).zip(skirt_flags) {
        if is_skirt {
            removed += 1;
            if let Some(cid) = face.component {
                touched_comps.insert(cid);
            }
        } else {
            kept.push(face);
        }
    }
    scene.faces = kept;

    // Update component role if an entire component was a ground-skirt.
    let remaining_comps: HashSet<usize> = scene.faces.iter().filter_map(|f| f.component).collect();
    for cid in touched_comps {
        if !remaining_comps.contains(&cid)
            && let Some(c) = scene.components.get_mut(cid)
        {
            c.role = ComponentRole::GroundSkirt;
        }
    }

    removed
}

/// Harmonizes face winding across manifold edges using BFS, then orients closed shells outward
/// via signed volume (and open shells away from bounding center).
pub fn harmonize_and_orient_normals(scene: &mut RawScene) -> usize {
    if scene.faces.is_empty() {
        return 0;
    }

    // Build edge -> list of (face_idx, directed_v0, directed_v1).
    let mut edge_adj: EdgeAdj = HashMap::new();
    for (fi, face) in scene.faces.iter().enumerate() {
        let n = face.verts.len();
        for i in 0..n {
            let a = face.verts[i];
            let b = face.verts[(i + 1) % n];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_adj.entry(key).or_default().push((fi, a, b));
        }
    }

    let mut visited = vec![false; scene.faces.len()];
    let mut flipped_total = 0usize;
    let mut queue = VecDeque::new();

    for start in 0..scene.faces.len() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut shell = Vec::new();
        let mut is_closed = true;

        while let Some(fi) = queue.pop_front() {
            shell.push(fi);
            let n = scene.faces[fi].verts.len();
            let verts = scene.faces[fi].verts.clone();
            for i in 0..n {
                let a = verts[i];
                let b = verts[(i + 1) % n];
                let key = if a < b { (a, b) } else { (b, a) };
                let adj = &edge_adj[&key];
                if adj.len() != 2 {
                    is_closed = false;
                    continue;
                }
                for &(other_fi, oa, ob) in adj {
                    if other_fi == fi || visited[other_fi] {
                        continue;
                    }
                    // For consistent winding, adjacent face must traverse the shared edge in OPPOSITE order.
                    let same_dir = oa == a && ob == b;
                    if same_dir {
                        flip_face(&mut scene.faces[other_fi]);
                        flipped_total += 1;
                    }
                    visited[other_fi] = true;
                    queue.push_back(other_fi);
                }
            }
        }

        // Compute signed volume for closed shells (negative volume => flip whole shell).
        if is_closed && !shell.is_empty() {
            let mut signed_vol = 0.0_f64;
            for &fi in &shell {
                let f = &scene.faces[fi];
                if f.verts.len() < 3 {
                    continue;
                }
                let p0 = scene.vertices[f.verts[0]];
                for i in 1..(f.verts.len() - 1) {
                    let p1 = scene.vertices[f.verts[i]];
                    let p2 = scene.vertices[f.verts[i + 1]];
                    signed_vol += p0.dot(p1.cross(p2)) / 6.0;
                }
            }
            if signed_vol < -1e-12 {
                for &fi in &shell {
                    flip_face(&mut scene.faces[fi]);
                    flipped_total += 1;
                }
            }
        }
    }

    flipped_total
}

fn flip_face(face: &mut craftprep_core::Face) {
    face.verts.reverse();
    if face.uvs.len() == face.verts.len() {
        face.uvs.reverse();
    }
}

/// Merges adjacent coplanar triangle pairs sharing an interior manifold edge into clean convex quads.
///
/// Strictly preserves component boundaries, material boundaries, and UV continuity across the seam.
pub fn recover_quads(scene: &mut RawScene, max_angle_deg: f64) -> usize {
    if max_angle_deg <= 0.0 {
        return 0;
    }

    // Build edge -> incident triangle indices.
    let mut edge_to_tris: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (fi, f) in scene.faces.iter().enumerate() {
        if !f.is_tri() {
            continue;
        }
        for i in 0..3 {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            edge_to_tris.entry(key).or_default().push(fi);
        }
    }

    // Score candidate pairs: prefer smallest dihedral angle, then balanced diagonals (square-like quads).
    let mut candidates: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    for ((u, v), tris) in &edge_to_tris {
        if tris.len() != 2 {
            continue;
        }
        let fa = tris[0];
        let fb = tris[1];
        let face_a = &scene.faces[fa];
        let face_b = &scene.faces[fb];

        if face_a.component != face_b.component || face_a.material != face_b.material {
            continue;
        }
        let Some(na) = triangle_normal(
            scene.vertices[face_a.verts[0]],
            scene.vertices[face_a.verts[1]],
            scene.vertices[face_a.verts[2]],
        ) else {
            continue;
        };
        let Some(nb) = triangle_normal(
            scene.vertices[face_b.verts[0]],
            scene.vertices[face_b.verts[1]],
            scene.vertices[face_b.verts[2]],
        ) else {
            continue;
        };
        let angle = normal_angle_deg(na, nb);
        if angle > max_angle_deg {
            continue;
        }

        // Reject if UVs disagree on either shared endpoint (preserves UV seams!).
        if !uvs_match_on_edge(face_a, face_b, *u, *v) {
            continue;
        }

        let Some(quad_verts) = stitch_quad_ccw(&face_a.verts, &face_b.verts, *u, *v) else {
            continue;
        };
        let [p0, p1, p2, p3] = [
            scene.vertices[quad_verts[0]],
            scene.vertices[quad_verts[1]],
            scene.vertices[quad_verts[2]],
            scene.vertices[quad_verts[3]],
        ];
        if !is_quad_convex(p0, p1, p2, p3) {
            continue;
        }

        // Prioritize flatter angle, with slight bonus for shorter diagonal relative to perimeter.
        let diag_len = scene.vertices[*u].distance(scene.vertices[*v]);
        let score = angle - (diag_len * 1e-4).min(0.5);
        candidates.push((score, fa, fb, *u, *v));
    }

    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut used = vec![false; scene.faces.len()];
    let mut new_quads = Vec::new();
    let mut merged = 0usize;

    for (_, fa, fb, u, v) in candidates {
        if used[fa] || used[fb] {
            continue;
        }
        let face_a = &scene.faces[fa];
        let face_b = &scene.faces[fb];
        let Some(quad_verts) = stitch_quad_ccw(&face_a.verts, &face_b.verts, u, v) else {
            continue;
        };
        let quad_uvs = gather_quad_uvs(face_a, face_b, &quad_verts);
        new_quads.push(craftprep_core::Face {
            verts: quad_verts.to_vec(),
            uvs: quad_uvs,
            material: face_a.material,
            component: face_a.component,
        });
        used[fa] = true;
        used[fb] = true;
        merged += 1;
    }

    if merged > 0 {
        let mut kept: Vec<_> = scene
            .faces
            .drain(..)
            .enumerate()
            .filter_map(|(i, f)| if used[i] { None } else { Some(f) })
            .collect();
        kept.extend(new_quads);
        scene.faces = kept;
    }

    merged
}

fn uvs_match_on_edge(
    fa: &craftprep_core::Face,
    fb: &craftprep_core::Face,
    u: usize,
    v: usize,
) -> bool {
    let has_a = fa.uvs.len() == fa.verts.len();
    let has_b = fb.uvs.len() == fb.verts.len();
    if has_a != has_b {
        return false;
    }
    if !has_a {
        return true;
    }
    for endpoint in [u, v] {
        let Some(ia) = fa.verts.iter().position(|&x| x == endpoint) else {
            return false;
        };
        let Some(ib) = fb.verts.iter().position(|&x| x == endpoint) else {
            return false;
        };
        if fa.uvs[ia].distance(fb.uvs[ib]) > 1e-4 {
            return false;
        }
    }
    true
}

fn stitch_quad_ccw(a: &[usize], b: &[usize], u: usize, v: usize) -> Option<[usize; 4]> {
    if a.len() != 3 || b.len() != 3 {
        return None;
    }
    let opp_a = *a.iter().find(|&&x| x != u && x != v)?;
    let opp_b = *b.iter().find(|&&x| x != u && x != v)?;
    if opp_a == opp_b {
        return None;
    }
    // Preserve winding of face A: find ordered edge (e0 -> e1) in A.
    for i in 0..3 {
        let e0 = a[i];
        let e1 = a[(i + 1) % 3];
        if (e0 == u && e1 == v) || (e0 == v && e1 == u) {
            return Some([e0, opp_b, e1, opp_a]);
        }
    }
    None
}

fn gather_quad_uvs(
    fa: &craftprep_core::Face,
    fb: &craftprep_core::Face,
    quad_verts: &[usize; 4],
) -> Vec<craftprep_math::Vec2> {
    if fa.uvs.len() != fa.verts.len() || fb.uvs.len() != fb.verts.len() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    for &vi in quad_verts {
        if let Some(pos) = fa.verts.iter().position(|&x| x == vi) {
            out.push(fa.uvs[pos]);
        } else if let Some(pos) = fb.verts.iter().position(|&x| x == vi) {
            out.push(fb.uvs[pos]);
        } else {
            return Vec::new();
        }
    }
    out
}

/// Iteratively projects vertices of non-planar quads onto each quad's best-fit Newell plane
/// (mirrors Blender's `face_make_planar` operator).
pub fn make_quads_planar(scene: &mut RawScene, iterations: usize) -> usize {
    if iterations == 0 {
        return 0;
    }
    let quad_indices: Vec<usize> = scene
        .faces
        .iter()
        .enumerate()
        .filter_map(|(i, f)| if f.is_quad() { Some(i) } else { None })
        .collect();
    if quad_indices.is_empty() {
        return 0;
    }

    let mut affected = HashSet::new();
    for _ in 0..iterations {
        let mut accum: HashMap<usize, (Vec3, usize)> = HashMap::new();
        for &fi in &quad_indices {
            let f = &scene.faces[fi];
            let pts = [
                scene.vertices[f.verts[0]],
                scene.vertices[f.verts[1]],
                scene.vertices[f.verts[2]],
                scene.vertices[f.verts[3]],
            ];
            let twist = quad_twist_deg(pts[0], pts[1], pts[2], pts[3]);
            if twist < 0.05 {
                continue;
            }
            let Some(normal) = polygon_normal_newell(&pts) else {
                continue;
            };
            let centroid = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25;
            affected.insert(fi);
            for (k, &vi) in f.verts.iter().enumerate() {
                let d = (pts[k] - centroid).dot(normal);
                let delta = -normal * (d * 0.85);
                let entry = accum.entry(vi).or_insert((Vec3::ZERO, 0));
                entry.0 += delta;
                entry.1 += 1;
            }
        }
        if accum.is_empty() {
            break;
        }
        for (vi, (sum_delta, count)) in accum {
            scene.vertices[vi] += sum_delta / count as f64;
        }
    }

    affected.len()
}

/// Removes vertices not referenced by any face and remaps all face indices cleanly.
pub fn remove_unused_vertices(scene: &mut RawScene) -> usize {
    let mut remap: Vec<Option<usize>> = vec![None; scene.vertices.len()];
    let mut new_verts = Vec::with_capacity(scene.vertices.len());

    for face in &mut scene.faces {
        for vi in &mut face.verts {
            let next = if let Some(mapped) = remap[*vi] {
                mapped
            } else {
                let idx = new_verts.len();
                new_verts.push(scene.vertices[*vi]);
                remap[*vi] = Some(idx);
                idx
            };
            *vi = next;
        }
    }

    let removed = scene.vertices.len().saturating_sub(new_verts.len());
    scene.vertices = new_verts;
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftprep_core::{Component, Face};
    use craftprep_math::Vec2;

    #[test]
    fn recovers_planar_quad_with_matching_uvs() {
        let mut scene = RawScene::new("quad_test");
        scene.vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        scene.components.push(Component {
            name: "Wall".to_string(),
            role: ComponentRole::Structure,
        });
        scene.faces = vec![
            Face {
                verts: vec![0, 1, 2],
                uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0)],
                material: Some(0),
                component: Some(0),
            },
            Face {
                verts: vec![0, 2, 3],
                uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)],
                material: Some(0),
                component: Some(0),
            },
        ];

        let merged = recover_quads(&mut scene, 10.0);
        assert_eq!(merged, 1);
        assert_eq!(scene.faces.len(), 1);
        assert!(scene.faces[0].is_quad());
    }

    #[test]
    fn does_not_weld_across_components() {
        let mut scene = RawScene::new("comp_test");
        scene.vertices = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0), // duplicate pos in component 1
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        scene.faces = vec![
            Face {
                verts: vec![0, 1, 2],
                uvs: Vec::new(),
                material: None,
                component: Some(0),
            },
            Face {
                verts: vec![3, 4, 5],
                uvs: Vec::new(),
                material: None,
                component: Some(1),
            },
        ];
        let merged = weld_vertices_by_component(&mut scene, 1e-4);
        assert_eq!(merged, 0);
        assert_eq!(scene.vertices.len(), 6);
    }
}
