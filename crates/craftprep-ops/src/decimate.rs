//! Garland-Heckbert Quadric Error Metrics (QEM) edge-collapse decimation.
//!
//! Designed specifically for high-poly AI-generated / photogrammetry scans:
//! - Strictly protects open boundaries, UV seams, material boundaries, and component boundaries.
//! - Uses a normal-flip / foldover guard so collapses never invert triangles or create slivers.
//! - Only runs when `decimate_ratio < 0.999` or `face_count > target_max_faces`, keeping
//!   already-clean low-poly architectural quads untouched.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::ops::{Add, AddAssign};

use craftprep_core::{Face, RawScene};
use craftprep_math::{Vec2, Vec3, triangle_area_3d, triangle_normal};

/// Symmetric 4x4 matrix storing `[a00, a01, a02, a03, a11, a12, a13, a22, a23, a33]`.
#[derive(Debug, Clone, Copy, Default)]
struct SymMat4([f64; 10]);

impl SymMat4 {
    /// Plane quadric $p p^T$ for unit normal `(nx, ny, nz)` and plane offset `d = -n · v0`.
    fn from_plane(nx: f64, ny: f64, nz: f64, dist: f64, weight: f64) -> Self {
        Self([
            nx * nx * weight,
            nx * ny * weight,
            nx * nz * weight,
            nx * dist * weight,
            ny * ny * weight,
            ny * nz * weight,
            ny * dist * weight,
            nz * nz * weight,
            nz * dist * weight,
            dist * dist * weight,
        ])
    }

    fn eval(self, pos: Vec3) -> f64 {
        let m = &self.0;
        let px = pos.x;
        let py = pos.y;
        let pz = pos.z;
        m[0] * px * px
            + 2.0 * m[1] * px * py
            + 2.0 * m[2] * px * pz
            + 2.0 * m[3] * px
            + m[4] * py * py
            + 2.0 * m[5] * py * pz
            + 2.0 * m[6] * py
            + m[7] * pz * pz
            + 2.0 * m[8] * pz
            + m[9]
    }
}

impl Add for SymMat4 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let mut out = [0.0; 10];
        for i in 0..10 {
            out[i] = self.0[i] + rhs.0[i];
        }
        Self(out)
    }
}

impl AddAssign for SymMat4 {
    fn add_assign(&mut self, rhs: Self) {
        for i in 0..10 {
            self.0[i] += rhs.0[i];
        }
    }
}

#[derive(Debug, Clone)]
struct CollapseCandidate {
    cost: f64,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    target: Vec3,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cost == other.cost && self.u == other.u && self.v == other.v
    }
}
impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: lower error cost has higher priority.
        other.cost.total_cmp(&self.cost)
    }
}

#[derive(Debug, Clone)]
struct TriState {
    verts: [usize; 3],
    uvs: [Vec2; 3],
    has_uv: bool,
    material: Option<usize>,
    component: Option<usize>,
    alive: bool,
}

/// Decimates `scene` using seam-preserving QEM edge collapses.
/// Returns the number of faces removed.
pub fn decimate_qem(
    scene: &mut RawScene,
    ratio: f64,
    target_max_faces: Option<usize>,
) -> usize {
    let cur_faces = scene.faces.len();
    if cur_faces <= 4 {
        return 0;
    }

    let mut target = if (0.01..0.999).contains(&ratio) {
        ((cur_faces as f64) * ratio).round().max(4.0) as usize
    } else {
        cur_faces
    };
    if let Some(cap) = target_max_faces
        && cap >= 4
    {
        target = target.min(cap);
    }
    if target >= cur_faces {
        return 0;
    }

    // Triangulate into working buffer only when decimation is actually requested.
    let mut tris: Vec<TriState> = Vec::with_capacity(cur_faces * 2);
    for face in &scene.faces {
        if face.verts.len() < 3 {
            continue;
        }
        let has_uv = face.uvs.len() == face.verts.len();
        for i in 1..(face.verts.len() - 1) {
            tris.push(TriState {
                verts: [face.verts[0], face.verts[i], face.verts[i + 1]],
                uvs: if has_uv {
                    [face.uvs[0], face.uvs[i], face.uvs[i + 1]]
                } else {
                    [Vec2::ZERO; 3]
                },
                has_uv,
                material: face.material,
                component: face.component,
                alive: true,
            });
        }
    }

    let original_tri_count = tris.len();
    if original_tri_count <= target {
        return 0;
    }

    let vert_count = scene.vertices.len();
    let mut positions = scene.vertices.clone();
    let mut versions = vec![0u32; vert_count];
    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); vert_count];
    let mut quadrics = vec![SymMat4::default(); vert_count];
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();

    // Build adjacency, quadrics, and detect protected vertices (boundary / UV seam / mat / comp).
    let mut vert_mats: Vec<Option<Option<usize>>> = vec![None; vert_count];
    let mut vert_comps: Vec<Option<Option<usize>>> = vec![None; vert_count];
    let mut vert_uvs: Vec<Option<Vec2>> = vec![None; vert_count];
    let mut locked = vec![false; vert_count];

    for (ti, tri) in tris.iter().enumerate() {
        let p0 = positions[tri.verts[0]];
        let p1 = positions[tri.verts[1]];
        let p2 = positions[tri.verts[2]];
        if let Some(norm) = triangle_normal(p0, p1, p2) {
            let area = triangle_area_3d(p0, p1, p2).max(1e-12);
            let dist = -norm.dot(p0);
            let q = SymMat4::from_plane(norm.x, norm.y, norm.z, dist, area);
            for &vi in &tri.verts {
                quadrics[vi] += q;
            }
        }
        for corner in 0..3 {
            let vi = tri.verts[corner];
            vert_tris[vi].push(ti);

            match vert_mats[vi] {
                None => vert_mats[vi] = Some(tri.material),
                Some(prev) if prev != tri.material => locked[vi] = true,
                Some(_) => {}
            }
            match vert_comps[vi] {
                None => vert_comps[vi] = Some(tri.component),
                Some(prev) if prev != tri.component => locked[vi] = true,
                Some(_) => {}
            }
            if tri.has_uv {
                match vert_uvs[vi] {
                    None => vert_uvs[vi] = Some(tri.uvs[corner]),
                    Some(prev) if prev.distance(tri.uvs[corner]) > 1e-4 => locked[vi] = true,
                    Some(_) => {}
                }
            }

            let a = tri.verts[corner];
            let b = tri.verts[(corner + 1) % 3];
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    // Lock open boundary and non-manifold vertices so shells never tear.
    for (&(a, b), &count) in &edge_counts {
        if count != 2 {
            locked[a] = true;
            locked[b] = true;
        }
    }

    // Seed priority queue with collapsible interior edges.
    let mut heap: BinaryHeap<CollapseCandidate> = BinaryHeap::new();
    for &(a, b) in edge_counts.keys() {
        if let Some(cand) = eval_edge(a, b, &positions, &quadrics, &versions, &locked) {
            heap.push(cand);
        }
    }

    let mut alive_tris = original_tri_count;
    let max_iters = edge_counts.len() * 2 + 128;
    let mut iters = 0usize;

    while alive_tris > target && iters < max_iters {
        iters += 1;
        let Some(cand) = heap.pop() else {
            break;
        };
        if cand.ver_u != versions[cand.u] || cand.ver_v != versions[cand.v] {
            continue;
        }
        if locked[cand.u] || locked[cand.v] || cand.u == cand.v {
            continue;
        }

        // Enforce topological Link Condition so collapses never create non-manifold edges or pinch shells.
        if !satisfies_link_condition(cand.u, cand.v, &tris, &vert_tris) {
            continue;
        }

        // Verify foldover guard: no surviving triangle around u or v flips or becomes degenerate.
        if would_flip_or_degenerate(cand.u, cand.v, cand.target, &tris, &vert_tris, &positions) {
            continue;
        }

        // Merge v into u at optimal target position.
        positions[cand.u] = cand.target;
        let q_v = quadrics[cand.v];
        quadrics[cand.u] += q_v;
        versions[cand.u] = versions[cand.u].wrapping_add(1);
        versions[cand.v] = versions[cand.v].wrapping_add(1);

        let moved_tris: Vec<usize> = std::mem::take(&mut vert_tris[cand.v]);
        let mut updated_neighbors: HashSet<usize> = HashSet::new();

        // Collect all incident tris on u as well for UV interpolation.
        let new_uv = average_vertex_uv(cand.u, cand.v, &tris, &vert_tris, &moved_tris);

        for ti in moved_tris {
            let tri = &mut tris[ti];
            if !tri.alive {
                continue;
            }
            if tri.verts.contains(&cand.u) {
                tri.alive = false;
                alive_tris = alive_tris.saturating_sub(1);
                continue;
            }
            for corner in 0..3 {
                if tri.verts[corner] == cand.v {
                    tri.verts[corner] = cand.u;
                    if let Some(uv) = new_uv {
                        tri.uvs[corner] = uv;
                    }
                } else {
                    updated_neighbors.insert(tri.verts[corner]);
                }
            }
            vert_tris[cand.u].push(ti);
        }

        // Also remove dead triangles sharing (u, v) from u's list and refresh u's corner UVs.
        let mut kept_u = Vec::with_capacity(vert_tris[cand.u].len());
        for ti in std::mem::take(&mut vert_tris[cand.u]) {
            let tri = &mut tris[ti];
            if !tri.alive {
                continue;
            }
            for corner in 0..3 {
                if tri.verts[corner] == cand.u {
                    if let Some(uv) = new_uv {
                        tri.uvs[corner] = uv;
                    }
                } else {
                    updated_neighbors.insert(tri.verts[corner]);
                }
            }
            kept_u.push(ti);
        }
        vert_tris[cand.u] = kept_u;

        // Deduplicate vert_tris[u].
        let mut seen_t = HashSet::new();
        vert_tris[cand.u].retain(|&ti| seen_t.insert(ti));

        // Re-evaluate all edges adjacent to u.
        for nb in updated_neighbors {
            if nb == cand.u {
                continue;
            }
            if let Some(next) = eval_edge(cand.u, nb, &positions, &quadrics, &versions, &locked) {
                heap.push(next);
            }
        }
    }

    let removed = original_tri_count.saturating_sub(alive_tris);
    if removed == 0 {
        return 0;
    }

    scene.vertices = positions;
    scene.faces = tris
        .into_iter()
        .filter(|t| t.alive)
        .map(|t| Face {
            verts: t.verts.to_vec(),
            uvs: if t.has_uv { t.uvs.to_vec() } else { Vec::new() },
            material: t.material,
            component: t.component,
        })
        .collect();

    cur_faces.saturating_sub(scene.faces.len())
}

fn eval_edge(
    u: usize,
    v: usize,
    positions: &[Vec3],
    quadrics: &[SymMat4],
    versions: &[u32],
    locked: &[bool],
) -> Option<CollapseCandidate> {
    if u == v || locked[u] || locked[v] {
        return None;
    }
    let qsum = quadrics[u] + quadrics[v];
    let pu = positions[u];
    let pv = positions[v];
    let mid = (pu + pv) * 0.5;

    // Pick lowest-error point among endpoints and midpoint (robust & avoids ill-conditioned matrix inversion!).
    let mut best_pos = mid;
    let mut best_cost = qsum.eval(mid).max(0.0);

    let cost_u = qsum.eval(pu).max(0.0);
    if cost_u < best_cost {
        best_cost = cost_u;
        best_pos = pu;
    }
    let cost_v = qsum.eval(pv).max(0.0);
    if cost_v < best_cost {
        best_cost = cost_v;
        best_pos = pv;
    }

    if !best_cost.is_finite() {
        return None;
    }

    // Small tie-breaker favoring shorter edges on flat regions.
    let len_bias = pu.distance(pv) * 1e-6;
    Some(CollapseCandidate {
        cost: best_cost + len_bias,
        u,
        v,
        ver_u: versions[u],
        ver_v: versions[v],
        target: best_pos,
    })
}

/// Topological Link Condition for an interior manifold edge `(u, v)`:
/// 1. At least 2 alive triangles must share both `u` and `v` (specifically exactly 2 for manifold).
/// 2. The set of 1-ring neighbor vertices shared by `u` and `v` must have cardinality **exactly 2**
///    (the two opposite vertices of those two triangles). Any extra shared neighbor would pinch the
///    surface and create non-manifold edges after collapsing `v` into `u`.
/// 3. Avoids collapsing the last triangle of a closed tetrahedron (`alive_tris` stays valid).
fn satisfies_link_condition(
    u: usize,
    v: usize,
    tris: &[TriState],
    vert_tris: &[Vec<usize>],
) -> bool {
    let mut shared_tris = 0usize;
    let mut nbrs_u: HashSet<usize> = HashSet::new();
    let mut nbrs_v: HashSet<usize> = HashSet::new();

    for &ti in &vert_tris[u] {
        let tri = &tris[ti];
        if !tri.alive {
            continue;
        }
        if tri.verts.contains(&v) {
            shared_tris += 1;
        }
        for &w in &tri.verts {
            if w != u && w != v {
                nbrs_u.insert(w);
            }
        }
    }
    if shared_tris != 2 {
        return false;
    }

    for &ti in &vert_tris[v] {
        let tri = &tris[ti];
        if !tri.alive {
            continue;
        }
        for &w in &tri.verts {
            if w != u && w != v {
                nbrs_v.insert(w);
            }
        }
    }

    let common = nbrs_u.intersection(&nbrs_v).count();
    common == 2
}

fn would_flip_or_degenerate(
    u: usize,
    v: usize,
    target: Vec3,
    tris: &[TriState],
    vert_tris: &[Vec<usize>],
    positions: &[Vec3],
) -> bool {
    let mut checked = HashSet::new();
    for &ti in vert_tris[u].iter().chain(vert_tris[v].iter()) {
        if !checked.insert(ti) {
            continue;
        }
        let tri = &tris[ti];
        if !tri.alive {
            continue;
        }
        // Triangles containing both u and v will be deleted.
        if tri.verts.contains(&u) && tri.verts.contains(&v) {
            continue;
        }
        let old_p = [
            positions[tri.verts[0]],
            positions[tri.verts[1]],
            positions[tri.verts[2]],
        ];
        let Some(old_n) = triangle_normal(old_p[0], old_p[1], old_p[2]) else {
            continue;
        };
        let new_p = [
            if tri.verts[0] == u || tri.verts[0] == v { target } else { old_p[0] },
            if tri.verts[1] == u || tri.verts[1] == v { target } else { old_p[1] },
            if tri.verts[2] == u || tri.verts[2] == v { target } else { old_p[2] },
        ];
        let Some(new_n) = triangle_normal(new_p[0], new_p[1], new_p[2]) else {
            return true;
        };
        if triangle_area_3d(new_p[0], new_p[1], new_p[2]) <= 1e-12 || old_n.dot(new_n) < 0.15 {
            return true;
        }
    }
    false
}

fn average_vertex_uv(
    u: usize,
    v: usize,
    tris: &[TriState],
    vert_tris: &[Vec<usize>],
    moved_tris: &[usize],
) -> Option<Vec2> {
    let mut uv_u = None;
    let mut uv_v = None;
    for &ti in &vert_tris[u] {
        let t = &tris[ti];
        if t.alive && t.has_uv
            && let Some(pos) = t.verts.iter().position(|&x| x == u)
        {
            uv_u = Some(t.uvs[pos]);
            break;
        }
    }
    for &ti in moved_tris {
        let t = &tris[ti];
        if t.alive && t.has_uv
            && let Some(pos) = t.verts.iter().position(|&x| x == v)
        {
            uv_v = Some(t.uvs[pos]);
            break;
        }
    }
    match (uv_u, uv_v) {
        (Some(a), Some(b)) => Some((a + b) * 0.5),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a closed-ish subdivided flat grid with locked boundary edges to test interior QEM collapse.
    #[test]
    fn decimates_interior_grid_triangles() {
        let n = 6usize;
        let mut scene = RawScene::new("grid");
        for y in 0..n {
            for x in 0..n {
                scene.vertices.push(Vec3::new(x as f64, 0.0, y as f64));
            }
        }
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i0 = y * n + x;
                let i1 = i0 + 1;
                let i2 = i0 + n + 1;
                let i3 = i0 + n;
                scene.faces.push(Face {
                    verts: vec![i0, i1, i2],
                    uvs: vec![
                        Vec2::new(x as f64 / 5.0, y as f64 / 5.0),
                        Vec2::new((x + 1) as f64 / 5.0, y as f64 / 5.0),
                        Vec2::new((x + 1) as f64 / 5.0, (y + 1) as f64 / 5.0),
                    ],
                    material: None,
                    component: Some(0),
                });
                scene.faces.push(Face {
                    verts: vec![i0, i2, i3],
                    uvs: vec![
                        Vec2::new(x as f64 / 5.0, y as f64 / 5.0),
                        Vec2::new((x + 1) as f64 / 5.0, (y + 1) as f64 / 5.0),
                        Vec2::new(x as f64 / 5.0, (y + 1) as f64 / 5.0),
                    ],
                    material: None,
                    component: Some(0),
                });
            }
        }
        let before = scene.faces.len(); // 50 tris
        let removed = decimate_qem(&mut scene, 0.5, None);
        assert!(removed > 10, "expected significant interior collapse, removed {removed}");
        assert!(scene.faces.len() < before);
    }
}
