//! GUI-agnostic 3D Y-up orbit camera, projection, diff view modes, heatmap tinting,
//! and depth-sorted render primitive emission for CraftPrep.

use std::collections::{HashMap, HashSet};

use craftprep_core::RawScene;
use craftprep_math::{BBox3, Vec2, Vec3, polygon_normal_newell, quad_twist_deg};

/// Screen-space rectangle in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2 {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect2 {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn center(self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }
}

/// Projected vertex in screen space with positive camera-forward depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedPoint {
    pub screen: Vec2,
    pub depth: f64,
}

/// Right-handed Y-up 3D orbit/pan/zoom camera centered around `target`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera3D {
    pub target: Vec3,
    /// Azimuth around +Y in radians (`0` looks from `+Z` toward origin).
    pub yaw_rad: f64,
    /// Elevation above XZ plane in radians.
    pub pitch_rad: f64,
    /// Distance from target to camera eye.
    pub distance: f64,
    /// Vertical field of view in radians.
    pub fov_y_rad: f64,
}

impl Default for OrbitCamera3D {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw_rad: 0.62,
            pitch_rad: 0.42,
            distance: 220.0,
            fov_y_rad: 42.0_f64.to_radians(),
        }
    }
}

impl OrbitCamera3D {
    const MAX_PITCH: f64 = 1.54;
    const MIN_DISTANCE: f64 = 1e-2;
    const MAX_DISTANCE: f64 = 1e6;

    pub fn eye(&self) -> Vec3 {
        let cos_p = self.pitch_rad.cos();
        let sin_p = self.pitch_rad.sin();
        let cos_y = self.yaw_rad.cos();
        let sin_y = self.yaw_rad.sin();
        let offset = Vec3::new(
            self.distance * cos_p * sin_y,
            self.distance * sin_p,
            self.distance * cos_p * cos_y,
        );
        self.target + offset
    }

    /// Orthonormal camera basis `(forward, right, up)` in Y-up world space.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let eye = self.eye();
        let forward = (self.target - eye)
            .normalized()
            .unwrap_or(Vec3::new(0.0, 0.0, -1.0));
        let world_up = Vec3::new(0.0, 1.0, 0.0);
        let right = forward
            .cross(world_up)
            .normalized()
            .unwrap_or(Vec3::new(1.0, 0.0, 0.0));
        let up = right.cross(forward).normalized().unwrap_or(world_up);
        (forward, right, up)
    }

    pub fn orbit(&mut self, dx: f64, dy: f64) {
        const SENS: f64 = 0.008;
        self.yaw_rad -= dx * SENS;
        self.pitch_rad = (self.pitch_rad + dy * SENS).clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    pub fn pan(&mut self, dx: f64, dy: f64, viewport_height_px: f64) {
        let h = viewport_height_px.max(1.0);
        let units_per_px = (2.0 * self.distance * (self.fov_y_rad * 0.5).tan()) / h;
        let (_, right, up) = self.basis();
        self.target -= right * (dx * units_per_px);
        self.target += up * (dy * units_per_px);
    }

    pub fn zoom(&mut self, scroll_delta: f64) {
        let factor = (-scroll_delta * 0.0018).exp();
        self.distance = (self.distance * factor).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
    }

    pub fn fit_bbox(&mut self, bbox: BBox3) {
        self.target = bbox.center();
        let radius = (bbox.diagonal() * 0.5).max(1.0);
        let half_fov = (self.fov_y_rad * 0.5).max(0.1);
        self.distance =
            ((radius / half_fov.sin()) * 1.35).clamp(Self::MIN_DISTANCE, Self::MAX_DISTANCE);
    }

    pub fn reset_angles(&mut self) {
        let d = Self::default();
        self.yaw_rad = d.yaw_rad;
        self.pitch_rad = d.pitch_rad;
    }

    pub fn project(&self, world: Vec3, viewport: Rect2) -> Option<ProjectedPoint> {
        let (forward, right, up) = self.basis();
        let rel = world - self.eye();
        let depth = rel.dot(forward);
        if depth <= 1e-3 || !depth.is_finite() {
            return None;
        }
        let f = (viewport.height.max(1.0) * 0.5) / (self.fov_y_rad * 0.5).tan();
        let center = viewport.center();
        let sx = center.x + (rel.dot(right) * f) / depth;
        let sy = center.y - (rel.dot(up) * f) / depth;
        Some(ProjectedPoint {
            screen: Vec2::new(sx, sy),
            depth,
        })
    }
}

/// Comparison view layout in the central 3D viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewMode {
    #[default]
    SideBySide,
    SplitSlider,
    Original,
    Optimized,
}

impl ViewMode {
    pub const ALL: [Self; 4] = [
        Self::SideBySide,
        Self::SplitSlider,
        Self::Original,
        Self::Optimized,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::SideBySide => "Nebeneinander",
            Self::SplitSlider => "Split-Slider",
            Self::Original => "Original",
            Self::Optimized => "Optimiert",
        }
    }
}

/// Diagnostic overlay heatmap coloring mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HeatmapMode {
    #[default]
    None,
    Components,
    QuadTwist,
    NonManifold,
    GroundSkirt,
    DepthLayers,
}

impl HeatmapMode {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::Components,
        Self::QuadTwist,
        Self::NonManifold,
        Self::GroundSkirt,
        Self::DepthLayers,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "Keine",
            Self::Components => "Komponenten",
            Self::QuadTwist => "Quad-Twist",
            Self::NonManifold => "Non-Manifold",
            Self::GroundSkirt => "Bodenplatte",
            Self::DepthLayers => "Pop-Up-Ebenen (Z)",
        }
    }
}

/// Options controlling scene render emission.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq)]
pub struct RenderOptions {
    pub show_textures: bool,
    pub show_wireframe: bool,
    pub cardstock_lighting: bool,
    pub heatmap: HeatmapMode,
    pub min_edge_mm: f64,
    pub hidden_components: HashSet<usize>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            show_textures: true,
            show_wireframe: true,
            cardstock_lighting: false,
            heatmap: HeatmapMode::None,
            min_edge_mm: 2.5,
            hidden_components: HashSet::new(),
        }
    }
}

/// A projected, shaded triangle ready for GPU rasterization in `egui`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderTri {
    pub screen: [Vec2; 3],
    pub uvs: [Vec2; 3],
    pub color: [u8; 4],
    pub texture_index: Option<usize>,
    pub depth: f64,
}

/// Semantic category for wireframe / diagnostic overlay edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Normal,
    Boundary,
    NonManifold,
    Short,
}

/// A projected 2D overlay line segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderEdge {
    pub a: Vec2,
    pub b: Vec2,
    pub kind: EdgeKind,
    pub depth: f64,
}

/// Combined draw lists produced from a [`RawScene`] and [`OrbitCamera3D`].
#[derive(Debug, Clone, Default)]
pub struct SceneDrawList {
    pub tris: Vec<RenderTri>,
    pub edges: Vec<RenderEdge>,
}

/// Projects `scene` into depth-sorted triangles and semantic overlay edges.
///
/// Renders polygon outlines (not quad diagonals!) so recovered quads are clearly visible.
pub fn build_draw_list(
    scene: &RawScene,
    camera: &OrbitCamera3D,
    viewport: Rect2,
    opts: &RenderOptions,
) -> SceneDrawList {
    let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
    let mut visible_faces: Vec<usize> = Vec::with_capacity(scene.faces.len());

    for (fi, face) in scene.faces.iter().enumerate() {
        if let Some(cid) = face.component
            && opts.hidden_components.contains(&cid)
        {
            continue;
        }
        if face.verts.len() < 3 {
            continue;
        }
        visible_faces.push(fi);
        let n = face.verts.len();
        for i in 0..n {
            let v0 = face.verts[i];
            let v1 = face.verts[(i + 1) % n];
            let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    let bbox = scene.bbox();
    let min_y = bbox.map_or(0.0, |b| b.min.y);
    let height_y = bbox.map_or(1.0, |b| b.size().y.max(1e-6));
    let min_z = bbox.map_or(0.0, |b| b.min.z);
    let depth_z = bbox.map_or(1.0, |b| b.size().z.max(1e-6));

    let light_dir = Vec3::new(0.42, 0.78, 0.46)
        .normalized()
        .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
    let mut tris = Vec::with_capacity(visible_faces.len() * 2);
    let mut edges = Vec::new();
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();

    for fi in visible_faces {
        let face = &scene.faces[fi];
        let positions: Vec<Vec3> = face.verts.iter().map(|&vi| scene.vertices[vi]).collect();
        let projected: Vec<Option<ProjectedPoint>> =
            positions.iter().map(|&p| camera.project(p, viewport)).collect();
        if projected.iter().any(Option::is_none) {
            continue;
        }
        let normal = polygon_normal_newell(&positions).unwrap_or(Vec3::new(0.0, 1.0, 0.0));
        let ndl = normal.dot(light_dir).abs();
        let shade = if opts.cardstock_lighting {
            0.70 + 0.30 * ndl
        } else {
            0.42 + 0.58 * ndl
        };

        let (base_rgb, use_tex) = resolve_face_color(
            scene,
            fi,
            &positions,
            (min_y, height_y, min_z, depth_z),
            &edge_counts,
            opts,
        );

        let r = (f64::from(base_rgb[0]) * shade).clamp(0.0, 255.0) as u8;
        let g = (f64::from(base_rgb[1]) * shade).clamp(0.0, 255.0) as u8;
        let b = (f64::from(base_rgb[2]) * shade).clamp(0.0, 255.0) as u8;

        let tex_index = if use_tex {
            face.material
                .and_then(|mi| scene.materials.get(mi))
                .and_then(|m| m.albedo_texture)
                .filter(|&ti| scene.textures.get(ti).is_some_and(|t| !t.role.is_data_map()))
        } else {
            None
        };
        let has_uv = tex_index.is_some() && face.uvs.len() == face.verts.len();

        // Fan-triangulate polygon for GPU rendering.
        let p0 = projected[0].unwrap_or(ProjectedPoint {
            screen: Vec2::ZERO,
            depth: 1.0,
        });
        for i in 1..(face.verts.len() - 1) {
            let Some(p1) = projected[i] else { continue };
            let Some(p2) = projected[i + 1] else { continue };
            let uvs = if has_uv {
                // Convert OBJ bottom-left V to egui top-left V.
                [
                    Vec2::new(face.uvs[0].x, 1.0 - face.uvs[0].y),
                    Vec2::new(face.uvs[i].x, 1.0 - face.uvs[i].y),
                    Vec2::new(face.uvs[i + 1].x, 1.0 - face.uvs[i + 1].y),
                ]
            } else {
                [Vec2::ZERO; 3]
            };
            tris.push(RenderTri {
                screen: [p0.screen, p1.screen, p2.screen],
                uvs,
                color: [r, g, b, base_rgb[3]],
                texture_index: tex_index,
                depth: (p0.depth + p1.depth + p2.depth) / 3.0,
            });
        }

        // Emit polygon boundary edges (quad diagonals stay hidden!).
        if opts.show_wireframe || opts.heatmap == HeatmapMode::NonManifold {
            let n = face.verts.len();
            for i in 0..n {
                let v0 = face.verts[i];
                let v1 = face.verts[(i + 1) % n];
                let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                if !seen_edges.insert(key) {
                    continue;
                }
                let Some(pa) = projected[i] else { continue };
                let Some(pb) = projected[(i + 1) % n] else {
                    continue;
                };
                let count = edge_counts.get(&key).copied().unwrap_or(1);
                let len = scene.vertices[v0].distance(scene.vertices[v1]);
                let kind = if count > 2 {
                    EdgeKind::NonManifold
                } else if count == 1 {
                    EdgeKind::Boundary
                } else if opts.min_edge_mm > 0.0 && len < opts.min_edge_mm && bbox.is_some_and(|b| b.size().y > 10.0) {
                    EdgeKind::Short
                } else {
                    EdgeKind::Normal
                };
                edges.push(RenderEdge {
                    a: pa.screen,
                    b: pb.screen,
                    kind,
                    depth: f64::midpoint(pa.depth, pb.depth),
                });
            }
        }
    }

    // Painter's sort: farthest triangles first.
    tris.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    SceneDrawList { tris, edges }
}

fn resolve_face_color(
    scene: &RawScene,
    face_idx: usize,
    positions: &[Vec3],
    bounds_yz: (f64, f64, f64, f64),
    edge_counts: &HashMap<(usize, usize), usize>,
    opts: &RenderOptions,
) -> ([u8; 4], bool) {
    let (min_y, height_y, min_z, depth_z) = bounds_yz;
    let face = &scene.faces[face_idx];
    match opts.heatmap {
        HeatmapMode::Components => {
            let cid = face.component.unwrap_or(0);
            (component_palette(cid), false)
        }
        HeatmapMode::DepthLayers => {
            const BAND_COLORS: [[u8; 4]; 4] = [
                [80, 125, 225, 255],  // back slice (cool blue)
                [90, 195, 175, 255],  // mid-back (teal)
                [245, 200, 90, 255],  // mid-front (amber)
                [235, 105, 95, 255],  // front slice (coral)
            ];
            let avg_z = positions.iter().map(|p| p.z).sum::<f64>() / positions.len().max(1) as f64;
            let norm_z = ((avg_z - min_z) / depth_z).clamp(0.0, 0.9999);
            let band = (norm_z * 4.0) as usize; // 4 PopCraft depth slices back -> front
            (BAND_COLORS[band.min(3)], false)
        }
        HeatmapMode::QuadTwist => {
            if face.is_quad() {
                let twist = quad_twist_deg(positions[0], positions[1], positions[2], positions[3]);
                let t = (twist / 20.0).clamp(0.0, 1.0);
                let red = (70.0 + 185.0 * t) as u8;
                let green = (210.0 * (1.0 - t * 0.75)) as u8;
                let blue = (85.0 * (1.0 - t)) as u8;
                ([red, green, blue, 255], false)
            } else {
                ([140, 150, 165, 255], false)
            }
        }
        HeatmapMode::NonManifold => {
            let n = face.verts.len();
            let has_nm = (0..n).any(|i| {
                let v0 = face.verts[i];
                let v1 = face.verts[(i + 1) % n];
                let key = if v0 < v1 { (v0, v1) } else { (v1, v0) };
                edge_counts.get(&key).copied().unwrap_or(0) > 2
            });
            if has_nm {
                ([235, 65, 210, 255], false)
            } else {
                ([185, 192, 204, 255], false)
            }
        }
        HeatmapMode::GroundSkirt => {
            let normal = polygon_normal_newell(positions).unwrap_or(Vec3::ZERO);
            let is_skirt = normal.y.abs() > 0.92
                && positions.iter().all(|p| (p.y - min_y) <= height_y * 0.05);
            if is_skirt {
                ([240, 130, 60, 255], false)
            } else {
                ([178, 188, 202, 255], false)
            }
        }
        HeatmapMode::None => {
            if opts.show_textures
                && let Some(mi) = face.material
                && let Some(mat) = scene.materials.get(mi)
                && mat.albedo_texture.is_some()
            {
                return ([255, 255, 255, 255], true);
            }
            if let Some(mi) = face.material
                && let Some(mat) = scene.materials.get(mi)
            {
                return (
                    [
                        (mat.base_color[0].clamp(0.0, 1.0) * 255.0) as u8,
                        (mat.base_color[1].clamp(0.0, 1.0) * 255.0) as u8,
                        (mat.base_color[2].clamp(0.0, 1.0) * 255.0) as u8,
                        255,
                    ],
                    false,
                );
            }
            ([210, 214, 222, 255], false)
        }
    }
}

/// Deterministic pleasant color palette for component overlays.
pub fn component_palette(index: usize) -> [u8; 4] {
    const COLORS: [[u8; 4]; 10] = [
        [102, 178, 255, 255],
        [120, 214, 150, 255],
        [255, 190, 92, 255],
        [235, 130, 165, 255],
        [168, 148, 255, 255],
        [98, 214, 214, 255],
        [255, 148, 110, 255],
        [185, 215, 105, 255],
        [235, 165, 220, 255],
        [150, 185, 235, 255],
    ];
    COLORS[index % COLORS.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use craftprep_core::{Component, ComponentRole, Face};

    #[test]
    fn camera_projects_origin_at_center() {
        let cam = OrbitCamera3D {
            target: Vec3::ZERO,
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            distance: 10.0,
            fov_y_rad: 45.0_f64.to_radians(),
        };
        let vp = Rect2::new(0.0, 0.0, 800.0, 600.0);
        let p = cam.project(Vec3::ZERO, vp).unwrap();
        assert!((p.screen.x - 400.0).abs() < 1e-6);
        assert!((p.screen.y - 300.0).abs() < 1e-6);
        assert!((p.depth - 10.0).abs() < 1e-6);
    }

    #[test]
    fn quad_draw_list_hides_diagonal_edge() {
        let mut scene = RawScene::new("quad");
        scene.vertices = vec![
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
        ];
        scene.components.push(Component {
            name: "Wall".to_string(),
            role: ComponentRole::Structure,
        });
        scene.faces.push(Face {
            verts: vec![0, 1, 2, 3],
            uvs: Vec::new(),
            material: None,
            component: Some(0),
        });
        let mut cam = OrbitCamera3D::default();
        cam.fit_bbox(scene.bbox().unwrap());
        let vp = Rect2::new(0.0, 0.0, 640.0, 480.0);
        let draw = build_draw_list(&scene, &cam, vp, &RenderOptions::default());
        assert_eq!(draw.tris.len(), 2);
        // Only the 4 outer edges of the quad are emitted (no diagonal!).
        assert_eq!(draw.edges.len(), 4);
    }

    #[test]
    fn depth_layers_assigns_distinct_band_colors() {
        let mut scene = RawScene::new("depth");
        scene.vertices = vec![
            // Back triangle at z=0
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            // Front triangle at z=10
            Vec3::new(-1.0, 0.0, 10.0),
            Vec3::new(1.0, 0.0, 10.0),
            Vec3::new(0.0, 1.0, 10.0),
        ];
        scene.faces.push(Face {
            verts: vec![0, 1, 2],
            uvs: Vec::new(),
            material: None,
            component: None,
        });
        scene.faces.push(Face {
            verts: vec![3, 4, 5],
            uvs: Vec::new(),
            material: None,
            component: None,
        });
        let mut cam = OrbitCamera3D::default();
        cam.fit_bbox(scene.bbox().unwrap());
        let opts = RenderOptions {
            heatmap: HeatmapMode::DepthLayers,
            ..RenderOptions::default()
        };
        let draw = build_draw_list(&scene, &cam, Rect2::new(0.0, 0.0, 640.0, 480.0), &opts);
        assert_eq!(draw.tris.len(), 2);
        assert_ne!(draw.tris[0].color, draw.tris[1].color);
    }
}
