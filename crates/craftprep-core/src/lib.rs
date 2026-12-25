//! Pure-data scene representation, presets, configuration, and diagnostic reports for CraftPrep.

use craftprep_math::{BBox3, Vec2, Vec3, polygon_area_3d, polygon_normal_newell};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors returned by core validation or scene operations.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("scene contains no geometry")]
    EmptyScene,
    #[error("vertex {index} contains non-finite coordinates")]
    NonFiniteVertex { index: usize },
    #[error("face {face_index} references out-of-range vertex {vertex_index} (count {vertex_count})")]
    InvalidVertexIndex {
        face_index: usize,
        vertex_index: usize,
        vertex_count: usize,
    },
}

/// Target paper-engineering application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum TargetApp {
    /// 3D-to-2D papercraft unfolding (prefers `.obj` + `.mtl` + PNG with real planar quads).
    #[default]
    Foldcraft,
    /// 180° pop-up cards and books (prefers Y-up, Front `+Z` `.glb` with embedded PNGs).
    Popcraft,
}

impl TargetApp {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Foldcraft => "foldcraft",
            Self::Popcraft => "popcraft",
        }
    }
}

/// High-level optimization preset tuned for real-world FoldCraft and PopCraft workflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum PrepPreset {
    /// Architectural models (castles, stations, houses): preserve named components, recover planar quads.
    #[default]
    FoldcraftArch,
    /// Organic / low-poly figures & animals: clean topology, keep UVs, preserve sharp edges.
    FoldcraftOrganic,
    /// PopCraft DepthSlices / CrossSlices: Y-up, Front +Z, optional skirt trim, clean PNG textures.
    PopcraftLayers,
    /// PopCraft Multi-Style 3D (Box/Tent/V-Fold): detach flat ground-skirt slabs, clean facade orientation.
    PopcraftMultistyle,
    /// AI-generated / photogrammetry cleanup: strip PBR data maps, orient, repair, cardstock tone-map.
    AiCleanup,
}

impl PrepPreset {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FoldcraftArch => "foldcraft-arch",
            Self::FoldcraftOrganic => "foldcraft-organic",
            Self::PopcraftLayers => "popcraft-layers",
            Self::PopcraftMultistyle => "popcraft-multistyle",
            Self::AiCleanup => "ai-cleanup",
        }
    }

    pub const fn default_target(self) -> TargetApp {
        match self {
            Self::FoldcraftArch | Self::FoldcraftOrganic => TargetApp::Foldcraft,
            Self::PopcraftLayers | Self::PopcraftMultistyle | Self::AiCleanup => TargetApp::Popcraft,
        }
    }

    /// Returns a tuned [`PrepConfig`] for this preset.
    pub fn to_config(self) -> PrepConfig {
        let base = PrepConfig {
            preset: self,
            target: self.default_target(),
            ..PrepConfig::default()
        };
        match self {
            Self::FoldcraftArch => PrepConfig {
                recover_quads_deg: 12.0,
                make_planar_iters: 4,
                min_edge_mm: 2.5,
                max_texture_px: 2048,
                target_dpi: 300.0,
                cardstock_brightness: 1.06,
                cardstock_saturation: 1.12,
                cardstock_contrast: 1.04,
                ..base
            },
            Self::FoldcraftOrganic => PrepConfig {
                recover_quads_deg: 6.0,
                make_planar_iters: 2,
                min_edge_mm: 2.0,
                max_texture_px: 2048,
                target_dpi: 300.0,
                cardstock_brightness: 1.05,
                cardstock_saturation: 1.10,
                cardstock_contrast: 1.03,
                ..base
            },
            Self::PopcraftLayers => PrepConfig {
                recover_quads_deg: 0.0,
                make_planar_iters: 0,
                remove_ground_skirt: false,
                min_edge_mm: 1.5,
                max_texture_px: 2048,
                target_dpi: 300.0,
                cardstock_brightness: 1.06,
                cardstock_saturation: 1.12,
                cardstock_contrast: 1.04,
                ..base
            },
            Self::PopcraftMultistyle => PrepConfig {
                recover_quads_deg: 0.0,
                make_planar_iters: 0,
                remove_ground_skirt: true,
                min_edge_mm: 1.5,
                max_texture_px: 2048,
                target_dpi: 300.0,
                cardstock_brightness: 1.06,
                cardstock_saturation: 1.12,
                cardstock_contrast: 1.04,
                ..base
            },
            Self::AiCleanup => PrepConfig {
                recover_quads_deg: 0.0,
                make_planar_iters: 0,
                target_max_faces: Some(6000),
                remove_ground_skirt: true,
                strip_data_maps: true,
                max_texture_px: 1536,
                target_dpi: 300.0,
                cardstock_brightness: 1.08,
                cardstock_saturation: 1.14,
                cardstock_contrast: 1.05,
                ..base
            },
        }
    }
}

/// Complete configuration controlling diagnostics and optimization.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrepConfig {
    pub preset: PrepPreset,
    pub target: TargetApp,
    /// Automatically swap Z/Y when area-weighted normal projection detects Z-up.
    pub auto_up: bool,
    /// Force swapping Z-up to Y-up regardless of heuristic.
    pub force_swap_yz: bool,
    /// Quarter turns (`0..=3`) around the vertical Y axis to orient the front toward `+Z`.
    pub yaw_quarters: u8,
    /// Center X/Z at origin and sit bottom on `Y = 0`.
    pub center_on_ground: bool,
    /// Scale model so its Y height equals this value in millimeters (if set).
    pub target_height_mm: Option<f64>,
    /// Scale model so its X width equals this value in millimeters (if set and height unset).
    pub target_width_mm: Option<f64>,
    /// Relative weld distance as a fraction of the bounding-box diagonal.
    pub weld_epsilon_rel: f64,
    /// Remove degenerate and exact duplicate faces.
    pub remove_duplicates: bool,
    /// Harmonize winding across manifold shells and orient closed shells outward.
    pub fix_normals: bool,
    /// Maximum dihedral angle (degrees) for merging adjacent coplanar triangles into quads (`0` disables).
    pub recover_quads_deg: f64,
    /// Number of iterative plane-projection passes to flatten non-planar quads.
    pub make_planar_iters: usize,
    /// Optional QEM edge-collapse decimation ratio (`1.0` disables; e.g. `0.5` targets half the faces).
    #[serde(default = "default_decimate_ratio")]
    pub decimate_ratio: f64,
    /// Optional hard face-count ceiling for QEM decimation (e.g. `Some(6000)` for high-poly AI scans).
    #[serde(default)]
    pub target_max_faces: Option<usize>,
    /// Remove flat, low-height ground-skirt geometry (helpful for PopCraft Multi-Style).
    pub remove_ground_skirt: bool,
    /// Ignore/strip non-albedo data maps (normal, roughness, metallic, AO, bump, etc.).
    pub strip_data_maps: bool,
    /// Shelf-pack eligible non-tiled `[0, 1]` albedo textures into a single RGBA8 PNG atlas.
    #[serde(default)]
    pub pack_atlas: bool,
    /// Maximum width/height (px) of the generated texture atlas.
    #[serde(default = "default_atlas_max_px")]
    pub atlas_max_px: u32,
    /// Gutter padding (px) inserted between packed atlas tiles to prevent bilinear bleed.
    #[serde(default = "default_atlas_padding_px")]
    pub atlas_padding_px: u32,
    /// Warn on edges shorter than this threshold (in mm when scaled).
    pub min_edge_mm: f64,
    /// Hard cap on texture width/height in pixels (`0` disables).
    pub max_texture_px: u32,
    /// Target print DPI used to evaluate effective texture resolution on scaled models.
    pub target_dpi: f64,
    /// Brightness multiplier for matte cardstock print tone-mapping (`1.0` = unchanged).
    pub cardstock_brightness: f32,
    /// Saturation multiplier for matte cardstock print tone-mapping (`1.0` = unchanged).
    pub cardstock_saturation: f32,
    /// Contrast multiplier centered around 0.5 (`1.0` = unchanged).
    pub cardstock_contrast: f32,
}

const fn default_decimate_ratio() -> f64 {
    1.0
}

const fn default_atlas_max_px() -> u32 {
    2048
}

const fn default_atlas_padding_px() -> u32 {
    4
}

impl Default for PrepConfig {
    fn default() -> Self {
        Self {
            preset: PrepPreset::FoldcraftArch,
            target: TargetApp::Foldcraft,
            auto_up: true,
            force_swap_yz: false,
            yaw_quarters: 0,
            center_on_ground: true,
            target_height_mm: None,
            target_width_mm: None,
            weld_epsilon_rel: 1e-5,
            remove_duplicates: true,
            fix_normals: true,
            recover_quads_deg: 12.0,
            make_planar_iters: 4,
            decimate_ratio: 1.0,
            target_max_faces: None,
            remove_ground_skirt: false,
            strip_data_maps: true,
            pack_atlas: false,
            atlas_max_px: 2048,
            atlas_padding_px: 4,
            min_edge_mm: 2.5,
            max_texture_px: 2048,
            target_dpi: 300.0,
            cardstock_brightness: 1.0,
            cardstock_saturation: 1.0,
            cardstock_contrast: 1.0,
        }
    }
}

/// Semantic role of a texture image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextureRole {
    #[default]
    Albedo,
    Normal,
    Roughness,
    Metallic,
    Occlusion,
    Bump,
    Emissive,
    Opacity,
    Other,
}

impl TextureRole {
    pub const fn is_data_map(self) -> bool {
        !matches!(self, Self::Albedo | Self::Emissive)
    }
}

/// Decoded RGBA8 texture kept in memory for inspection, tone-mapping, and PNG/GLB export.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureData {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub source_format: String,
    pub role: TextureRole,
}

impl TextureData {
    /// Returns true if the pixel data looks like a tangent-space normal map (blue-dominant centered normals).
    #[allow(clippy::similar_names)]
    pub fn looks_like_normal_map(&self) -> bool {
        if self.width < 4 || self.height < 4 || self.rgba.len() < (self.width * self.height * 4) as usize {
            return false;
        }
        let step_x = (self.width / 32).max(1);
        let step_y = (self.height / 32).max(1);
        let mut samples = 0usize;
        let mut blue_dom = 0usize;
        let mut sum_nx = 0.0_f64;
        let mut sum_ny = 0.0_f64;
        let mut sum_len_ok = 0usize;

        let mut row = 0;
        while row < self.height {
            let mut col = 0;
            while col < self.width {
                let idx = ((row * self.width + col) * 4) as usize;
                let red = f64::from(self.rgba[idx]);
                let green = f64::from(self.rgba[idx + 1]);
                let blue = f64::from(self.rgba[idx + 2]);
                let nx = (red / 127.5) - 1.0;
                let ny = (green / 127.5) - 1.0;
                let nz = (blue / 127.5) - 1.0;
                let len = (nx * nx + ny * ny + nz * nz).sqrt();
                sum_nx += nx;
                sum_ny += ny;
                if blue >= 180.0 && blue > red + 40.0 && blue > green + 40.0 {
                    blue_dom += 1;
                }
                if (0.75..=1.25).contains(&len) && nz > 0.35 {
                    sum_len_ok += 1;
                }
                samples += 1;
                col += step_x;
            }
            row += step_y;
        }
        if samples < 16 {
            return false;
        }
        let sample_f = samples as f64;
        let mean_nx = (sum_nx / sample_f).abs();
        let mean_ny = (sum_ny / sample_f).abs();
        (blue_dom as f64 / sample_f) > 0.72
            && (sum_len_ok as f64 / sample_f) > 0.80
            && mean_nx < 0.25
            && mean_ny < 0.25
    }
}

/// Classifies a texture role by filename/URI heuristics.
pub fn classify_texture_name(name: &str) -> TextureRole {
    let lower = name.to_ascii_lowercase();
    let stem = lower
        .rsplit('/')
        .next()
        .unwrap_or(&lower)
        .rsplit('\\')
        .next()
        .unwrap_or(&lower);
    let stem_no_ext = stem.rsplit_once('.').map_or(stem, |(s, _)| s);

    // Split on non-alphanumeric separators so e.g. "oak" does not match "ao", "normal_room" matches "normal".
    let tokens: Vec<&str> = stem_no_ext
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    let has = |keys: &[&str]| tokens.iter().any(|t| keys.contains(t));

    if has(&["normal", "norm", "nrm", "nmap", "normalmap", "ddn", "nor"]) {
        TextureRole::Normal
    } else if has(&["roughness", "rough", "rgh", "gloss", "glossiness", "smoothness"]) {
        TextureRole::Roughness
    } else if has(&["metallic", "metalness", "metal", "met", "orm", "arm", "mrao"]) {
        TextureRole::Metallic
    } else if has(&["ao", "occlusion", "ambientocclusion"]) {
        TextureRole::Occlusion
    } else if has(&["bump", "disp", "displacement", "height", "parallax"]) {
        TextureRole::Bump
    } else if has(&["emissive", "emission", "emit", "glow"]) {
        TextureRole::Emissive
    } else if has(&["opacity", "alpha", "mask"]) {
        TextureRole::Opacity
    } else {
        TextureRole::Albedo
    }
}

/// Material definition referencing optional albedo texture and recording stripped PBR maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub albedo_texture: Option<usize>,
    pub stripped_maps: Vec<String>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            base_color: [0.85, 0.85, 0.85, 1.0],
            albedo_texture: None,
            stripped_maps: Vec::new(),
        }
    }
}

/// Semantic role of a mesh component / sub-object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
    #[default]
    Structure,
    GroundSkirt,
    Detail,
    Hidden,
}

/// Named sub-object preserved across import, repair, and OBJ/GLB export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Component {
    pub name: String,
    pub role: ComponentRole,
}

/// Polygon face preserving triangles, real quads, and N-gons together with per-corner UVs.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    pub verts: Vec<usize>,
    pub uvs: Vec<Vec2>,
    pub material: Option<usize>,
    pub component: Option<usize>,
}

impl Face {
    pub fn is_tri(&self) -> bool {
        self.verts.len() == 3
    }

    pub fn is_quad(&self) -> bool {
        self.verts.len() == 4
    }

    pub fn positions(&self, vertices: &[Vec3]) -> Vec<Vec3> {
        self.verts.iter().map(|&i| vertices[i]).collect()
    }

    pub fn normal(&self, vertices: &[Vec3]) -> Option<Vec3> {
        let pts = self.positions(vertices);
        polygon_normal_newell(&pts)
    }

    pub fn area(&self, vertices: &[Vec3]) -> f64 {
        let pts = self.positions(vertices);
        polygon_area_3d(&pts)
    }
}

/// Pure-data 3D scene representation shared by IO, diagnostics, and optimization passes.
#[derive(Debug, Clone, PartialEq)]
pub struct RawScene {
    pub name: String,
    pub vertices: Vec<Vec3>,
    pub faces: Vec<Face>,
    pub materials: Vec<Material>,
    pub textures: Vec<TextureData>,
    pub components: Vec<Component>,
}

impl RawScene {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            vertices: Vec::new(),
            faces: Vec::new(),
            materials: Vec::new(),
            textures: Vec::new(),
            components: Vec::new(),
        }
    }

    pub fn bbox(&self) -> Option<BBox3> {
        BBox3::from_points(self.vertices.iter().copied())
    }

    pub fn validate(&self) -> Result<(), CoreError> {
        if self.vertices.is_empty() || self.faces.is_empty() {
            return Err(CoreError::EmptyScene);
        }
        for (i, v) in self.vertices.iter().enumerate() {
            if !v.is_finite() {
                return Err(CoreError::NonFiniteVertex { index: i });
            }
        }
        for (fi, f) in self.faces.iter().enumerate() {
            for &vi in &f.verts {
                if vi >= self.vertices.len() {
                    return Err(CoreError::InvalidVertexIndex {
                        face_index: fi,
                        vertex_index: vi,
                        vertex_count: self.vertices.len(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Severity of a diagnostic finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IssueSeverity {
    Info,
    Warning,
    Error,
}

/// Human- and machine-readable diagnostic issue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticIssue {
    pub severity: IssueSeverity,
    pub code: String,
    pub message: String,
}

/// Comprehensive paper-readiness diagnostics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticsReport {
    pub score: u8,
    pub vertex_count: usize,
    pub face_count: usize,
    pub tri_count: usize,
    pub quad_count: usize,
    pub ngon_count: usize,
    pub component_count: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub non_manifold_edges: usize,
    pub boundary_edges: usize,
    pub duplicate_faces: usize,
    pub degenerate_faces: usize,
    pub sliver_triangles: usize,
    pub non_planar_quads: usize,
    pub max_quad_twist_deg: f64,
    pub short_edges: usize,
    pub ground_skirt_ratio: f64,
    pub detected_z_up: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
    pub data_map_textures: usize,
    pub non_png_textures: usize,
    pub effective_dpi_min: Option<f64>,
    pub effective_dpi_max: Option<f64>,
    pub issues: Vec<DiagnosticIssue>,
}

/// Optimization summary comparing diagnostics before and after running the pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationReport {
    pub target: TargetApp,
    pub preset: PrepPreset,
    pub before: DiagnosticsReport,
    pub after: DiagnosticsReport,
    pub steps_applied: Vec<String>,
    pub warnings: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_role_classification() {
        assert_eq!(classify_texture_name("roof_normal.png"), TextureRole::Normal);
        assert_eq!(classify_texture_name("wall_nrm.jpg"), TextureRole::Normal);
        assert_eq!(classify_texture_name("stone_roughness.webp"), TextureRole::Roughness);
        assert_eq!(classify_texture_name("metal_ORM.png"), TextureRole::Metallic);
        assert_eq!(classify_texture_name("oak_facade.png"), TextureRole::Albedo);
        assert_eq!(classify_texture_name("castle_albedo.png"), TextureRole::Albedo);
        assert_eq!(classify_texture_name("wall_ao.png"), TextureRole::Occlusion);
    }
}
