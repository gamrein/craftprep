//! Native CraftPrep desktop UI (`eframe` 0.37 / `egui` + `wgpu`).
//!
//! 3-column layout:
//! - Left: Presets & non-destructive optimization recipe stack
//! - Center: Interactive 3D viewport (Side-by-Side, Split-Slider, Original, Optimized)
//!   with synchronized Y-up orbit camera, GPU-textured triangles, quad-outline wireframe,
//!   and diagnostic heatmaps
//! - Right: Before/After paper-readiness score, metrics diff, issues, component toggles,
//!   texture summary, and direct export buttons for FoldCraft & PopCraft.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;

use craftprep_core::{
    IssueSeverity, OptimizationReport, PrepConfig, PrepPreset, RawScene, TargetApp,
};
use craftprep_io::blender::{BlenderBridgeConfig, find_blender, load_scene_with_bridge};
use craftprep_io::{
    gltf::export_glb,
    obj::{export_obj_mtl_png, export_zip_obj_mtl_png},
};
use craftprep_ops::optimize;
use craftprep_viewport::{
    EdgeKind, HeatmapMode, OrbitCamera3D, Rect2, RenderOptions, ViewMode, build_draw_list,
    component_palette,
};
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Mesh, Pos2, Rect, Sense, Shape, Stroke,
    TextureHandle, TextureOptions, Vec2 as EguiVec2, epaint::Vertex,
};

use crate::demo::build_demo_house;

#[allow(clippy::struct_excessive_bools)]
pub struct CraftPrepApp {
    original_scene: RawScene,
    optimized_scene: RawScene,
    report: OptimizationReport,
    source_path: Option<PathBuf>,
    config: PrepConfig,
    auto_recompute: bool,
    dirty_config: bool,
    height_mm_enabled: bool,
    height_mm_value: f64,
    dark_theme: bool,

    view_mode: ViewMode,
    split_ratio: f32,
    render_opts: RenderOptions,
    camera: OrbitCamera3D,

    orig_textures: Vec<Option<TextureHandle>>,
    opt_textures: Vec<Option<TextureHandle>>,
    textures_dirty: bool,

    status_msg: String,
    blender_available: bool,
}

impl CraftPrepApp {
    pub fn new(initial_path: Option<PathBuf>) -> Self {
        let blender_available = find_blender(None).is_some();
        let config = PrepPreset::FoldcraftArch.to_config();
        let demo = build_demo_house();
        let mut optimized = demo.clone();
        let report = optimize(&mut optimized, &config);

        let mut app = Self {
            original_scene: demo,
            optimized_scene: optimized,
            report,
            source_path: None,
            config,
            auto_recompute: true,
            dirty_config: false,
            height_mm_enabled: false,
            height_mm_value: 120.0,
            dark_theme: true,
            view_mode: ViewMode::SideBySide,
            split_ratio: 0.5,
            render_opts: RenderOptions::default(),
            camera: OrbitCamera3D::default(),
            orig_textures: Vec::new(),
            opt_textures: Vec::new(),
            textures_dirty: true,
            status_msg: "Demo-Modell geladen — öffne per Drag & Drop oder Ctrl+O eine 3D-Datei."
                .to_string(),
            blender_available,
        };
        app.fit_camera();

        if let Some(path) = initial_path {
            app.load_from_path(&path);
        }
        app
    }

    fn fit_camera(&mut self) {
        if let Some(bbox) = self.optimized_scene.bbox().or_else(|| self.original_scene.bbox()) {
            self.camera.fit_bbox(bbox);
        }
    }

    fn apply_preset(&mut self, preset: PrepPreset) {
        let target_h = if self.height_mm_enabled {
            Some(self.height_mm_value)
        } else {
            None
        };
        self.config = preset.to_config();
        self.config.target_height_mm = target_h;
        self.dirty_config = true;
        self.status_msg = format!("Preset '{}' ausgewählt.", preset.as_str());
    }

    fn recompute_optimization(&mut self) {
        self.config.target_height_mm = if self.height_mm_enabled {
            Some(self.height_mm_value.max(1.0))
        } else {
            None
        };
        let mut next = self.original_scene.clone();
        let report = optimize(&mut next, &self.config);
        self.optimized_scene = next;
        self.report = report;
        self.dirty_config = false;
        self.textures_dirty = true;
        self.status_msg = format!(
            "Optimiert: Score {} -> {} / 100 | {} Faces ({} Tris, {} Quads).",
            self.report.before.score,
            self.report.after.score,
            self.report.after.face_count,
            self.report.after.tri_count,
            self.report.after.quad_count
        );
    }

    fn load_from_path(&mut self, path: &std::path::Path) {
        let bridge = BlenderBridgeConfig::default();
        match load_scene_with_bridge(path, &bridge) {
            Ok(scene) => {
                self.source_path = Some(path.to_path_buf());
                self.original_scene = scene;
                self.render_opts.hidden_components = HashSet::new();
                self.recompute_optimization();
                self.fit_camera();
                self.status_msg = format!("Geladen: {}", path.display());
            }
            Err(err) => {
                self.status_msg = format!("Fehler beim Laden: {err}");
            }
        }
    }

    fn open_file_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("3D-Modell öffnen")
            .add_filter(
                "3D-Modelle",
                &[
                    "obj", "glb", "gltf", "stl", "zip", "blend", "fbx", "dae", "abc", "usd",
                ],
            )
            .pick_file()
        {
            self.load_from_path(&path);
        }
    }

    fn export_foldcraft_dialog(&mut self) {
        let stem = self.default_export_stem();
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Für FoldCraft exportieren (.obj + .mtl + PNG)")
            .set_file_name(format!("{stem}.obj"))
            .add_filter("Wavefront OBJ", &["obj"])
            .save_file()
        {
            match export_obj_mtl_png(&self.optimized_scene, &path) {
                Ok(()) => {
                    self.status_msg = format!("FoldCraft-Export gespeichert: {}", path.display());
                }
                Err(err) => {
                    self.status_msg = format!("Export-Fehler: {err}");
                }
            }
        }
    }

    fn export_popcraft_dialog(&mut self) {
        let stem = self.default_export_stem();
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Für PopCraft exportieren (.glb)")
            .set_file_name(format!("{stem}_popcraft.glb"))
            .add_filter("Binary glTF 2.0", &["glb"])
            .save_file()
        {
            match export_glb(&self.optimized_scene, &path) {
                Ok(()) => {
                    self.status_msg = format!("PopCraft-Export gespeichert: {}", path.display());
                }
                Err(err) => {
                    self.status_msg = format!("Export-Fehler: {err}");
                }
            }
        }
    }

    fn export_zip_dialog(&mut self) {
        let stem = self.default_export_stem();
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Als .zip exportieren (.obj + .mtl + PNG)")
            .set_file_name(format!("{stem}.zip"))
            .add_filter("ZIP-Archiv", &["zip"])
            .save_file()
        {
            match export_zip_obj_mtl_png(&self.optimized_scene, &path) {
                Ok(()) => {
                    self.status_msg = format!("ZIP-Export gespeichert: {}", path.display());
                }
                Err(err) => {
                    self.status_msg = format!("Export-Fehler: {err}");
                }
            }
        }
    }

    fn export_report_dialog(&mut self) {
        let stem = self.default_export_stem();
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Diagnose-Report speichern (.json)")
            .set_file_name(format!("{stem}.report.json"))
            .add_filter("JSON-Report", &["json"])
            .save_file()
        {
            match serde_json::to_string_pretty(&self.report)
                .map_err(|e| e.to_string())
                .and_then(|s| fs::write(&path, s).map_err(|e| e.to_string()))
            {
                Ok(()) => {
                    self.status_msg = format!("Report gespeichert: {}", path.display());
                }
                Err(err) => {
                    self.status_msg = format!("Report-Fehler: {err}");
                }
            }
        }
    }

    fn default_export_stem(&self) -> String {
        self.source_path
            .as_deref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .map_or_else(|| "craft_model".to_string(), ToString::to_string)
    }

    fn sync_gpu_textures(&mut self, ctx: &egui::Context) {
        if !self.textures_dirty {
            return;
        }
        self.orig_textures = upload_scene_textures(ctx, &self.original_scene, "orig");
        self.opt_textures = upload_scene_textures(ctx, &self.optimized_scene, "opt");
        self.textures_dirty = false;
    }

    fn draw_top_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("CraftPrep");
            ui.separator();

            if ui.button("Öffnen…").clicked() {
                self.open_file_dialog();
            }
            if ui.button("Demo").clicked() {
                self.source_path = None;
                self.original_scene = build_demo_house();
                self.render_opts.hidden_components.clear();
                self.recompute_optimization();
                self.fit_camera();
            }
            ui.separator();

            for mode in ViewMode::ALL {
                if ui
                    .selectable_label(self.view_mode == mode, mode.label())
                    .clicked()
                {
                    self.view_mode = mode;
                }
            }
            ui.separator();

            ui.toggle_value(&mut self.render_opts.show_textures, "Texturen");
            ui.toggle_value(&mut self.render_opts.show_wireframe, "Kanten");
            ui.toggle_value(&mut self.render_opts.cardstock_lighting, "Karton-Licht");

            egui::ComboBox::from_id_salt("heatmap_combo")
                .selected_text(format!("Overlay: {}", self.render_opts.heatmap.label()))
                .show_ui(ui, |ui| {
                    for hm in HeatmapMode::ALL {
                        ui.selectable_value(&mut self.render_opts.heatmap, hm, hm.label());
                    }
                });

            if ui.button("Kamera").on_hover_text("Ansicht zentrieren (R)").clicked() {
                self.fit_camera();
                self.camera.reset_angles();
            }

            let theme_lbl = if self.dark_theme { "Hell" } else { "Dunkel" };
            if ui.button(theme_lbl).clicked() {
                self.dark_theme = !self.dark_theme;
                ctx.set_theme(if self.dark_theme {
                    egui::Theme::Dark
                } else {
                    egui::Theme::Light
                });
            }
        });
    }

    fn draw_left_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Presets");
            let presets = [
                (PrepPreset::FoldcraftArch, "FoldCraft: Architektur"),
                (PrepPreset::FoldcraftOrganic, "FoldCraft: Organisch"),
                (PrepPreset::PopcraftLayers, "PopCraft: Layers / Slices"),
                (PrepPreset::PopcraftMultistyle, "PopCraft: Multi-Style"),
                (PrepPreset::AiCleanup, "KI- / Scan-Cleanup"),
            ];
            for (preset, label) in presets {
                let selected = self.config.preset == preset;
                if ui.selectable_label(selected, label).clicked() {
                    self.apply_preset(preset);
                }
            }
            ui.separator();

            let mut changed = false;
            ui.collapsing("Orientierung & Massstab", |ui| {
                changed |= ui.checkbox(&mut self.config.auto_up, "Auto-Up (Z→Y erkennen)").changed();
                changed |= ui.checkbox(&mut self.config.force_swap_yz, "Z-up → Y-up erzwingen").changed();
                ui.horizontal(|ui| {
                    ui.label("Drehung Y:");
                    for q in 0..4u8 {
                        let lbl = format!("{}°", u32::from(q) * 90);
                        if ui.selectable_label(self.config.yaw_quarters == q, lbl).clicked() {
                            self.config.yaw_quarters = q;
                            changed = true;
                        }
                    }
                });
                changed |= ui
                    .checkbox(&mut self.config.center_on_ground, "Zentrieren & auf Y=0 setzen")
                    .changed();
                changed |= ui
                    .checkbox(&mut self.height_mm_enabled, "Zielhöhe vorgeben (mm)")
                    .changed();
                if self.height_mm_enabled {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.height_mm_value, 20.0..=500.0)
                                .suffix(" mm"),
                        )
                        .changed();
                }
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.min_edge_mm, 0.5..=10.0)
                            .text("Min. Kante")
                            .suffix(" mm"),
                    )
                    .changed();
                self.render_opts.min_edge_mm = self.config.min_edge_mm;
            });

            ui.collapsing("Topologie & Quads", |ui| {
                changed |= ui
                    .checkbox(&mut self.config.remove_duplicates, "Doppelte/Degenerierte entfernen")
                    .changed();
                changed |= ui
                    .checkbox(&mut self.config.fix_normals, "Normalen harmonisieren")
                    .changed();
                changed |= ui
                    .checkbox(&mut self.config.remove_ground_skirt, "Bodenplatte entfernen (PopCraft)")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.recover_quads_deg, 0.0..=30.0)
                            .text("Quad-Winkel")
                            .suffix("°"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.make_planar_iters, 0..=12)
                            .text("Planar-Iterationen"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.decimate_ratio, 0.1..=1.0)
                            .text("QEM-Reduktion (1.0=aus)"),
                    )
                    .changed();
            });

            ui.collapsing("Texturen & Karton-Druck", |ui| {
                changed |= ui
                    .checkbox(&mut self.config.strip_data_maps, "Normal-/PBR-Maps filtern")
                    .changed();
                changed |= ui
                    .checkbox(&mut self.config.pack_atlas, "Textur-Atlas packen (nicht-kachelnd)")
                    .changed();
                if self.config.pack_atlas {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.config.atlas_max_px, 256..=4096)
                                .text("Atlas-Max")
                                .suffix(" px"),
                        )
                        .changed();
                }
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.max_texture_px, 0..=4096)
                            .text("Max. Textur")
                            .suffix(" px"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.cardstock_brightness, 0.7..=1.4)
                            .text("Helligkeit"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.cardstock_saturation, 0.5..=1.6)
                            .text("Sättigung"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut self.config.cardstock_contrast, 0.7..=1.4)
                            .text("Kontrast"),
                    )
                    .changed();
                if ui.button("Preset: Vivid (Karton)").clicked() {
                    self.config.cardstock_brightness = 1.09;
                    self.config.cardstock_saturation = 1.22;
                    self.config.cardstock_contrast = 1.06;
                    changed = true;
                }
            });

            if changed {
                self.dirty_config = true;
            }

            ui.separator();
            ui.checkbox(&mut self.auto_recompute, "Live neu berechnen");
            ui.horizontal(|ui| {
                if ui.button("Optimierung anwenden").clicked() {
                    self.recompute_optimization();
                }
                if ui.button("Zurücksetzen").clicked() {
                    self.apply_preset(self.config.preset);
                    self.recompute_optimization();
                }
            });
            ui.separator();
            let blender_txt = if self.blender_available {
                "Blender-Bridge: bereit (.blend/.fbx)"
            } else {
                "Blender-Bridge: optional (nicht im PATH)"
            };
            ui.weak(blender_txt);
        });
    }

    fn draw_right_panel(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let before = &self.report.before;
            let after = &self.report.after;
            let score_color = if after.score >= 90 {
                Color32::from_rgb(80, 200, 120)
            } else if after.score >= 70 {
                Color32::from_rgb(235, 190, 75)
            } else {
                Color32::from_rgb(235, 95, 95)
            };

            ui.horizontal(|ui| {
                ui.heading("Qualitäts-Score");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.colored_label(
                        score_color,
                        egui::RichText::new(format!("{} / 100", after.score))
                            .size(20.0)
                            .strong(),
                    );
                });
            });
            ui.weak(format!("Vorher: {} / 100", before.score));
            ui.separator();

            egui::Grid::new("metrics_diff")
                .num_columns(3)
                .striped(true)
                .spacing([10.0, 4.0])
                .show(ui, |ui| {
                    ui.strong("Metrik");
                    ui.strong("Original");
                    ui.strong("Optimiert");
                    ui.end_row();

                    metric_row(ui, "Faces", before.face_count, after.face_count);
                    metric_row(ui, "Dreiecke", before.tri_count, after.tri_count);
                    metric_row(ui, "Quads", before.quad_count, after.quad_count);
                    metric_row(ui, "Vertices", before.vertex_count, after.vertex_count);
                    metric_row(ui, "Non-Manifold", before.non_manifold_edges, after.non_manifold_edges);
                    metric_row(ui, "Twist-Quads", before.non_planar_quads, after.non_planar_quads);
                    ui.label("Bodenplatte");
                    ui.label(format!("{:.0}%", before.ground_skirt_ratio * 100.0));
                    ui.label(format!("{:.0}%", after.ground_skirt_ratio * 100.0));
                    ui.end_row();
                    ui.label("Z-up");
                    ui.label(if before.detected_z_up { "Ja" } else { "Nein" });
                    ui.label(if after.detected_z_up { "Ja" } else { "Nein" });
                    ui.end_row();
                });

            if !self.report.steps_applied.is_empty() {
                ui.separator();
                ui.collapsing(
                    format!("Schritte ({})", self.report.steps_applied.len()),
                    |ui| {
                        for step in &self.report.steps_applied {
                            ui.label(format!("• {step}"));
                        }
                    },
                );
            }

            if !after.issues.is_empty() {
                ui.separator();
                ui.collapsing(format!("Hinweise ({})", after.issues.len()), |ui| {
                    for issue in &after.issues {
                        let (tag, col) = match issue.severity {
                            IssueSeverity::Error => ("ERR", Color32::from_rgb(240, 95, 95)),
                            IssueSeverity::Warning => ("WARN", Color32::from_rgb(240, 195, 80)),
                            IssueSeverity::Info => ("INFO", Color32::from_rgb(120, 180, 240)),
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(col, tag);
                            ui.label(&issue.message);
                        });
                    }
                });
            }

            ui.separator();
            ui.collapsing(
                format!("Komponenten ({})", self.optimized_scene.components.len()),
                |ui| {
                    for (cid, comp) in self.optimized_scene.components.iter().enumerate() {
                        let mut visible = !self.render_opts.hidden_components.contains(&cid);
                        let [r, g, b, _] = component_palette(cid);
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut visible, "").changed() {
                                if visible {
                                    self.render_opts.hidden_components.remove(&cid);
                                } else {
                                    self.render_opts.hidden_components.insert(cid);
                                }
                            }
                            ui.colored_label(Color32::from_rgb(r, g, b), "●");
                            ui.label(&comp.name);
                            if comp.role == craftprep_core::ComponentRole::GroundSkirt {
                                ui.weak("(Boden entfernt)");
                            }
                        });
                    }
                },
            );

            ui.collapsing(
                format!("Texturen ({})", self.optimized_scene.textures.len()),
                |ui| {
                    for tex in &self.optimized_scene.textures {
                        ui.weak(format!(
                            "{} ({}×{}, {:?})",
                            tex.name, tex.width, tex.height, tex.role
                        ));
                    }
                },
            );

            ui.separator();
            ui.heading("Export");
            let fc_btn = egui::Button::new("Für FoldCraft (.obj + .mtl + PNG)…");
            if ui.add_sized([ui.available_width(), 28.0], fc_btn).clicked() {
                self.export_foldcraft_dialog();
            }
            let pc_btn = egui::Button::new("Für PopCraft (.glb)…");
            if ui.add_sized([ui.available_width(), 28.0], pc_btn).clicked() {
                self.export_popcraft_dialog();
            }
            ui.horizontal(|ui| {
                if ui.button("Als .zip…").clicked() {
                    self.export_zip_dialog();
                }
                if ui.button("Report .json…").clicked() {
                    self.export_report_dialog();
                }
            });
            ui.weak(format!(
                "Ziel-Preset: {} ({})",
                self.config.preset.as_str(),
                match self.config.target {
                    TargetApp::Foldcraft => "Quads + Komponenten",
                    TargetApp::Popcraft => "Y-up + eingebettete PNGs",
                }
            ));
        });
    }

    fn draw_viewport(&mut self, ui: &mut egui::Ui, avail: Rect) {
        let resp = ui.allocate_rect(avail, Sense::click_and_drag());

        // Camera controls (left-drag orbit, right/middle or Shift-drag pan, wheel zoom).
        if resp.dragged() {
            let delta = resp.drag_delta();
            let shift = ui.input(|i| i.modifiers.shift);
            if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
                || shift
            {
                self.camera
                    .pan(f64::from(delta.x), f64::from(delta.y), f64::from(avail.height()));
            } else {
                self.camera.orbit(f64::from(delta.x), f64::from(delta.y));
            }
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.camera.zoom(f64::from(scroll) * 3.0);
            }
        }

        let bg = if self.render_opts.cardstock_lighting {
            Color32::from_rgb(245, 239, 228) // warm matte cardstock #F5EFE4
        } else if self.dark_theme {
            Color32::from_rgb(28, 31, 38)
        } else {
            Color32::from_rgb(232, 236, 242)
        };

        let painter = ui.painter_at(avail);
        painter.rect_filled(avail, 4.0, bg);

        match self.view_mode {
            ViewMode::Original => {
                self.paint_scene(&painter, avail, true, "ORIGINAL");
            }
            ViewMode::Optimized => {
                self.paint_scene(&painter, avail, false, "OPTIMIERT");
            }
            ViewMode::SideBySide => {
                let half = avail.width() * 0.5;
                let left = Rect::from_min_max(avail.min, Pos2::new(avail.min.x + half - 1.5, avail.max.y));
                let right = Rect::from_min_max(Pos2::new(avail.min.x + half + 1.5, avail.min.y), avail.max);
                self.paint_scene(&painter.with_clip_rect(left), left, true, "ORIGINAL");
                self.paint_scene(&painter.with_clip_rect(right), right, false, "OPTIMIERT");
                painter.line_segment(
                    [Pos2::new(avail.min.x + half, avail.min.y), Pos2::new(avail.min.x + half, avail.max.y)],
                    Stroke::new(2.0, Color32::from_rgb(90, 96, 110)),
                );
            }
            ViewMode::SplitSlider => {
                let split_x = avail.min.x + avail.width() * self.split_ratio.clamp(0.05, 0.95);
                let left_clip = Rect::from_min_max(avail.min, Pos2::new(split_x, avail.max.y));
                let right_clip = Rect::from_min_max(Pos2::new(split_x, avail.min.y), avail.max);
                self.paint_scene(&painter.with_clip_rect(left_clip), avail, true, "ORIGINAL");
                self.paint_scene(&painter.with_clip_rect(right_clip), avail, false, "OPTIMIERT");
                painter.line_segment(
                    [Pos2::new(split_x, avail.min.y), Pos2::new(split_x, avail.max.y)],
                    Stroke::new(2.5, Color32::from_rgb(100, 175, 255)),
                );
                let handle = Rect::from_center_size(
                    Pos2::new(split_x, avail.center().y),
                    EguiVec2::new(14.0, 44.0),
                );
                painter.rect_filled(handle, 4.0, Color32::from_rgb(100, 175, 255));
                let hresp = ui.interact(handle, ui.scope_id().with("split_handle"), Sense::drag());
                if hresp.dragged() {
                    self.split_ratio =
                        ((split_x + hresp.drag_delta().x - avail.min.x) / avail.width().max(1.0))
                            .clamp(0.05, 0.95);
                }
            }
        }
    }

    fn paint_scene(&self, painter: &egui::Painter, rect: Rect, is_original: bool, badge: &str) {
        let scene = if is_original {
            &self.original_scene
        } else {
            &self.optimized_scene
        };
        let tex_handles = if is_original {
            &self.orig_textures
        } else {
            &self.opt_textures
        };

        let vp = Rect2::new(
            f64::from(rect.min.x),
            f64::from(rect.min.y),
            f64::from(rect.width()),
            f64::from(rect.height()),
        );
        let draw = build_draw_list(scene, &self.camera, vp, &self.render_opts);

        for tri in &draw.tris {
            let color = Color32::from_rgba_unmultiplied(
                tri.color[0],
                tri.color[1],
                tri.color[2],
                tri.color[3],
            );
            let mut mesh = Mesh::default();
            if let Some(ti) = tri.texture_index
                && let Some(Some(handle)) = tex_handles.get(ti)
            {
                mesh.texture_id = handle.id();
                for k in 0..3 {
                    mesh.vertices.push(Vertex {
                        pos: Pos2::new(tri.screen[k].x as f32, tri.screen[k].y as f32),
                        uv: Pos2::new(tri.uvs[k].x as f32, tri.uvs[k].y as f32),
                        color,
                    });
                }
            } else {
                for pt in &tri.screen {
                    mesh.vertices.push(Vertex {
                        pos: Pos2::new(pt.x as f32, pt.y as f32),
                        uv: egui::pos2(0.0, 0.0),
                        color,
                    });
                }
            }
            mesh.indices.extend_from_slice(&[0, 1, 2]);
            painter.add(Shape::mesh(mesh));
        }

        for edge in &draw.edges {
            let stroke = match edge.kind {
                EdgeKind::NonManifold => Stroke::new(2.2, Color32::from_rgb(245, 70, 220)),
                EdgeKind::Boundary => Stroke::new(1.5, Color32::from_rgb(245, 160, 55)),
                EdgeKind::Short => Stroke::new(1.4, Color32::from_rgb(255, 215, 75)),
                EdgeKind::Normal => {
                    if self.render_opts.cardstock_lighting {
                        Stroke::new(0.8, Color32::from_rgba_unmultiplied(55, 50, 44, 140))
                    } else {
                        Stroke::new(0.8, Color32::from_rgba_unmultiplied(20, 24, 30, 150))
                    }
                }
            };
            painter.line_segment(
                [
                    Pos2::new(edge.a.x as f32, edge.a.y as f32),
                    Pos2::new(edge.b.x as f32, edge.b.y as f32),
                ],
                stroke,
            );
        }

        let stats = if is_original {
            &self.report.before
        } else {
            &self.report.after
        };
        let label = format!(
            "{badge}  ·  {} Tris  ·  {} Quads",
            stats.tri_count, stats.quad_count
        );
        let pill_pos = Pos2::new(rect.min.x + 12.0, rect.min.y + 10.0);
        let pill_bg = Color32::from_rgba_unmultiplied(18, 22, 28, 195);
        let text_galley = painter.layout_no_wrap(label, FontId::proportional(12.5), Color32::WHITE);
        let pill_rect = Rect::from_min_size(pill_pos, text_galley.size() + EguiVec2::new(14.0, 6.0));
        painter.rect_filled(pill_rect, 4.0, pill_bg);
        painter.text(
            pill_rect.center(),
            Align2::CENTER_CENTER,
            text_galley.text(),
            FontId::proportional(12.5),
            Color32::WHITE,
        );
    }
}

impl eframe::App for CraftPrepApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Handle dropped files anywhere on the window.
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if let Some(first) = dropped.into_iter().next() {
            self.load_from_path(&first);
        }

        if !ctx.egui_wants_keyboard_input() {
            let (open_k, reset_k, space_k) = ctx.input(|i| {
                (
                    i.modifiers.command && i.key_pressed(egui::Key::O),
                    i.key_pressed(egui::Key::R),
                    i.key_pressed(egui::Key::Space),
                )
            });
            if open_k {
                self.open_file_dialog();
            }
            if reset_k {
                self.fit_camera();
                self.camera.reset_angles();
            }
            if space_k {
                self.view_mode = match self.view_mode {
                    ViewMode::Original => ViewMode::Optimized,
                    ViewMode::Optimized => ViewMode::SideBySide,
                    _ => ViewMode::Original,
                };
            }
        }

        if self.dirty_config && self.auto_recompute {
            self.recompute_optimization();
        }
        self.sync_gpu_textures(&ctx);

        egui::Panel::top("top_bar").show(ui, |ui| {
            self.draw_top_bar(ui, &ctx);
        });
        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.status_msg);
            });
        });
        egui::Panel::left("recipe_panel")
            .default_size(275.0)
            .resizable(true)
            .show(ui, |ui| {
                self.draw_left_panel(ui);
            });
        egui::Panel::right("diagnostics_panel")
            .default_size(295.0)
            .resizable(true)
            .show(ui, |ui| {
                self.draw_right_panel(ui);
            });
        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_rect_before_wrap();
            self.draw_viewport(ui, avail);
        });
    }
}

fn upload_scene_textures(
    ctx: &egui::Context,
    scene: &RawScene,
    prefix: &str,
) -> Vec<Option<TextureHandle>> {
    scene
        .textures
        .iter()
        .enumerate()
        .map(|(idx, tex)| {
            let expected = (tex.width * tex.height * 4) as usize;
            if tex.role.is_data_map() || tex.rgba.len() != expected || tex.width == 0 || tex.height == 0 {
                return None;
            }
            let img = ColorImage::from_rgba_unmultiplied(
                [tex.width as usize, tex.height as usize],
                &tex.rgba,
            );
            Some(ctx.load_texture(format!("cp_{prefix}_{idx}"), img, TextureOptions::LINEAR))
        })
        .collect()
}

fn metric_row(ui: &mut egui::Ui, label: &str, before: usize, after: usize) {
    ui.label(label);
    ui.label(format!("{before}"));
    let text = format!("{after}");
    if after == before {
        ui.label(text);
    } else {
        ui.colored_label(Color32::from_rgb(100, 195, 255), text);
    }
    ui.end_row();
}
