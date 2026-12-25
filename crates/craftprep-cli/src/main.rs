//! CraftPrep headless CLI: inspect, optimize, convert, batch, watch, and doctor.
//!
//! Exports FoldCraft-ready `.obj`+`.mtl`+PNG (preserving real quads & `o` components)
//! and PopCraft-ready `.glb` (Y-up, Front `+Z`, embedded RGBA8 PNG albedo).
//! Supports `.blend`/`.fbx`/`.dae`/`.abc`/`.usd*` transparently when Blender is installed.

mod preflight;
mod watch;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use preflight::run_preflight;
use craftprep_core::{
    DiagnosticsReport, IssueSeverity, OptimizationReport, PrepConfig, PrepPreset, TargetApp,
};
use craftprep_io::blender::{
    BLENDER_EXTENSIONS, BlenderBridgeConfig, blender_version, find_blender, is_blender_format,
    load_scene_with_bridge,
};
use craftprep_io::{
    gltf::export_glb,
    obj::{export_obj_mtl_png, export_zip_obj_mtl_png},
};
use craftprep_ops::{diagnose, optimize};
use watch::{WatchConfig, WatchRule, load_watch_config, run_once, run_watch_loop};

#[derive(Debug, Parser)]
#[command(
    name = "craftprep",
    version,
    about = "Mesh preparation, repair, quad-recovery, watch-folder & Blender bridge for FoldCraft & PopCraft"
)]
struct Cli {
    #[command(flatten)]
    blender: BlenderArgs,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Args)]
struct BlenderArgs {
    /// Optional path to the Blender executable (overrides CRAFTPREP_BLENDER and PATH)
    #[arg(long, global = true)]
    blender_bin: Option<PathBuf>,
    /// When importing via Blender, bake procedural materials to PNG albedo textures (Cycles CPU)
    #[arg(long, global = true)]
    bake_procedural: bool,
    /// When importing via Blender, blend subtle ambient occlusion into baked albedo textures
    #[arg(long, global = true)]
    bake_ao: bool,
}

impl BlenderArgs {
    fn to_config(&self) -> BlenderBridgeConfig {
        BlenderBridgeConfig {
            executable: self.blender_bin.clone(),
            bake_procedural: self.bake_procedural,
            bake_ao: self.bake_ao,
            ..BlenderBridgeConfig::default()
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliPreset {
    FoldcraftArch,
    FoldcraftOrganic,
    PopcraftLayers,
    PopcraftMultistyle,
    AiCleanup,
}

impl From<CliPreset> for PrepPreset {
    fn from(p: CliPreset) -> Self {
        match p {
            CliPreset::FoldcraftArch => Self::FoldcraftArch,
            CliPreset::FoldcraftOrganic => Self::FoldcraftOrganic,
            CliPreset::PopcraftLayers => Self::PopcraftLayers,
            CliPreset::PopcraftMultistyle => Self::PopcraftMultistyle,
            CliPreset::AiCleanup => Self::AiCleanup,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTarget {
    Foldcraft,
    Popcraft,
}

impl From<CliTarget> for TargetApp {
    fn from(t: CliTarget) -> Self {
        match t {
            CliTarget::Foldcraft => Self::Foldcraft,
            CliTarget::Popcraft => Self::Popcraft,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Inspect a 3D mesh (.obj, .glb, .gltf, .stl, .zip, or .blend/.fbx with Blender)
    Inspect {
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = CliTarget::Foldcraft)]
        target: CliTarget,
        #[arg(long)]
        height_mm: Option<f64>,
        #[arg(long)]
        width_mm: Option<f64>,
        #[arg(long)]
        json: bool,
    },
    /// Optimize a 3D mesh for FoldCraft (.obj+.mtl+PNG) or PopCraft (.glb / .zip)
    Optimize {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = CliPreset::FoldcraftArch)]
        preset: CliPreset,
        #[arg(long, value_enum)]
        target: Option<CliTarget>,
        #[arg(long)]
        height_mm: Option<f64>,
        #[arg(long)]
        width_mm: Option<f64>,
        #[arg(long)]
        no_auto_up: bool,
        #[arg(long)]
        swap_yz: bool,
        #[arg(long, default_value_t = 0)]
        yaw_quarters: u8,
        #[arg(long)]
        quad_angle: Option<f64>,
        #[arg(long)]
        planar_iters: Option<usize>,
        /// Optional QEM edge-collapse decimation ratio (0.02..1.0; 1.0 disables)
        #[arg(long)]
        decimate_ratio: Option<f64>,
        /// Optional hard face ceiling for QEM decimation (e.g. 6000 for high-poly AI scans)
        #[arg(long)]
        max_faces: Option<usize>,
        #[arg(long)]
        remove_skirt: Option<bool>,
        /// Pack eligible non-tiled [0,1] albedo textures into a single PNG atlas
        #[arg(long)]
        pack_atlas: bool,
        /// Maximum width/height (px) of generated texture atlas
        #[arg(long)]
        atlas_max_px: Option<u32>,
        #[arg(long)]
        max_tex: Option<u32>,
        #[arg(long)]
        vivid: bool,
        #[arg(long)]
        no_tonemap: bool,
        /// Run a live pre-flight probe with foldcraft-cli or popcraft-cli if available
        #[arg(long)]
        preflight: bool,
        /// Optional explicit path to foldcraft-cli or popcraft-cli for --preflight
        #[arg(long)]
        preflight_bin: Option<PathBuf>,
        #[arg(long)]
        report: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Convert a 3D model cleanly between formats (e.g. JPEG-GLB -> PNG OBJ+MTL, BLEND -> GLB)
    Convert {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Batch-optimize all supported models in a directory
    Batch {
        input_dir: PathBuf,
        #[arg(short, long)]
        output_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = CliPreset::FoldcraftArch)]
        preset: CliPreset,
        #[arg(long)]
        height_mm: Option<f64>,
        #[arg(long)]
        vivid: bool,
        #[arg(long)]
        report_dir: Option<PathBuf>,
    },
    /// Watch one or more folders for incoming 3D downloads (AI generators, exports) and auto-optimize
    Watch {
        /// Optional TOML config file defining one or more [[rules]]
        #[arg(long)]
        config: Option<PathBuf>,
        /// Single-rule inbox directory (used when --config is omitted)
        #[arg(long)]
        inbox: Option<PathBuf>,
        /// Single-rule output directory (used when --config is omitted)
        #[arg(short, long)]
        output_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = CliPreset::AiCleanup)]
        preset: CliPreset,
        #[arg(long)]
        height_mm: Option<f64>,
        #[arg(long)]
        vivid: bool,
        #[arg(long)]
        no_report: bool,
        /// File stability wait time in milliseconds before processing
        #[arg(long, default_value_t = 1200)]
        debounce_ms: u64,
        /// Process all currently waiting files once and exit
        #[arg(long)]
        once: bool,
    },
    /// Check available external integrations (Blender bridge, foldcraft-cli, popcraft-cli)
    Doctor,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let bridge = cli.blender.to_config();

    match cli.command {
        Command::Inspect {
            input,
            target,
            height_mm,
            width_mm,
            json,
        } => {
            let scene = load_scene_with_bridge(&input, &bridge)
                .with_context(|| format!("failed to load {}", input.display()))?;
            let cfg = PrepConfig {
                target: target.into(),
                target_height_mm: height_mm,
                target_width_mm: width_mm,
                ..PrepConfig::default()
            };
            let report = diagnose(&scene, &cfg);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_diagnostics(&scene.name, &input, &report);
            }
        }
        Command::Optimize {
            input,
            output,
            preset,
            target,
            height_mm,
            width_mm,
            no_auto_up,
            swap_yz,
            yaw_quarters,
            quad_angle,
            planar_iters,
            decimate_ratio,
            max_faces,
            remove_skirt,
            pack_atlas,
            atlas_max_px,
            max_tex,
            vivid,
            no_tonemap,
            preflight,
            preflight_bin,
            report,
            json,
        } => {
            let mut cfg = PrepPreset::from(preset).to_config();
            if let Some(t) = target {
                cfg.target = t.into();
            }
            if height_mm.is_some() {
                cfg.target_height_mm = height_mm;
            }
            if width_mm.is_some() {
                cfg.target_width_mm = width_mm;
            }
            if no_auto_up {
                cfg.auto_up = false;
            }
            if swap_yz {
                cfg.force_swap_yz = true;
            }
            cfg.yaw_quarters = yaw_quarters;
            if let Some(a) = quad_angle {
                cfg.recover_quads_deg = a;
            }
            if let Some(iters) = planar_iters {
                cfg.make_planar_iters = iters;
            }
            if let Some(dr) = decimate_ratio {
                cfg.decimate_ratio = dr;
            }
            if max_faces.is_some() {
                cfg.target_max_faces = max_faces;
            }
            if let Some(rs) = remove_skirt {
                cfg.remove_ground_skirt = rs;
            }
            if pack_atlas {
                cfg.pack_atlas = true;
            }
            if let Some(apx) = atlas_max_px {
                cfg.atlas_max_px = apx;
            }
            if let Some(mt) = max_tex {
                cfg.max_texture_px = mt;
            }
            if vivid {
                cfg.cardstock_brightness = 1.09;
                cfg.cardstock_saturation = 1.22;
                cfg.cardstock_contrast = 1.06;
            }
            if no_tonemap {
                cfg.cardstock_brightness = 1.0;
                cfg.cardstock_saturation = 1.0;
                cfg.cardstock_contrast = 1.0;
            }

            let mut scene = load_scene_with_bridge(&input, &bridge)
                .with_context(|| format!("failed to load {}", input.display()))?;
            let opt_report = optimize(&mut scene, &cfg);
            export_by_extension(&scene, &output)?;

            if let Some(report_path) = report {
                if let Some(p) = report_path.parent()
                    && !p.as_os_str().is_empty()
                {
                    fs::create_dir_all(p)?;
                }
                fs::write(&report_path, serde_json::to_string_pretty(&opt_report)?)?;
            }

            if json {
                println!("{}", serde_json::to_string_pretty(&opt_report)?);
            } else {
                print_optimization_report(&input, &output, &opt_report);
            }

            if preflight {
                let pf = run_preflight(cfg.target, &output, preflight_bin.as_deref());
                let tag = if !pf.available {
                    "SKIP"
                } else if pf.ok {
                    "OK"
                } else {
                    "FAIL"
                };
                println!("Pre-flight [{tag}] ({}): {}", pf.tool, pf.summary);
                if pf.available && !pf.ok {
                    bail!("pre-flight check via {} failed", pf.tool);
                }
            }
        }
        Command::Convert { input, output } => {
            let scene = load_scene_with_bridge(&input, &bridge)
                .with_context(|| format!("failed to load {}", input.display()))?;
            export_by_extension(&scene, &output)?;
            println!(
                "Converted {} -> {} ({} verts, {} faces, {} tris, {} quads, {} textures)",
                input.display(),
                output.display(),
                scene.vertices.len(),
                scene.faces.len(),
                scene.faces.iter().filter(|f| f.is_tri()).count(),
                scene.faces.iter().filter(|f| f.is_quad()).count(),
                scene.textures.len()
            );
        }
        Command::Batch {
            input_dir,
            output_dir,
            preset,
            height_mm,
            vivid,
            report_dir,
        } => {
            fs::create_dir_all(&output_dir)?;
            if let Some(rd) = &report_dir {
                fs::create_dir_all(rd)?;
            }
            let prep_preset = PrepPreset::from(preset);
            let mut processed = 0usize;
            for entry in fs::read_dir(&input_dir)? {
                let entry = entry?;
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .map_or_default(str::to_ascii_lowercase);
                if !matches!(ext.as_str(), "obj" | "glb" | "gltf" | "stl" | "zip")
                    && !is_blender_format(&path)
                {
                    continue;
                }
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model");
                let mut cfg = prep_preset.to_config();
                cfg.target_height_mm = height_mm;
                if vivid {
                    cfg.cardstock_brightness = 1.09;
                    cfg.cardstock_saturation = 1.22;
                    cfg.cardstock_contrast = 1.06;
                }

                let mut scene = load_scene_with_bridge(&path, &bridge)
                    .with_context(|| format!("failed to load {}", path.display()))?;
                let opt_report = optimize(&mut scene, &cfg);

                let out_path = match cfg.target {
                    TargetApp::Foldcraft => output_dir.join(stem).join(format!("{stem}.obj")),
                    TargetApp::Popcraft => output_dir.join(format!("{stem}.glb")),
                };
                export_by_extension(&scene, &out_path)?;

                if let Some(rd) = &report_dir {
                    fs::write(
                        rd.join(format!("{stem}.report.json")),
                        serde_json::to_string_pretty(&opt_report)?,
                    )?;
                }
                println!(
                    "[OK] {} -> {} (score {} -> {}, tris {} -> {}, quads {} -> {})",
                    path.display(),
                    out_path.display(),
                    opt_report.before.score,
                    opt_report.after.score,
                    opt_report.before.tri_count,
                    opt_report.after.tri_count,
                    opt_report.before.quad_count,
                    opt_report.after.quad_count,
                );
                processed += 1;
            }
            println!("Batch completed: {processed} model(s) processed.");
        }
        Command::Watch {
            config,
            inbox,
            output_dir,
            preset,
            height_mm,
            vivid,
            no_report,
            debounce_ms,
            once,
        } => {
            let watch_cfg = if let Some(cfg_path) = config {
                load_watch_config(&cfg_path)?
            } else {
                let Some(inbox_path) = inbox else {
                    bail!("either --config <watch.toml> or --inbox <dir> --output-dir <dir> is required");
                };
                let Some(out_path) = output_dir else {
                    bail!("--output-dir <dir> is required when using --inbox");
                };
                WatchConfig {
                    debounce_ms,
                    rules: vec![WatchRule {
                        name: None,
                        inbox: inbox_path,
                        output: out_path,
                        preset: preset.into(),
                        height_mm,
                        vivid,
                        write_report: !no_report,
                        processed_dir: None,
                        failed_dir: None,
                    }],
                }
            };

            if once {
                let summary = run_once(&watch_cfg, &bridge)?;
                println!(
                    "Watch pass completed: {} processed, {} failed.",
                    summary.processed, summary.failed
                );
            } else {
                run_watch_loop(&watch_cfg, &bridge)?;
            }
        }
        Command::Doctor => {
            run_doctor(bridge.executable.as_deref());
        }
    }
    Ok(())
}

fn run_doctor(explicit_blender: Option<&Path>) {
    println!("=== CraftPrep Doctor ===");
    println!("Native formats:  .obj (+ .mtl), .glb, .gltf, .stl (ASCII/Bin), .zip");
    println!("Image codecs:    PNG, JPEG, WebP, BMP, TGA, TIFF -> RGBA8 PNG");
    println!(
        "Bridge formats:  {}",
        BLENDER_EXTENSIONS
            .iter()
            .map(|e| format!(".{e}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    match find_blender(explicit_blender) {
        Some(path) => {
            let ver = blender_version(&path).unwrap_or_else(|| "version unknown".to_string());
            println!("Blender bridge:  [OK] {} ({ver})", path.display());
        }
        None => {
            println!("Blender bridge:  [MISSING] optional — install Blender or set CRAFTPREP_BLENDER");
        }
    }
    for (label, candidates) in [
        ("foldcraft-cli", &["foldcraft", "foldcraft-cli"][..]),
        ("popcraft-cli", &["popcraft-cli", "popcraft"][..]),
    ] {
        match candidates.iter().find_map(|c| find_on_path(c)) {
            Some(path) => println!("{label:<16} [OK] {}", path.display()),
            None => println!("{label:<16} [OPTIONAL] not found on PATH"),
        }
    }
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let exe_names: Vec<String> = if cfg!(windows) {
        vec![format!("{name}.exe"), name.to_string()]
    } else {
        vec![name.to_string()]
    };
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        for exe in &exe_names {
            let candidate = dir.join(exe);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn export_by_extension(scene: &craftprep_core::RawScene, output: &Path) -> Result<()> {
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);
    match ext.as_str() {
        "obj" => export_obj_mtl_png(scene, output)?,
        "glb" => export_glb(scene, output)?,
        "zip" => export_zip_obj_mtl_png(scene, output)?,
        other => bail!("unsupported output extension '.{other}' (expected .obj, .glb, or .zip)"),
    }
    Ok(())
}

fn print_diagnostics(name: &str, path: &Path, r: &DiagnosticsReport) {
    println!("=== CraftPrep Inspect: {name} ===");
    println!("File:         {}", path.display());
    println!("Score:        {}/100", r.score);
    println!(
        "Geometry:     {} verts | {} faces ({} tris, {} quads, {} n-gons)",
        r.vertex_count, r.face_count, r.tri_count, r.quad_count, r.ngon_count
    );
    println!(
        "Structure:    {} component(s) | {} material(s) | {} texture(s)",
        r.component_count, r.material_count, r.texture_count
    );
    println!(
        "Bounds:       {:.3} x {:.3} x {:.3}  (Z-up detected: {})",
        r.size[0], r.size[1], r.size[2], if r.detected_z_up { "YES" } else { "no" }
    );
    println!(
        "Topology:     {} non-manifold | {} boundary | {} duplicate | {} degenerate | {} sliver",
        r.non_manifold_edges,
        r.boundary_edges,
        r.duplicate_faces,
        r.degenerate_faces,
        r.sliver_triangles
    );
    println!(
        "Paper Checks: {} non-planar quads (max twist {:.1} deg) | ground-skirt {:.0}%",
        r.non_planar_quads,
        r.max_quad_twist_deg,
        r.ground_skirt_ratio * 100.0
    );
    if let (Some(dmin), Some(dmax)) = (r.effective_dpi_min, r.effective_dpi_max) {
        println!("Texture DPI:  {dmin:.0} .. {dmax:.0} DPI");
    }
    if r.data_map_textures > 0 || r.non_png_textures > 0 {
        println!(
            "Textures:     {} PBR data map(s) | {} non-PNG image(s)",
            r.data_map_textures, r.non_png_textures
        );
    }
    if r.issues.is_empty() {
        println!("Issues:       none");
    } else {
        println!("Issues:");
        for issue in &r.issues {
            let tag = match issue.severity {
                IssueSeverity::Error => "ERR ",
                IssueSeverity::Warning => "WARN",
                IssueSeverity::Info => "INFO",
            };
            println!("  [{tag}] ({}) {}", issue.code, issue.message);
        }
    }
}

fn print_optimization_report(input: &Path, output: &Path, r: &OptimizationReport) {
    println!(
        "=== CraftPrep Optimize ({} / {}) ===",
        r.target.as_str(),
        r.preset.as_str()
    );
    println!("Input:  {}", input.display());
    println!("Output: {}", output.display());
    println!("Score:  {} -> {} / 100", r.before.score, r.after.score);
    println!(
        "Faces:  {} -> {} (tris {} -> {}, quads {} -> {}, n-gons {} -> {})",
        r.before.face_count,
        r.after.face_count,
        r.before.tri_count,
        r.after.tri_count,
        r.before.quad_count,
        r.after.quad_count,
        r.before.ngon_count,
        r.after.ngon_count
    );
    println!(
        "Verts:  {} -> {} | Non-manifold: {} -> {} | Non-planar quads: {} -> {}",
        r.before.vertex_count,
        r.after.vertex_count,
        r.before.non_manifold_edges,
        r.after.non_manifold_edges,
        r.before.non_planar_quads,
        r.after.non_planar_quads
    );
    if !r.steps_applied.is_empty() {
        println!("Steps:");
        for s in &r.steps_applied {
            println!("  - {s}");
        }
    }
    if !r.warnings.is_empty() {
        println!("Warnings:");
        for w in &r.warnings {
            println!("  ! {w}");
        }
    }
}
