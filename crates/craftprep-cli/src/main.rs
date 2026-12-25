//! CraftPrep headless CLI: inspect, optimize, convert, and batch-prepare 3D meshes
//! for FoldCraft (`.obj`+`.mtl`+PNG with real quads & `o` components) and PopCraft (`.glb` Y-up PNG).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use craftprep_core::{DiagnosticsReport, IssueSeverity, OptimizationReport, PrepConfig, PrepPreset, TargetApp};
use craftprep_io::{gltf::export_glb, load_scene, obj::{export_obj_mtl_png, export_zip_obj_mtl_png}};
use craftprep_ops::{diagnose, optimize};

#[derive(Debug, Parser)]
#[command(
    name = "craftprep",
    version,
    about = "Mesh preparation, repair, quad-recovery, and texture optimization for FoldCraft & PopCraft"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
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
    /// Inspect a 3D mesh (.obj, .glb, .gltf, .stl, .zip) and print its paper-readiness report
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
        #[arg(long)]
        remove_skirt: Option<bool>,
        #[arg(long)]
        max_tex: Option<u32>,
        #[arg(long)]
        vivid: bool,
        #[arg(long)]
        no_tonemap: bool,
        #[arg(long)]
        report: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Convert a 3D model cleanly between formats (e.g. JPEG-GLB -> PNG OBJ+MTL, ZIP -> GLB)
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            input,
            target,
            height_mm,
            width_mm,
            json,
        } => {
            let scene = load_scene(&input)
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
            remove_skirt,
            max_tex,
            vivid,
            no_tonemap,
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
            if let Some(rs) = remove_skirt {
                cfg.remove_ground_skirt = rs;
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

            let mut scene = load_scene(&input)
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
        }
        Command::Convert { input, output } => {
            let scene = load_scene(&input)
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
                if !matches!(ext.as_str(), "obj" | "glb" | "gltf" | "stl" | "zip") {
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

                let mut scene = load_scene(&path)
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
    }
    Ok(())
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
