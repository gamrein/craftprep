//! Event-driven watch-folder processor for AI-3D generators (Meshy, Tripo, Rodin, Polycam, etc.)
//! and automated asset drops.
//!
//! Safety guarantees:
//! - Ignores partial browser downloads (`.part`, `.crdownload`, `.tmp`, `.download`, dotfiles).
//! - Waits until each file's size stabilizes over `debounce_ms` before processing.
//! - **Never deletes original files**: moves successes to `<inbox>/processed/` and failures
//!   to `<inbox>/failed/` alongside a `<stem>.error.log`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use craftprep_core::{PrepPreset, TargetApp};
use craftprep_io::blender::{BlenderBridgeConfig, is_blender_format, load_scene_with_bridge};
use craftprep_io::{gltf::export_glb, obj::export_obj_mtl_png};
use craftprep_ops::optimize;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};

const NATIVE_EXTS: &[&str] = &["obj", "glb", "gltf", "stl", "zip"];
const IGNORED_EXTS: &[&str] = &["part", "crdownload", "tmp", "download", "partial", "log", "json"];

/// Multi-folder watch configuration loaded from TOML.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchConfig {
    #[serde(default = "default_debounce_ms")]
    pub debounce_ms: u64,
    pub rules: Vec<WatchRule>,
}

/// Single watch-folder rule mapping an `inbox` directory to an `output` directory and preset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchRule {
    pub name: Option<String>,
    pub inbox: PathBuf,
    pub output: PathBuf,
    pub preset: PrepPreset,
    #[serde(default)]
    pub height_mm: Option<f64>,
    #[serde(default)]
    pub vivid: bool,
    #[serde(default = "default_write_report")]
    pub write_report: bool,
    #[serde(default)]
    pub processed_dir: Option<PathBuf>,
    #[serde(default)]
    pub failed_dir: Option<PathBuf>,
}

const fn default_debounce_ms() -> u64 {
    1200
}

const fn default_write_report() -> bool {
    true
}

/// Summary returned by a single pass over all watch rules (e.g. `--once` mode or unit tests).
#[derive(Debug, Clone, Default)]
pub struct WatchPassSummary {
    pub processed: usize,
    pub failed: usize,
}

impl WatchRule {
    fn resolved_processed_dir(&self) -> PathBuf {
        self.processed_dir
            .clone()
            .unwrap_or_else(|| self.inbox.join("processed"))
    }

    fn resolved_failed_dir(&self) -> PathBuf {
        self.failed_dir
            .clone()
            .unwrap_or_else(|| self.inbox.join("failed"))
    }

    fn ensure_dirs(&self) -> Result<()> {
        fs::create_dir_all(&self.inbox)
            .with_context(|| format!("failed to create inbox {}", self.inbox.display()))?;
        fs::create_dir_all(&self.output)
            .with_context(|| format!("failed to create output {}", self.output.display()))?;
        fs::create_dir_all(self.resolved_processed_dir())?;
        fs::create_dir_all(self.resolved_failed_dir())?;
        Ok(())
    }
}

/// Loads a [`WatchConfig`] from a TOML file.
pub fn load_watch_config(path: &Path) -> Result<WatchConfig> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read watch config {}", path.display()))?;
    let mut cfg: WatchConfig = toml::from_str(&text)
        .with_context(|| format!("invalid TOML in watch config {}", path.display()))?;
    anyhow::ensure!(!cfg.rules.is_empty(), "watch config must define at least one [[rules]] entry");
    for rule in &mut cfg.rules {
        rule.inbox = expand_tilde(&rule.inbox);
        rule.output = expand_tilde(&rule.output);
        rule.processed_dir = rule.processed_dir.as_deref().map(expand_tilde);
        rule.failed_dir = rule.failed_dir.as_deref().map(expand_tilde);
    }
    Ok(cfg)
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if let Some(rest) = s.strip_prefix("~/")
        && let Ok(home) = std::env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    path.to_path_buf()
}

/// Returns `true` if `path` is a top-level candidate model file for watching.
pub fn is_supported_watch_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    if fname.starts_with('.') {
        return false;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);
    if IGNORED_EXTS.contains(&ext.as_str()) {
        return false;
    }
    NATIVE_EXTS.contains(&ext.as_str()) || is_blender_format(path)
}

/// Processes all currently present files in every configured rule's inbox once and exits.
pub fn run_once(cfg: &WatchConfig, bridge: &BlenderBridgeConfig) -> Result<WatchPassSummary> {
    let mut summary = WatchPassSummary::default();
    for rule in &cfg.rules {
        rule.ensure_dirs()?;
        let entries: Vec<PathBuf> = fs::read_dir(&rule.inbox)?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| is_supported_watch_file(p))
            .collect();
        for path in entries {
            if process_single_file(&path, rule, bridge) {
                summary.processed += 1;
            } else {
                summary.failed += 1;
            }
        }
    }
    Ok(summary)
}

/// Starts the continuous event-driven watch loop using `notify` until interrupted (`Ctrl+C`).
pub fn run_watch_loop(cfg: &WatchConfig, bridge: &BlenderBridgeConfig) -> Result<()> {
    for rule in &cfg.rules {
        rule.ensure_dirs()?;
        let label = rule.name.as_deref().unwrap_or(rule.preset.as_str());
        println!(
            "[WATCH] [{label}] {} -> {} (preset: {})",
            rule.inbox.display(),
            rule.output.display(),
            rule.preset.as_str()
        );
    }

    // First sweep: handle files that were already sitting in the inbox before startup.
    let initial = run_once(cfg, bridge)?;
    if initial.processed > 0 || initial.failed > 0 {
        println!(
            "[WATCH] Initial sweep: {} processed, {} failed.",
            initial.processed, initial.failed
        );
    }

    let (tx, rx) = mpsc::channel::<notify::Result<Event>>();
    let mut watcher: RecommendedWatcher = notify::recommended_watcher(move |res| {
        let _ = tx.send(res);
    })
    .context("failed to initialize filesystem watcher")?;

    for rule in &cfg.rules {
        watcher
            .watch(&rule.inbox, RecursiveMode::NonRecursive)
            .with_context(|| format!("failed to watch {}", rule.inbox.display()))?;
    }

    let debounce = Duration::from_millis(cfg.debounce_ms.max(100));
    let mut pending: HashMap<PathBuf, (usize, u64, Instant)> = HashMap::new();

    println!("[WATCH] Listening for new 3D assets (Ctrl+C to stop)...");

    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Ok(event)) => {
                if matches!(
                    event.kind,
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Any
                ) {
                    for path in event.paths {
                        if !is_supported_watch_file(&path) {
                            continue;
                        }
                        if let Some(rule_idx) = find_rule_for_path(&path, &cfg.rules) {
                            let size = fs::metadata(&path).map_or(0, |m| m.len());
                            pending.insert(path, (rule_idx, size, Instant::now()));
                        }
                    }
                }
            }
            Ok(Err(err)) => {
                eprintln!("[WATCH] Filesystem watcher error: {err}");
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        // Check debounced files for size stability before running optimization.
        let now = Instant::now();
        let ready: Vec<(PathBuf, usize)> = pending
            .iter()
            .filter_map(|(path, (rule_idx, prev_size, last_seen))| {
                if now.duration_since(*last_seen) < debounce {
                    return None;
                }
                let cur_size = fs::metadata(path).map_or(0, |m| m.len());
                if cur_size == 0 || cur_size != *prev_size {
                    return None;
                }
                Some((path.clone(), *rule_idx))
            })
            .collect();

        // Refresh timestamps for files whose size is still changing (active download).
        for (path, entry) in &mut pending {
            if let Ok(meta) = fs::metadata(path)
                && meta.len() != entry.1
            {
                entry.1 = meta.len();
                entry.2 = now;
            }
        }

        for (path, rule_idx) in ready {
            pending.remove(&path);
            if path.is_file() {
                let _ = process_single_file(&path, &cfg.rules[rule_idx], bridge);
            }
        }

        thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

fn find_rule_for_path(path: &Path, rules: &[WatchRule]) -> Option<usize> {
    let parent = path.parent()?;
    let canon_parent = fs::canonicalize(parent).ok();
    rules.iter().position(|r| {
        if r.inbox == parent {
            return true;
        }
        if let (Some(cp), Ok(cr)) = (&canon_parent, fs::canonicalize(&r.inbox)) {
            return cp == &cr;
        }
        false
    })
}

fn process_single_file(path: &Path, rule: &WatchRule, bridge: &BlenderBridgeConfig) -> bool {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");

    let mut cfg = rule.preset.to_config();
    cfg.target_height_mm = rule.height_mm;
    if rule.vivid {
        cfg.cardstock_brightness = 1.09;
        cfg.cardstock_saturation = 1.22;
        cfg.cardstock_contrast = 1.06;
    }

    let result: Result<(PathBuf, String)> = (|| {
        let mut scene = load_scene_with_bridge(path, bridge)
            .with_context(|| format!("failed to load {}", path.display()))?;
        let report = optimize(&mut scene, &cfg);

        let out_path = match cfg.target {
            TargetApp::Foldcraft => rule.output.join(stem).join(format!("{stem}.obj")),
            TargetApp::Popcraft => rule.output.join(format!("{stem}.glb")),
        };

        match cfg.target {
            TargetApp::Foldcraft => export_obj_mtl_png(&scene, &out_path)?,
            TargetApp::Popcraft => export_glb(&scene, &out_path)?,
        }

        if rule.write_report {
            let report_path = match cfg.target {
                TargetApp::Foldcraft => rule.output.join(stem).join(format!("{stem}.report.json")),
                TargetApp::Popcraft => rule.output.join(format!("{stem}.report.json")),
            };
            fs::write(&report_path, serde_json::to_string_pretty(&report)?)?;
        }

        let summary = format!(
            "score {} -> {}, faces {} -> {} (tris {}, quads {})",
            report.before.score,
            report.after.score,
            report.before.face_count,
            report.after.face_count,
            report.after.tri_count,
            report.after.quad_count
        );
        Ok((out_path, summary))
    })();

    match result {
        Ok((out_path, summary)) => {
            let dest = unique_dest_path(&rule.resolved_processed_dir(), path);
            if let Err(err) = move_file_safe(path, &dest) {
                eprintln!(
                    "[WATCH] Processed {} -> {}, but failed to move original to {}: {err}",
                    path.display(),
                    out_path.display(),
                    dest.display()
                );
            } else {
                println!(
                    "[OK] {} -> {} ({summary}) [archived: {}]",
                    path.display(),
                    out_path.display(),
                    dest.display()
                );
            }
            true
        }
        Err(err) => {
            let fail_dir = rule.resolved_failed_dir();
            let dest = unique_dest_path(&fail_dir, path);
            let _ = move_file_safe(path, &dest);
            let log_path = dest.with_extension("error.log");
            let _ = fs::write(&log_path, format!("{err:#}\n"));
            eprintln!(
                "[ERR] {} failed: {err:#} [moved to {}]",
                path.display(),
                dest.display()
            );
            false
        }
    }
}

fn unique_dest_path(dir: &Path, src: &Path) -> PathBuf {
    let fname = src.file_name().unwrap_or_default();
    let candidate = dir.join(fname);
    if !candidate.exists() {
        return candidate;
    }
    let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("file");
    let ext = src.extension().and_then(|s| s.to_str()).unwrap_or("");
    for i in 1..10_000 {
        let name = if ext.is_empty() {
            format!("{stem}_{i}")
        } else {
            format!("{stem}_{i}.{ext}")
        };
        let next = dir.join(name);
        if !next.exists() {
            return next;
        }
    }
    candidate
}

fn move_file_safe(src: &Path, dest: &Path) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if fs::rename(src, dest).is_ok() {
        return Ok(());
    }
    // Cross-device fallback (copy then remove original).
    fs::copy(src, dest)?;
    fs::remove_file(src)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_filter_ignores_partial_downloads() {
        let dir = std::env::temp_dir().join(format!("cp_watch_filter_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let obj = dir.join("model.obj");
        let part = dir.join("model.glb.crdownload");
        let dot = dir.join(".hidden.glb");
        let blend = dir.join("castle.blend");
        for f in [&obj, &part, &dot, &blend] {
            fs::write(f, b"data").unwrap();
        }
        assert!(is_supported_watch_file(&obj));
        assert!(is_supported_watch_file(&blend));
        assert!(!is_supported_watch_file(&part));
        assert!(!is_supported_watch_file(&dot));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_toml_watch_config() {
        let toml_text = r#"
debounce_ms = 800

[[rules]]
name = "AI-PopCraft"
inbox = "/tmp/inbox/popcraft"
output = "/tmp/out/popcraft"
preset = "ai-cleanup"
height_mm = 110.0
vivid = true

[[rules]]
name = "FoldCraft-Arch"
inbox = "/tmp/inbox/foldcraft"
output = "/tmp/out/foldcraft"
preset = "foldcraft-arch"
"#;
        let cfg: WatchConfig = toml::from_str(toml_text).unwrap();
        assert_eq!(cfg.debounce_ms, 800);
        assert_eq!(cfg.rules.len(), 2);
        assert_eq!(cfg.rules[0].preset, PrepPreset::AiCleanup);
        assert_eq!(cfg.rules[1].preset, PrepPreset::FoldcraftArch);
    }

    #[test]
    fn run_once_processes_valid_obj_and_archives_original() {
        let base = std::env::temp_dir().join(format!("cp_watch_once_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let inbox = base.join("inbox");
        let output = base.join("out");
        fs::create_dir_all(&inbox).unwrap();

        let sample_obj = "\
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3
f 1 3 4
";
        let in_file = inbox.join("square.obj");
        fs::write(&in_file, sample_obj).unwrap();
        let bad_file = inbox.join("broken.obj");
        fs::write(&bad_file, "not valid obj").unwrap();

        let cfg = WatchConfig {
            debounce_ms: 100,
            rules: vec![WatchRule {
                name: Some("test".to_string()),
                inbox: inbox.clone(),
                output: output.clone(),
                preset: PrepPreset::FoldcraftArch,
                height_mm: Some(50.0),
                vivid: false,
                write_report: true,
                processed_dir: None,
                failed_dir: None,
            }],
        };

        let summary = run_once(&cfg, &BlenderBridgeConfig::default()).unwrap();
        assert_eq!(summary.processed, 1);
        assert_eq!(summary.failed, 1);
        assert!(output.join("square").join("square.obj").is_file());
        assert!(output.join("square").join("square.report.json").is_file());
        assert!(inbox.join("processed").join("square.obj").is_file());
        assert!(inbox.join("failed").join("broken.obj").is_file());
        assert!(inbox.join("failed").join("broken.error.log").is_file());

        let _ = fs::remove_dir_all(&base);
    }
}
