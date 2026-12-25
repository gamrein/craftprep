//! Optional live pre-flight verification by invoking `foldcraft-cli` or `popcraft-cli`
//! on exported `.obj` / `.glb` files when those binaries are available on the system.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use craftprep_core::TargetApp;

/// Result of a dry-run probe against `foldcraft-cli` or `popcraft-cli`.
#[derive(Debug, Clone)]
pub struct PreflightResult {
    pub tool: &'static str,
    pub available: bool,
    pub ok: bool,
    pub summary: String,
}

/// Runs a fast pre-flight probe on `exported_path` using the target app's CLI if available.
pub fn run_preflight(
    target: TargetApp,
    exported_path: &Path,
    explicit_bin: Option<&Path>,
) -> PreflightResult {
    let names: &[&str] = match target {
        TargetApp::Foldcraft => &["foldcraft", "foldcraft-cli"],
        TargetApp::Popcraft => &["popcraft-cli", "popcraft"],
    };
    let tool = match target {
        TargetApp::Foldcraft => "foldcraft",
        TargetApp::Popcraft => "popcraft-cli",
    };

    let Some(bin) = find_cli_binary(names, explicit_bin) else {
        return PreflightResult {
            tool,
            available: false,
            ok: true,
            summary: format!("{tool} not found on PATH (skipped)"),
        };
    };

    match target {
        TargetApp::Foldcraft => run_foldcraft_probe(&bin, exported_path),
        TargetApp::Popcraft => run_popcraft_probe(&bin, exported_path),
    }
}

fn find_cli_binary(names: &[&str], explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit
        && p.is_file()
    {
        return Some(p.to_path_buf());
    }
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        for name in names {
            let exe_names: Vec<String> = if cfg!(windows) {
                vec![format!("{name}.exe"), (*name).to_string()]
            } else {
                vec![(*name).to_string()]
            };
            for exe in &exe_names {
                let candidate = dir.join(exe);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn run_foldcraft_probe(bin: &Path, obj_path: &Path) -> PreflightResult {
    let output = Command::new(bin).arg("inspect").arg(obj_path).output();
    match output {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            let err = String::from_utf8_lossy(&out.stderr);
            let summary = if out.status.success() {
                let key_lines: Vec<&str> = text
                    .lines()
                    .filter(|l| {
                        l.starts_with("Auto-Unfold:")
                            || l.starts_with("Edges:")
                            || l.starts_with("Materials:")
                    })
                    .map(str::trim)
                    .collect();
                if key_lines.is_empty() {
                    text.trim().to_string()
                } else {
                    key_lines.join(" | ")
                }
            } else {
                err.trim().to_string()
            };
            PreflightResult {
                tool: "foldcraft-cli",
                available: true,
                ok: out.status.success(),
                summary,
            }
        }
        Err(e) => PreflightResult {
            tool: "foldcraft-cli",
            available: true,
            ok: false,
            summary: format!("failed to execute: {e}"),
        },
    }
}

fn run_popcraft_probe(bin: &Path, model_path: &Path) -> PreflightResult {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = env::temp_dir().join(format!("craftprep_preflight_{}_{stamp}", std::process::id()));
    let output = Command::new(bin)
        .arg("import")
        .arg(model_path)
        .arg(&tmp_dir)
        .arg("--mode")
        .arg("auto")
        .output();
    let _ = fs::remove_dir_all(&tmp_dir);

    match output {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            let err = String::from_utf8_lossy(&out.stderr);
            let summary = if out.status.success() {
                text.lines()
                    .find(|l| l.starts_with("Modus:") || l.contains("Validierung:"))
                    .map_or_else(|| text.trim().to_string(), |s| s.trim().to_string())
            } else {
                err.trim().to_string()
            };
            PreflightResult {
                tool: "popcraft-cli",
                available: true,
                ok: out.status.success(),
                summary,
            }
        }
        Err(e) => PreflightResult {
            tool: "popcraft-cli",
            available: true,
            ok: false,
            summary: format!("failed to execute: {e}"),
        },
    }
}
