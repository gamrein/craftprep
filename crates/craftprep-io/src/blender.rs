//! Optional headless Blender bridge for converting `.blend`, `.fbx`, `.dae`, `.abc`,
//! and `.usd`/`.usda`/`.usdc` files into CraftPrep-readable `.obj`+`.mtl`+PNG bundles
//! (preserving real quads, named components, and optionally baking procedural materials / AO).
//!
//! When Blender is not installed, all native formats (`.obj`, `.glb`, `.gltf`, `.stl`, `.zip`)
//! continue working without any dependency on Blender.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use craftprep_core::RawScene;

use crate::{IoError, load_scene};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// File extensions that require the optional headless Blender bridge.
pub const BLENDER_EXTENSIONS: &[&str] = &["blend", "fbx", "dae", "abc", "usd", "usda", "usdc"];

/// Configuration for invoking headless Blender.
#[derive(Debug, Clone)]
pub struct BlenderBridgeConfig {
    /// Explicit path to the `blender` executable (overrides `CRAFTPREP_BLENDER` and `PATH`).
    pub executable: Option<PathBuf>,
    /// Angle limit (degrees) for Blender Planar Decimate (`0` disables).
    pub planar_angle_deg: f64,
    /// Optional Collapse Decimate ratio (`1.0` disables).
    pub collapse_ratio: f64,
    /// Iterations for `face_make_planar` (`0` disables).
    pub planar_iterations: u32,
    /// Vertex merge distance in Blender units (`0` disables).
    pub merge_distance: f64,
    /// Bake procedural / non-image materials to PNG albedo maps if Blender supports it.
    pub bake_procedural: bool,
    /// Blend subtle ambient occlusion into baked albedo textures.
    pub bake_ao: bool,
    /// Texture resolution used when baking procedural materials or AO.
    pub bake_size: u32,
}

impl Default for BlenderBridgeConfig {
    fn default() -> Self {
        Self {
            executable: None,
            planar_angle_deg: 0.0, // let CraftPrep handle quad recovery by default
            collapse_ratio: 1.0,
            planar_iterations: 0,
            merge_distance: 1e-4,
            bake_procedural: false,
            bake_ao: false,
            bake_size: 1024,
        }
    }
}

/// Returns `true` if `path` has a file extension handled via the headless Blender bridge.
pub fn is_blender_format(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| BLENDER_EXTENSIONS.iter().any(|&b| ext.eq_ignore_ascii_case(b)))
}

/// Searches for a Blender executable (`explicit` -> `CRAFTPREP_BLENDER` -> `PATH` -> common install paths).
pub fn find_blender(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit
        && path.is_file()
    {
        return Some(path.to_path_buf());
    }
    if let Ok(env_path) = env::var("CRAFTPREP_BLENDER") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    // Check PATH via `which`-style scan.
    let bin_names: &[&str] = if cfg!(windows) {
        &["blender.exe", "blender"]
    } else {
        &["blender"]
    };
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            for bin in bin_names {
                let candidate = dir.join(bin);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    // Common OS-specific install locations.
    let fallbacks: &[&str] = if cfg!(target_os = "macos") {
        &["/Applications/Blender.app/Contents/MacOS/Blender"]
    } else if cfg!(windows) {
        &[
            r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 3.6\blender.exe",
        ]
    } else {
        &["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"]
    };

    for f in fallbacks {
        let p = PathBuf::from(f);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Returns the version banner of the given Blender executable, if callable.
pub fn blender_version(blender_exe: &Path) -> Option<String> {
    let output = Command::new(blender_exe).arg("--version").output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines().next().map(|s| s.trim().to_string())
}

/// Loads any supported file, transparently invoking headless Blender for `.blend`/`.fbx`/`.dae`/etc.
pub fn load_scene_with_bridge(
    path: &Path,
    bridge: &BlenderBridgeConfig,
) -> Result<RawScene, IoError> {
    if is_blender_format(path) {
        load_via_blender(path, bridge)
    } else {
        load_scene(path)
    }
}

/// Converts `input` via headless Blender into a temporary quad-preserving `.obj`+`.mtl`+PNG
/// bundle and loads it into a [`RawScene`].
pub fn load_via_blender(input: &Path, bridge: &BlenderBridgeConfig) -> Result<RawScene, IoError> {
    let Some(blender_exe) = find_blender(bridge.executable.as_deref()) else {
        let ext = input
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("blend");
        return Err(IoError::Parse {
            format: "BLENDER",
            message: format!(
                "'.{ext}' requires Blender, but no Blender executable was found. \
                 Install Blender (3.x/4.x), add it to PATH, or set CRAFTPREP_BLENDER / --blender-bin."
            ),
        });
    };

    let tmp_dir = TempDirGuard::new("craftprep_blender")?;
    let script_path = tmp_dir.path.join("bridge_export.py");
    let obj_path = tmp_dir.path.join("bridge_out.obj");

    fs::write(&script_path, EMBEDDED_BRIDGE_SCRIPT)?;

    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    let mut cmd = Command::new(&blender_exe);
    cmd.arg("--background");
    if ext == "blend" {
        cmd.arg(input);
    } else {
        cmd.arg("--factory-startup");
    }
    cmd.arg("--python")
        .arg(&script_path)
        .arg("--python-exit-code")
        .arg("1")
        .arg("--")
        .arg("--output")
        .arg(&obj_path)
        .arg("--angle")
        .arg(format!("{}", bridge.planar_angle_deg))
        .arg("--ratio")
        .arg(format!("{}", bridge.collapse_ratio))
        .arg("--planar-iters")
        .arg(format!("{}", bridge.planar_iterations))
        .arg("--merge")
        .arg(format!("{}", bridge.merge_distance))
        .arg("--bake-size")
        .arg(format!("{}", bridge.bake_size));

    if ext != "blend" {
        cmd.arg("--import").arg(input);
    }
    if bridge.bake_procedural {
        cmd.arg("--bake-procedural");
    }
    if bridge.bake_ao {
        cmd.arg("--bake-ao");
    }

    let output = cmd.output().map_err(|e| IoError::Parse {
        format: "BLENDER",
        message: format!("failed to launch '{}': {e}", blender_exe.display()),
    })?;

    if !output.status.success() || !obj_path.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let tail = if stderr.trim().is_empty() {
            stdout.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
        } else {
            stderr.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
        };
        return Err(IoError::Parse {
            format: "BLENDER",
            message: format!(
                "Blender bridge failed (exit {:?}):\n{tail}",
                output.status.code()
            ),
        });
    }

    let mut scene = load_scene(&obj_path)?;
    if let Some(stem) = input.file_stem().and_then(|s| s.to_str()) {
        scene.name = stem.to_string();
    }
    Ok(scene)
}

/// Embedded Python bridge script so `craftprep` works as a standalone binary even when moved.
/// Matches `tools/blender/bridge_export.py`.
const EMBEDDED_BRIDGE_SCRIPT: &str = include_str!("../../../tools/blender/bridge_export.py");

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, IoError> {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = env::temp_dir().join(format!("{prefix}_{}_{nanos}_{seq}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_blender_extensions() {
        assert!(is_blender_format(Path::new("castle.blend")));
        assert!(is_blender_format(Path::new("model.FBX")));
        assert!(is_blender_format(Path::new("scene.dae")));
        assert!(is_blender_format(Path::new("mesh.usd")));
        assert!(!is_blender_format(Path::new("model.obj")));
        assert!(!is_blender_format(Path::new("model.glb")));
        assert!(!is_blender_format(Path::new("archive.zip")));
    }

    #[test]
    fn missing_blender_returns_clear_error() {
        let cfg = BlenderBridgeConfig {
            executable: Some(PathBuf::from("/nonexistent/blender-binary-xyz")),
            ..BlenderBridgeConfig::default()
        };
        // If no system blender exists either, load_via_blender must return IoError::Parse("BLENDER", ...).
        if find_blender(cfg.executable.as_deref()).is_none() {
            let err = load_via_blender(Path::new("missing.blend"), &cfg).unwrap_err();
            assert!(err.to_string().contains("Blender"));
        }
    }
}
