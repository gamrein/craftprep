# CraftPrep

Mesh preparation, repair, quad-recovery, and texture optimization tool for **[FoldCraft](https://github.com/gamrein/foldcraft)** and **[PopCraft](https://github.com/gamrein/popcraft)**.

Built in pure Rust (Edition 2024, `unsafe_code = "forbid"`) using established pure-Rust crates (`image`, `zip`, `notify`, `toml`, `serde`, `serde_json`, `clap`, `base64`, `thiserror`).

## Workspace Architecture

| Crate | Responsibility |
|---|---|
| `crates/craftprep-math` | 2D/3D vector math, `Mat4` TRS transforms, `BBox3`, Newell normals, quad twist/convexity, sliver detection |
| `crates/craftprep-core` | Pure-data `RawScene` (preserving real quads, N-gons, named components, PBR texture roles), presets, diagnostics & optimization reports |
| `crates/craftprep-ops` | Paper-readiness diagnostics (`0..=100` score), Z-up detection, scaling/grounding, component-isolated vertex welding, normal harmonization, ground-skirt filtering, UV-safe quad recovery, iterative quad planarization, Lanczos3 texture resizing & matte cardstock tone-mapping |
| `crates/craftprep-io` | Universal loader (`.obj`+`.mtl`, `.glb`/`.gltf`, `.stl` ASCII/Binary, `.zip` in-memory; PNG/JPEG/WebP/BMP/TGA/TIFF textures), optional headless Blender bridge (`.blend`/`.fbx`/`.dae`/`.abc`/`.usd*`), and exporters tailored to FoldCraft (`.obj`+`.mtl`+`textures/*.png` with real quads & `o` components) and PopCraft (`.glb` Y-up with embedded PNG albedo) |
| `crates/craftprep-viewport` | GUI-agnostic Y-up 3D orbit camera, comparison modes (`SideBySide`, `SplitSlider`, `Original`, `Optimized`), diagnostic heatmaps (`Components`, `QuadTwist`, `NonManifold`, `GroundSkirt`), and quad-outline wireframe emission |
| `crates/craftprep-cli` | Headless CLI: `inspect`, `optimize`, `convert`, `batch`, `watch`, `doctor` |
| `crates/craftprep-app` | Standalone native cross-platform desktop GUI (`eframe` 0.37 / `egui` + `wgpu`, `rfd`) with Drag & Drop, live recipe stack, diff 3D viewport, heatmaps, component toggles, and FoldCraft/PopCraft exports |
| `tools/blender/` | Installable **CraftPrep Blender Add-on** (`craftprep_addon/`) evolved from `foldcraft_prep.py` and headless script (`bridge_export.py`) |

## Quick Start

### Desktop GUI (`craftprep-app`, Windows / macOS / Linux)

```bash
cargo run --manifest-path crates/craftprep-app/Cargo.toml --release
# Or open a 3D model directly:
cargo run --manifest-path crates/craftprep-app/Cargo.toml --release -- model.zip
```

> **Linux build dependencies (Ubuntu/Debian):**
> `sudo apt-get install libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libxkbcommon-dev libgtk-3-dev`

### Headless CLI

```bash
# Check available external integrations (optional Blender bridge, foldcraft-cli, popcraft-cli)
cargo run --release -p craftprep-cli -- doctor

# Inspect a model and get a paper-readiness score
cargo run --release -p craftprep-cli -- inspect model.zip --target foldcraft --height-mm 120

# Optimize an architectural model for FoldCraft (preserves named components, recovers planar quads, optional atlas + preflight)
cargo run --release -p craftprep-cli -- optimize bahnhof_luzern.zip \
  --preset foldcraft-arch \
  --height-mm 140 \
  --vivid \
  --pack-atlas \
  --preflight \
  -o out/bahnhof_luzern/bahnhof_luzern.obj

# Optimize a high-poly / AI model for PopCraft (QEM decimation, Y-up, Front +Z, embedded PNG albedo)
cargo run --release -p craftprep-cli -- optimize crab.zip \
  --preset popcraft-multistyle \
  --height-mm 100 \
  --decimate-ratio 0.6 \
  --preflight \
  -o out/crab_popcraft.glb

# Cleanly convert JPEG/WebP assets to FoldCraft/PopCraft-ready PNG bundles
cargo run --release -p craftprep-cli -- convert input.glb -o output.obj

# Batch-process a folder of models with JSON reports
cargo run --release -p craftprep-cli -- batch ./inbox -o ./out --preset ai-cleanup --report-dir ./reports
```

## Phase 4 Features

- **Seam-preserving QEM Decimation (`--decimate-ratio`, `--max-faces`)**: Garland–Heckbert edge collapse protecting UV seams, open boundaries, material boundaries, and component boundaries, guarded by the topological Link Condition and a normal-flip foldover check.
- **UV-safe Texture Atlas Packing (`--pack-atlas`, `--atlas-max-px`)**: shelf-packs eligible non-tiled `[0, 1]` albedo textures into a single RGBA8 PNG atlas with edge-extruded gutter padding; repeating/tiled textures are skipped automatically.
- **Live Pre-Flight Probe (`--preflight`, `--preflight-bin`)**: dry-runs the exported `.obj`/`.glb` directly through `foldcraft` or `popcraft-cli` when installed.
- **PopCraft Depth-Layers Overlay (`Pop-Up-Ebenen (Z)`)**: colors faces into 4 discrete Z-depth bands inside `craftprep-app` to preview `DepthSlices` / `CrossSlices` splits before opening PopCraft.

## Watch-Folder for AI-3D Generators (Phase 2)

Automatically monitors one or more download/export folders (`.zip`, `.glb`, `.gltf`, `.obj`, `.stl`, plus `.blend`/`.fbx` when Blender is installed), waits until each download's size stabilizes, cleans/optimizes the asset, writes the output + optional `.report.json`, and safely archives originals (never deletes them) into `processed/` or `failed/` (+ `.error.log`):

```bash
# Single folder (quick mode)
craftprep watch --inbox ~/Downloads/3d-inbox -o ~/3D-Out --preset ai-cleanup --height-mm 110 --vivid

# Multiple folders via TOML config (see examples/watch.example.toml)
craftprep watch --config examples/watch.example.toml

# Process waiting files once and exit (useful for cron / scripts)
craftprep watch --config examples/watch.example.toml --once
```

## Blender Add-on & Headless Bridge (Phase 2)

### A. Installable Blender 3.x / 4.x Add-on
1. Zip the folder `tools/blender/craftprep_addon/`.
2. In Blender: **Edit → Preferences → Add-ons → Install…** and select the ZIP.
3. Enable **CraftPrep (FoldCraft & PopCraft Bridge)**.
4. Open the Sidebar in the 3D Viewport (`N`) → tab **CraftPrep**.

Features: non-destructive temporary copies, Planar Decimate (preserving UV/Material/Sharp), optional Collapse Decimate & Voxel Remesh, `remove_doubles` + `face_make_planar`, optional **Cycles CPU procedural shader & subtle AO baking**, 1-click export for **FoldCraft** (`.obj`+`.mtl`+PNG) and **PopCraft** (`.glb`), and optional automatic `craftprep` CLI post-processing.

### B. Optional Headless Blender Bridge
When `blender` is installed on `PATH` (or configured via `CRAFTPREP_BLENDER` / `--blender-bin`), all `craftprep` commands automatically accept `.blend`, `.fbx`, `.dae`, `.abc`, and `.usd`/`.usda`/`.usdc`:

```bash
craftprep optimize castle.blend --preset foldcraft-arch --height-mm 140 -o out/castle/castle.obj
craftprep optimize statue.fbx --preset ai-cleanup --bake-procedural --bake-ao -o out/statue.glb
```

## Export Compatibility (Zero Changes Needed in Target Apps)

- **FoldCraft (`.obj` + `.mtl` + `textures/*.png`)**: preserves real planar quads (`f v1 v2 v3 v4`), named `o <component>` objects, per-corner UVs, and strictly writes PNG albedo maps.
- **PopCraft (`.glb` or `.zip`)**: compact single-file binary glTF 2.0 with Y-up orientation, embedded RGBA8 `image/png` albedo textures, and stripped PBR data maps (normal/roughness/metallic/AO).

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
python3 -m py_compile tools/blender/bridge_export.py tools/blender/craftprep_addon/__init__.py
```
