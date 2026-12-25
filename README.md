# CraftPrep

Mesh preparation, repair, quad-recovery, and texture optimization tool for **[FoldCraft](https://github.com/gamrein/foldcraft)** and **[PopCraft](https://github.com/gamrein/popcraft)**.

Built in pure Rust (Edition 2024, `unsafe_code = "forbid"`) using established pure-Rust crates (`image`, `zip`, `serde`, `serde_json`, `clap`, `base64`, `thiserror`).

## Workspace Architecture

| Crate | Responsibility |
|---|---|
| `crates/craftprep-math` | 2D/3D vector math, `Mat4` TRS transforms, `BBox3`, Newell normals, quad twist/convexity, sliver detection |
| `crates/craftprep-core` | Pure-data `RawScene` (preserving real quads, N-gons, named components, PBR texture roles), presets, diagnostics & optimization reports |
| `crates/craftprep-ops` | Paper-readiness diagnostics (`0..=100` score), Z-up detection, scaling/grounding, component-isolated vertex welding, normal harmonization, ground-skirt filtering, UV-safe quad recovery, iterative quad planarization, Lanczos3 texture resizing & matte cardstock tone-mapping |
| `crates/craftprep-io` | Universal loader (`.obj`+`.mtl`, `.glb`/`.gltf`, `.stl` ASCII/Binary, `.zip` in-memory; PNG/JPEG/WebP/BMP/TGA/TIFF textures) and exporters tailored to FoldCraft (`.obj`+`.mtl`+`textures/*.png` with real quads & `o` components) and PopCraft (`.glb` Y-up with embedded PNG albedo) |
| `crates/craftprep-cli` | Headless CLI: `inspect`, `optimize`, `convert`, `batch` |

## Quick Start

```bash
# Inspect a model and get a paper-readiness score
cargo run --release -p craftprep-cli -- inspect model.zip --target foldcraft --height-mm 120

# Optimize an architectural model for FoldCraft (preserves named components & recovers planar quads)
cargo run --release -p craftprep-cli -- optimize bahnhof_luzern.zip \
  --preset foldcraft-arch \
  --height-mm 140 \
  --vivid \
  -o out/bahnhof_luzern/bahnhof_luzern.obj

# Optimize a 3D model for PopCraft (Y-up, Front +Z, embedded PNG albedo, optional ground-skirt removal)
cargo run --release -p craftprep-cli -- optimize crab.zip \
  --preset popcraft-multistyle \
  --height-mm 100 \
  -o out/crab_popcraft.glb

# Cleanly convert JPEG/WebP assets to FoldCraft/PopCraft-ready PNG bundles
cargo run --release -p craftprep-cli -- convert input.glb -o output.obj

# Batch-process a folder of models with JSON reports
cargo run --release -p craftprep-cli -- batch ./inbox -o ./out --preset ai-cleanup --report-dir ./reports
```

## Export Compatibility (Zero Changes Needed in Target Apps)

- **FoldCraft (`.obj` + `.mtl` + `textures/*.png`)**: preserves real planar quads (`f v1 v2 v3 v4`), named `o <component>` objects, per-corner UVs, and strictly writes PNG albedo maps.
- **PopCraft (`.glb` or `.zip`)**: compact single-file binary glTF 2.0 with Y-up orientation, embedded RGBA8 `image/png` albedo textures, and stripped PBR data maps (normal/roughness/metallic/AO).

## Development

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
