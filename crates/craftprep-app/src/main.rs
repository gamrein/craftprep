#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! Native cross-platform desktop entry point for CraftPrep (Windows, macOS, Linux).
//!
//! Uses `eframe` 0.37 with its default `wgpu` GPU backend (DirectX 12 on Windows,
//! Metal on macOS, Vulkan on Linux). Accepts an optional file path argument to open directly.

mod app;
mod demo;

use std::path::PathBuf;

use eframe::egui;

use crate::app::CraftPrepApp;

fn main() -> eframe::Result {
    let initial_path = std::env::args_os().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("CraftPrep — Mesh-Optimierung für FoldCraft & PopCraft")
            .with_inner_size(egui::vec2(1440.0, 880.0))
            .with_min_inner_size(egui::vec2(940.0, 560.0))
            .with_drag_and_drop(true),
        ..Default::default()
    };

    eframe::run_native(
        "CraftPrep",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            Ok(Box::new(CraftPrepApp::new(initial_path)))
        }),
    )
}
