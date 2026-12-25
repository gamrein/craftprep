//! Built-in Z-up architectural demo scene so users immediately see CraftPrep's
//! Z-up -> Y-up detection, quad recovery, ground-skirt detection, and cardstock tone-mapping.

use craftprep_core::{Component, ComponentRole, Face, Material, RawScene, TextureData, TextureRole};
use craftprep_math::{Vec2, Vec3};

/// Builds a small Z-up gabled house with named components (`Bodenplatte`, `Mauern`, `Dach`)
/// and triangulated planar faces ready for quad recovery.
pub fn build_demo_house() -> RawScene {
    let mut scene = RawScene::new("Demo-Haus (Z-up)");

    // Procedural facade texture (warm plaster + subtle brick courses).
    scene.textures.push(make_facade_texture(64, 64));
    // Procedural terracotta roof tile texture.
    scene.textures.push(make_roof_texture(64, 64));
    // Procedural stone ground slab texture.
    scene.textures.push(make_ground_texture(64, 64));

    scene.materials.push(Material {
        name: "Fassade".to_string(),
        base_color: [0.90, 0.85, 0.76, 1.0],
        albedo_texture: Some(0),
        stripped_maps: Vec::new(),
    });
    scene.materials.push(Material {
        name: "Dachziegel".to_string(),
        base_color: [0.76, 0.34, 0.24, 1.0],
        albedo_texture: Some(1),
        stripped_maps: Vec::new(),
    });
    scene.materials.push(Material {
        name: "Bodenplatte".to_string(),
        base_color: [0.58, 0.62, 0.56, 1.0],
        albedo_texture: Some(2),
        stripped_maps: Vec::new(),
    });

    scene.components.push(Component {
        name: "Bodenplatte".to_string(),
        role: ComponentRole::Structure,
    });
    scene.components.push(Component {
        name: "Mauern".to_string(),
        role: ComponentRole::Structure,
    });
    scene.components.push(Component {
        name: "Dach".to_string(),
        role: ComponentRole::Structure,
    });

    // Helper: add a triangulated quad (so quad recovery turns it back into 1 clean quad!).
    let add_tri_quad = |scene: &mut RawScene,
                        p0: Vec3,
                        p1: Vec3,
                        p2: Vec3,
                        p3: Vec3,
                        mat: usize,
                        comp: usize| {
        let base = scene.vertices.len();
        scene.vertices.extend([p0, p1, p2, p3]);
        let uv0 = Vec2::new(0.0, 0.0);
        let uv1 = Vec2::new(1.0, 0.0);
        let uv2 = Vec2::new(1.0, 1.0);
        let uv3 = Vec2::new(0.0, 1.0);
        scene.faces.push(Face {
            verts: vec![base, base + 1, base + 2],
            uvs: vec![uv0, uv1, uv2],
            material: Some(mat),
            component: Some(comp),
        });
        scene.faces.push(Face {
            verts: vec![base, base + 2, base + 3],
            uvs: vec![uv0, uv2, uv3],
            material: Some(mat),
            component: Some(comp),
        });
    };

    // Z-up coordinates: ground lies on Z=0, eaves at Z=30, ridge at Z=50.
    // 1. Flat ground skirt (Z = 0).
    add_tri_quad(
        &mut scene,
        Vec3::new(-46.0, -34.0, 0.0),
        Vec3::new(46.0, -34.0, 0.0),
        Vec3::new(46.0, 34.0, 0.0),
        Vec3::new(-46.0, 34.0, 0.0),
        2,
        0,
    );

    // 2. Walls (X in [-28, 28], Y in [-18, 18], Z in [0, 30]).
    let (x0, x1, y0, y1, z0, z1, zr) = (-28.0, 28.0, -18.0, 18.0, 0.0, 30.0, 50.0);
    // Front wall (-Y)
    add_tri_quad(
        &mut scene,
        Vec3::new(x0, y0, z0),
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y0, z1),
        Vec3::new(x0, y0, z1),
        0,
        1,
    );
    // Back wall (+Y)
    add_tri_quad(
        &mut scene,
        Vec3::new(x1, y1, z0),
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y1, z1),
        Vec3::new(x1, y1, z1),
        0,
        1,
    );
    // Left wall (-X) + gable triangle
    add_tri_quad(
        &mut scene,
        Vec3::new(x0, y1, z0),
        Vec3::new(x0, y0, z0),
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, y1, z1),
        0,
        1,
    );
    let lg = scene.vertices.len();
    scene.vertices.extend([
        Vec3::new(x0, y1, z1),
        Vec3::new(x0, y0, z1),
        Vec3::new(x0, 0.0, zr),
    ]);
    scene.faces.push(Face {
        verts: vec![lg, lg + 1, lg + 2],
        uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.5, 0.8)],
        material: Some(0),
        component: Some(1),
    });
    // Right wall (+X) + gable triangle
    add_tri_quad(
        &mut scene,
        Vec3::new(x1, y0, z0),
        Vec3::new(x1, y1, z0),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, y0, z1),
        0,
        1,
    );
    let rg = scene.vertices.len();
    scene.vertices.extend([
        Vec3::new(x1, y0, z1),
        Vec3::new(x1, y1, z1),
        Vec3::new(x1, 0.0, zr),
    ]);
    scene.faces.push(Face {
        verts: vec![rg, rg + 1, rg + 2],
        uvs: vec![Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(0.5, 0.8)],
        material: Some(0),
        component: Some(1),
    });

    // 3. Pitched roof slopes with slight overhang.
    let oh = 3.0;
    add_tri_quad(
        &mut scene,
        Vec3::new(x0 - oh, y0 - oh, z1 - 1.5),
        Vec3::new(x1 + oh, y0 - oh, z1 - 1.5),
        Vec3::new(x1 + oh, 0.0, zr),
        Vec3::new(x0 - oh, 0.0, zr),
        1,
        2,
    );
    add_tri_quad(
        &mut scene,
        Vec3::new(x1 + oh, y1 + oh, z1 - 1.5),
        Vec3::new(x0 - oh, y1 + oh, z1 - 1.5),
        Vec3::new(x0 - oh, 0.0, zr),
        Vec3::new(x1 + oh, 0.0, zr),
        1,
        2,
    );

    scene
}

fn make_facade_texture(width: u32, height: u32) -> TextureData {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = ((row * width + col) * 4) as usize;
            let brick = (row % 8 == 0) || ((col + (row / 8) * 8) % 16 == 0);
            let win_x = (14..26).contains(&col) || (38..50).contains(&col);
            let win_y = (20..40).contains(&row);
            let (red, green, blue) = if win_x && win_y {
                (76, 102, 128)
            } else if brick {
                (198, 186, 168)
            } else {
                (224, 212, 192)
            };
            rgba[idx] = red;
            rgba[idx + 1] = green;
            rgba[idx + 2] = blue;
            rgba[idx + 3] = 255;
        }
    }
    TextureData {
        name: "fassade_demo".to_string(),
        width,
        height,
        rgba,
        source_format: "png".to_string(),
        role: TextureRole::Albedo,
    }
}

fn make_roof_texture(width: u32, height: u32) -> TextureData {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = ((row * width + col) * 4) as usize;
            let tile = (row % 8 == 0) || ((col + (row / 8) * 4) % 8 == 0);
            let (red, green, blue) = if tile {
                (136, 56, 38)
            } else {
                (176, 78, 52)
            };
            rgba[idx] = red;
            rgba[idx + 1] = green;
            rgba[idx + 2] = blue;
            rgba[idx + 3] = 255;
        }
    }
    TextureData {
        name: "dach_demo".to_string(),
        width,
        height,
        rgba,
        source_format: "png".to_string(),
        role: TextureRole::Albedo,
    }
}

fn make_ground_texture(width: u32, height: u32) -> TextureData {
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for row in 0..height {
        for col in 0..width {
            let idx = ((row * width + col) * 4) as usize;
            let stone = ((col / 8) + (row / 8)) % 2 == 0;
            let (red, green, blue) = if stone {
                (132, 146, 126)
            } else {
                (118, 132, 112)
            };
            rgba[idx] = red;
            rgba[idx + 1] = green;
            rgba[idx + 2] = blue;
            rgba[idx + 3] = 255;
        }
    }
    TextureData {
        name: "boden_demo".to_string(),
        width,
        height,
        rgba,
        source_format: "png".to_string(),
        role: TextureRole::Albedo,
    }
}
