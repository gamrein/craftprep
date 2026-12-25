//! Core 2D/3D vector, matrix, bounding-box, and polygon geometry utilities for CraftPrep.

use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// 2D floating-point vector (primarily UV coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn length(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    pub fn distance(self, other: Self) -> f64 {
        (self - other).length()
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl Mul<f64> for Vec2 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

/// 3D floating-point vector.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    pub fn length_sq(self) -> f64 {
        self.dot(self)
    }

    pub fn length(self) -> f64 {
        self.length_sq().sqrt()
    }

    pub fn normalized(self) -> Option<Self> {
        let len = self.length();
        if len > 1e-12 && len.is_finite() {
            Some(self / len)
        } else {
            None
        }
    }

    pub fn distance(self, rhs: Self) -> f64 {
        (self - rhs).length()
    }

    pub fn to_array_f64(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign for Vec3 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign for Vec3 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl Div<f64> for Vec3 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

/// Column-major 4x4 homogeneous transformation matrix (matches glTF 2.0 layout).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat4 {
    pub m: [f64; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    pub const fn from_cols_array(m: [f64; 16]) -> Self {
        Self { m }
    }

    /// Builds a TRS matrix from translation, quaternion `(x, y, z, w)`, and scale.
    pub fn from_trs(translation: [f64; 3], quat: [f64; 4], scale: [f64; 3]) -> Self {
        let [qx, qy, qz, qw] = quat;
        let x2 = qx + qx;
        let y2 = qy + qy;
        let z2 = qz + qz;
        let xx = qx * x2;
        let xy = qx * y2;
        let xz = qx * z2;
        let yy = qy * y2;
        let yz = qy * z2;
        let zz = qz * z2;
        let wx = qw * x2;
        let wy = qw * y2;
        let wz = qw * z2;

        Self {
            m: [
                (1.0 - (yy + zz)) * scale[0],
                (xy + wz) * scale[0],
                (xz - wy) * scale[0],
                0.0,
                (xy - wz) * scale[1],
                (1.0 - (xx + zz)) * scale[1],
                (yz + wx) * scale[1],
                0.0,
                (xz + wy) * scale[2],
                (yz - wx) * scale[2],
                (1.0 - (xx + yy)) * scale[2],
                0.0,
                translation[0],
                translation[1],
                translation[2],
                1.0,
            ],
        }
    }

    pub fn transform_point(self, point: Vec3) -> Vec3 {
        let rx = self.m[0] * point.x + self.m[4] * point.y + self.m[8] * point.z + self.m[12];
        let ry = self.m[1] * point.x + self.m[5] * point.y + self.m[9] * point.z + self.m[13];
        let rz = self.m[2] * point.x + self.m[6] * point.y + self.m[10] * point.z + self.m[14];
        let rw = self.m[3] * point.x + self.m[7] * point.y + self.m[11] * point.z + self.m[15];
        if rw.abs() > 1e-12 && (rw - 1.0).abs() > 1e-12 {
            Vec3::new(rx / rw, ry / rw, rz / rw)
        } else {
            Vec3::new(rx, ry, rz)
        }
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let mut out = [0.0; 16];
        for col in 0..4 {
            for row in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += self.m[k * 4 + row] * rhs.m[col * 4 + k];
                }
                out[col * 4 + row] = sum;
            }
        }
        Self { m: out }
    }
}

/// 3D axis-aligned bounding box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox3 {
    pub min: Vec3,
    pub max: Vec3,
}

impl BBox3 {
    pub fn from_points<I: IntoIterator<Item = Vec3>>(points: I) -> Option<Self> {
        let mut iter = points.into_iter();
        let first = iter.next()?;
        let mut min = first;
        let mut max = first;
        for p in iter {
            min.x = min.x.min(p.x);
            min.y = min.y.min(p.y);
            min.z = min.z.min(p.z);
            max.x = max.x.max(p.x);
            max.y = max.y.max(p.y);
            max.z = max.z.max(p.z);
        }
        Some(Self { min, max })
    }

    pub fn size(self) -> Vec3 {
        self.max - self.min
    }

    pub fn center(self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn diagonal(self) -> f64 {
        self.size().length()
    }
}

/// Computes the unit normal of triangle `(a, b, c)`, or `None` if degenerate.
pub fn triangle_normal(a: Vec3, b: Vec3, c: Vec3) -> Option<Vec3> {
    (b - a).cross(c - a).normalized()
}

/// Computes the area of triangle `(a, b, c)`.
pub fn triangle_area_3d(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    0.5 * (b - a).cross(c - a).length()
}

/// Computes the Newell polygon normal for an arbitrary planar or nearly planar polygon.
pub fn polygon_normal_newell(pts: &[Vec3]) -> Option<Vec3> {
    if pts.len() < 3 {
        return None;
    }
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let cur = pts[i];
        let next = pts[(i + 1) % pts.len()];
        n.x += (cur.y - next.y) * (cur.z + next.z);
        n.y += (cur.z - next.z) * (cur.x + next.x);
        n.z += (cur.x - next.x) * (cur.y + next.y);
    }
    n.normalized()
}

/// Computes polygon area by fan triangulation from vertex 0.
pub fn polygon_area_3d(pts: &[Vec3]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut area = 0.0;
    for i in 1..(pts.len() - 1) {
        area += triangle_area_3d(pts[0], pts[i], pts[i + 1]);
    }
    area
}

/// Unsigned angle between two unit normals in degrees (`0.0..=180.0`).
pub fn normal_angle_deg(n1: Vec3, n2: Vec3) -> f64 {
    n1.dot(n2).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Measures the non-planarity (twist) of a quad `[a, b, c, d]` in degrees.
///
/// Takes the minimum dihedral angle between triangles across both diagonals so
/// slightly bent quads report their true fold angle.
pub fn quad_twist_deg(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f64 {
    let diag1 = match (triangle_normal(a, b, c), triangle_normal(a, c, d)) {
        (Some(n1), Some(n2)) => normal_angle_deg(n1, n2),
        _ => 180.0,
    };
    let diag2 = match (triangle_normal(b, c, d), triangle_normal(b, d, a)) {
        (Some(n1), Some(n2)) => normal_angle_deg(n1, n2),
        _ => 180.0,
    };
    diag1.min(diag2)
}

/// Checks whether a quad `[a, b, c, d]` is strictly convex relative to its Newell normal.
pub fn is_quad_convex(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> bool {
    let pts = [a, b, c, d];
    let Some(normal) = polygon_normal_newell(&pts) else {
        return false;
    };
    for i in 0..4 {
        let prev = pts[(i + 3) % 4];
        let curr = pts[i];
        let next = pts[(i + 1) % 4];
        let cross = (curr - prev).cross(next - curr);
        if cross.dot(normal) <= 1e-10 {
            return false;
        }
    }
    true
}

/// Checks triangle quality via ratio `min_edge / max_edge` and normalized aspect.
/// Returns `true` if the triangle is a thin "sliver" triangle.
pub fn is_sliver_triangle(a: Vec3, b: Vec3, c: Vec3) -> bool {
    let l0 = a.distance(b);
    let l1 = b.distance(c);
    let l2 = c.distance(a);
    let max_l = l0.max(l1).max(l2);
    if max_l <= 1e-12 {
        return true;
    }
    let area = triangle_area_3d(a, b, c);
    let altitude = 2.0 * area / max_l;
    (altitude / max_l) < 0.04
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat4_trs_and_transform() {
        let m = Mat4::from_trs([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], [2.0, 2.0, 2.0]);
        let p = m.transform_point(Vec3::new(1.0, -1.0, 0.5));
        assert_eq!(p, Vec3::new(3.0, 0.0, 4.0));
    }

    #[test]
    fn quad_twist_flat_vs_bent() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(1.0, 0.0, 0.0);
        let c = Vec3::new(1.0, 1.0, 0.0);
        let d = Vec3::new(0.0, 1.0, 0.0);
        assert!(quad_twist_deg(a, b, c, d) < 1e-6);
        assert!(is_quad_convex(a, b, c, d));

        let d_bent = Vec3::new(0.0, 1.0, 0.3);
        assert!(quad_twist_deg(a, b, c, d_bent) > 10.0);
    }

    #[test]
    fn sliver_detection() {
        assert!(is_sliver_triangle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(5.0, 0.01, 0.0),
        ));
        assert!(!is_sliver_triangle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.5, 0.866, 0.0),
        ));
    }
}
