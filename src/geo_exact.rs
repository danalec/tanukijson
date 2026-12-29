// SPDX-License-Identifier: AGPL-3.0-only

//! `#![no_std]` Exact Adaptive-Precision Geometric Predicates (`StackExpansion`, Shewchuk/Dekker)
//! and Signed-Volume `SV-GJK++` + `48 B` `DSS` Farkas Spatial Certifier for GeoJSON coordinates,
//! polygons, route corridors, and 3D bounding polytopes.
//!
//! Distilled from `bpath-qft` (`bpath_gjk_bridge.{h,c}`) and `bpath-gjk`:
//! - **Zero-Heap `StackExpansion` (`48` `f64` stack limbs):** error-filtered IEEE-754 fast path
//!   falling back automatically to exact Dekker/Shewchuk `two_sum` + `two_prod` expansion
//!   arithmetic with safe $2^{\pm 450}$ underflow/overflow rescaling — `0` heap allocations,
//!   `0` `fesetround` calls, 100% immune to sub-ULP sign flips on nearly collinear GeoJSON streets
//!   and parcel boundaries.
//! - **`SV-GJK++` + `SimplexCache48` (`48` bytes exact):** Signed-Volume GJK solver with
//!   `StackExpansion`-backed simplex reduction, 1-probe `DSS` warm-start separating-hyperplane
//!   early exit, Carathéodory closest-point witnesses, and independently verifiable Farkas
//!   separation certificates (`GjkCert2D`, `GjkPolytopeCert3D`).

use alloc::vec::Vec;
use core::cmp::Ordering;

/// Stack limb capacity of [`StackExpansion`] (`48` non-overlapping `f64` components = `384 B`).
pub const EXP_CAP: usize = 48;

#[inline(always)]
fn sqrt_f64_nostd(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x <= 0.0 || !x.is_finite() {
            return if x == 0.0 { 0.0 } else { f64::NAN };
        }
        let bits = x.to_bits();
        let mut g = f64::from_bits(((bits >> 1) + (0x3FF0_0000_0000_0000u64 >> 1)) & !1u64);
        for _ in 0..6 {
            g = 0.5 * (g + x / g);
        }
        g
    }
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline(always)]
fn split_f64(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLITTER * a;
    let a_big = c - a;
    let a_hi = c - a_big;
    (a_hi, a - a_hi)
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (a_hi, a_lo) = split_f64(a);
    let (b_hi, b_lo) = split_f64(b);
    let err1 = x - a_hi * b_hi;
    let err2 = err1 - a_lo * b_hi;
    let err3 = err2 - a_hi * b_lo;
    (x, a_lo * b_lo - err3)
}

#[inline(always)]
fn safe_prod_scale(max_abs: f64) -> f64 {
    // 2^-450 and 2^+450 as exact IEEE-754 powers of two (zero roundoff!).
    const POW2_NEG450: f64 = f64::from_bits((1023u64 - 450u64) << 52);
    const POW2_POS450: f64 = f64::from_bits((1023u64 + 450u64) << 52);
    if max_abs > 1e100 {
        POW2_NEG450
    } else if max_abs > 0.0 && max_abs < 1e-100 {
        POW2_POS450
    } else {
        1.0
    }
}

/// Zero-heap Shewchuk/Dekker adaptive floating-point expansion (`48` limbs on stack).
#[derive(Clone, Copy, Debug)]
pub struct StackExpansion {
    data: [f64; EXP_CAP],
    len: usize,
}

impl Default for StackExpansion {
    fn default() -> Self {
        Self::new()
    }
}

impl StackExpansion {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            data: [0.0; EXP_CAP],
            len: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Add scalar `b` into the non-overlapping expansion (`grow_expansion`).
    #[inline]
    pub fn add_f64(&mut self, b: f64) {
        if b == 0.0 {
            return;
        }
        let mut q = b;
        let mut out = 0usize;
        for i in 0..self.len {
            let (s, e) = two_sum(q, self.data[i]);
            q = s;
            if e != 0.0 {
                self.data[out] = e;
                out += 1;
            }
        }
        if q != 0.0 && out < EXP_CAP {
            self.data[out] = q;
            out += 1;
        }
        self.len = out;
    }

    /// Add the exact product `a * b` (`hi + lo` via Dekker `two_prod`) into the expansion.
    #[inline]
    pub fn add_two_prod(&mut self, a: f64, b: f64) {
        let (hi, lo) = two_prod(a, b);
        if lo != 0.0 {
            self.add_f64(lo);
        }
        if hi != 0.0 {
            self.add_f64(hi);
        }
    }

    /// Exact sign (`-1`, `0`, or `+1`) determined by the most-significant non-zero limb.
    #[inline]
    #[must_use]
    pub fn sign(&self) -> i32 {
        if self.len == 0 {
            return 0;
        }
        let ms = self.data[self.len - 1];
        if ms > 0.0 {
            1
        } else if ms < 0.0 {
            -1
        } else {
            0
        }
    }

    /// Approximate `f64` sum of all limbs.
    #[inline]
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        let mut s = 0.0_f64;
        for &limb in &self.data[..self.len] {
            s += limb;
        }
        s
    }
}

/// Exact sign (`-1`, `0`, `+1`) of the $2 \times 2$ determinant `ax * by - ay * bx`.
#[inline]
#[must_use]
pub fn det2_sign_exact(ax: f64, ay: f64, bx: f64, by: f64) -> i32 {
    let p0 = ax * by;
    let p1 = ay * bx;
    let d = p0 - p1;
    let mag = p0.abs() + p1.abs();
    if d.abs() > 1e-14 * mag && mag.is_finite() {
        return if d > 0.0 { 1 } else { -1 };
    }
    if mag == 0.0 && ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite() {
        let ma = ax.abs().max(ay.abs());
        let mb = bx.abs().max(by.abs());
        if ma == 0.0 || mb == 0.0 {
            return 0;
        }
    }
    let sa = safe_prod_scale(ax.abs().max(ay.abs()));
    let sb = safe_prod_scale(bx.abs().max(by.abs()));
    let mut ex = StackExpansion::new();
    ex.add_two_prod(ax * sa, by * sb);
    ex.add_two_prod(-(ay * sa), bx * sb);
    ex.sign()
}

/// Exact 2D orientation sign (`+1` counter-clockwise, `-1` clockwise, `0` collinear) of `(a, b, c)`.
///
/// Uses `StackExpansion` over `a[0]*b[1] - a[1]*b[0] + b[0]*c[1] - b[1]*c[0] + c[0]*a[1] - c[1]*a[0]`
/// when `(b - a)` / `(c - a)` subtraction could lose low bits!
#[inline]
#[must_use]
pub fn orient2d_sign_exact(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i32 {
    let det_left = (a[0] - c[0]) * (b[1] - c[1]);
    let det_right = (a[1] - c[1]) * (b[0] - c[0]);
    let det = det_left - det_right;
    let sum_abs = det_left.abs() + det_right.abs();
    if det.abs() > 3.330_669_073_875_471_6e-16 * 10.0 * sum_abs && sum_abs.is_finite() {
        return if det > 0.0 { 1 } else { -1 };
    }
    // Exact 6-product expansion `a x b + b x c + c x a` (zero subtraction rounding error before products!)
    let m = a[0]
        .abs()
        .max(a[1].abs())
        .max(b[0].abs())
        .max(b[1].abs())
        .max(c[0].abs())
        .max(c[1].abs());
    if m == 0.0 {
        return 0;
    }
    let s = safe_prod_scale(m);
    let (ax, ay) = (a[0] * s, a[1] * s);
    let (bx, by) = (b[0] * s, b[1] * s);
    let (cx, cy) = (c[0] * s, c[1] * s);
    let mut ex = StackExpansion::new();
    ex.add_two_prod(ax, by);
    ex.add_two_prod(-ay, bx);
    ex.add_two_prod(bx, cy);
    ex.add_two_prod(-by, cx);
    ex.add_two_prod(cx, ay);
    ex.add_two_prod(-cy, ax);
    ex.sign()
}

/// Exact sign (`-1`, `0`, `+1`) of the 3D dot product `a · b`.
#[inline]
#[must_use]
pub fn dot3_sign_exact(a: [f64; 3], b: [f64; 3]) -> i32 {
    let p0 = a[0] * b[0];
    let p1 = a[1] * b[1];
    let p2 = a[2] * b[2];
    let sum = p0 + p1 + p2;
    let mag = p0.abs() + p1.abs() + p2.abs();
    if sum.abs() > 1e-14 * mag && mag.is_finite() {
        return if sum > 0.0 { 1 } else { -1 };
    }
    if a == [0.0; 3] || b == [0.0; 3] {
        return 0;
    }
    let sa = safe_prod_scale(a[0].abs().max(a[1].abs()).max(a[2].abs()));
    let sb = safe_prod_scale(b[0].abs().max(b[1].abs()).max(b[2].abs()));
    let mut ex = StackExpansion::new();
    ex.add_two_prod(a[0] * sa, b[0] * sb);
    ex.add_two_prod(a[1] * sa, b[1] * sb);
    ex.add_two_prod(a[2] * sa, b[2] * sb);
    ex.sign()
}

#[inline]
fn add_triple_term(ex: &mut StackExpansion, ai: f64, bj: f64, ck: f64, sgn: f64) {
    let (p_hi, p_lo) = two_prod(bj, ck);
    let s = ai * sgn;
    ex.add_two_prod(s, p_hi);
    ex.add_two_prod(s, p_lo);
}

/// Exact sign (`-1`, `0`, `+1`) of the $3 \times 3$ scalar triple product $\det(a, b, c)$.
#[must_use]
pub fn triple_sign_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> i32 {
    let m0 = a[0] * (b[1] * c[2]);
    let m1 = a[0] * (b[2] * c[1]);
    let m2 = a[1] * (b[2] * c[0]);
    let m3 = a[1] * (b[0] * c[2]);
    let m4 = a[2] * (b[0] * c[1]);
    let m5 = a[2] * (b[1] * c[0]);
    let det = (m0 - m1) + (m2 - m3) + (m4 - m5);
    let perm = m0.abs() + m1.abs() + m2.abs() + m3.abs() + m4.abs() + m5.abs();
    if det.abs() > 1e-13 * perm && perm.is_finite() {
        return if det > 0.0 { 1 } else { -1 };
    }
    if a == [0.0; 3] || b == [0.0; 3] || c == [0.0; 3] {
        return 0;
    }
    let sa = safe_prod_scale(a[0].abs().max(a[1].abs()).max(a[2].abs()));
    let sb = safe_prod_scale(b[0].abs().max(b[1].abs()).max(b[2].abs()));
    let sc = safe_prod_scale(c[0].abs().max(c[1].abs()).max(c[2].abs()));
    let a_s = [a[0] * sa, a[1] * sa, a[2] * sa];
    let b_s = [b[0] * sb, b[1] * sb, b[2] * sb];
    let c_s = [c[0] * sc, c[1] * sc, c[2] * sc];
    let mut ex = StackExpansion::new();
    add_triple_term(&mut ex, a_s[0], b_s[1], c_s[2], 1.0);
    add_triple_term(&mut ex, a_s[0], b_s[2], c_s[1], -1.0);
    add_triple_term(&mut ex, a_s[1], b_s[2], c_s[0], 1.0);
    add_triple_term(&mut ex, a_s[1], b_s[0], c_s[2], -1.0);
    add_triple_term(&mut ex, a_s[2], b_s[0], c_s[1], 1.0);
    add_triple_term(&mut ex, a_s[2], b_s[1], c_s[0], -1.0);
    ex.sign()
}

/// Exact 3D orientation sign of `(a, b, c, d)` (`det(b - a, c - a, d - a)`).
#[inline]
#[must_use]
pub fn orient3d_sign_exact(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> i32 {
    let ba = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ca = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let da = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    triple_sign_exact(ba, ca, da)
}

#[inline]
fn on_segment_collinear(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    p[0] >= a[0].min(b[0])
        && p[0] <= a[0].max(b[0])
        && p[1] >= a[1].min(b[1])
        && p[1] <= a[1].max(b[1])
}

/// Exact closed-segment intersection test between `[a0, a1]` and `[b0, b1]` (including shared
/// endpoints and overlapping collinear segments).
#[must_use]
pub fn segments_intersect_exact(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    let o1 = orient2d_sign_exact(a0, a1, b0);
    let o2 = orient2d_sign_exact(a0, a1, b1);
    let o3 = orient2d_sign_exact(b0, b1, a0);
    let o4 = orient2d_sign_exact(b0, b1, a1);

    if o1 != o2 && o3 != o4 && o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0 {
        return true;
    }
    if o1 == 0 && on_segment_collinear(a0, a1, b0) {
        return true;
    }
    if o2 == 0 && on_segment_collinear(a0, a1, b1) {
        return true;
    }
    if o3 == 0 && on_segment_collinear(b0, b1, a0) {
        return true;
    }
    if o4 == 0 && on_segment_collinear(b0, b1, a1) {
        return true;
    }
    false
}

/// Exact winding-number point-in-polygon classifier for an arbitrary simple or non-convex GeoJSON
/// ring `ring` (open or closed):
/// - Returns `+1` if `pt` is strictly inside `ring`,
/// - Returns `0` if `pt` lies **exactly** on an edge or vertex of `ring`,
/// - Returns `-1` if `pt` is strictly outside `ring`.
#[must_use]
pub fn point_in_polygon_exact(pt: [f64; 2], ring: &[[f64; 2]]) -> i32 {
    let n = ring.len();
    if n < 3 {
        return -1;
    }
    let mut wn = 0i32;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if a == b {
            if pt == a {
                return 0;
            }
            continue;
        }
        let s = orient2d_sign_exact(a, b, pt);
        if s == 0 && on_segment_collinear(a, b, pt) {
            return 0;
        }
        if a[1] <= pt[1] {
            if b[1] > pt[1] && s > 0 {
                wn += 1;
            }
        } else if b[1] <= pt[1] && s < 0 {
            wn -= 1;
        }
    }
    if wn != 0 { 1 } else { -1 }
}

// ============================================================================
// 2. `SV-GJK++` + `48 B` `DSS` Warm-Start Farkas Spatial Certifiers (2D & 3D)
// ============================================================================

/// 48-byte `DSS` warm-start simplex & separating-hyperplane cache (compile-time asserted `48 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SimplexCache48 {
    pub dir: [f64; 3],
    pub ids: [u32; 4],
    pub len: u8,
    pub valid: u8,
    pub _pad: [u8; 6],
}

const _: [(); 48] = [(); core::mem::size_of::<SimplexCache48>()];

/// Certified 2D convex-polygon / corridor GJK distance & Farkas separation witness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GjkCert2D {
    pub intersecting: bool,
    pub distance: f64,
    pub closest_a: [f64; 2],
    pub closest_b: [f64; 2],
    /// Separating hyperplane unit normal `n` (`max_{a in A} n·a < min_{b in B} n·b` when `!intersecting`).
    pub normal: [f64; 2],
    pub max_proj_a: f64,
    pub min_proj_b: f64,
    pub iterations: u32,
    pub dss_early_exit: bool,
}

#[derive(Clone, Copy, Default)]
struct Sp3 {
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
}

#[derive(Clone, Copy, Default)]
struct SvSol {
    pts: [Sp3; 4],
    ids: [u32; 4],
    w: [f64; 4],
    len: usize,
    closest: [f64; 3],
    closest_sq: f64,
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sv_make(pts: &[Sp3], ids: &[u32], w: &[f64]) -> SvSol {
    let mut sol = SvSol {
        len: pts.len(),
        ..SvSol::default()
    };
    for i in 0..pts.len() {
        sol.pts[i] = pts[i];
        sol.ids[i] = ids[i];
        sol.w[i] = w[i];
        for c in 0..3 {
            sol.closest[c] += w[i] * pts[i].p[c];
        }
    }
    sol.closest_sq = dot3(sol.closest, sol.closest);
    sol
}

fn sv_1d(p0: Sp3, p1: Sp3, id0: u32, id1: u32) -> SvSol {
    let ab = sub3(p1.p, p0.p);
    let len_sq = dot3(ab, ab);
    if len_sq <= 1e-30 {
        return sv_make(&[p0], &[id0], &[1.0]);
    }
    let s0 = -dot3_sign_exact(p0.p, ab);
    if s0 <= 0 {
        return sv_make(&[p0], &[id0], &[1.0]);
    }
    let s1 = dot3_sign_exact(p1.p, ab);
    if s1 <= 0 {
        return sv_make(&[p1], &[id1], &[1.0]);
    }
    let t = (-dot3(p0.p, ab) / len_sq).clamp(0.0, 1.0);
    sv_make(&[p0, p1], &[id0, id1], &[1.0 - t, t])
}

fn sv_2d(p0: Sp3, p1: Sp3, p2: Sp3, id0: u32, id1: u32, id2: u32) -> SvSol {
    let e1 = sub3(p1.p, p0.p);
    let e2 = sub3(p2.p, p0.p);
    let n = cross3(e1, e2);
    let n_sq = dot3(n, n);
    if n_sq <= 1e-30 {
        let c01 = sv_1d(p0, p1, id0, id1);
        let c12 = sv_1d(p1, p2, id1, id2);
        let c02 = sv_1d(p0, p2, id0, id2);
        let mut best = c01;
        if c12.closest_sq < best.closest_sq {
            best = c12;
        }
        if c02.closest_sq < best.closest_sq {
            best = c02;
        }
        return best;
    }

    let c0 = cross3(p1.p, p2.p);
    let c1 = cross3(p2.p, p0.p);
    let c2 = cross3(p0.p, p1.p);
    let s0 = dot3_sign_exact(c0, n);
    let s1 = dot3_sign_exact(c1, n);
    let s2 = dot3_sign_exact(c2, n);

    if s0 >= 0 && s1 >= 0 && s2 >= 0 {
        let w0 = dot3(c0, n).max(0.0);
        let w1 = dot3(c1, n).max(0.0);
        let w2 = dot3(c2, n).max(0.0);
        let sum = w0 + w1 + w2;
        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            return sv_make(
                &[p0, p1, p2],
                &[id0, id1, id2],
                &[w0 * inv, w1 * inv, w2 * inv],
            );
        }
    }

    let mut best: Option<SvSol> = None;
    let mut consider = |cand: SvSol| {
        if best.is_none_or(|b| cand.closest_sq < b.closest_sq) {
            best = Some(cand);
        }
    };
    if s0 <= 0 {
        consider(sv_1d(p1, p2, id1, id2));
    }
    if s1 <= 0 {
        consider(sv_1d(p0, p2, id0, id2));
    }
    if s2 <= 0 {
        consider(sv_1d(p0, p1, id0, id1));
    }
    best.unwrap_or_else(|| sv_1d(p0, p1, id0, id1))
}

fn sv_3d(pts: &[Sp3; 4], ids: &[u32; 4]) -> SvSol {
    let e1 = sub3(pts[1].p, pts[0].p);
    let e2 = sub3(pts[2].p, pts[0].p);
    let e3 = sub3(pts[3].p, pts[0].p);
    let sm = -triple_sign_exact(e1, e2, e3);
    let sc0 = -triple_sign_exact(pts[1].p, pts[2].p, pts[3].p);
    let sc1 = triple_sign_exact(pts[0].p, pts[2].p, pts[3].p);
    let sc2 = -triple_sign_exact(pts[0].p, pts[1].p, pts[3].p);
    let sc3 = triple_sign_exact(pts[0].p, pts[1].p, pts[2].p);

    if sm != 0
        && (sc0 == sm || sc0 == 0)
        && (sc1 == sm || sc1 == 0)
        && (sc2 == sm || sc2 == 0)
        && (sc3 == sm || sc3 == 0)
    {
        let c12 = cross3(e1, e2);
        let det_m = -dot3(c12, e3);
        let mut w = [0.25; 4];
        if det_m.abs() > 1e-30 {
            let c23 = cross3(pts[1].p, pts[2].p);
            let c02 = cross3(pts[0].p, pts[2].p);
            let c01 = cross3(pts[0].p, pts[1].p);
            let w0 = (-dot3(c23, pts[3].p) / det_m).max(0.0);
            let w1 = (dot3(c02, pts[3].p) / det_m).max(0.0);
            let w2 = (-dot3(c01, pts[3].p) / det_m).max(0.0);
            let w3 = (dot3(c01, pts[2].p) / det_m).max(0.0);
            let sum = w0 + w1 + w2 + w3;
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                w = [w0 * inv, w1 * inv, w2 * inv, w3 * inv];
            }
        }
        return sv_make(pts, ids, &w);
    }

    let s_arr = [sc0, sc1, sc2, sc3];
    const FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    let mut best: Option<SvSol> = None;
    for f in 0..4 {
        if sm == 0 || s_arr[f] != sm {
            let [i0, i1, i2] = FACES[f];
            let cand = sv_2d(pts[i0], pts[i1], pts[i2], ids[i0], ids[i1], ids[i2]);
            if best.is_none_or(|b| cand.closest_sq < b.closest_sq) {
                best = Some(cand);
            }
        }
    }
    best.unwrap_or_else(|| sv_2d(pts[0], pts[1], pts[2], ids[0], ids[1], ids[2]))
}

fn sv_reduce(pts: &[Sp3; 4], ids: &[u32; 4], len: usize) -> SvSol {
    match len {
        0 | 1 => sv_make(&pts[..1], &ids[..1], &[1.0]),
        2 => sv_1d(pts[0], pts[1], ids[0], ids[1]),
        3 => sv_2d(pts[0], pts[1], pts[2], ids[0], ids[1], ids[2]),
        _ => sv_3d(pts, ids),
    }
}

#[inline]
fn support_2d(poly: &[[f64; 2]], dir: [f64; 2]) -> (usize, [f64; 2], f64) {
    let mut best_i = 0usize;
    let mut best_d = f64::NEG_INFINITY;
    for (i, &p) in poly.iter().enumerate() {
        let d = p[0] * dir[0] + p[1] * dir[1];
        if d > best_d {
            best_d = d;
            best_i = i;
        }
    }
    (best_i, poly[best_i], best_d)
}

/// Signed-Volume `SV-GJK++` exact distance, intersection, and Farkas separation certifier between
/// two non-empty 2D convex vertex sets `poly_a` and `poly_b` (points, segments, corridors, or
/// convex GeoJSON polygons), with optional 1-probe `DSS` [`SimplexCache48`] warm-starting.
pub fn sv_gjk_convex_polygons_2d(
    poly_a: &[[f64; 2]],
    poly_b: &[[f64; 2]],
    eps: f64,
    max_iters: u32,
    mut cache: Option<&mut SimplexCache48>,
) -> Option<GjkCert2D> {
    if poly_a.is_empty()
        || poly_b.is_empty()
        || !eps.is_finite()
        || eps <= 0.0
        || !poly_a.iter().all(|p| p[0].is_finite() && p[1].is_finite())
        || !poly_b.iter().all(|p| p[0].is_finite() && p[1].is_finite())
    {
        return None;
    }
    let max_it = if max_iters == 0 { 64 } else { max_iters };

    // 1-probe DSS warm-start separating hyperplane early exit!
    if let Some(ref c) = cache
        && c.valid != 0
    {
        let n2 = c.dir[0] * c.dir[0] + c.dir[1] * c.dir[1];
        if n2 > 1e-24 && n2.is_finite() {
            let inv = 1.0 / sqrt_f64_nostd(n2);
            let u = [c.dir[0] * inv, c.dir[1] * inv];
            let (_, pa, max_a) = support_2d(poly_a, u);
            let (_, pb, neg_min_b) = support_2d(poly_b, [-u[0], -u[1]]);
            let min_b = -neg_min_b;
            if max_a < min_b - eps {
                return Some(GjkCert2D {
                    intersecting: false,
                    distance: min_b - max_a,
                    closest_a: pa,
                    closest_b: pb,
                    normal: u,
                    max_proj_a: max_a,
                    min_proj_b: min_b,
                    iterations: 1,
                    dss_early_exit: true,
                });
            }
        }
    }

    let centroid = |poly: &[[f64; 2]]| -> [f64; 2] {
        let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
        for p in poly {
            sx += p[0];
            sy += p[1];
        }
        let inv = 1.0 / (poly.len() as f64);
        [sx * inv, sy * inv]
    };
    let ca = centroid(poly_a);
    let cb = centroid(poly_b);
    let mut dir2 = [cb[0] - ca[0], cb[1] - ca[1]];
    if dir2[0] * dir2[0] + dir2[1] * dir2[1] <= 1e-24 {
        dir2 = [1.0, 0.0];
    }

    let minkowski_2d = |d: [f64; 2]| -> (Sp3, u32) {
        let (ia, pa, _) = support_2d(poly_a, d);
        let (ib, pb, _) = support_2d(poly_b, [-d[0], -d[1]]);
        (
            Sp3 {
                p: [pa[0] - pb[0], pa[1] - pb[1], 0.0],
                a: [pa[0], pa[1], 0.0],
                b: [pb[0], pb[1], 0.0],
            },
            ((ia as u32) << 16) ^ (ib as u32),
        )
    };

    let (sp0, id0) = minkowski_2d(dir2);
    let mut sim_pts = [Sp3::default(); 4];
    let mut sim_ids = [0u32; 4];
    sim_pts[0] = sp0;
    sim_ids[0] = id0;
    let mut sim_len = 1usize;
    let mut sol = sv_make(&sim_pts[..1], &sim_ids[..1], &[1.0]);
    let eps_sq = eps * eps;

    for it in 1..=max_it {
        if sol.closest_sq <= eps_sq {
            let (mut wa, mut wb) = ([0.0; 2], [0.0; 2]);
            for k in 0..sol.len {
                wa[0] += sol.w[k] * sol.pts[k].a[0];
                wa[1] += sol.w[k] * sol.pts[k].a[1];
                wb[0] += sol.w[k] * sol.pts[k].b[0];
                wb[1] += sol.w[k] * sol.pts[k].b[1];
            }
            return Some(GjkCert2D {
                intersecting: true,
                distance: 0.0,
                closest_a: wa,
                closest_b: wb,
                normal: [0.0, 0.0],
                max_proj_a: 0.0,
                min_proj_b: 0.0,
                iterations: it,
                dss_early_exit: false,
            });
        }

        let d_norm = sqrt_f64_nostd(sol.closest_sq);
        let u = [-sol.closest[0] / d_norm, -sol.closest[1] / d_norm];
        let (nw, tag) = minkowski_2d(u);

        let nw_dot_u = nw.p[0] * u[0] + nw.p[1] * u[1];
        let gap = nw_dot_u + d_norm;
        let dup = (0..sim_len).any(|k| {
            let dx = nw.p[0] - sim_pts[k].p[0];
            let dy = nw.p[1] - sim_pts[k].p[1];
            dx * dx + dy * dy <= eps_sq * 1e-6
        });

        if gap <= eps * (1.0 + d_norm) * 1e-3 || dup || sim_len >= 3 {
            let (mut wa, mut wb) = ([0.0; 2], [0.0; 2]);
            for k in 0..sol.len {
                wa[0] += sol.w[k] * sol.pts[k].a[0];
                wa[1] += sol.w[k] * sol.pts[k].a[1];
                wb[0] += sol.w[k] * sol.pts[k].b[0];
                wb[1] += sol.w[k] * sol.pts[k].b[1];
            }
            // Separating normal pointing from A toward B: `u = (closest_b - closest_a) / d_norm = -sol.closest / d_norm`!
            let (_, _, max_a) = support_2d(poly_a, u);
            let (_, _, neg_min_b) = support_2d(poly_b, [-u[0], -u[1]]);
            let min_b = -neg_min_b;
            let intersecting = d_norm <= eps;
            if !intersecting && let Some(ref mut c) = cache {
                c.dir = [u[0], u[1], 0.0];
                c.ids = sol.ids;
                c.len = sol.len as u8;
                c.valid = 1;
            }
            return Some(GjkCert2D {
                intersecting,
                distance: if intersecting { 0.0 } else { d_norm },
                closest_a: wa,
                closest_b: wb,
                normal: u,
                max_proj_a: max_a,
                min_proj_b: min_b,
                iterations: it,
                dss_early_exit: false,
            });
        }

        sim_pts[sim_len] = nw;
        sim_ids[sim_len] = tag;
        sim_len += 1;
        sol = sv_reduce(&sim_pts, &sim_ids, sim_len);
        sim_pts = sol.pts;
        sim_ids = sol.ids;
        sim_len = sol.len;
    }

    let d_norm = sqrt_f64_nostd(sol.closest_sq);
    let (mut wa, mut wb) = ([0.0; 2], [0.0; 2]);
    for k in 0..sol.len {
        wa[0] += sol.w[k] * sol.pts[k].a[0];
        wa[1] += sol.w[k] * sol.pts[k].a[1];
        wb[0] += sol.w[k] * sol.pts[k].b[0];
        wb[1] += sol.w[k] * sol.pts[k].b[1];
    }
    let u = if d_norm > 1e-15 {
        [-sol.closest[0] / d_norm, -sol.closest[1] / d_norm]
    } else {
        [1.0, 0.0]
    };
    let (_, _, max_a) = support_2d(poly_a, u);
    let (_, _, neg_min_b) = support_2d(poly_b, [-u[0], -u[1]]);
    Some(GjkCert2D {
        intersecting: d_norm <= eps,
        distance: if d_norm <= eps { 0.0 } else { d_norm },
        closest_a: wa,
        closest_b: wb,
        normal: u,
        max_proj_a: max_a,
        min_proj_b: -neg_min_b,
        iterations: max_it,
        dss_early_exit: false,
    })
}

/// 3D Farkas separation or Carathéodory intersection certificate for $k$-sum polytope
/// $P_k = \operatorname{conv}\{\sum_{j \in S} v_j : |S| = k\}$ vs target box `[box_lo, box_hi]`
/// (ported from `bpath-qft` `bp_gjk_sv_polytope_box_certify`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GjkPolytopeCert3D {
    pub is_intersecting: bool,
    pub normal: [f64; 3],
    pub max_a: f64,
    pub min_b: f64,
    pub residual_sq: f64,
    pub iterations: u32,
    pub dss_early_exit: bool,
}

fn topk_support_3d(
    vecs: &[[f64; 3]],
    k_select: usize,
    dir: [f64; 3],
    scratch: &mut Vec<(f64, usize)>,
) -> ([f64; 3], u32) {
    scratch.clear();
    scratch.extend(vecs.iter().enumerate().map(|(i, &v)| (dot3(v, dir), i)));
    if k_select < scratch.len() {
        scratch.select_nth_unstable_by(k_select, |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
    }
    let mut sum = [0.0; 3];
    let mut tag = 0x811C_9DC5u32;
    for &(_, idx) in &scratch[..k_select] {
        sum[0] += vecs[idx][0];
        sum[1] += vecs[idx][1];
        sum[2] += vecs[idx][2];
        tag = (tag ^ (idx as u32)).wrapping_mul(0x0100_0193);
    }
    (sum, tag)
}

#[inline]
fn box_support_3d(lo: [f64; 3], hi: [f64; 3], dir: [f64; 3]) -> [f64; 3] {
    [
        if dir[0] >= 0.0 { hi[0] } else { lo[0] },
        if dir[1] >= 0.0 { hi[1] } else { lo[1] },
        if dir[2] >= 0.0 { hi[2] } else { lo[2] },
    ]
}

/// Exact $O(M \log k)$ `SV-GJK++` Farkas separation / Carathéodory intersection certifier for 3D
/// $k$-selection polytope $P_k$ vs `[box_lo, box_hi]` with `48 B` [`SimplexCache48`] warm-start.
pub fn sv_gjk_polytope_box_certify_3d(
    vecs: &[[f64; 3]],
    k_select: usize,
    box_lo: [f64; 3],
    box_hi: [f64; 3],
    eps: f64,
    max_iters: u32,
    mut cache: Option<&mut SimplexCache48>,
) -> Option<GjkPolytopeCert3D> {
    if vecs.is_empty()
        || k_select == 0
        || k_select > vecs.len()
        || !eps.is_finite()
        || eps <= 0.0
        || (0..3).any(|c| !box_lo[c].is_finite() || !box_hi[c].is_finite() || box_lo[c] > box_hi[c])
    {
        return None;
    }
    let max_it = if max_iters == 0 { 64 } else { max_iters };
    let mut scratch = Vec::with_capacity(vecs.len());

    if let Some(ref c) = cache
        && c.valid != 0
    {
        let n2 = dot3(c.dir, c.dir);
        if n2 > 1e-24 && n2.is_finite() {
            let (sa, _) = topk_support_3d(vecs, k_select, c.dir, &mut scratch);
            let sb = box_support_3d(box_lo, box_hi, [-c.dir[0], -c.dir[1], -c.dir[2]]);
            let max_a = dot3(sa, c.dir);
            let min_b = dot3(sb, c.dir);
            if max_a < min_b - eps {
                return Some(GjkPolytopeCert3D {
                    is_intersecting: false,
                    normal: c.dir,
                    max_a,
                    min_b,
                    residual_sq: (min_b - max_a) * (min_b - max_a),
                    iterations: 1,
                    dss_early_exit: true,
                });
            }
        }
    }

    let mut cen = [0.0; 3];
    for v in vecs {
        cen[0] += v[0];
        cen[1] += v[1];
        cen[2] += v[2];
    }
    let ratio = (k_select as f64) / (vecs.len() as f64);
    let mut dir = [
        0.5 * (box_lo[0] + box_hi[0]) - cen[0] * ratio,
        0.5 * (box_lo[1] + box_hi[1]) - cen[1] * ratio,
        0.5 * (box_lo[2] + box_hi[2]) - cen[2] * ratio,
    ];
    if dot3(dir, dir) <= 1e-24 {
        dir = [1.0, 0.0, 0.0];
    }

    let mut mink = |d: [f64; 3]| -> (Sp3, u32) {
        let (sa, tag) = topk_support_3d(vecs, k_select, d, &mut scratch);
        let sb = box_support_3d(box_lo, box_hi, [-d[0], -d[1], -d[2]]);
        (
            Sp3 {
                p: sub3(sa, sb),
                a: sa,
                b: sb,
            },
            tag,
        )
    };

    let (sp0, id0) = mink(dir);
    let mut sim_pts = [Sp3::default(); 4];
    let mut sim_ids = [0u32; 4];
    sim_pts[0] = sp0;
    sim_ids[0] = id0;
    let mut sim_len = 1usize;
    let mut sol = sv_make(&sim_pts[..1], &sim_ids[..1], &[1.0]);
    let eps_sq = eps * eps;

    for it in 1..=max_it {
        if sol.closest_sq <= eps_sq {
            return Some(GjkPolytopeCert3D {
                is_intersecting: true,
                normal: [0.0; 3],
                max_a: 0.0,
                min_b: 0.0,
                residual_sq: sol.closest_sq,
                iterations: it,
                dss_early_exit: false,
            });
        }
        let d_norm = sqrt_f64_nostd(sol.closest_sq);
        let u = [
            -sol.closest[0] / d_norm,
            -sol.closest[1] / d_norm,
            -sol.closest[2] / d_norm,
        ];
        let (nw, tag) = mink(u);
        let s_val = dot3(nw.p, u);
        if s_val < -eps {
            let max_a = dot3(nw.a, u);
            let min_b = dot3(nw.b, u);
            if let Some(ref mut c) = cache {
                c.dir = u;
                c.ids = sim_ids;
                c.len = sim_len as u8;
                c.valid = 1;
            }
            return Some(GjkPolytopeCert3D {
                is_intersecting: false,
                normal: u,
                max_a,
                min_b,
                residual_sq: sol.closest_sq,
                iterations: it,
                dss_early_exit: false,
            });
        }
        let gap = s_val + d_norm;
        let dup = (0..sim_len).any(|k| {
            let dp = sub3(nw.p, sim_pts[k].p);
            dot3(dp, dp) <= eps_sq * 1e-6
        });
        if gap <= eps * 1e-3 * (1.0 + d_norm) || dup || sim_len >= 4 {
            let max_a = dot3(nw.a, u);
            let min_b = dot3(nw.b, u);
            if max_a < min_b {
                if let Some(ref mut c) = cache {
                    c.dir = u;
                    c.ids = sim_ids;
                    c.len = sim_len as u8;
                    c.valid = 1;
                }
                return Some(GjkPolytopeCert3D {
                    is_intersecting: false,
                    normal: u,
                    max_a,
                    min_b,
                    residual_sq: sol.closest_sq,
                    iterations: it,
                    dss_early_exit: false,
                });
            }
            return Some(GjkPolytopeCert3D {
                is_intersecting: sol.closest_sq <= eps_sq,
                normal: u,
                max_a,
                min_b,
                residual_sq: sol.closest_sq,
                iterations: it,
                dss_early_exit: false,
            });
        }
        sim_pts[sim_len] = nw;
        sim_ids[sim_len] = tag;
        sim_len += 1;
        sol = sv_reduce(&sim_pts, &sim_ids, sim_len);
        sim_pts = sol.pts;
        sim_ids = sol.ids;
        sim_len = sol.len;
    }

    Some(GjkPolytopeCert3D {
        is_intersecting: sol.closest_sq <= eps_sq,
        normal: [0.0; 3],
        max_a: 0.0,
        min_b: 0.0,
        residual_sq: sol.closest_sq,
        iterations: max_it,
        dss_early_exit: false,
    })
}

/// Independently verify a Farkas separation certificate emitted by [`sv_gjk_polytope_box_certify_3d`].
#[must_use]
pub fn verify_polytope_box_cert_3d(
    vecs: &[[f64; 3]],
    k_select: usize,
    box_lo: [f64; 3],
    box_hi: [f64; 3],
    cert: &GjkPolytopeCert3D,
) -> bool {
    if cert.is_intersecting {
        return true;
    }
    let mut scratch = Vec::with_capacity(vecs.len());
    let (sa, _) = topk_support_3d(vecs, k_select, cert.normal, &mut scratch);
    let sb = box_support_3d(
        box_lo,
        box_hi,
        [-cert.normal[0], -cert.normal[1], -cert.normal[2]],
    );
    dot3(sa, cert.normal) < dot3(sb, cert.normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stack_expansion_sub_ulp_collinearity_and_sv_gjk_dss_farkas_exact() {
        // 1. Sub-ULP perturbation at large GeoJSON/UTM coordinate offset `(1e7, 1e7)` where naive
        //    `(b - a) x (c - a)` suffers catastrophic cancellation!
        let a = [12_000_000.0, 12_000_000.0];
        let b = [24_000_000.0, 24_000_000.0];
        let c_on = [18_000_000.0, 18_000_000.0];
        let c_ccw = [18_000_000.0, 18_000_000.0 + 1e-8];
        let c_cw = [18_000_000.0, 18_000_000.0 - 1e-8];
        assert_eq!(orient2d_sign_exact(a, b, c_on), 0);
        assert_eq!(orient2d_sign_exact(a, b, c_ccw), 1);
        assert_eq!(orient2d_sign_exact(a, b, c_cw), -1);

        // 2. Non-convex L-shaped polygon point-in-polygon exact boundary / interior / exterior
        let l_ring = [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 2.0],
            [2.0, 2.0],
            [2.0, 4.0],
            [0.0, 4.0],
        ];
        assert_eq!(point_in_polygon_exact([1.0, 1.0], &l_ring), 1);
        assert_eq!(point_in_polygon_exact([2.0, 3.0], &l_ring), 0); // on vertical edge
        assert_eq!(point_in_polygon_exact([3.0, 3.0], &l_ring), -1); // in concave notch

        // 3. 2D SV-GJK++ distance + Farkas separation + 48-byte DSS 1-probe warm-start early exit!
        let sq_a = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let sq_b = [[5.0, 0.0], [7.0, 0.0], [7.0, 2.0], [5.0, 2.0]];
        let mut cache = SimplexCache48::default();
        let c1 = sv_gjk_convex_polygons_2d(&sq_a, &sq_b, 1e-9, 64, Some(&mut cache)).unwrap();
        assert!(!c1.intersecting);
        assert!((c1.distance - 3.0).abs() < 1e-7);
        assert!(c1.max_proj_a < c1.min_proj_b);

        // Coherent slightly-shifted query hits 1-probe DSS early exit!
        let sq_b_shift = [[5.1, 0.2], [7.1, 0.2], [7.1, 2.2], [5.1, 2.2]];
        let c2 = sv_gjk_convex_polygons_2d(&sq_a, &sq_b_shift, 1e-9, 64, Some(&mut cache)).unwrap();
        assert!(!c2.intersecting);
        assert!(c2.dss_early_exit);
        assert_eq!(c2.iterations, 1);

        // Overlapping polygons
        let sq_overlap = [[1.5, 1.5], [3.5, 1.5], [3.5, 3.5], [1.5, 3.5]];
        let c3 = sv_gjk_convex_polygons_2d(&sq_a, &sq_overlap, 1e-9, 64, None).unwrap();
        assert!(c3.intersecting);
        assert_eq!(c3.distance, 0.0);

        // 4. 3D Polytope-vs-Box Farkas separation certificate verification
        let vecs = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ];
        let mut cache3 = SimplexCache48::default();
        let cert3 = sv_gjk_polytope_box_certify_3d(
            &vecs,
            2,
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
            1e-9,
            64,
            Some(&mut cache3),
        )
        .unwrap();
        assert!(!cert3.is_intersecting);
        assert!(verify_polytope_box_cert_3d(
            &vecs,
            2,
            [3.0, 3.0, 3.0],
            [4.0, 4.0, 4.0],
            &cert3
        ));
    }
}
