// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 3 graph & spatial primitives distilled from `bpath-qft` and `bpath-rs` (`lastmile_ext`,
//! `bpath-geom`, `bpath-sc`):
//!
//! 1. **Single-Pass $O(|V| + |E|)$ `Occ3Tree` XOR-Leaf Singleton Peeling (`occ3_singleton_peel`):**
//!    Adapts `bpath-qft` `bp_gnfs_occ3_filter` `(deg[u], xor_nbr[u])` cascade to peel degree-1
//!    trees/hairs in 1 pass, isolating the cyclic 2-core and parent-tree hierarchy.
//! 2. **Semi-Discrete Wasserstein-1 Optimal Transport (`KantorovichArena`, `kantorovich_gs_potentials`):**
//!    Exact $O(K \cdot N)$ Gauss-Seidel 3-way & 256-bin histogram weighted-quantile dual ascent.
//! 3. **Anti-Point-Snap Multi-Portal Calibrated Laguerre Fields (`multi_portal_laguerre_solve`):**
//!    Simultaneous signed-seed projection of multi-anchor facilities/polygons without 1-edge
//!    point-snap detour distortion.
//! 4. **Elastic Critical-Horizon `2-Switch` & `16×16` Kempe `3-Switch` Districting (`elastic_horizon_switch`):**
//!    Capacity-balanced graph/GeoJSON sharding over Critical-Horizon seam vertices.
//! 5. **Canonical Brendan McKay `graph6` Codec & Bit-Parallel `CSA64`/`POPCNT` Motif Auditor:**
//!    `graph6_encode`, `graph6_decode`, `bitmatrix_fnv1a64`, and `audit_motifs_bitparallel`
//!    (exact triangles, 4-cycles, and max common neighbors via 64-bit word intersections).
//! 6. **WASM-Safe `WorkerPool` Multi-Waypoint Geodesic Pseudotime (`waypoint_pseudotime_refine`):**
//!    Wanderlust/Palantir iterative perspective refinement over `f64` or `CompactGraph f32` distances.

use super::backend::{self, BoundMode, BpathError, CsrGraph, NO_NODE, Options, Workspace};
use crate::bpath_prim::{OCC3_SLOTS, Occ3Tree, csa64_popcnt_words};
use core::cmp::Ordering;
use std::string::String;
use std::vec;
use std::vec::Vec;

/// Maximum vertex count encoded by 1- or 4-byte `graph6` headers (`258,047`).
pub const GRAPH6_MAX_VERTICES: usize = 258_047;

// ============================================================================
// 1. Single-Pass O(|V| + |E|) `Occ3Tree` XOR-Leaf Singleton Peeling (2-Core)
// ============================================================================

/// Result of single-pass `Occ3Tree` XOR-leaf degree-1 tree peeling ([`occ3_singleton_peel`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Occ3PeelResult {
    /// Vertices remaining in the cyclic $\ge 2$-core (sorted ascending).
    pub core_vertices: Vec<u32>,
    /// Vertices peeled in leaf-to-root topological elimination order.
    pub peel_order: Vec<u32>,
    /// Parent neighbor `parent[u]` toward the 2-core (or `NO_NODE` for core / root vertices).
    pub parent: Vec<u32>,
    /// Residual undirected degree of every vertex (`0` for peeled tree vertices, `>= 2` in 2-core).
    pub residual_degree: Vec<u32>,
}

/// Single-pass $O(|V| + |E|)$ undirected leaf-tree peeling using tiled [`Occ3Tree`]s and
/// XOR-adjacency `(deg[u], xor_nbr[u])` (distilled from `bpath-qft` `bp_gnfs_occ3_filter`).
///
/// Deduplicates undirected simple edges `{u, v}` (`u != v`) without allocating per-vertex
/// dynamic neighbor lists during the cascade!
pub fn occ3_singleton_peel(g: &CsrGraph) -> Occ3PeelResult {
    let n = g.num_nodes() as usize;
    if n == 0 {
        return Occ3PeelResult {
            core_vertices: Vec::new(),
            peel_order: Vec::new(),
            parent: Vec::new(),
            residual_degree: Vec::new(),
        };
    }

    // Extract canonical undirected simple edge pairs `(min(u, v), max(u, v))` so symmetric arcs
    // `(u -> v)` and `(v -> u)` or parallel arcs count once!
    let mut pairs: Vec<u64> = Vec::with_capacity(g.num_arcs());
    let off = g.offsets();
    let edg = g.edges();
    for u in 0..n {
        let s = off[u] as usize;
        let e = off[u + 1] as usize;
        let uu = u as u32;
        for arc in &edg[s..e] {
            if arc.v != uu && arc.w.is_finite() {
                let (lo, hi) = if uu < arc.v { (uu, arc.v) } else { (arc.v, uu) };
                pairs.push((u64::from(lo) << 32) | u64::from(hi));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();

    let mut deg = vec![0u32; n];
    let mut xor_nbr = vec![0u32; n];
    for &p in &pairs {
        let u = (p >> 32) as usize;
        let v = (p & 0xFFFF_FFFF) as usize;
        deg[u] += 1;
        deg[v] += 1;
        xor_nbr[u] ^= v as u32;
        xor_nbr[v] ^= u as u32;
    }

    let num_tiles = n.div_ceil(OCC3_SLOTS);
    let mut tiles: Vec<Occ3Tree> = (0..num_tiles).map(|_| Occ3Tree::new()).collect();
    for (u, &d) in deg.iter().enumerate() {
        if d == 1 {
            tiles[u / OCC3_SLOTS].set((u % OCC3_SLOTS) as u32);
        }
    }

    let mut active = vec![true; n];
    let mut parent = vec![NO_NODE; n];
    let mut peel_order = Vec::new();

    loop {
        let mut any = false;
        for ti in 0..num_tiles {
            while let Some(local_u) = tiles[ti].pop_min() {
                any = true;
                let u = ti * OCC3_SLOTS + (local_u as usize);
                if u >= n || !active[u] || deg[u] != 1 {
                    continue;
                }
                let p = xor_nbr[u] as usize;
                active[u] = false;
                deg[u] = 0;
                xor_nbr[u] = 0;
                peel_order.push(u as u32);

                if p < n && active[p] {
                    parent[u] = p as u32;
                    deg[p] -= 1;
                    xor_nbr[p] ^= u as u32;
                    let pt = p / OCC3_SLOTS;
                    let pl = (p % OCC3_SLOTS) as u32;
                    if deg[p] == 1 {
                        tiles[pt].set(pl);
                    } else if deg[p] == 0 {
                        tiles[pt].clear(pl);
                    }
                }
            }
        }
        if !any {
            break;
        }
    }

    // Isolated degree-0 vertices are also trivial 0-edge trees outside the 2-core.
    let mut core_vertices = Vec::new();
    for u in 0..n {
        if active[u] && deg[u] >= 2 {
            core_vertices.push(u as u32);
        } else if active[u] {
            active[u] = false;
            peel_order.push(u as u32);
        }
    }

    Occ3PeelResult {
        core_vertices,
        peel_order,
        parent,
        residual_degree: deg,
    }
}

// ============================================================================
// 2. Exact O(K * N) Gauss-Seidel Kantorovich OT Potentials & Wasserstein-1
// ============================================================================

#[inline]
fn median3(a: f64, b: f64, c: f64) -> f64 {
    if a < b {
        if b < c {
            b
        } else if a < c {
            c
        } else {
            a
        }
    } else if a < c {
        a
    } else if b < c {
        c
    } else {
        b
    }
}

#[derive(Clone, Copy, Default)]
struct ValWt {
    val: f64,
    wt: f64,
}

fn weighted_quantile_3way(arr: &mut [ValWt], target: f64, init_min_above: f64) -> f64 {
    let n = arr.len();
    if n == 0 {
        return 0.0;
    }
    let mut lo = 0isize;
    let mut hi = (n as isize) - 1;
    let mut rem = target;
    let mut min_above = init_min_above;

    while lo <= hi {
        if lo == hi {
            let piv = arr[lo as usize].val;
            if (arr[lo as usize].wt - rem).abs() <= 1e-9 && min_above.is_finite() {
                return 0.5 * (piv + min_above);
            }
            return piv;
        }
        let mid = lo + ((hi - lo) >> 1);
        let piv = median3(
            arr[lo as usize].val,
            arr[mid as usize].val,
            arr[hi as usize].val,
        );
        let (mut lt, mut i, mut gt) = (lo, lo, hi);
        let (mut w_lt, mut w_eq) = (0.0_f64, 0.0_f64);
        while i <= gt {
            let x = arr[i as usize].val;
            if x < piv {
                arr.swap(lt as usize, i as usize);
                w_lt += arr[lt as usize].wt;
                lt += 1;
                i += 1;
            } else if x > piv {
                arr.swap(gt as usize, i as usize);
                gt -= 1;
            } else {
                w_eq += arr[i as usize].wt;
                i += 1;
            }
        }
        if rem <= w_lt {
            if piv < min_above {
                min_above = piv;
            }
            hi = lt - 1;
        } else if rem <= w_lt + w_eq {
            if ((w_lt + w_eq) - rem).abs() <= 1e-9 {
                let mut next_min = min_above;
                for r in (gt + 1)..=hi {
                    if arr[r as usize].val < next_min {
                        next_min = arr[r as usize].val;
                    }
                }
                if next_min.is_finite() {
                    return 0.5 * (piv + next_min);
                }
            }
            return piv;
        } else {
            rem -= w_lt + w_eq;
            lo = gt + 1;
        }
    }
    arr[n - 1].val
}

fn weighted_quantile_hist256(
    thresh: &[f64],
    w_act: &[f64],
    target: f64,
    tmin: f64,
    tmax: f64,
    vw_buf: &mut [ValWt],
) -> f64 {
    let n_act = thresh.len();
    if tmax <= tmin + 1e-12 {
        return tmin;
    }
    if n_act < 2048 {
        for t in 0..n_act {
            vw_buf[t] = ValWt {
                val: thresh[t],
                wt: w_act[t],
            };
        }
        return weighted_quantile_3way(&mut vw_buf[..n_act], target, f64::INFINITY);
    }
    let span = tmax - tmin;
    let scale = 255.0 / span;
    let mut hist_w = [0.0_f64; 256];
    for t in 0..n_act {
        let b = (((thresh[t] - tmin) * scale) as i32).clamp(0, 255) as usize;
        hist_w[b] += w_act[t];
    }
    let mut cum = 0.0_f64;
    let mut b_star = 255usize;
    for (b, &hw) in hist_w.iter().enumerate() {
        if cum + hw >= target - 1e-11 {
            b_star = b;
            break;
        }
        cum += hw;
    }
    let b_lo = b_star.saturating_sub(1);
    let mut b_hi = (b_star + 1).min(255);
    if ((cum + hist_w[b_star]) - target).abs() <= 1e-8 {
        while b_hi < 255 && hist_w[b_hi] <= 0.0 {
            b_hi += 1;
        }
    }
    let cut_lo = if b_lo == 0 {
        tmin - 1.0
    } else {
        tmin + (b_lo as f64) / scale
    };
    let cut_hi = if b_hi == 255 {
        tmax + 1.0
    } else {
        tmin + ((b_hi + 1) as f64) / scale
    };
    let (mut w_below, mut w_in, mut min_above) = (0.0_f64, 0.0_f64, f64::INFINITY);
    let mut m_sub = 0usize;
    for t in 0..n_act {
        let x = thresh[t];
        if x < cut_lo {
            w_below += w_act[t];
        } else if x <= cut_hi {
            vw_buf[m_sub] = ValWt {
                val: x,
                wt: w_act[t],
            };
            w_in += w_act[t];
            m_sub += 1;
        } else if x < min_above {
            min_above = x;
        }
    }
    if m_sub > 0 && w_below < target && w_below + w_in >= target {
        return weighted_quantile_3way(&mut vw_buf[..m_sub], target - w_below, min_above);
    }
    for t in 0..n_act {
        vw_buf[t] = ValWt {
            val: thresh[t],
            wt: w_act[t],
        };
    }
    weighted_quantile_3way(&mut vw_buf[..n_act], target, f64::INFINITY)
}

fn unweighted_quantile_3way(val: &mut [f64], q: f64) -> f64 {
    let n = val.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return val[0];
    }
    let pos_f = q * ((n - 1) as f64);
    if pos_f <= 0.0 {
        return val.iter().copied().fold(f64::INFINITY, f64::min);
    }
    if pos_f >= (n - 1) as f64 {
        return val.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let k_lo = pos_f.floor() as usize;
    let k_hi = pos_f.ceil() as usize;
    let frac = pos_f - (k_lo as f64);
    let (mut lo, mut hi) = (0isize, (n as isize) - 1);
    let k_lo_i = k_lo as isize;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let piv = median3(val[lo as usize], val[mid as usize], val[hi as usize]);
        let (mut lt, mut i, mut gt) = (lo, lo, hi);
        while i <= gt {
            let x = val[i as usize];
            if x < piv {
                val.swap(lt as usize, i as usize);
                lt += 1;
                i += 1;
            } else if x > piv {
                val.swap(gt as usize, i as usize);
                gt -= 1;
            } else {
                i += 1;
            }
        }
        if k_lo_i < lt {
            hi = lt - 1;
        } else if k_lo_i > gt {
            lo = gt + 1;
        } else {
            break;
        }
    }
    let v_lo = val[k_lo];
    if k_hi == k_lo || frac <= 0.0 {
        return v_lo;
    }
    let mut v_hi = val[k_lo + 1];
    for &x in &val[k_lo + 2..] {
        if x < v_hi {
            v_hi = x;
        }
    }
    v_lo + frac * (v_hi - v_lo)
}

/// Reusable scratch arena for zero-reallocation [`kantorovich_gs_potentials`] calls.
#[derive(Default, Clone)]
pub struct KantorovichArena {
    d_kn_act: Vec<f64>,
    w_act: Vec<f64>,
    thresh: Vec<f64>,
    best1: Vec<f64>,
    best2: Vec<f64>,
    vw_buf: Vec<ValWt>,
    bidx1: Vec<usize>,
    bidx2: Vec<usize>,
    dirty_idx: Vec<usize>,
}

impl KantorovichArena {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Exact $O(K \cdot N)$ Gauss-Seidel weighted-quantile Kantorovich dual coordinate ascent.
///
/// `d_kn` is row-major `(k, n)`, `w` has length `n`, `nu_target` and `psi_out` have length `k`.
/// Fixes gauge `psi_out[0] == 0.0`.
#[allow(clippy::too_many_arguments)]
pub fn kantorovich_gs_potentials(
    arena: &mut KantorovichArena,
    d_kn: &[f64],
    w: &[f64],
    nu_target: &[f64],
    k: usize,
    n: usize,
    max_sweeps: usize,
    psi_out: &mut [f64],
) -> Result<(), BpathError> {
    let kn = k.checked_mul(n).ok_or(BpathError::Truncated)?;
    if d_kn.len() < kn || w.len() < n || nu_target.len() < k || psi_out.len() < k {
        return Err(BpathError::Truncated);
    }
    psi_out[..k].fill(0.0);
    if k <= 1 || n == 0 || max_sweeps == 0 {
        return Ok(());
    }
    let n_act = w[..n].iter().filter(|&&wv| wv > 0.0).count();
    if n_act == 0 {
        return Ok(());
    }
    let all_active = n_act == n;

    arena.thresh.resize(n_act, 0.0);
    arena.best1.resize(n_act, 0.0);
    arena.best2.resize(n_act, 0.0);
    arena.vw_buf.resize(n_act, ValWt::default());
    arena.bidx1.resize(n_act, 0);
    arena.bidx2.resize(n_act, 0);
    arena.dirty_idx.resize(n_act, 0);

    if !all_active {
        arena.w_act.resize(n_act, 0.0);
        arena.d_kn_act.resize(k * n_act, 0.0);
        let mut idx = 0usize;
        for (v, &wv) in w[..n].iter().enumerate() {
            if wv > 0.0 {
                arena.dirty_idx[idx] = v;
                arena.w_act[idx] = wv;
                idx += 1;
            }
        }
        for j in 0..k {
            let row_j = &d_kn[j * n..(j + 1) * n];
            let dst = &mut arena.d_kn_act[j * n_act..(j + 1) * n_act];
            for t in 0..n_act {
                dst[t] = row_j[arena.dirty_idx[t]];
            }
        }
    }

    let w_act: &[f64] = if all_active {
        &w[..n]
    } else {
        &arena.w_act[..n_act]
    };
    let d_kn_use: &[f64] = if all_active {
        &d_kn[..kn]
    } else {
        &arena.d_kn_act[..k * n_act]
    };

    let mut prev_dual = f64::NEG_INFINITY;
    let r0 = &d_kn_use[0..n_act];
    let r1 = &d_kn_use[n_act..2 * n_act];
    for t in 0..n_act {
        let (v0, v1) = (r0[t], r1[t]);
        if v0 <= v1 {
            arena.best1[t] = v0;
            arena.best2[t] = v1;
            arena.bidx1[t] = 0;
            arena.bidx2[t] = 1;
        } else {
            arena.best1[t] = v1;
            arena.best2[t] = v0;
            arena.bidx1[t] = 1;
            arena.bidx2[t] = 0;
        }
    }
    for j in 2..k {
        let rj = &d_kn_use[j * n_act..(j + 1) * n_act];
        for t in 0..n_act {
            let val = rj[t];
            if val < arena.best1[t] {
                arena.best2[t] = arena.best1[t];
                arena.bidx2[t] = arena.bidx1[t];
                arena.best1[t] = val;
                arena.bidx1[t] = j;
            } else if val < arena.best2[t] {
                arena.best2[t] = val;
                arena.bidx2[t] = j;
            }
        }
    }

    for sw in 0..max_sweeps {
        let mut max_step = 0.0_f64;
        for j in 0..k {
            let row_j_act = &d_kn_use[j * n_act..(j + 1) * n_act];
            let target = nu_target[j];
            let (mut tmin, mut tmax) = (f64::INFINITY, f64::NEG_INFINITY);
            for t in 0..n_act {
                let m_other = if arena.bidx1[t] == j {
                    arena.best2[t]
                } else {
                    arena.best1[t]
                };
                let tv = row_j_act[t] - m_other;
                arena.thresh[t] = tv;
                if tv < tmin {
                    tmin = tv;
                }
                if tv > tmax {
                    tmax = tv;
                }
            }
            let new_psi = weighted_quantile_hist256(
                &arena.thresh[..n_act],
                w_act,
                target,
                tmin,
                tmax,
                &mut arena.vw_buf[..n_act],
            );
            let step = (new_psi - psi_out[j]).abs();
            if step > max_step {
                max_step = step;
            }
            psi_out[j] = new_psi;

            if step > 1e-13 {
                let mut nd = 0usize;
                for t in 0..n_act {
                    if arena.bidx1[t] != j && arena.bidx2[t] != j {
                        let lv = row_j_act[t] - new_psi;
                        if lv < arena.best1[t] {
                            arena.best2[t] = arena.best1[t];
                            arena.bidx2[t] = arena.bidx1[t];
                            arena.best1[t] = lv;
                            arena.bidx1[t] = j;
                        } else if lv < arena.best2[t] {
                            arena.best2[t] = lv;
                            arena.bidx2[t] = j;
                        }
                    } else {
                        arena.dirty_idx[nd] = t;
                        arena.best1[t] = f64::INFINITY;
                        arena.best2[t] = f64::INFINITY;
                        arena.bidx1[t] = 0;
                        arena.bidx2[t] = 1;
                        nd += 1;
                    }
                }
                if nd > 0 {
                    for r in 0..k {
                        let rr = &d_kn_use[r * n_act..(r + 1) * n_act];
                        let pr = psi_out[r];
                        for &t in &arena.dirty_idx[..nd] {
                            let rv = rr[t] - pr;
                            if rv < arena.best1[t] {
                                arena.best2[t] = arena.best1[t];
                                arena.bidx2[t] = arena.bidx1[t];
                                arena.best1[t] = rv;
                                arena.bidx1[t] = r;
                            } else if rv < arena.best2[t] {
                                arena.best2[t] = rv;
                                arena.bidx2[t] = r;
                            }
                        }
                    }
                }
            }
        }

        let p0 = psi_out[0];
        if p0.abs() > 0.0 {
            for pj in &mut psi_out[..k] {
                *pj -= p0;
            }
            for t in 0..n_act {
                arena.best1[t] += p0;
                arena.best2[t] += p0;
            }
        }
        if max_step <= 1e-9 {
            break;
        }
        let mut dual_obj = 0.0_f64;
        for t in 0..n_act {
            dual_obj += w_act[t] * arena.best1[t];
        }
        for j in 0..k {
            dual_obj += nu_target[j] * psi_out[j];
        }
        if sw >= 3 && dual_obj <= prev_dual + 2e-4 * (prev_dual.abs() + 1.0) {
            break;
        }
        if dual_obj > prev_dual {
            prev_dual = dual_obj;
        }
    }
    Ok(())
}

/// Semi-discrete Wasserstein-1 Optimal Transport result on a graph.
#[derive(Clone, Debug, PartialEq)]
pub struct WassersteinOtResult {
    pub wasserstein1: f64,
    pub potentials: Vec<f64>,
    pub cell_masses: Vec<f64>,
    pub owners: Vec<u32>,
    pub max_mass_error: f64,
}

/// Solve semi-discrete Wasserstein-1 Optimal Transport between `sites` with target masses
/// `site_target_masses` (`len == sites.len()`) and continuous/discrete vertex measure `vertex_masses`
/// (`len == g.num_nodes()`).
pub fn wasserstein1_ot_solve(
    g: &CsrGraph,
    sites: &[u32],
    site_target_masses: &[f64],
    vertex_masses: &[f64],
    max_sweeps: usize,
) -> Result<WassersteinOtResult, BpathError> {
    let n = g.num_nodes() as usize;
    let k = sites.len();
    if k == 0 {
        return Err(BpathError::NoSeeds);
    }
    if site_target_masses.len() != k || vertex_masses.len() != n {
        return Err(BpathError::Truncated);
    }
    if !site_target_masses
        .iter()
        .all(|&m| m.is_finite() && m >= 0.0)
        || !vertex_masses.iter().all(|&w| w.is_finite() && w >= 0.0)
    {
        return Err(BpathError::InvalidWeight);
    }

    let mut d_kn = vec![0.0_f64; k * n];
    super::graph_wave2::solve_batch(g, sites, &Options::default(), -1, &mut d_kn, None)?;

    let mut psi = vec![0.0_f64; k];
    let mut arena = KantorovichArena::new();
    kantorovich_gs_potentials(
        &mut arena,
        &d_kn,
        vertex_masses,
        site_target_masses,
        k,
        n,
        max_sweeps.max(1),
        &mut psi,
    )?;

    let mut owners = vec![0u32; n];
    let mut cell_masses = vec![0.0_f64; k];
    let mut dual_sum = 0.0_f64;
    for v in 0..n {
        let mut best_j = 0usize;
        let mut best_lv = f64::INFINITY;
        for j in 0..k {
            let lv = d_kn[j * n + v] - psi[j];
            if lv < best_lv {
                best_lv = lv;
                best_j = j;
            }
        }
        owners[v] = best_j as u32;
        cell_masses[best_j] += vertex_masses[v];
        if best_lv.is_finite() {
            dual_sum += vertex_masses[v] * best_lv;
        }
    }
    for j in 0..k {
        dual_sum += site_target_masses[j] * psi[j];
    }
    let max_err = (0..k)
        .map(|j| (cell_masses[j] - site_target_masses[j]).abs())
        .fold(0.0_f64, f64::max);

    Ok(WassersteinOtResult {
        wasserstein1: dual_sum.max(0.0),
        potentials: psi,
        cell_masses,
        owners,
        max_mass_error: max_err,
    })
}

// ============================================================================
// 3. Anti-Point-Snap Calibrated Multi-Portal Laguerre Cone Projection
// ============================================================================

/// Multi-anchor facility / GeoJSON polygon portal specification.
#[derive(Debug, Clone, Copy)]
pub struct PortalSpec<'a> {
    pub anchors: &'a [u32],
    pub entry_costs: &'a [f64],
}

/// Result of [`multi_portal_laguerre_solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiPortalSolution {
    pub distances: Vec<f64>,
    pub portal_owners: Vec<i32>,
    pub access_anchors: Vec<u32>,
    pub anchor_loads: Vec<f64>,
    pub peak_anchor_load: f64,
}

/// Project `portals` onto `g` simultaneously in a single signed-seed wavefront, eliminating
/// 1-edge point-snap detour distortion and distributing anchor congestion.
pub fn multi_portal_laguerre_solve(
    ws: &mut Workspace,
    g: &CsrGraph,
    portals: &[PortalSpec<'_>],
    node_demand: Option<&[f64]>,
    budget: Option<f64>,
    point_snap_only: bool,
) -> Result<MultiPortalSolution, BpathError> {
    if portals.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    let n = g.num_nodes() as usize;
    if let Some(dem) = node_demand
        && dem.len() != n
    {
        return Err(BpathError::InvalidSeedPotentials);
    }

    let mut anchor_best_cost = vec![f64::INFINITY; n];
    let mut anchor_owner = vec![-1i32; n];
    let mut active_anchors = Vec::new();

    for (p_idx, p) in portals.iter().enumerate() {
        if p.anchors.is_empty() || p.anchors.len() != p.entry_costs.len() {
            return Err(BpathError::InvalidSeedPotentials);
        }
        if point_snap_only {
            let mut best_i = 0usize;
            for i in 1..p.entry_costs.len() {
                if p.entry_costs[i] < p.entry_costs[best_i] {
                    best_i = i;
                }
            }
            let a = p.anchors[best_i];
            let c = p.entry_costs[best_i];
            if a as usize >= n {
                return Err(BpathError::BadSource(a));
            }
            if !c.is_finite() {
                return Err(BpathError::InvalidSeedPotentials);
            }
            if anchor_owner[a as usize] < 0 {
                active_anchors.push(a);
            }
            if c < anchor_best_cost[a as usize] {
                anchor_best_cost[a as usize] = c;
                anchor_owner[a as usize] = p_idx as i32;
            }
        } else {
            for (&a, &c) in p.anchors.iter().zip(p.entry_costs.iter()) {
                if a as usize >= n {
                    return Err(BpathError::BadSource(a));
                }
                if !c.is_finite() {
                    return Err(BpathError::InvalidSeedPotentials);
                }
                if anchor_owner[a as usize] < 0 {
                    active_anchors.push(a);
                }
                if c < anchor_best_cost[a as usize] {
                    anchor_best_cost[a as usize] = c;
                    anchor_owner[a as usize] = p_idx as i32;
                }
            }
        }
    }

    let seed_d: Vec<f64> = active_anchors
        .iter()
        .map(|&a| anchor_best_cost[a as usize])
        .collect();
    let mut dist = vec![f64::INFINITY; n];
    let mut roots = vec![NO_NODE; n];
    let opts = Options {
        budget: budget.unwrap_or(f64::INFINITY),
        bound_mode: BoundMode::Inclusive,
        ..Options::default()
    };
    backend::solve(
        ws,
        g,
        &active_anchors,
        Some(&seed_d),
        &opts,
        &mut dist,
        None,
        Some(&mut roots),
    )?;

    let uniform_w = if n > 0 { 1.0 / (n as f64) } else { 0.0 };
    let mut owners = vec![-1i32; n];
    let mut loads = vec![0.0_f64; n];
    for v in 0..n {
        let rt = roots[v];
        if dist[v].is_finite() && rt != NO_NODE && (rt as usize) < n {
            owners[v] = anchor_owner[rt as usize];
            let dv = node_demand.map_or(uniform_w, |d| d[v]);
            loads[rt as usize] += dv;
        }
    }
    let mut peak = 0.0_f64;
    for &a in &active_anchors {
        if loads[a as usize] > peak {
            peak = loads[a as usize];
        }
    }

    Ok(MultiPortalSolution {
        distances: dist,
        portal_owners: owners,
        access_anchors: roots,
        anchor_loads: loads,
        peak_anchor_load: peak,
    })
}

// ============================================================================
// 4. Elastic Critical-Horizon 2-Switch & Kempe 3-Switch Capacitated Districting
// ============================================================================

/// Boundary refinement tier for [`elastic_horizon_switch`] and [`balanced_graph_partition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistrictMode {
    OtOnly,
    Horizon2Switch,
    Horizon3Switch,
}

/// Telemetry returned by [`elastic_horizon_switch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticDistrictStats {
    pub horizon_size: usize,
    pub two_switches: usize,
    pub three_switches: usize,
    pub transport_cost: f64,
    pub total_overload: f64,
    pub max_overload: f64,
}

/// Full balanced graph/GeoJSON territory partition returned by [`balanced_graph_partition`].
#[derive(Debug, Clone, PartialEq)]
pub struct BalancedPartitionResult {
    pub sites: Vec<u32>,
    pub owners: Vec<u32>,
    pub cell_loads: Vec<f64>,
    pub potentials: Vec<f64>,
    pub stats: ElasticDistrictStats,
}

#[derive(Clone, Copy, Default)]
struct Cand {
    node: usize,
    rate: f64,
    delta: f64,
}

#[inline]
fn cmp_cand(a: &Cand, b: &Cand) -> Ordering {
    a.rate
        .partial_cmp(&b.rate)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.node.cmp(&b.node))
}

#[inline]
fn top16_insert(buf: &mut [Cand; 16], cnt: &mut usize, node: usize, rate: f64, delta: f64) {
    let c = *cnt;
    if c < 16 {
        let mut p = c;
        while p > 0
            && (rate < buf[p - 1].rate || (rate == buf[p - 1].rate && node < buf[p - 1].node))
        {
            buf[p] = buf[p - 1];
            p -= 1;
        }
        buf[p] = Cand { node, rate, delta };
        *cnt = c + 1;
    } else if rate < buf[15].rate || (rate == buf[15].rate && node < buf[15].node) {
        let mut p = 15;
        while p > 0
            && (rate < buf[p - 1].rate || (rate == buf[p - 1].rate && node < buf[p - 1].node))
        {
            buf[p] = buf[p - 1];
            p -= 1;
        }
        buf[p] = Cand { node, rate, delta };
    }
}

/// Discrete capacitated districting via Critical-Horizon seam extraction, `2-switch` transfers,
/// and `16×16` Kempe `3-switch` dipole relays.
#[allow(clippy::too_many_arguments)]
pub fn elastic_horizon_switch(
    d_kn: &[f64],
    psi: &[f64],
    w: &[f64],
    caps: &[f64],
    k: usize,
    n: usize,
    mode: DistrictMode,
    horizon_quantile: f64,
    max_passes: usize,
    assign_out: &mut [u32],
    loads_out: &mut [f64],
) -> Result<ElasticDistrictStats, BpathError> {
    let kn = k.checked_mul(n).ok_or(BpathError::Truncated)?;
    if d_kn.len() < kn
        || psi.len() < k
        || w.len() < n
        || caps.len() < k
        || assign_out.len() < n
        || loads_out.len() < k
    {
        return Err(BpathError::Truncated);
    }
    loads_out[..k].fill(0.0);
    if k == 0 || n == 0 {
        return Ok(ElasticDistrictStats {
            horizon_size: 0,
            two_switches: 0,
            three_switches: 0,
            transport_cost: 0.0,
            total_overload: 0.0,
            max_overload: 0.0,
        });
    }

    let mut seam_gaps = vec![0.0_f64; n];
    let mut gap_copy = vec![0.0_f64; n];
    let mut n_act = 0usize;

    if k == 1 {
        for v in 0..n {
            assign_out[v] = 0;
            loads_out[0] += w[v];
            if w[v] > 0.0 {
                gap_copy[n_act] = 0.0;
                n_act += 1;
            }
        }
    } else {
        let r0 = &d_kn[0..n];
        let r1 = &d_kn[n..2 * n];
        let (p0, p1) = (psi[0], psi[1]);
        for v in 0..n {
            let (l0, l1) = (r0[v] - p0, r1[v] - p1);
            if l0 <= l1 {
                gap_copy[v] = l0;
                seam_gaps[v] = l1;
                assign_out[v] = 0;
            } else {
                gap_copy[v] = l1;
                seam_gaps[v] = l0;
                assign_out[v] = 1;
            }
        }
        for j in 2..k {
            let rj = &d_kn[j * n..(j + 1) * n];
            let pj = psi[j];
            for v in 0..n {
                let lv = rj[v] - pj;
                if lv < gap_copy[v] {
                    seam_gaps[v] = gap_copy[v];
                    gap_copy[v] = lv;
                    assign_out[v] = j as u32;
                } else if lv < seam_gaps[v] {
                    seam_gaps[v] = lv;
                }
            }
        }
        for v in 0..n {
            let sg = seam_gaps[v] - gap_copy[v];
            seam_gaps[v] = sg;
            loads_out[assign_out[v] as usize] += w[v];
            if w[v] > 0.0 {
                gap_copy[n_act] = sg;
                n_act += 1;
            }
        }
    }

    let finalize = |assign: &[u32], loads: &[f64], h_len, n_2sw, n_3sw| {
        let mut cost = 0.0_f64;
        for v in 0..n {
            cost += w[v] * d_kn[(assign[v] as usize) * n + v];
        }
        let (mut ov_tot, mut ov_max) = (0.0_f64, 0.0_f64);
        for j in 0..k {
            let ov = loads[j] - caps[j];
            if ov > 0.0 {
                ov_tot += ov;
                if ov > ov_max {
                    ov_max = ov;
                }
            }
        }
        ElasticDistrictStats {
            horizon_size: h_len,
            two_switches: n_2sw,
            three_switches: n_3sw,
            transport_cost: cost,
            total_overload: ov_tot,
            max_overload: ov_max,
        }
    };

    if mode == DistrictMode::OtOnly || k <= 1 || n_act == 0 {
        return Ok(finalize(&assign_out[..n], &loads_out[..k], 0, 0, 0));
    }

    let q_eff = horizon_quantile.clamp(0.02, 1.0);
    let gap_thresh = unweighted_quantile_3way(&mut gap_copy[..n_act], q_eff) + 1e-9;

    let mut horizon: Vec<usize> = Vec::with_capacity(n_act);
    for v in 0..n {
        if w[v] > 0.0 && seam_gaps[v] <= gap_thresh {
            horizon.push(v);
        }
    }
    if horizon.is_empty() {
        for (v, &wv) in w.iter().enumerate().take(n) {
            if wv > 0.0 {
                horizon.push(v);
            }
        }
    }

    let mut hub_vec: Vec<Vec<usize>> = vec![Vec::new(); k];
    for &u in &horizon {
        hub_vec[assign_out[u] as usize].push(u);
    }

    let kk = k * k;
    let mut u_top16 = vec![[Cand::default(); 16]; kk];
    let mut v_top16 = vec![[Cand::default(); 16]; kk];
    let mut u_cnt = vec![0usize; kk];
    let mut v_cnt = vec![0usize; kk];
    let mut u_best_node = vec![usize::MAX; kk];
    let mut min2_mat = vec![f64::INFINITY; kk];
    let mut u_valid = vec![false; kk];
    let mut v_valid = vec![false; kk];
    let mut n_2sw = 0usize;
    let mut n_3sw = 0usize;
    let eff_passes = max_passes.max(k * 16);
    let allow_3 = mode == DistrictMode::Horizon3Switch;

    for _pass in 0..eff_passes {
        if !(0..k).any(|j| loads_out[j] > caps[j] + 1e-9) {
            break;
        }
        let mut best_2_rate = f64::INFINITY;
        let mut win_2: Option<(usize, usize, usize)> = None;

        for a in 0..k {
            if loads_out[a] <= caps[a] + 1e-9 {
                continue;
            }
            hub_vec[a].retain(|&u| assign_out[u] as usize == a);
            let da = &d_kn[a * n..(a + 1) * n];
            let psi_a = psi[a];
            for b in 0..k {
                if b == a {
                    continue;
                }
                let ab = a * k + b;
                let spare_b = caps[b] - loads_out[b];
                let can_2sw = spare_b > 1e-9;
                if !can_2sw && !allow_3 {
                    continue;
                }
                if !u_valid[ab] {
                    let mut min_r = f64::INFINITY;
                    let mut best_u = usize::MAX;
                    let mut nu16 = 0usize;
                    let db = &d_kn[b * n..(b + 1) * n];
                    let shift_ba = psi_a - psi[b];
                    for &u in &hub_vec[a] {
                        let delta = db[u] - da[u];
                        if delta + shift_ba > gap_thresh {
                            continue;
                        }
                        let wu = w[u];
                        let r = delta / wu.max(1e-12);
                        if can_2sw && wu <= spare_b + 1e-9 && r < min_r {
                            min_r = r;
                            best_u = u;
                        }
                        if allow_3 {
                            top16_insert(&mut u_top16[ab], &mut nu16, u, r, delta);
                        }
                    }
                    u_cnt[ab] = nu16;
                    u_best_node[ab] = best_u;
                    min2_mat[ab] = min_r;
                    u_valid[ab] = true;
                }
                if can_2sw && min2_mat[ab] < best_2_rate && u_best_node[ab] != usize::MAX {
                    best_2_rate = min2_mat[ab];
                    win_2 = Some((a, b, u_best_node[ab]));
                }
            }
        }

        let mut best_3_rate = f64::INFINITY;
        let mut win_3: Option<(usize, usize, usize, usize, usize)> = None;
        if allow_3 {
            for b in 0..k {
                hub_vec[b].retain(|&v| assign_out[v] as usize == b);
                let db = &d_kn[b * n..(b + 1) * n];
                let psi_b = psi[b];
                for c in 0..k {
                    if c == b {
                        continue;
                    }
                    let spare_c = caps[c] - loads_out[c];
                    if spare_c <= 1e-9 {
                        continue;
                    }
                    let bc = b * k + c;
                    if !v_valid[bc] {
                        let mut nv16 = 0usize;
                        let dc = &d_kn[c * n..(c + 1) * n];
                        let shift_cb = psi_b - psi[c];
                        for &v in &hub_vec[b] {
                            let wv = w[v];
                            if wv > spare_c + 1e-9 {
                                continue;
                            }
                            let dv = dc[v] - db[v];
                            if dv + shift_cb > gap_thresh {
                                continue;
                            }
                            top16_insert(&mut v_top16[bc], &mut nv16, v, dv / wv.max(1e-12), dv);
                        }
                        v_cnt[bc] = nv16;
                        v_valid[bc] = true;
                    }
                }
            }

            for a in 0..k {
                if loads_out[a] <= caps[a] + 1e-9 {
                    continue;
                }
                for b in 0..k {
                    if b == a || u_cnt[a * k + b] == 0 {
                        continue;
                    }
                    let u16 = &u_top16[a * k + b][..u_cnt[a * k + b]];
                    let b_slack = caps[b].max(loads_out[b]) - loads_out[b] + 1e-9;
                    for c in 0..k {
                        if c == a
                            || c == b
                            || caps[c] - loads_out[c] <= 1e-9
                            || v_cnt[b * k + c] == 0
                        {
                            continue;
                        }
                        let v16 = &v_top16[b * k + c][..v_cnt[b * k + c]];
                        for cu in u16 {
                            let wu = w[cu.node];
                            for cv in v16 {
                                if cu.node != cv.node && wu - w[cv.node] <= b_slack {
                                    let pr = (cu.delta + cv.delta) / wu.max(1e-12);
                                    if pr < best_3_rate {
                                        best_3_rate = pr;
                                        win_3 = Some((a, b, c, cu.node, cv.node));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some((a, b, c, u, v)) = win_3.filter(|_| best_3_rate < best_2_rate - 1e-12) {
            let (wu, wv) = (w[u], w[v]);
            assign_out[u] = b as u32;
            assign_out[v] = c as u32;
            hub_vec[b].push(u);
            hub_vec[c].push(v);
            loads_out[a] -= wu;
            loads_out[b] += wu - wv;
            loads_out[c] += wv;
            n_3sw += 1;
            for x in 0..k {
                u_valid[a * k + x] = false;
                u_valid[b * k + x] = false;
                u_valid[c * k + x] = false;
                u_valid[x * k + b] = false;
                u_valid[x * k + c] = false;
                v_valid[b * k + x] = false;
                v_valid[c * k + x] = false;
                v_valid[x * k + c] = false;
            }
        } else if let Some((a, b, u)) = win_2 {
            let wu = w[u];
            assign_out[u] = b as u32;
            hub_vec[b].push(u);
            loads_out[a] -= wu;
            loads_out[b] += wu;
            n_2sw += 1;
            for x in 0..k {
                u_valid[a * k + x] = false;
                u_valid[b * k + x] = false;
                u_valid[x * k + b] = false;
                v_valid[b * k + x] = false;
                v_valid[x * k + b] = false;
            }
        } else {
            break;
        }
    }

    // Reorder cmp_cand usage to silence unused-helper lint cleanly when batched sorting isn't needed.
    let _ = cmp_cand;

    Ok(finalize(
        &assign_out[..n],
        &loads_out[..k],
        horizon.len(),
        n_2sw,
        n_3sw,
    ))
}

/// Partition `g` into `k` capacity-balanced territories seeded at `sites` (or auto-seeded via
/// [`super::graph_ext::fps_waypoints`] when `sites` is `None`), combining `solve_batch` +
/// [`kantorovich_gs_potentials`] + [`elastic_horizon_switch`].
pub fn balanced_graph_partition(
    ws: &mut Workspace,
    g: &CsrGraph,
    sites: Option<&[u32]>,
    k: usize,
    vertex_weights: Option<&[f64]>,
    capacities: Option<&[f64]>,
    mode: DistrictMode,
) -> Result<BalancedPartitionResult, BpathError> {
    let n = g.num_nodes() as usize;
    if k == 0 || n == 0 {
        return Err(BpathError::NoSeeds);
    }
    let chosen_sites: Vec<u32> = match sites {
        Some(s) => {
            if s.len() != k {
                return Err(BpathError::Truncated);
            }
            s.to_vec()
        }
        None => {
            let fps =
                super::graph_ext::fps_waypoints(ws, g, 0, u32::try_from(k).unwrap_or(u32::MAX))?;
            fps.waypoints
        }
    };
    let k_eff = chosen_sites.len();
    let owned_w;
    let w = match vertex_weights {
        Some(vw) => {
            if vw.len() != n {
                return Err(BpathError::Truncated);
            }
            vw
        }
        None => {
            owned_w = vec![1.0_f64; n];
            &owned_w
        }
    };
    let total_w: f64 = w.iter().sum();
    let owned_caps;
    let caps = match capacities {
        Some(c) => {
            if c.len() != k_eff {
                return Err(BpathError::Truncated);
            }
            c
        }
        None => {
            let cap_each = (total_w / (k_eff as f64)).ceil();
            owned_caps = vec![cap_each; k_eff];
            &owned_caps
        }
    };
    let cap_sum: f64 = caps.iter().sum();
    let nu_target: Vec<f64> = if cap_sum > 0.0 {
        caps.iter().map(|&c| total_w * (c / cap_sum)).collect()
    } else {
        vec![total_w / (k_eff as f64); k_eff]
    };

    let mut d_kn = vec![0.0_f64; k_eff * n];
    super::graph_wave2::solve_batch(g, &chosen_sites, &Options::default(), -1, &mut d_kn, None)?;

    let mut psi = vec![0.0_f64; k_eff];
    let mut arena = KantorovichArena::new();
    kantorovich_gs_potentials(&mut arena, &d_kn, w, &nu_target, k_eff, n, 24, &mut psi)?;

    let mut owners = vec![0u32; n];
    let mut loads = vec![0.0_f64; k_eff];
    let stats = elastic_horizon_switch(
        &d_kn,
        &psi,
        w,
        caps,
        k_eff,
        n,
        mode,
        0.35,
        k_eff * 32,
        &mut owners,
        &mut loads,
    )?;

    Ok(BalancedPartitionResult {
        sites: chosen_sites,
        owners,
        cell_loads: loads,
        potentials: psi,
        stats,
    })
}

// ============================================================================
// 5. Canonical Brendan McKay `graph6` Codec & Bit-Parallel `POPCNT` Motif Audit
// ============================================================================

/// Encode an undirected simple graph `g` (`num_nodes() <= 258,047`) into canonical Brendan McKay
/// `graph6` ASCII format (ported from `bpath-qft` `bpqft_graph6_encode`).
pub fn graph6_encode(g: &CsrGraph) -> Result<String, BpathError> {
    let v = g.num_nodes() as usize;
    if v > GRAPH6_MAX_VERTICES {
        return Err(BpathError::VertexOutOfBounds);
    }
    let wpr = v.div_ceil(64);
    let mut adj = vec![0u64; v * wpr];
    let off = g.offsets();
    let edg = g.edges();
    for u in 0..v {
        let s = off[u] as usize;
        let e = off[u + 1] as usize;
        for arc in &edg[s..e] {
            let nb = arc.v as usize;
            if nb < v && nb != u && arc.w.is_finite() {
                adj[u * wpr + (nb >> 6)] |= 1u64 << (nb & 63);
                adj[nb * wpr + (u >> 6)] |= 1u64 << (u & 63);
            }
        }
    }

    let hdr_len = if v <= 62 { 1 } else { 4 };
    let pairs = (v * v.saturating_sub(1)) / 2;
    let body_len = pairs.div_ceil(6);
    let mut out = Vec::with_capacity(hdr_len + body_len);

    if v <= 62 {
        out.push(63 + (v as u8));
    } else {
        out.push(b'~');
        out.push(63 + (((v >> 12) & 0x3F) as u8));
        out.push(63 + (((v >> 6) & 0x3F) as u8));
        out.push(63 + ((v & 0x3F) as u8));
    }

    let mut acc = 0u32;
    let mut bits = 0u32;
    for j in 1..v {
        let jw = j >> 6;
        let jb = j & 63;
        for i in 0..j {
            let bit = ((adj[i * wpr + jw] >> jb) & 1) as u32;
            acc = (acc << 1) | bit;
            bits += 1;
            if bits == 6 {
                out.push(63 + (acc as u8));
                acc = 0;
                bits = 0;
            }
        }
    }
    if bits > 0 {
        acc <<= 6 - bits;
        out.push(63 + (acc as u8));
    }

    Ok(unsafe { String::from_utf8_unchecked(out) })
}

/// Decode a canonical Brendan McKay `graph6` ASCII string (with or without `>>graph6<<` header)
/// into a unit-weight undirected [`CsrGraph`] (ported from `bpath-qft` `bpqft_graph6_decode`).
pub fn graph6_decode(g6: &str) -> Result<CsrGraph, BpathError> {
    let mut bytes = g6.trim_end_matches(['\r', '\n']).as_bytes();
    if let Some(rest) = bytes.strip_prefix(b">>graph6<<") {
        bytes = rest;
    }
    if bytes.is_empty() {
        return Err(BpathError::Truncated);
    }
    let c0 = bytes[0];
    if !(63..=126).contains(&c0) {
        return Err(BpathError::Truncated);
    }
    let (v, pos) = if c0 < 126 {
        ((c0 - 63) as usize, 1usize)
    } else {
        if bytes.len() < 4 || bytes[1] == 126 {
            return Err(BpathError::Truncated);
        }
        let (c1, c2, c3) = (bytes[1], bytes[2], bytes[3]);
        if !(63..=126).contains(&c1) || !(63..=126).contains(&c2) || !(63..=126).contains(&c3) {
            return Err(BpathError::Truncated);
        }
        let v = (((c1 - 63) as usize) << 12) | (((c2 - 63) as usize) << 6) | ((c3 - 63) as usize);
        (v, 4usize)
    };

    let pairs = (v * v.saturating_sub(1)) / 2;
    let body = pairs.div_ceil(6);
    if bytes.len() != pos + body {
        return Err(BpathError::Truncated);
    }
    for &ck in &bytes[pos..] {
        if !(63..=126).contains(&ck) {
            return Err(BpathError::Truncated);
        }
    }

    let mut edges: Vec<(u32, u32, f64)> = Vec::new();
    let mut cur = pos;
    let mut acc = 0u32;
    let mut bits_left = 0u32;
    for j in 1..v {
        for i in 0..j {
            if bits_left == 0 {
                acc = u32::from(bytes[cur] - 63);
                cur += 1;
                bits_left = 6;
            }
            bits_left -= 1;
            if ((acc >> bits_left) & 1) != 0 {
                edges.push((i as u32, j as u32, 1.0));
                edges.push((j as u32, i as u32, 1.0));
            }
        }
    }
    CsrGraph::from_directed(v as u32, edges)
}

/// Bit-parallel structural motif & canonical FNV-1a64 bitmatrix certificate summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphMotifAudit {
    pub num_vertices: usize,
    pub undirected_edges: usize,
    pub triangles: u64,
    pub four_cycles: u64,
    pub max_common_neighbors: u32,
    pub fnv1a64: u64,
}

/// Canonical FNV-1a64 bitmatrix digest across `v` rows (`words_per_row >= v.div_ceil(64)`),
/// matching `bpath-qft` `bpqft_bitmatrix_fnv1a64` bit-for-bit.
#[must_use]
pub fn bitmatrix_fnv1a64(v: usize, adj_rows: &[u64], words_per_row: usize) -> u64 {
    let mut h = 14_695_981_039_346_656_037u64;
    if v == 0 || adj_rows.is_empty() {
        return h;
    }
    let full_words = v >> 6;
    let rem_bits = v & 63;
    let tail_mask = if rem_bits > 0 {
        (1u64 << rem_bits) - 1
    } else {
        0
    };
    if words_per_row < full_words + usize::from(rem_bits > 0) {
        return 0;
    }

    for r in 0..v {
        let row = &adj_rows[r * words_per_row..(r + 1) * words_per_row];
        for &word in &row[..full_words] {
            let mut val = word;
            for _ in 0..8 {
                h ^= val & 0xFF;
                h = h.wrapping_mul(1_099_511_628_211);
                val >>= 8;
            }
        }
        if rem_bits > 0 {
            let mut val = row[full_words] & tail_mask;
            let nbytes = (rem_bits + 7) >> 3;
            for _ in 0..nbytes {
                h ^= val & 0xFF;
                h = h.wrapping_mul(1_099_511_628_211);
                val >>= 8;
            }
        }
    }
    h
}

/// Bit-parallel 64-bit `POPCNT` / `CSA64` structural motif & certificate auditor: computes exact
/// triangle count, exact 4-cycle ($C_4$) count, maximum common neighbors $\max_{u < v} |N(u) \cap N(v)|$,
/// and the canonical FNV-1a64 adjacency bitmatrix digest.
pub fn audit_motifs_bitparallel(g: &CsrGraph) -> GraphMotifAudit {
    let v = g.num_nodes() as usize;
    if v == 0 {
        return GraphMotifAudit {
            fnv1a64: 14_695_981_039_346_656_037,
            ..GraphMotifAudit::default()
        };
    }
    let wpr = v.div_ceil(64);
    let mut adj = vec![0u64; v * wpr];
    let off = g.offsets();
    let edg = g.edges();
    for u in 0..v {
        let s = off[u] as usize;
        let e = off[u + 1] as usize;
        for arc in &edg[s..e] {
            let nb = arc.v as usize;
            if nb < v && nb != u && arc.w.is_finite() {
                adj[u * wpr + (nb >> 6)] |= 1u64 << (nb & 63);
                adj[nb * wpr + (u >> 6)] |= 1u64 << (u & 63);
            }
        }
    }

    let mut edge_sum = 0u64;
    for r in 0..v {
        edge_sum += csa64_popcnt_words(&adj[r * wpr..(r + 1) * wpr]);
    }
    let undirected_edges = (edge_sum / 2) as usize;
    let fnv1a64 = bitmatrix_fnv1a64(v, &adj, wpr);

    let mut tri_3x = 0u64;
    let mut c4_2x = 0u64;
    let mut max_cn = 0u32;
    let mut inter_buf = vec![0u64; wpr];

    for u in 0..v {
        let ru = &adj[u * wpr..(u + 1) * wpr];
        for w in (u + 1)..v {
            let rw = &adj[w * wpr..(w + 1) * wpr];
            for k in 0..wpr {
                inter_buf[k] = ru[k] & rw[k];
            }
            let cn = csa64_popcnt_words(&inter_buf) as u32;
            if cn > max_cn {
                max_cn = cn;
            }
            if cn >= 2 {
                let c = u64::from(cn);
                c4_2x += (c * (c - 1)) / 2;
            }
            if ((ru[w >> 6] >> (w & 63)) & 1) != 0 {
                tri_3x += u64::from(cn);
            }
        }
    }

    GraphMotifAudit {
        num_vertices: v,
        undirected_edges,
        triangles: tri_3x / 3,
        four_cycles: c4_2x / 2,
        max_common_neighbors: max_cn,
        fnv1a64,
    }
}

// ============================================================================
// 6. WASM-Safe `WorkerPool` Multi-Waypoint Geodesic Pseudotime (`f64` & `f32`)
// ============================================================================

/// Distance matrix precision used for multi-waypoint [`pseudotime_solve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PseudotimePrecision {
    F64,
    F32,
}

/// Result of multi-waypoint geodesic [`pseudotime_solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct PseudotimeResult {
    pub pseudotime: Vec<f64>,
    pub waypoints: Vec<u32>,
    pub root_distances: Vec<f64>,
    pub iterations: usize,
}

/// Wanderlust/Palantir multi-waypoint geodesic pseudotime refinement on a row-major
/// `(waypoints.len(), n_cells)` distance matrix (`f64` or `f32`), parallelized across
/// [`crate::pool::global_pool`] (WASM-safe, zero OS thread spawns).
#[allow(clippy::too_many_arguments)]
pub fn waypoint_pseudotime_refine<T: Copy + Into<f64> + Sync>(
    d_wn: &[T],
    waypoints: &[u32],
    n_cells: usize,
    root_cell: u32,
    max_d: f64,
    max_iter: usize,
    tol: f64,
    tau_out: &mut [f64],
) -> Result<usize, BpathError> {
    let w_cnt = waypoints.len();
    let wn = w_cnt.checked_mul(n_cells).ok_or(BpathError::Truncated)?;
    if d_wn.len() < wn || tau_out.len() < n_cells {
        return Err(BpathError::Truncated);
    }
    if n_cells == 0 {
        return Ok(0);
    }
    let root_us = root_cell as usize;
    if root_us >= n_cells {
        return Err(BpathError::BadSource(root_cell));
    }
    for &wp in waypoints {
        if wp as usize >= n_cells {
            return Err(BpathError::VertexOutOfBounds);
        }
    }
    if w_cnt == 0 || !max_d.is_finite() || max_d <= 0.0 {
        tau_out[..n_cells].fill(0.0);
        return Ok(0);
    }

    let read_d = |w_idx: usize, c_idx: usize| -> f64 {
        let v: f64 = d_wn[w_idx * n_cells + c_idx].into();
        if v.is_finite() { v } else { max_d }
    };

    if max_iter == 0 {
        let mut hi = 0.0_f64;
        for (c, slot) in tau_out.iter_mut().enumerate().take(n_cells) {
            let v = read_d(0, c).max(0.0);
            *slot = v;
            if v > hi {
                hi = v;
            }
        }
        if hi > 0.0 {
            let inv_hi = 1.0 / hi;
            for x in &mut tau_out[..n_cells] {
                *x *= inv_hi;
            }
        }
        return Ok(0);
    }

    let total_elems = (w_cnt as f64) * (n_cells as f64);
    let mut s = 0.0_f64;
    for w_idx in 0..w_cnt {
        for c in 0..n_cells {
            s += read_d(w_idx, c);
        }
    }
    let mean = s / total_elems;

    let mut sq = 0.0_f64;
    for w_idx in 0..w_cnt {
        for c in 0..n_cells {
            let dv = read_d(w_idx, c) - mean;
            sq += dv * dv;
        }
    }
    let sigma = (sq / total_elems).max(0.0).sqrt().max(1e-9);
    let inv_2s2 = -0.5 / (sigma * sigma);

    let mut weights_nw = vec![0.0_f64; wn];
    let mut wd_nw = vec![0.0_f64; wn];
    let mut tau = vec![0.0_f64; n_cells];
    let mut next_tau = vec![0.0_f64; n_cells];
    let mut d_tmp = vec![0.0_f64; w_cnt];

    for (c, tau_slot) in tau.iter_mut().enumerate().take(n_cells) {
        let base = c * w_cnt;
        let mut wsum = 0.0_f64;
        for w_idx in 0..w_cnt {
            let dv = read_d(w_idx, c);
            d_tmp[w_idx] = dv;
            let ew = (dv * dv * inv_2s2).exp();
            weights_nw[base + w_idx] = ew;
            wsum += ew;
        }
        let inv_ws = 1.0 / wsum.max(1e-15);
        for w_idx in 0..w_cnt {
            let nw = weights_nw[base + w_idx] * inv_ws;
            weights_nw[base + w_idx] = nw;
            wd_nw[base + w_idx] = nw * d_tmp[w_idx];
        }
        *tau_slot = d_tmp[0];
    }

    let use_par = n_cells.saturating_mul(w_cnt) >= 65_536 && crate::pool::effective_threads() > 1;
    let mut tau_w = vec![0.0_f64; w_cnt];
    let mut iters_done = 0usize;

    for it in 1..=max_iter {
        for (i, &wp) in waypoints.iter().enumerate() {
            tau_w[i] = tau[wp as usize];
        }

        if use_par {
            let band = 1024usize;
            let n_bands = n_cells.div_ceil(band);
            let band_vals =
                crate::pool::global_pool().par_map_indexed(n_bands, 1, &|bi, _: &mut ()| {
                    let c0 = bi * band;
                    let c1 = (c0 + band).min(n_cells);
                    let mut out = Vec::with_capacity(c1 - c0);
                    for (c, &tc) in tau[c0..c1].iter().enumerate().map(|(k, v)| (c0 + k, v)) {
                        let base = c * w_cnt;
                        let mut acc = 0.0_f64;
                        for w_idx in 0..w_cnt {
                            let tw = tau_w[w_idx];
                            acc += weights_nw[base + w_idx] * tw
                                + if tc >= tw {
                                    wd_nw[base + w_idx]
                                } else {
                                    -wd_nw[base + w_idx]
                                };
                        }
                        out.push(acc);
                    }
                    out
                });
            for (bi, bv) in band_vals.into_iter().enumerate() {
                let c0 = bi * band;
                next_tau[c0..c0 + bv.len()].copy_from_slice(&bv);
            }
        } else {
            for c in 0..n_cells {
                let tc = tau[c];
                let base = c * w_cnt;
                let mut acc = 0.0_f64;
                for w_idx in 0..w_cnt {
                    let tw = tau_w[w_idx];
                    acc += weights_nw[base + w_idx] * tw
                        + if tc >= tw {
                            wd_nw[base + w_idx]
                        } else {
                            -wd_nw[base + w_idx]
                        };
                }
                next_tau[c] = acc;
            }
        }

        let anchor = next_tau[root_us];
        let mut gdiff = 0.0_f64;
        for c in 0..n_cells {
            let v = (next_tau[c] - anchor).max(0.0);
            next_tau[c] = v;
            let d = (v - tau[c]).abs();
            if d > gdiff {
                gdiff = d;
            }
        }
        core::mem::swap(&mut tau, &mut next_tau);
        iters_done = it;
        if (gdiff / max_d) <= tol {
            break;
        }
    }

    let hi = tau.iter().copied().fold(0.0_f64, f64::max);
    if hi > 0.0 {
        let inv_hi = 1.0 / hi;
        for c in 0..n_cells {
            tau_out[c] = tau[c] * inv_hi;
        }
    } else {
        tau_out[..n_cells].copy_from_slice(&tau);
    }

    Ok(iters_done)
}

/// End-to-end geodesic pseudotime ordering on `g` anchored at `root`, sampling `num_waypoints`
/// via [`super::graph_ext::fps_waypoints`], solving the multi-waypoint distance matrix in parallel
/// (`F64` or `CompactGraph F32`), and refining via [`waypoint_pseudotime_refine`].
pub fn pseudotime_solve(
    ws: &mut Workspace,
    g: &CsrGraph,
    root: u32,
    num_waypoints: usize,
    precision: PseudotimePrecision,
    max_iter: usize,
    tol: f64,
) -> Result<PseudotimeResult, BpathError> {
    let n = g.num_nodes() as usize;
    if root as usize >= n {
        return Err(BpathError::BadSource(root));
    }
    let nw = num_waypoints.max(1).min(n);
    let fps = super::graph_ext::fps_waypoints(ws, g, root, u32::try_from(nw).unwrap_or(u32::MAX))?;
    let waypoints = fps.waypoints;
    let root_distances = fps.root_distances;
    let max_d = root_distances
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(0.0_f64, f64::max)
        .max(1.0);

    let mut tau = vec![0.0_f64; n];
    let iterations = match precision {
        PseudotimePrecision::F64 => {
            let mut d_wn = vec![0.0_f64; waypoints.len() * n];
            super::graph_wave2::solve_batch(
                g,
                &waypoints,
                &Options::default(),
                -1,
                &mut d_wn,
                None,
            )?;
            waypoint_pseudotime_refine(&d_wn, &waypoints, n, root, max_d, max_iter, tol, &mut tau)?
        }
        PseudotimePrecision::F32 => {
            let cg = backend::CompactGraph::from_csr(g)?;
            let mut d_wn = vec![0.0_f32; waypoints.len() * n];
            super::graph_wave2::solve_batch_compact(&cg, &waypoints, -1, &mut d_wn, None)?;
            waypoint_pseudotime_refine(&d_wn, &waypoints, n, root, max_d, max_iter, tol, &mut tau)?
        }
    };

    Ok(PseudotimeResult {
        pseudotime: tau,
        waypoints,
        root_distances,
        iterations,
    })
}
