// SPDX-License-Identifier: AGPL-3.0-only

//! Distilled `bpath-rs v0.5.0` ALT (`A*` + Landmarks + Triangle inequality), Graph Analytics,
//! and Tesla/Venturi Fluidic primitives over `tanukijson::graph`:
//!
//! - **Parallel & Symmetric [`Landmarks`]**: Voronoi-pruned `Radix16` farthest-point landmark
//!   selection ($O(H_k \cdot (V + E))$), multi-core parallel shortest-path tree construction on
//!   [`crate::pool::global_pool`], `-50%` RAM single-table symmetric storage for undirected
//!   graphs, and 64-lane bitmask dynamic weight-decrease repair.
//! - **512-Bit `AVX-512F` (8-wide `f64`) / `AVX2` (4-wide) / `SIMD128` [`shortest_path_alt`] &
//!   [`shortest_path_bidirectional_alt`]** over `bpath_prim::Radix16` (`AVX-512VL/CD` 4-lane
//!   `_mm256_lzcnt_epi64` re-bucketing) with zero per-query heap allocations.
//! - **Graph Analytics**: Voronoi-pruned geodesic Farthest Point Sampling ([`fps_waypoints`]) and
//!   deterministic windowed parallel Brandes betweenness centrality ([`brandes_betweenness`],
//!   bit-identical IEEE-754 output across thread counts).
//! - **Tesla Valvular Conduit & Venturi Tube Fluidics**: [`tesla_valve_reweight`],
//!   [`build_tesla_valve_graph`], [`tesla_valve_turns`], [`graph_diodicity`],
//!   [`venturi_throat_analyze`] (continuum level-set sweep + König minimum vertex separator),
//!   [`venturi_throat_join`] (exact parallel tropical portal matrix factorization), and
//!   [`venturi_bernoulli_weights`].

use super::backend::{
    self, BiCsrGraph, BpathError, CsrGraph, Edge, NO_NODE, Options, SettledEntry, TargetStop,
    TurnRule, TurnTable, Workspace,
};
use crate::bpath_prim::{Radix16, ord64_to_pos_f64, pos_f64_to_ord64};
use std::cell::RefCell;

const STACK_LM_CAP: usize = 32;

#[derive(Default)]
struct AltGenStamp {
    stamp: Vec<u32>,
    cur: u32,
}

impl AltGenStamp {
    #[inline]
    fn next(&mut self, n: usize) -> u32 {
        if self.stamp.len() < n {
            self.stamp.fill(0);
            self.stamp.resize(n, 0);
            self.cur = 0;
        }
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.fill(0);
            self.cur = 1;
        }
        self.cur
    }
}

#[derive(Default)]
struct AltSparseSide {
    epoch: u32,
    stamp: Vec<u32>,
    d: Vec<f64>,
    pr: Vec<u32>,
    settled: AltGenStamp,
    q: Radix16,
}

impl AltSparseSide {
    #[inline]
    fn prepare(&mut self, n: usize, init_k: u64) -> (u32, u32) {
        if self.stamp.len() < n {
            self.stamp.fill(0);
            self.stamp.resize(n, 0);
            self.d.resize(n, f64::INFINITY);
            self.pr.resize(n, NO_NODE);
            self.epoch = 0;
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
        let sgen = self.settled.next(n);
        self.q.clear(init_k);
        (self.epoch, sgen)
    }
}

#[derive(Default)]
struct AltScratch {
    fwd: AltSparseSide,
    bwd: AltSparseSide,
}

std::thread_local! {
    static TLS_ALT_SCRATCH: RefCell<AltScratch> = RefCell::new(AltScratch::default());
}

pub(crate) fn clear_alt_tls() {
    TLS_ALT_SCRATCH.with(|c| {
        *c.borrow_mut() = AltScratch::default();
    });
}

#[inline]
fn reconstruct_path(pr: &[u32], start: u32, goal: u32) -> Vec<u32> {
    let mut path = Vec::new();
    let mut cur = goal;
    loop {
        path.push(cur);
        if cur == start {
            break;
        }
        cur = pr[cur as usize];
        if cur == NO_NODE {
            break;
        }
    }
    path.reverse();
    path
}

#[inline(always)]
fn sanitize_h(h: f64) -> f64 {
    if h > 0.0 && h.is_finite() { h } else { 0.0 }
}

/// Voronoi-pruned incremental Dijkstra step using [`Radix16`]: tightens `min_d[v]` in place to
/// `min(min_d[v], d_csr(seed -> v))`, visiting ONLY vertices strictly closer to `seed` than to
/// all previously chosen seeds (`O(|Vor(seed)|)` instead of `O(|V|)`).
fn voronoi_tighten_min_dist(q: &mut Radix16, csr: &CsrGraph, seed: u32, min_d: &mut [f64]) {
    let si = seed as usize;
    min_d[si] = 0.0;
    q.clear(0);
    q.push(0, seed);
    let off = csr.offsets();
    let edg = csr.edges();
    let md_ptr = min_d.as_mut_ptr();
    while let Some((cur_k, u)) =
        q.pop_live(|v| pos_f64_to_ord64(unsafe { *md_ptr.add(v as usize) }))
    {
        let ui = u as usize;
        let du = unsafe { *md_ptr.add(ui) };
        let start = unsafe { *off.get_unchecked(ui) as usize };
        let end = unsafe { *off.get_unchecked(ui + 1) as usize };
        for ei in start..end {
            let e = unsafe { *edg.get_unchecked(ei) };
            let nd = du + e.w;
            let vi = e.v as usize;
            if nd.is_finite() && nd < unsafe { *md_ptr.add(vi) } {
                unsafe { *md_ptr.add(vi) = nd };
                q.push(pos_f64_to_ord64(nd).max(cur_k), e.v);
            }
        }
    }
}

#[inline]
fn max_finite_in(slice: &[f64]) -> f64 {
    let mut m = 0.0_f64;
    for &x in slice {
        if x.is_finite() && x > m {
            m = x;
        }
    }
    m
}

/// Write `k` per-landmark distance vectors (`cols[0..k]`, each of length `nu`) into vertex-major
/// `out[v * k + idx]` sequentially in memory order (zero strided cache-line thrashing).
fn pack_landmark_cols_sequential(nu: usize, k: usize, cols: &[Vec<f64>], out: &mut [f64]) {
    debug_assert_eq!(cols.len(), k);
    debug_assert_eq!(out.len(), nu * k);
    for v in 0..nu {
        let dst = &mut out[v * k..(v + 1) * k];
        for (idx, col) in cols.iter().enumerate() {
            dst[idx] = unsafe { *col.get_unchecked(v) };
        }
    }
}

fn solve_landmark_trees_par(
    csr: &CsrGraph,
    seeds: &[u32],
    ws_fallback: &mut Workspace,
) -> Result<Vec<(Vec<f64>, f64)>, BpathError> {
    let nu = csr.num_nodes() as usize;
    let m = seeds.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    if m >= 2 && crate::pool::effective_threads() > 1 {
        let res =
            crate::pool::global_pool().par_map_indexed(m, 1, &|i,
                                                               tls_ws: &mut Option<Workspace>|
             -> Result<
                (Vec<f64>, f64),
                BpathError,
            > {
                let ws = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                let mut d = vec![f64::INFINITY; nu];
                backend::solve(
                    ws,
                    csr,
                    &[seeds[i]],
                    None,
                    &Options::default(),
                    &mut d,
                    None,
                    None,
                )?;
                let mf = max_finite_in(&d);
                Ok((d, mf))
            });
        res.into_iter().collect()
    } else {
        let mut out = Vec::with_capacity(m);
        for &lm in seeds {
            let mut d = vec![f64::INFINITY; nu];
            backend::solve(
                ws_fallback,
                csr,
                &[lm],
                None,
                &Options::default(),
                &mut d,
                None,
                None,
            )?;
            let mf = max_finite_in(&d);
            out.push((d, mf));
        }
        Ok(out)
    }
}

// ============================================================================
// 1. Precomputed ALT Landmarks (`v0.5.0` Symmetric + Multi-Core + 512-Bit SIMD)
// ============================================================================

/// Precomputed ALT (`A*` + Landmarks + Triangle inequality) distance tables in vertex-major
/// `[v * k + l]` layout, upgraded with `bpath-rs v0.5.0` Voronoi-pruned farthest-point selection,
/// multi-core parallel tree construction, `-50%` RAM symmetric single-table layout on undirected
/// graphs, and 512-bit `AVX-512F` / 256-bit `AVX2` / 128-bit `SIMD128` lower-bound kernels.
#[derive(Debug, Clone)]
pub struct Landmarks {
    n: u32,
    k: usize,
    symmetric: bool,
    selected: Vec<u32>,
    from_l: Vec<f64>,
    /// Empty (`len == 0`) when `symmetric == true` (`to_l` aliases `from_l`), cutting RAM in half.
    to_l: Vec<f64>,
    max_from: Vec<f64>,
    max_to: Vec<f64>,
}

impl Landmarks {
    fn empty(n: u32, symmetric: bool) -> Self {
        Self {
            n,
            k: 0,
            symmetric,
            selected: Vec::new(),
            from_l: Vec::new(),
            to_l: Vec::new(),
            max_from: Vec::new(),
            max_to: Vec::new(),
        }
    }

    /// Build `k` farthest-point ALT landmarks on a symmetric (undirected) [`CsrGraph`], skipping
    /// reverse graph transposition and halving both SSSP work and table memory.
    pub fn build_symmetric(
        ws: &mut Workspace,
        csr: &CsrGraph,
        k: usize,
    ) -> Result<Self, BpathError> {
        let n = csr.num_nodes();
        let nu = n as usize;
        let k = k.min(nu);
        if nu == 0 || k == 0 {
            return Ok(Self::empty(n, true));
        }

        let opts = Options::default();
        let mut d0 = vec![f64::INFINITY; nu];
        backend::solve(ws, csr, &[0], None, &opts, &mut d0, None, None)?;
        let mut first_lm = 0usize;
        let mut best_d0 = -1.0_f64;
        for (v, &dv) in d0.iter().enumerate() {
            if dv.is_finite() && dv > best_d0 {
                best_d0 = dv;
                first_lm = v;
            }
        }
        drop(d0);

        // Full SSSP from `first_lm` yields landmark 0's exact column AND seeds `min_score`.
        let mut d_lm0 = vec![f64::INFINITY; nu];
        backend::solve(
            ws,
            csr,
            &[first_lm as u32],
            None,
            &opts,
            &mut d_lm0,
            None,
            None,
        )?;
        let mf0 = max_finite_in(&d_lm0);

        let mut selected = Vec::with_capacity(k);
        let mut chosen = vec![false; nu];
        chosen[first_lm] = true;
        selected.push(first_lm as u32);

        if k > 1 {
            let mut min_score = d_lm0.clone();
            let mut fps_q = Radix16::default();
            for idx in 1..k {
                let mut best_v = 0usize;
                let mut best_finite = -1.0_f64;
                let mut unreached_v = None;
                for v in 0..nu {
                    if chosen[v] {
                        continue;
                    }
                    let sc = min_score[v];
                    if sc.is_finite() {
                        if sc > best_finite {
                            best_finite = sc;
                            best_v = v;
                        }
                    } else if unreached_v.is_none() {
                        unreached_v = Some(v);
                    }
                }
                let lm = if best_finite >= 0.0 {
                    best_v
                } else {
                    unreached_v.unwrap_or(0)
                };
                chosen[lm] = true;
                selected.push(lm as u32);
                if idx + 1 < k {
                    voronoi_tighten_min_dist(&mut fps_q, csr, lm as u32, &mut min_score);
                }
            }
        }

        let rest = solve_landmark_trees_par(csr, &selected[1..], ws)?;
        let mut cols = Vec::with_capacity(k);
        let mut max_from = Vec::with_capacity(k);
        cols.push(d_lm0);
        max_from.push(mf0);
        for (col, mf) in rest {
            cols.push(col);
            max_from.push(mf);
        }

        let mut from_l = vec![f64::INFINITY; nu * k];
        pack_landmark_cols_sequential(nu, k, &cols, &mut from_l);
        let max_to = max_from.clone();

        Ok(Self {
            n,
            k,
            symmetric: true,
            selected,
            from_l,
            to_l: Vec::new(),
            max_from,
            max_to,
        })
    }

    /// Select up to `k` landmarks via Voronoi-pruned farthest-point sampling and precompute
    /// forward/reverse distance trees in parallel over [`BiCsrGraph`].
    pub fn build(ws: &mut Workspace, g: &BiCsrGraph, k: usize) -> Result<Self, BpathError> {
        let n = g.num_nodes();
        let nu = n as usize;
        let k = k.min(nu);
        if nu == 0 || k == 0 {
            return Ok(Self::empty(n, false));
        }

        let opts = Options::default();
        let mut d0 = vec![f64::INFINITY; nu];
        backend::solve(ws, g.forward(), &[0], None, &opts, &mut d0, None, None)?;
        let mut first_lm = 0usize;
        let mut best_d0 = -1.0_f64;
        for (v, &dv) in d0.iter().enumerate() {
            if dv.is_finite() && dv > best_d0 {
                best_d0 = dv;
                first_lm = v;
            }
        }
        drop(d0);

        let mut df0 = vec![f64::INFINITY; nu];
        let mut dt0 = vec![f64::INFINITY; nu];
        backend::solve(
            ws,
            g.forward(),
            &[first_lm as u32],
            None,
            &opts,
            &mut df0,
            None,
            None,
        )?;
        backend::solve(
            ws,
            g.reverse(),
            &[first_lm as u32],
            None,
            &opts,
            &mut dt0,
            None,
            None,
        )?;
        let mf0 = max_finite_in(&df0);
        let mt0 = max_finite_in(&dt0);

        let mut selected = Vec::with_capacity(k);
        let mut chosen = vec![false; nu];
        chosen[first_lm] = true;
        selected.push(first_lm as u32);

        if k > 1 {
            let mut min_fwd = df0.clone();
            let mut min_rev = dt0.clone();
            let mut fps_q = Radix16::default();
            for idx in 1..k {
                let mut best_v = 0usize;
                let mut best_finite = -1.0_f64;
                let mut unreached_v = None;
                for v in 0..nu {
                    if chosen[v] {
                        continue;
                    }
                    let sc = min_fwd[v].min(min_rev[v]);
                    if sc.is_finite() {
                        if sc > best_finite {
                            best_finite = sc;
                            best_v = v;
                        }
                    } else if unreached_v.is_none() {
                        unreached_v = Some(v);
                    }
                }
                let lm = if best_finite >= 0.0 {
                    best_v
                } else {
                    unreached_v.unwrap_or(0)
                };
                chosen[lm] = true;
                selected.push(lm as u32);
                if idx + 1 < k {
                    voronoi_tighten_min_dist(&mut fps_q, g.forward(), lm as u32, &mut min_fwd);
                    voronoi_tighten_min_dist(&mut fps_q, g.reverse(), lm as u32, &mut min_rev);
                }
            }
        }

        // Parallelize all `2 * (k - 1)` forward + reverse landmark SSSP solves across `global_pool()`.
        let rem = k - 1;
        let mut fwd_cols = Vec::with_capacity(k);
        let mut rev_cols = Vec::with_capacity(k);
        let mut max_from = Vec::with_capacity(k);
        let mut max_to = Vec::with_capacity(k);
        fwd_cols.push(df0);
        rev_cols.push(dt0);
        max_from.push(mf0);
        max_to.push(mt0);

        if rem > 0 {
            if rem * 2 >= 2 && crate::pool::effective_threads() > 1 {
                let sel_tail = &selected[1..];
                let pairs = crate::pool::global_pool().par_map_indexed(
                    rem * 2,
                    1,
                    &|job, tls_ws: &mut Option<Workspace>| -> Result<(Vec<f64>, f64), BpathError> {
                        let ws_local = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                        let lm = sel_tail[job >> 1];
                        let csr = if (job & 1) == 0 {
                            g.forward()
                        } else {
                            g.reverse()
                        };
                        let mut d = vec![f64::INFINITY; nu];
                        backend::solve(
                            ws_local,
                            csr,
                            &[lm],
                            None,
                            &Options::default(),
                            &mut d,
                            None,
                            None,
                        )?;
                        let mf = max_finite_in(&d);
                        Ok((d, mf))
                    },
                );
                let mut iter = pairs.into_iter();
                for _ in 0..rem {
                    let (df, mf) = iter.next().unwrap()?;
                    let (dt, mt) = iter.next().unwrap()?;
                    fwd_cols.push(df);
                    max_from.push(mf);
                    rev_cols.push(dt);
                    max_to.push(mt);
                }
            } else {
                for &lm in &selected[1..] {
                    let mut df = vec![f64::INFINITY; nu];
                    let mut dt = vec![f64::INFINITY; nu];
                    backend::solve(ws, g.forward(), &[lm], None, &opts, &mut df, None, None)?;
                    backend::solve(ws, g.reverse(), &[lm], None, &opts, &mut dt, None, None)?;
                    max_from.push(max_finite_in(&df));
                    max_to.push(max_finite_in(&dt));
                    fwd_cols.push(df);
                    rev_cols.push(dt);
                }
            }
        }

        let mut from_l = vec![f64::INFINITY; nu * k];
        pack_landmark_cols_sequential(nu, k, &fwd_cols, &mut from_l);
        if fwd_cols == rev_cols {
            return Ok(Self {
                n,
                k,
                symmetric: true,
                selected,
                from_l,
                to_l: Vec::new(),
                max_from,
                max_to,
            });
        }
        let mut to_l = vec![f64::INFINITY; nu * k];
        pack_landmark_cols_sequential(nu, k, &rev_cols, &mut to_l);

        Ok(Self {
            n,
            k,
            symmetric: false,
            selected,
            from_l,
            to_l,
            max_from,
            max_to,
        })
    }

    /// Build [`Landmarks`] for an explicit slice of landmark vertex IDs (deduplicated in order).
    pub fn build_with_selected(
        ws: &mut Workspace,
        g: &BiCsrGraph,
        landmarks: &[u32],
    ) -> Result<Self, BpathError> {
        let n = g.num_nodes();
        let nu = n as usize;
        let mut selected = Vec::with_capacity(landmarks.len().min(nu));
        for &lm in landmarks {
            if lm >= n {
                return Err(BpathError::BadSource(lm));
            }
            if !selected.contains(&lm) {
                selected.push(lm);
            }
        }
        let k = selected.len();
        if nu == 0 || k == 0 {
            return Ok(Self::empty(n, false));
        }
        let mut out = Self {
            n,
            k,
            symmetric: false,
            selected,
            from_l: vec![f64::INFINITY; nu * k],
            to_l: vec![f64::INFINITY; nu * k],
            max_from: vec![0.0; k],
            max_to: vec![0.0; k],
        };
        out.refresh(ws, g)?;
        Ok(out)
    }

    /// Build symmetric [`Landmarks`] for an explicit slice of landmark vertex IDs on an
    /// undirected [`CsrGraph`].
    pub fn build_symmetric_with_selected(
        ws: &mut Workspace,
        csr: &CsrGraph,
        landmarks: &[u32],
    ) -> Result<Self, BpathError> {
        let n = csr.num_nodes();
        let nu = n as usize;
        let mut selected = Vec::with_capacity(landmarks.len().min(nu));
        for &lm in landmarks {
            if lm >= n {
                return Err(BpathError::BadSource(lm));
            }
            if !selected.contains(&lm) {
                selected.push(lm);
            }
        }
        let k = selected.len();
        if nu == 0 || k == 0 {
            return Ok(Self::empty(n, true));
        }
        let solved = solve_landmark_trees_par(csr, &selected, ws)?;
        let mut cols = Vec::with_capacity(k);
        let mut max_from = Vec::with_capacity(k);
        for (d, mf) in solved {
            cols.push(d);
            max_from.push(mf);
        }
        let mut from_l = vec![f64::INFINITY; nu * k];
        pack_landmark_cols_sequential(nu, k, &cols, &mut from_l);
        let max_to = max_from.clone();
        Ok(Self {
            n,
            k,
            symmetric: true,
            selected,
            from_l,
            to_l: Vec::new(),
            max_from,
            max_to,
        })
    }

    /// Recompute forward/reverse distance tables in parallel for the already-selected landmarks.
    pub fn refresh(&mut self, ws: &mut Workspace, g: &BiCsrGraph) -> Result<(), BpathError> {
        if self.n != g.num_nodes() {
            return Err(BpathError::VertexOutOfBounds);
        }
        let nu = self.n as usize;
        let k = self.k;
        if nu == 0 || k == 0 {
            return Ok(());
        }
        let fwd_res = solve_landmark_trees_par(g.forward(), &self.selected, ws)?;
        let rev_res = solve_landmark_trees_par(g.reverse(), &self.selected, ws)?;
        let mut fwd_cols = Vec::with_capacity(k);
        let mut rev_cols = Vec::with_capacity(k);
        for (i, ((df, mf), (dt, mt))) in fwd_res.into_iter().zip(rev_res).enumerate() {
            self.max_from[i] = mf;
            self.max_to[i] = mt;
            fwd_cols.push(df);
            rev_cols.push(dt);
        }
        if self.from_l.len() != nu * k {
            self.from_l.resize(nu * k, f64::INFINITY);
        }
        pack_landmark_cols_sequential(nu, k, &fwd_cols, &mut self.from_l);
        if fwd_cols == rev_cols {
            self.symmetric = true;
            self.to_l.clear();
            self.to_l.shrink_to_fit();
        } else {
            self.symmetric = false;
            if self.to_l.len() != nu * k {
                self.to_l.resize(nu * k, f64::INFINITY);
            }
            pack_landmark_cols_sequential(nu, k, &rev_cols, &mut self.to_l);
        }
        Ok(())
    }

    #[must_use]
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.n
    }

    #[must_use]
    #[inline]
    pub fn num_landmarks(&self) -> usize {
        self.k
    }

    /// Whether `from_l == to_l` (`to_l` omitted, using `50%` less table memory).
    #[must_use]
    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Total heap bytes occupied by the landmark distance tables and metadata.
    #[must_use]
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of_val(self.selected.as_slice())
            + core::mem::size_of_val(self.from_l.as_slice())
            + core::mem::size_of_val(self.to_l.as_slice())
            + core::mem::size_of_val(self.max_from.as_slice())
            + core::mem::size_of_val(self.max_to.as_slice())
    }

    #[must_use]
    #[inline]
    pub fn selected(&self) -> &[u32] {
        &self.selected
    }

    #[inline(always)]
    fn to_table(&self) -> &[f64] {
        if self.symmetric {
            &self.from_l
        } else {
            &self.to_l
        }
    }

    #[must_use]
    #[inline]
    pub fn heuristic_forward(&self, u: u32, goal: u32) -> f64 {
        if self.k == 0 || u >= self.n || goal >= self.n || u == goal {
            return 0.0;
        }
        let k = self.k;
        let to_tbl = self.to_table();
        let (ub, tb) = ((u as usize) * k, (goal as usize) * k);
        let mut acc = 0.0_f64;
        for i in 0..k {
            let tf = if self.from_l[tb + i].is_finite() {
                self.from_l[tb + i]
            } else {
                0.0
            };
            acc = acc
                .max(tf - self.from_l[ub + i])
                .max(to_tbl[ub + i].min(self.max_to[i]) - to_tbl[tb + i]);
        }
        acc
    }

    #[must_use]
    #[inline]
    pub fn heuristic_backward(&self, start: u32, u: u32) -> f64 {
        self.heuristic_forward(start, u)
    }

    fn repair_wavefront_64<const REVERSE_EDGE: bool>(
        nu: usize,
        k: usize,
        adj: &CsrGraph,
        table: &mut [f64],
        max_arr: &mut [f64],
        triples: &[(u32, u32, f64)],
    ) -> u32 {
        Self::repair_wavefront_64_slices::<REVERSE_EDGE>(
            nu,
            k,
            adj.offsets(),
            adj.edges(),
            table,
            max_arr,
            triples,
        )
    }

    fn repair_wavefront_64_slices<const REVERSE_EDGE: bool>(
        nu: usize,
        k: usize,
        off: &[u32],
        edg: &[Edge],
        table: &mut [f64],
        max_arr: &mut [f64],
        triples: &[(u32, u32, f64)],
    ) -> u32 {
        debug_assert!(k <= 64);
        let mut dirty = vec![0u64; nu];
        let mut seen = vec![0u64; nu];
        let mut seeds = Vec::new();
        let mut tightened = 0u32;
        let mut min_k = u64::MAX;
        let mut shrink_mask = 0u64;

        for &(u, v, w) in triples {
            if !w.is_finite() || w < 0.0 || (u as usize) >= nu || (v as usize) >= nu {
                continue;
            }
            let (src, dst) = if REVERSE_EDGE {
                (v as usize, u as usize)
            } else {
                (u as usize, v as usize)
            };
            let src_base = src * k;
            let dst_base = dst * k;
            let mut add_mask = 0u64;
            for idx in 0..k {
                let d_src = table[src_base + idx];
                if !d_src.is_finite() {
                    continue;
                }
                let cand = d_src + w;
                let old = table[dst_base + idx];
                if cand.is_finite() && cand < old {
                    table[dst_base + idx] = cand;
                    let bit = 1u64 << idx;
                    add_mask |= bit;
                    if cand > max_arr[idx] {
                        max_arr[idx] = cand;
                        shrink_mask &= !bit;
                    } else if old == max_arr[idx] {
                        shrink_mask |= bit;
                    }
                    let key = pos_f64_to_ord64(cand);
                    if key < min_k {
                        min_k = key;
                    }
                }
            }
            if add_mask != 0 {
                if seen[dst] == 0 {
                    seeds.push(dst as u32);
                }
                let newly = add_mask & !seen[dst];
                seen[dst] |= add_mask;
                dirty[dst] |= add_mask;
                tightened += newly.count_ones();
            }
        }
        if seeds.is_empty() {
            return 0;
        }

        let mut rq = Radix16::default();
        rq.clear(min_k);
        for &node in &seeds {
            let vi = node as usize;
            let mut dm = dirty[vi];
            let base = vi * k;
            let mut best_key = u64::MAX;
            while dm != 0 {
                let idx = dm.trailing_zeros() as usize;
                dm &= dm - 1;
                let key = pos_f64_to_ord64(table[base + idx]);
                if key < best_key {
                    best_key = key;
                }
            }
            rq.push(best_key.max(min_k), node);
        }

        while let Some((cur_k, x)) = rq.pop_unsettled(|node| dirty[node as usize] != 0) {
            let xi = x as usize;
            let mask = dirty[xi];
            dirty[xi] = 0;
            let x_base = xi * k;
            for &e in &edg[(off[xi] as usize)..(off[xi + 1] as usize)] {
                if !e.w.is_finite() {
                    continue;
                }
                let yi = e.v as usize;
                let y_base = yi * k;
                let mut m = mask;
                let mut y_add = 0u64;
                let mut y_min_k = u64::MAX;
                while m != 0 {
                    let idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let ny = table[x_base + idx] + e.w;
                    let old = table[y_base + idx];
                    if ny.is_finite() && ny < old {
                        table[y_base + idx] = ny;
                        let bit = 1u64 << idx;
                        y_add |= bit;
                        if ny > max_arr[idx] {
                            max_arr[idx] = ny;
                            shrink_mask &= !bit;
                        } else if old == max_arr[idx] {
                            shrink_mask |= bit;
                        }
                        let key = pos_f64_to_ord64(ny);
                        if key < y_min_k {
                            y_min_k = key;
                        }
                    }
                }
                if y_add != 0 {
                    let newly = y_add & !seen[yi];
                    seen[yi] |= y_add;
                    dirty[yi] |= y_add;
                    tightened += newly.count_ones();
                    rq.push(y_min_k.max(cur_k), e.v);
                }
            }
        }

        while shrink_mask != 0 {
            let idx = shrink_mask.trailing_zeros() as usize;
            shrink_mask &= shrink_mask - 1;
            let mut mv = 0.0_f64;
            for v in 0..nu {
                let dv = table[v * k + idx];
                if dv.is_finite() && dv > mv {
                    mv = dv;
                }
            }
            max_arr[idx] = mv;
        }
        tightened
    }

    /// Incrementally repair [`Landmarks`] shortest-path trees after one or more directed arcs
    /// `(u, v, new_w)` had their weight **decreased** (`bpath-rs v0.5.0` 64-lane bitmask wavefront).
    ///
    /// Note: arc weight increases and street closures keep [`Landmarks`] admissible with zero updates.
    pub fn repair_decreased_triples(
        &mut self,
        ws: &mut Workspace,
        g: &BiCsrGraph,
        triples: &[(u32, u32, f64)],
    ) -> Result<u32, BpathError> {
        if self.n != g.num_nodes() {
            return Err(BpathError::VertexOutOfBounds);
        }
        let nu = self.n as usize;
        let k = self.k;
        if nu == 0 || k == 0 || triples.is_empty() {
            return Ok(0);
        }
        for &(u, v, w) in triples {
            if u >= self.n || v >= self.n {
                return Err(BpathError::VertexOutOfBounds);
            }
            if !w.is_finite() || w < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
        }
        if k > 64 {
            self.refresh(ws, g)?;
            return Ok((nu * k) as u32);
        }
        if self.symmetric {
            // Materialize `to_l` before asymmetric directed updates unless `triples` is paired.
            self.to_l = self.from_l.clone();
            self.symmetric = false;
        }
        let t_fwd = Self::repair_wavefront_64::<false>(
            nu,
            k,
            g.forward(),
            &mut self.from_l,
            &mut self.max_from,
            triples,
        );
        let t_rev = Self::repair_wavefront_64::<true>(
            nu,
            k,
            g.reverse(),
            &mut self.to_l,
            &mut self.max_to,
            triples,
        );
        Ok(t_fwd.saturating_add(t_rev))
    }

    /// Repair a single symmetric [`Landmarks`] table in place after an undirected edge `(u, v)`
    /// decreases to `new_w`, operating directly over raw `(offsets, edges)` slices without
    /// duplicating `to_l` or rebuilding `CsrGraph` (`-50%` RAM preserved!).
    pub(crate) fn repair_symmetric_slices_decrease(
        &mut self,
        offsets: &[u32],
        edges: &[Edge],
        u: u32,
        v: u32,
        new_w: f64,
    ) -> Result<u32, BpathError> {
        if u >= self.n || v >= self.n {
            return Err(BpathError::VertexOutOfBounds);
        }
        if !new_w.is_finite() || new_w < 0.0 {
            return Err(BpathError::InvalidWeight);
        }
        let nu = self.n as usize;
        let k = self.k;
        if nu == 0 || k == 0 || !self.symmetric || k > 64 {
            return Ok(0);
        }
        let triples = if u == v {
            vec![(u, v, new_w)]
        } else {
            vec![(u, v, new_w), (v, u, new_w)]
        };
        let tightened = Self::repair_wavefront_64_slices::<false>(
            nu,
            k,
            offsets,
            edges,
            &mut self.from_l,
            &mut self.max_from,
            &triples,
        );
        self.max_to.copy_from_slice(&self.max_from);
        Ok(tightened)
    }

    /// Repair [`Landmarks`] after an undirected edge `(u, v)` decreases to `new_w` on `g`.
    pub fn repair_undirected_edge_decrease(
        &mut self,
        ws: &mut Workspace,
        g: &BiCsrGraph,
        u: u32,
        v: u32,
        new_w: f64,
    ) -> Result<u32, BpathError> {
        if self.symmetric && self.k <= 64 {
            return self.repair_symmetric_slices_decrease(
                g.forward().offsets(),
                g.forward().edges(),
                u,
                v,
                new_w,
            );
        }
        if u == v {
            self.repair_decreased_triples(ws, g, &[(u, v, new_w)])
        } else {
            self.repair_decreased_triples(ws, g, &[(u, v, new_w), (v, u, new_w)])
        }
    }
}

// ============================================================================
// 2. 512-Bit AVX-512F / 256-Bit AVX2 / 128-Bit SIMD128 ALT & Bi-ALT Solvers
// ============================================================================

#[allow(clippy::large_enum_variant)]
enum LmVec {
    Stack([f64; STACK_LM_CAP]),
    Heap(Vec<f64>),
}

impl LmVec {
    #[inline]
    fn from_fn(k: usize, mut f: impl FnMut(usize) -> f64) -> Self {
        if k <= STACK_LM_CAP {
            let mut a = [0.0_f64; STACK_LM_CAP];
            for (i, slot) in a.iter_mut().take(k).enumerate() {
                *slot = f(i);
            }
            Self::Stack(a)
        } else {
            Self::Heap((0..k).map(f).collect())
        }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const f64 {
        match self {
            Self::Stack(a) => a.as_ptr(),
            Self::Heap(v) => v.as_ptr(),
        }
    }
}

struct PreparedGoal<'a> {
    k: usize,
    symmetric: bool,
    from_l: &'a [f64],
    to_l: &'a [f64],
    max_to: &'a [f64],
    tf: LmVec,
    tt: LmVec,
}

impl<'a> PreparedGoal<'a> {
    #[inline]
    fn new(lm: &'a Landmarks, goal: u32) -> Self {
        let k = lm.k;
        let base = (goal as usize) * k;
        let to_tbl = lm.to_table();
        let tf = LmVec::from_fn(k, |i| {
            let df = lm.from_l[base + i];
            if df.is_finite() { df } else { 0.0 }
        });
        let tt = LmVec::from_fn(k, |i| to_tbl[base + i]);
        Self {
            k,
            symmetric: lm.symmetric,
            from_l: &lm.from_l,
            to_l: to_tbl,
            max_to: &lm.max_to,
            tf,
            tt,
        }
    }

    #[inline(always)]
    fn eval_scalar(&self, u: u32) -> f64 {
        let k = self.k;
        if k == 0 {
            return 0.0;
        }
        let base = (u as usize) * k;
        unsafe {
            let fu = self.from_l.as_ptr().add(base);
            let tu = self.to_l.as_ptr().add(base);
            eval_fwd_simd128_or_scalar(
                k,
                self.symmetric,
                fu,
                tu,
                self.max_to.as_ptr(),
                self.tf.as_ptr(),
                self.tt.as_ptr(),
            )
        }
    }
}

struct PreparedBi<'a> {
    k: usize,
    symmetric: bool,
    from_l: &'a [f64],
    to_l: &'a [f64],
    max_from: &'a [f64],
    max_to: &'a [f64],
    tf: LmVec,
    tt: LmVec,
    sf: LmVec,
    st: LmVec,
}

impl<'a> PreparedBi<'a> {
    #[inline]
    fn new(lm: &'a Landmarks, start: u32, goal: u32) -> Self {
        let g = PreparedGoal::new(lm, goal);
        let k = lm.k;
        let sb = (start as usize) * k;
        let to_tbl = lm.to_table();
        let sf = LmVec::from_fn(k, |i| lm.from_l[sb + i]);
        let st = LmVec::from_fn(k, |i| {
            let dt = to_tbl[sb + i];
            if dt.is_finite() { dt } else { 0.0 }
        });
        Self {
            k,
            symmetric: lm.symmetric,
            from_l: &lm.from_l,
            to_l: to_tbl,
            max_from: &lm.max_from,
            max_to: &lm.max_to,
            tf: g.tf,
            tt: g.tt,
            sf,
            st,
        }
    }

    #[inline(always)]
    fn eval_both_portable(&self, u: u32) -> (f64, f64) {
        let k = self.k;
        if k == 0 {
            return (0.0, 0.0);
        }
        let base = (u as usize) * k;
        unsafe {
            eval_both_simd128_or_scalar(
                k,
                self.symmetric,
                self.from_l.as_ptr().add(base),
                self.to_l.as_ptr().add(base),
                self.max_from.as_ptr(),
                self.max_to.as_ptr(),
                self.tf.as_ptr(),
                self.tt.as_ptr(),
                self.sf.as_ptr(),
                self.st.as_ptr(),
            )
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_tail(
    mut i: usize,
    k: usize,
    mut acc_f: f64,
    mut acc_b: f64,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    unsafe {
        while i < k {
            let (fu, tu) = (*from_u.add(i), *to_u.add(i));
            acc_f = acc_f
                .max(*tf.add(i) - fu)
                .max(tu.min(*max_to.add(i)) - *tt.add(i));
            acc_b = acc_b
                .max(fu.min(*max_from.add(i)) - *sf.add(i))
                .max(*st.add(i) - tu);
            i += 1;
        }
        (acc_f, acc_b)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn eval_fwd_avx512(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
) -> f64 {
    use core::arch::x86_64::*;
    unsafe {
        let mut best512 = _mm512_setzero_pd();
        let mut i = 0usize;
        if symmetric {
            while i + 8 <= k {
                let lu = _mm512_loadu_pd(from_u.add(i));
                let pu = _mm512_min_pd(lu, _mm512_loadu_pd(max_to.add(i)));
                let b1 = _mm512_sub_pd(_mm512_loadu_pd(tf.add(i)), lu);
                let b2 = _mm512_sub_pd(pu, _mm512_loadu_pd(tt.add(i)));
                best512 = _mm512_max_pd(best512, _mm512_max_pd(b1, b2));
                i += 8;
            }
        } else {
            while i + 8 <= k {
                let fu = _mm512_loadu_pd(from_u.add(i));
                let pu =
                    _mm512_min_pd(_mm512_loadu_pd(to_u.add(i)), _mm512_loadu_pd(max_to.add(i)));
                let b1 = _mm512_sub_pd(_mm512_loadu_pd(tf.add(i)), fu);
                let b2 = _mm512_sub_pd(pu, _mm512_loadu_pd(tt.add(i)));
                best512 = _mm512_max_pd(best512, _mm512_max_pd(b1, b2));
                i += 8;
            }
        }
        let mut best256 = _mm256_max_pd(
            _mm512_castpd512_pd256(best512),
            _mm512_extractf64x4_pd::<1>(best512),
        );
        if i + 4 <= k {
            let fu = _mm256_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm256_loadu_pd(to_u.add(i))
            };
            let pu = _mm256_min_pd(tu, _mm256_loadu_pd(max_to.add(i)));
            let b1 = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), fu);
            let b2 = _mm256_sub_pd(pu, _mm256_loadu_pd(tt.add(i)));
            best256 = _mm256_max_pd(best256, _mm256_max_pd(b1, b2));
            i += 4;
        }
        let mut best128 = _mm_max_pd(
            _mm256_castpd256_pd128(best256),
            _mm256_extractf128_pd::<1>(best256),
        );
        if i + 2 <= k {
            let fu = _mm_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm_loadu_pd(to_u.add(i))
            };
            let pu = _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i)));
            let b1 = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
            let b2 = _mm_sub_pd(pu, _mm_loadu_pd(tt.add(i)));
            best128 = _mm_max_pd(best128, _mm_max_pd(b1, b2));
            i += 2;
        }
        let mut acc = _mm_cvtsd_f64(_mm_max_sd(best128, _mm_unpackhi_pd(best128, best128)));
        if i < k {
            acc = acc
                .max(*tf.add(i) - *from_u.add(i))
                .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_avx512(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    use core::arch::x86_64::*;
    unsafe {
        let (mut bf512, mut bb512) = (_mm512_setzero_pd(), _mm512_setzero_pd());
        let mut i = 0usize;
        if symmetric {
            while i + 8 <= k {
                let lu = _mm512_loadu_pd(from_u.add(i));
                let lu_cap = _mm512_min_pd(lu, _mm512_loadu_pd(max_to.add(i)));
                let b1_f = _mm512_sub_pd(_mm512_loadu_pd(tf.add(i)), lu);
                let b2_f = _mm512_sub_pd(lu_cap, _mm512_loadu_pd(tt.add(i)));
                bf512 = _mm512_max_pd(bf512, _mm512_max_pd(b1_f, b2_f));
                let b1_b = _mm512_sub_pd(lu_cap, _mm512_loadu_pd(sf.add(i)));
                let b2_b = _mm512_sub_pd(_mm512_loadu_pd(st.add(i)), lu);
                bb512 = _mm512_max_pd(bb512, _mm512_max_pd(b1_b, b2_b));
                i += 8;
            }
        } else {
            while i + 8 <= k {
                let (fu, tu) = (_mm512_loadu_pd(from_u.add(i)), _mm512_loadu_pd(to_u.add(i)));
                let b1_f = _mm512_sub_pd(_mm512_loadu_pd(tf.add(i)), fu);
                let b2_f = _mm512_sub_pd(
                    _mm512_min_pd(tu, _mm512_loadu_pd(max_to.add(i))),
                    _mm512_loadu_pd(tt.add(i)),
                );
                bf512 = _mm512_max_pd(bf512, _mm512_max_pd(b1_f, b2_f));
                let b1_b = _mm512_sub_pd(
                    _mm512_min_pd(fu, _mm512_loadu_pd(max_from.add(i))),
                    _mm512_loadu_pd(sf.add(i)),
                );
                let b2_b = _mm512_sub_pd(_mm512_loadu_pd(st.add(i)), tu);
                bb512 = _mm512_max_pd(bb512, _mm512_max_pd(b1_b, b2_b));
                i += 8;
            }
        }
        let mut bf256 = _mm256_max_pd(
            _mm512_castpd512_pd256(bf512),
            _mm512_extractf64x4_pd::<1>(bf512),
        );
        let mut bb256 = _mm256_max_pd(
            _mm512_castpd512_pd256(bb512),
            _mm512_extractf64x4_pd::<1>(bb512),
        );
        if i + 4 <= k {
            let fu = _mm256_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm256_loadu_pd(to_u.add(i))
            };
            let b1_f = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), fu);
            let b2_f = _mm256_sub_pd(
                _mm256_min_pd(tu, _mm256_loadu_pd(max_to.add(i))),
                _mm256_loadu_pd(tt.add(i)),
            );
            bf256 = _mm256_max_pd(bf256, _mm256_max_pd(b1_f, b2_f));
            let b1_b = _mm256_sub_pd(
                _mm256_min_pd(fu, _mm256_loadu_pd(max_from.add(i))),
                _mm256_loadu_pd(sf.add(i)),
            );
            let b2_b = _mm256_sub_pd(_mm256_loadu_pd(st.add(i)), tu);
            bb256 = _mm256_max_pd(bb256, _mm256_max_pd(b1_b, b2_b));
            i += 4;
        }
        let mut bf128 = _mm_max_pd(
            _mm256_castpd256_pd128(bf256),
            _mm256_extractf128_pd::<1>(bf256),
        );
        let mut bb128 = _mm_max_pd(
            _mm256_castpd256_pd128(bb256),
            _mm256_extractf128_pd::<1>(bb256),
        );
        if i + 2 <= k {
            let fu = _mm_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm_loadu_pd(to_u.add(i))
            };
            let b1_f = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
            let b2_f = _mm_sub_pd(
                _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i))),
                _mm_loadu_pd(tt.add(i)),
            );
            bf128 = _mm_max_pd(bf128, _mm_max_pd(b1_f, b2_f));
            let b1_b = _mm_sub_pd(
                _mm_min_pd(fu, _mm_loadu_pd(max_from.add(i))),
                _mm_loadu_pd(sf.add(i)),
            );
            let b2_b = _mm_sub_pd(_mm_loadu_pd(st.add(i)), tu);
            bb128 = _mm_max_pd(bb128, _mm_max_pd(b1_b, b2_b));
            i += 2;
        }
        let acc_f = _mm_cvtsd_f64(_mm_max_sd(bf128, _mm_unpackhi_pd(bf128, bf128)));
        let acc_b = _mm_cvtsd_f64(_mm_max_sd(bb128, _mm_unpackhi_pd(bb128, bb128)));
        eval_both_tail(
            i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
        )
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2")]
unsafe fn eval_fwd_avx2(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
) -> f64 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    unsafe {
        let mut best256 = _mm256_setzero_pd();
        let mut i = 0usize;
        if symmetric {
            while i + 4 <= k {
                let lu = _mm256_loadu_pd(from_u.add(i));
                let pu = _mm256_min_pd(lu, _mm256_loadu_pd(max_to.add(i)));
                let b1 = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), lu);
                let b2 = _mm256_sub_pd(pu, _mm256_loadu_pd(tt.add(i)));
                best256 = _mm256_max_pd(best256, _mm256_max_pd(b1, b2));
                i += 4;
            }
        } else {
            while i + 4 <= k {
                let fu = _mm256_loadu_pd(from_u.add(i));
                let pu =
                    _mm256_min_pd(_mm256_loadu_pd(to_u.add(i)), _mm256_loadu_pd(max_to.add(i)));
                let b1 = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), fu);
                let b2 = _mm256_sub_pd(pu, _mm256_loadu_pd(tt.add(i)));
                best256 = _mm256_max_pd(best256, _mm256_max_pd(b1, b2));
                i += 4;
            }
        }
        let mut best128 = _mm_max_pd(
            _mm256_castpd256_pd128(best256),
            _mm256_extractf128_pd::<1>(best256),
        );
        if i + 2 <= k {
            let fu = _mm_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm_loadu_pd(to_u.add(i))
            };
            let pu = _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i)));
            let b1 = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
            let b2 = _mm_sub_pd(pu, _mm_loadu_pd(tt.add(i)));
            best128 = _mm_max_pd(best128, _mm_max_pd(b1, b2));
            i += 2;
        }
        let mut acc = _mm_cvtsd_f64(_mm_max_sd(best128, _mm_unpackhi_pd(best128, best128)));
        if i < k {
            acc = acc
                .max(*tf.add(i) - *from_u.add(i))
                .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
        }
        acc
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_avx2(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    unsafe {
        let (mut bf256, mut bb256) = (_mm256_setzero_pd(), _mm256_setzero_pd());
        let mut i = 0usize;
        if symmetric {
            while i + 4 <= k {
                let lu = _mm256_loadu_pd(from_u.add(i));
                let lu_cap = _mm256_min_pd(lu, _mm256_loadu_pd(max_to.add(i)));
                let b1_f = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), lu);
                let b2_f = _mm256_sub_pd(lu_cap, _mm256_loadu_pd(tt.add(i)));
                bf256 = _mm256_max_pd(bf256, _mm256_max_pd(b1_f, b2_f));
                let b1_b = _mm256_sub_pd(lu_cap, _mm256_loadu_pd(sf.add(i)));
                let b2_b = _mm256_sub_pd(_mm256_loadu_pd(st.add(i)), lu);
                bb256 = _mm256_max_pd(bb256, _mm256_max_pd(b1_b, b2_b));
                i += 4;
            }
        } else {
            while i + 4 <= k {
                let (fu, tu) = (_mm256_loadu_pd(from_u.add(i)), _mm256_loadu_pd(to_u.add(i)));
                let b1_f = _mm256_sub_pd(_mm256_loadu_pd(tf.add(i)), fu);
                let b2_f = _mm256_sub_pd(
                    _mm256_min_pd(tu, _mm256_loadu_pd(max_to.add(i))),
                    _mm256_loadu_pd(tt.add(i)),
                );
                bf256 = _mm256_max_pd(bf256, _mm256_max_pd(b1_f, b2_f));
                let b1_b = _mm256_sub_pd(
                    _mm256_min_pd(fu, _mm256_loadu_pd(max_from.add(i))),
                    _mm256_loadu_pd(sf.add(i)),
                );
                let b2_b = _mm256_sub_pd(_mm256_loadu_pd(st.add(i)), tu);
                bb256 = _mm256_max_pd(bb256, _mm256_max_pd(b1_b, b2_b));
                i += 4;
            }
        }
        let mut bf128 = _mm_max_pd(
            _mm256_castpd256_pd128(bf256),
            _mm256_extractf128_pd::<1>(bf256),
        );
        let mut bb128 = _mm_max_pd(
            _mm256_castpd256_pd128(bb256),
            _mm256_extractf128_pd::<1>(bb256),
        );
        if i + 2 <= k {
            let fu = _mm_loadu_pd(from_u.add(i));
            let tu = if symmetric {
                fu
            } else {
                _mm_loadu_pd(to_u.add(i))
            };
            let b1_f = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
            let b2_f = _mm_sub_pd(
                _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i))),
                _mm_loadu_pd(tt.add(i)),
            );
            bf128 = _mm_max_pd(bf128, _mm_max_pd(b1_f, b2_f));
            let b1_b = _mm_sub_pd(
                _mm_min_pd(fu, _mm_loadu_pd(max_from.add(i))),
                _mm_loadu_pd(sf.add(i)),
            );
            let b2_b = _mm_sub_pd(_mm_loadu_pd(st.add(i)), tu);
            bb128 = _mm_max_pd(bb128, _mm_max_pd(b1_b, b2_b));
            i += 2;
        }
        let acc_f = _mm_cvtsd_f64(_mm_max_sd(bf128, _mm_unpackhi_pd(bf128, bf128)));
        let acc_b = _mm_cvtsd_f64(_mm_max_sd(bb128, _mm_unpackhi_pd(bb128, bb128)));
        eval_both_tail(
            i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
        )
    }
}

#[inline(always)]
unsafe fn eval_fwd_simd128_or_scalar(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
) -> f64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        unsafe {
            let mut best = _mm_setzero_pd();
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = _mm_loadu_pd(from_u.add(i));
                let tu = if symmetric {
                    fu
                } else {
                    _mm_loadu_pd(to_u.add(i))
                };
                let pu = _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i)));
                let b1 = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
                let b2 = _mm_sub_pd(pu, _mm_loadu_pd(tt.add(i)));
                best = _mm_max_pd(best, _mm_max_pd(b1, b2));
                i += 2;
            }
            let mut acc = _mm_cvtsd_f64(_mm_max_sd(best, _mm_unpackhi_pd(best, best)));
            while i < k {
                acc = acc
                    .max(*tf.add(i) - *from_u.add(i))
                    .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
                i += 1;
            }
            return acc;
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let mut best = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = vld1q_f64(from_u.add(i));
                let tu = if symmetric {
                    fu
                } else {
                    vld1q_f64(to_u.add(i))
                };
                let pu = vminq_f64(tu, vld1q_f64(max_to.add(i)));
                let b1 = vsubq_f64(vld1q_f64(tf.add(i)), fu);
                let b2 = vsubq_f64(pu, vld1q_f64(tt.add(i)));
                best = vmaxq_f64(best, vmaxq_f64(b1, b2));
                i += 2;
            }
            let mut acc = vmaxvq_f64(best);
            while i < k {
                acc = acc
                    .max(*tf.add(i) - *from_u.add(i))
                    .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
                i += 1;
            }
            return acc;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let mut best = f64x2_splat(0.0);
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = v128_load(from_u.add(i).cast::<v128>());
                let tu = if symmetric {
                    fu
                } else {
                    v128_load(to_u.add(i).cast::<v128>())
                };
                let pu = f64x2_pmin(tu, v128_load(max_to.add(i).cast::<v128>()));
                let b1 = f64x2_sub(v128_load(tf.add(i).cast::<v128>()), fu);
                let b2 = f64x2_sub(pu, v128_load(tt.add(i).cast::<v128>()));
                best = f64x2_pmax(best, f64x2_pmax(b1, b2));
                i += 2;
            }
            let mut acc = f64x2_extract_lane::<0>(best).max(f64x2_extract_lane::<1>(best));
            while i < k {
                acc = acc
                    .max(*tf.add(i) - *from_u.add(i))
                    .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
                i += 1;
            }
            return acc;
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        let _ = symmetric;
        let mut acc = 0.0_f64;
        for i in 0..k {
            acc = acc
                .max(*tf.add(i) - *from_u.add(i))
                .max((*to_u.add(i)).min(*max_to.add(i)) - *tt.add(i));
        }
        acc
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_both_simd128_or_scalar(
    k: usize,
    symmetric: bool,
    from_u: *const f64,
    to_u: *const f64,
    max_from: *const f64,
    max_to: *const f64,
    tf: *const f64,
    tt: *const f64,
    sf: *const f64,
    st: *const f64,
) -> (f64, f64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        unsafe {
            let (mut bf, mut bb) = (_mm_setzero_pd(), _mm_setzero_pd());
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = _mm_loadu_pd(from_u.add(i));
                let tu = if symmetric {
                    fu
                } else {
                    _mm_loadu_pd(to_u.add(i))
                };
                let b1_f = _mm_sub_pd(_mm_loadu_pd(tf.add(i)), fu);
                let b2_f = _mm_sub_pd(
                    _mm_min_pd(tu, _mm_loadu_pd(max_to.add(i))),
                    _mm_loadu_pd(tt.add(i)),
                );
                bf = _mm_max_pd(bf, _mm_max_pd(b1_f, b2_f));
                let b1_b = _mm_sub_pd(
                    _mm_min_pd(fu, _mm_loadu_pd(max_from.add(i))),
                    _mm_loadu_pd(sf.add(i)),
                );
                let b2_b = _mm_sub_pd(_mm_loadu_pd(st.add(i)), tu);
                bb = _mm_max_pd(bb, _mm_max_pd(b1_b, b2_b));
                i += 2;
            }
            let acc_f = _mm_cvtsd_f64(_mm_max_sd(bf, _mm_unpackhi_pd(bf, bf)));
            let acc_b = _mm_cvtsd_f64(_mm_max_sd(bb, _mm_unpackhi_pd(bb, bb)));
            return eval_both_tail(
                i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
            );
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        unsafe {
            let (mut bf, mut bb) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = vld1q_f64(from_u.add(i));
                let tu = if symmetric {
                    fu
                } else {
                    vld1q_f64(to_u.add(i))
                };
                let b1_f = vsubq_f64(vld1q_f64(tf.add(i)), fu);
                let b2_f = vsubq_f64(
                    vminq_f64(tu, vld1q_f64(max_to.add(i))),
                    vld1q_f64(tt.add(i)),
                );
                bf = vmaxq_f64(bf, vmaxq_f64(b1_f, b2_f));
                let b1_b = vsubq_f64(
                    vminq_f64(fu, vld1q_f64(max_from.add(i))),
                    vld1q_f64(sf.add(i)),
                );
                let b2_b = vsubq_f64(vld1q_f64(st.add(i)), tu);
                bb = vmaxq_f64(bb, vmaxq_f64(b1_b, b2_b));
                i += 2;
            }
            return eval_both_tail(
                i,
                k,
                vmaxvq_f64(bf),
                vmaxvq_f64(bb),
                from_u,
                to_u,
                max_from,
                max_to,
                tf,
                tt,
                sf,
                st,
            );
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        unsafe {
            let (mut bf, mut bb) = (f64x2_splat(0.0), f64x2_splat(0.0));
            let mut i = 0usize;
            while i + 2 <= k {
                let fu = v128_load(from_u.add(i).cast::<v128>());
                let tu = if symmetric {
                    fu
                } else {
                    v128_load(to_u.add(i).cast::<v128>())
                };
                let b1_f = f64x2_sub(v128_load(tf.add(i).cast::<v128>()), fu);
                let b2_f = f64x2_sub(
                    f64x2_pmin(tu, v128_load(max_to.add(i).cast::<v128>())),
                    v128_load(tt.add(i).cast::<v128>()),
                );
                bf = f64x2_pmax(bf, f64x2_pmax(b1_f, b2_f));
                let b1_b = f64x2_sub(
                    f64x2_pmin(fu, v128_load(max_from.add(i).cast::<v128>())),
                    v128_load(sf.add(i).cast::<v128>()),
                );
                let b2_b = f64x2_sub(v128_load(st.add(i).cast::<v128>()), tu);
                bb = f64x2_pmax(bb, f64x2_pmax(b1_b, b2_b));
                i += 2;
            }
            let acc_f = f64x2_extract_lane::<0>(bf).max(f64x2_extract_lane::<1>(bf));
            let acc_b = f64x2_extract_lane::<0>(bb).max(f64x2_extract_lane::<1>(bb));
            return eval_both_tail(
                i, k, acc_f, acc_b, from_u, to_u, max_from, max_to, tf, tt, sf, st,
            );
        }
    }
    #[allow(unreachable_code)]
    unsafe {
        let _ = symmetric;
        eval_both_tail(
            0, k, 0.0, 0.0, from_u, to_u, max_from, max_to, tf, tt, sf, st,
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_alt_unidirectional(
    sc: &mut AltSparseSide,
    nu: usize,
    offsets: &[u32],
    edges: &[Edge],
    start: u32,
    goal: u32,
    mut pop_next: impl FnMut(&mut Radix16, *mut u32, u32) -> Option<(u64, u32)>,
    mut eval_h: impl FnMut(u32) -> f64,
) -> Option<(f64, Vec<u32>)> {
    let k0 = pos_f64_to_ord64(sanitize_h(eval_h(start)));
    let (sp_gen, s_gen) = sc.prepare(nu, k0);
    let si = start as usize;
    sc.stamp[si] = sp_gen;
    sc.d[si] = 0.0;
    sc.pr[si] = NO_NODE;
    sc.q.push(k0, start);

    let s_ptr = sc.settled.stamp.as_mut_ptr();
    let st_ptr = sc.stamp.as_mut_ptr();
    let d_ptr = sc.d.as_mut_ptr();
    let pr_ptr = sc.pr.as_mut_ptr();
    let off_ptr = offsets.as_ptr();
    let edg_ptr = edges.as_ptr();

    while let Some((cur_k, u)) = pop_next(&mut sc.q, s_ptr, s_gen) {
        let ui = u as usize;
        unsafe {
            *s_ptr.add(ui) = s_gen;
            let gu = *d_ptr.add(ui);
            if u == goal {
                return Some((gu, reconstruct_path(&sc.pr, start, goal)));
            }
            let mut ei = *off_ptr.add(ui) as usize;
            let e_end = *off_ptr.add(ui + 1) as usize;
            while ei < e_end {
                let e = *edg_ptr.add(ei);
                let vi = e.v as usize;
                if *s_ptr.add(vi) != s_gen {
                    let nd = gu + e.w;
                    if nd.is_finite() && (*st_ptr.add(vi) != sp_gen || nd < *d_ptr.add(vi)) {
                        *st_ptr.add(vi) = sp_gen;
                        *d_ptr.add(vi) = nd;
                        *pr_ptr.add(vi) = u;
                        let hv = if e.v == goal {
                            0.0
                        } else {
                            sanitize_h(eval_h(e.v))
                        };
                        sc.q.push(pos_f64_to_ord64(nd + hv).max(cur_k), e.v);
                    }
                }
                ei += 1;
            }
        }
    }
    None
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512cd,bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn alt_uni_avx512cd(
    sc: &mut AltSparseSide,
    nu: usize,
    offsets: &[u32],
    edges: &[Edge],
    prep: &PreparedGoal<'_>,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let k = prep.k;
    let sym = prep.symmetric;
    let (fl, tl, mt, tf, tt) = (
        prep.from_l.as_ptr(),
        prep.to_l.as_ptr(),
        prep.max_to.as_ptr(),
        prep.tf.as_ptr(),
        prep.tt.as_ptr(),
    );
    run_alt_unidirectional(
        sc,
        nu,
        offsets,
        edges,
        start,
        goal,
        |q, s_ptr, s_gen| unsafe { q.pop_unsettled_avx512cd(|v| *s_ptr.add(v as usize) != s_gen) },
        |v| {
            let base = (v as usize) * k;
            unsafe { eval_fwd_avx512(k, sym, fl.add(base), tl.add(base), mt, tf, tt) }
        },
    )
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn alt_uni_avx2(
    sc: &mut AltSparseSide,
    nu: usize,
    offsets: &[u32],
    edges: &[Edge],
    prep: &PreparedGoal<'_>,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let k = prep.k;
    let sym = prep.symmetric;
    let (fl, tl, mt, tf, tt) = (
        prep.from_l.as_ptr(),
        prep.to_l.as_ptr(),
        prep.max_to.as_ptr(),
        prep.tf.as_ptr(),
        prep.tt.as_ptr(),
    );
    run_alt_unidirectional(
        sc,
        nu,
        offsets,
        edges,
        start,
        goal,
        |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
        |v| {
            let base = (v as usize) * k;
            unsafe { eval_fwd_avx2(k, sym, fl.add(base), tl.add(base), mt, tf, tt) }
        },
    )
}

pub(crate) fn shortest_path_raw_slices(
    n: u32,
    offsets: &[u32],
    edges: &[Edge],
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    let nu = n as usize;
    let res = TLS_ALT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        run_alt_unidirectional(
            &mut sc.fwd,
            nu,
            offsets,
            edges,
            start,
            goal,
            |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
            |_| 0.0,
        )
    });
    Ok(res)
}

pub(crate) fn shortest_path_alt_slices(
    n: u32,
    offsets: &[u32],
    edges: &[Edge],
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != n {
        return shortest_path_raw_slices(n, offsets, edges, start, goal);
    }
    let nu = n as usize;
    let prep = PreparedGoal::new(landmarks, goal);
    let res = TLS_ALT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if crate::detect::avx512cd_vl() {
            return unsafe {
                alt_uni_avx512cd(&mut sc.fwd, nu, offsets, edges, &prep, start, goal)
            };
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
            return unsafe { alt_uni_avx2(&mut sc.fwd, nu, offsets, edges, &prep, start, goal) };
        }
        run_alt_unidirectional(
            &mut sc.fwd,
            nu,
            offsets,
            edges,
            start,
            goal,
            |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
            |v| prep.eval_scalar(v),
        )
    });
    Ok(res)
}

/// Unidirectional ALT shortest path using precomputed [`Landmarks`] (`AVX-512F` 8-wide / `AVX2`
/// 4-wide / `SIMD128` 2-wide lower-bound kernel over `Radix16`).
pub fn shortest_path_alt(
    ws: &mut Workspace,
    g: &CsrGraph,
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let n = g.num_nodes();
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != n {
        return backend::shortest_path_astar(ws, g, start, goal, |_| 0.0);
    }
    shortest_path_alt_slices(n, g.offsets(), g.edges(), landmarks, start, goal)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_bi_alt_core(
    sc: &mut AltScratch,
    nu: usize,
    fwd_offsets: &[u32],
    fwd_edges: &[Edge],
    rev_offsets: &[u32],
    rev_edges: &[Edge],
    start: u32,
    goal: u32,
    mut pop_next: impl FnMut(&mut Radix16, *mut u32, u32) -> Option<(u64, u32)>,
    mut eval_both: impl FnMut(u32) -> (f64, f64),
) -> Option<(f64, Vec<u32>)> {
    let (hf_s, hb_s) = eval_both(start);
    let (hf_t, hb_t) = eval_both(goal);
    let (pf_start, pb_goal) = (0.5 * (hf_s - hb_s), 0.5 * (hb_t - hf_t));
    let (cf, cb) = ((-pf_start).max(0.0), (-pb_goal).max(0.0));
    let kf0 = pos_f64_to_ord64((pf_start + cf).max(0.0));
    let kb0 = pos_f64_to_ord64((pb_goal + cb).max(0.0));

    let (f_gen, f_sgen) = sc.fwd.prepare(nu, kf0);
    let (b_gen, b_sgen) = sc.bwd.prepare(nu, kb0);

    let (si, ti) = (start as usize, goal as usize);
    sc.fwd.stamp[si] = f_gen;
    sc.fwd.d[si] = 0.0;
    sc.fwd.pr[si] = NO_NODE;
    sc.fwd.q.push(kf0, start);

    sc.bwd.stamp[ti] = b_gen;
    sc.bwd.d[ti] = 0.0;
    sc.bwd.pr[ti] = NO_NODE;
    sc.bwd.q.push(kb0, goal);

    let (fs_ptr, bs_ptr) = (
        sc.fwd.settled.stamp.as_mut_ptr(),
        sc.bwd.settled.stamp.as_mut_ptr(),
    );
    let (fst_ptr, bst_ptr) = (sc.fwd.stamp.as_mut_ptr(), sc.bwd.stamp.as_mut_ptr());
    let (fd_ptr, bd_ptr) = (sc.fwd.d.as_mut_ptr(), sc.bwd.d.as_mut_ptr());
    let (fpr_ptr, bpr_ptr) = (sc.fwd.pr.as_mut_ptr(), sc.bwd.pr.as_mut_ptr());
    let (fwd_off, fwd_edg) = (fwd_offsets.as_ptr(), fwd_edges.as_ptr());
    let (rev_off, rev_edg) = (rev_offsets.as_ptr(), rev_edges.as_ptr());

    let mut mu = f64::INFINITY;
    let mut meet = NO_NODE;
    let (mut cur_f, mut cur_b) = (None, None);

    macro_rules! step_side {
        ($cur_k:expr, $u:expr, $s_ptr:expr, $sgen:expr, $st_ptr:expr, $ep:expr, $d_ptr:expr, $pr_ptr:expr, $o_st:expr, $o_gen:expr, $o_d:expr, $off:expr, $edg:expr, $q:expr, $c_off:expr, $is_fwd:expr) => {{
            let (cur_k, u) = ($cur_k, $u);
            let ui = u as usize;
            unsafe {
                *$s_ptr.add(ui) = $sgen;
                let gu = *$d_ptr.add(ui);
                if *$o_st.add(ui) == $o_gen {
                    let cand = gu + *$o_d.add(ui);
                    if cand < mu {
                        mu = cand;
                        meet = u;
                    }
                }
                let mut ei = *$off.add(ui) as usize;
                let e_end = *$off.add(ui + 1) as usize;
                while ei < e_end {
                    let e = *$edg.add(ei);
                    let vi = e.v as usize;
                    if *$s_ptr.add(vi) != $sgen {
                        let nd = gu + e.w;
                        if nd.is_finite()
                            && nd < mu
                            && (*$st_ptr.add(vi) != $ep || nd < *$d_ptr.add(vi))
                        {
                            *$st_ptr.add(vi) = $ep;
                            *$d_ptr.add(vi) = nd;
                            *$pr_ptr.add(vi) = u;
                            if *$o_st.add(vi) == $o_gen {
                                let cand = nd + *$o_d.add(vi);
                                if cand < mu {
                                    mu = cand;
                                    meet = e.v;
                                }
                            }
                            let (hf, hb) = eval_both(e.v);
                            let (h_dir, p) = if $is_fwd {
                                (hf, 0.5 * (hf - hb))
                            } else {
                                (hb, 0.5 * (hb - hf))
                            };
                            if mu.is_finite() && nd + h_dir > mu + (mu.abs() * 1e-12 + 1e-12) {
                                ei += 1;
                                continue;
                            }
                            let key = pos_f64_to_ord64((nd + p + $c_off).max(0.0)).max(cur_k);
                            $q.push(key, e.v);
                        }
                    }
                    ei += 1;
                }
            }
        }};
    }

    loop {
        if cur_f.is_none() {
            cur_f = pop_next(&mut sc.fwd.q, fs_ptr, f_sgen);
            if cur_f.is_none() {
                break;
            }
        }
        if cur_b.is_none() {
            cur_b = pop_next(&mut sc.bwd.q, bs_ptr, b_sgen);
            if cur_b.is_none() {
                break;
            }
        }

        let (kf, _) = unsafe { cur_f.unwrap_unchecked() };
        let (kb, _) = unsafe { cur_b.unwrap_unchecked() };

        if mu.is_finite() {
            let top_sum = (ord64_to_pos_f64(kf) - cf) + (ord64_to_pos_f64(kb) - cb);
            if top_sum >= mu - (mu.abs() * 1e-12 + 1e-12) {
                break;
            }
        }

        if kf <= kb {
            let (cur_k, u) = unsafe { cur_f.take().unwrap_unchecked() };
            step_side!(
                cur_k, u, fs_ptr, f_sgen, fst_ptr, f_gen, fd_ptr, fpr_ptr, bst_ptr, b_gen, bd_ptr,
                fwd_off, fwd_edg, sc.fwd.q, cf, true
            );
        } else {
            let (cur_k, u) = unsafe { cur_b.take().unwrap_unchecked() };
            step_side!(
                cur_k, u, bs_ptr, b_sgen, bst_ptr, b_gen, bd_ptr, bpr_ptr, fst_ptr, f_gen, fd_ptr,
                rev_off, rev_edg, sc.bwd.q, cb, false
            );
        }
    }

    if meet == NO_NODE {
        return None;
    }
    let mut path = reconstruct_path(&sc.fwd.pr, start, meet);
    let mut cur = sc.bwd.pr[meet as usize];
    while cur != NO_NODE {
        path.push(cur);
        cur = sc.bwd.pr[cur as usize];
    }
    Some((mu, path))
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512cd,bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn bi_alt_avx512cd(
    sc: &mut AltScratch,
    nu: usize,
    fwd_offsets: &[u32],
    fwd_edges: &[Edge],
    rev_offsets: &[u32],
    rev_edges: &[Edge],
    prep: &PreparedBi<'_>,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let k = prep.k;
    let sym = prep.symmetric;
    let (fl, tl, mf, mt, tf, tt, sf, st) = (
        prep.from_l.as_ptr(),
        prep.to_l.as_ptr(),
        prep.max_from.as_ptr(),
        prep.max_to.as_ptr(),
        prep.tf.as_ptr(),
        prep.tt.as_ptr(),
        prep.sf.as_ptr(),
        prep.st.as_ptr(),
    );
    run_bi_alt_core(
        sc,
        nu,
        fwd_offsets,
        fwd_edges,
        rev_offsets,
        rev_edges,
        start,
        goal,
        |q, s_ptr, s_gen| unsafe { q.pop_unsettled_avx512cd(|v| *s_ptr.add(v as usize) != s_gen) },
        |v| {
            let base = (v as usize) * k;
            unsafe { eval_both_avx512(k, sym, fl.add(base), tl.add(base), mf, mt, tf, tt, sf, st) }
        },
    )
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn bi_alt_avx2(
    sc: &mut AltScratch,
    nu: usize,
    fwd_offsets: &[u32],
    fwd_edges: &[Edge],
    rev_offsets: &[u32],
    rev_edges: &[Edge],
    prep: &PreparedBi<'_>,
    start: u32,
    goal: u32,
) -> Option<(f64, Vec<u32>)> {
    let k = prep.k;
    let sym = prep.symmetric;
    let (fl, tl, mf, mt, tf, tt, sf, st) = (
        prep.from_l.as_ptr(),
        prep.to_l.as_ptr(),
        prep.max_from.as_ptr(),
        prep.max_to.as_ptr(),
        prep.tf.as_ptr(),
        prep.tt.as_ptr(),
        prep.sf.as_ptr(),
        prep.st.as_ptr(),
    );
    run_bi_alt_core(
        sc,
        nu,
        fwd_offsets,
        fwd_edges,
        rev_offsets,
        rev_edges,
        start,
        goal,
        |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
        |v| {
            let base = (v as usize) * k;
            unsafe { eval_both_avx2(k, sym, fl.add(base), tl.add(base), mf, mt, tf, tt, sf, st) }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shortest_path_bidirectional_raw_slices(
    n: u32,
    fwd_offsets: &[u32],
    fwd_edges: &[Edge],
    rev_offsets: &[u32],
    rev_edges: &[Edge],
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    let nu = n as usize;
    let res = TLS_ALT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        run_bi_alt_core(
            &mut sc,
            nu,
            fwd_offsets,
            fwd_edges,
            rev_offsets,
            rev_edges,
            start,
            goal,
            |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
            |_| (0.0, 0.0),
        )
    });
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shortest_path_bidirectional_alt_slices(
    n: u32,
    fwd_offsets: &[u32],
    fwd_edges: &[Edge],
    rev_offsets: &[u32],
    rev_edges: &[Edge],
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if start == goal {
        return Ok(Some((0.0, vec![start])));
    }
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != n {
        return shortest_path_bidirectional_raw_slices(
            n,
            fwd_offsets,
            fwd_edges,
            rev_offsets,
            rev_edges,
            start,
            goal,
        );
    }
    let nu = n as usize;
    let prep = PreparedBi::new(landmarks, start, goal);
    let res = TLS_ALT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if crate::detect::avx512cd_vl() {
            return unsafe {
                bi_alt_avx512cd(
                    &mut sc,
                    nu,
                    fwd_offsets,
                    fwd_edges,
                    rev_offsets,
                    rev_edges,
                    &prep,
                    start,
                    goal,
                )
            };
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        if crate::detect::avx2() && crate::detect::bmi2_popcnt() {
            return unsafe {
                bi_alt_avx2(
                    &mut sc,
                    nu,
                    fwd_offsets,
                    fwd_edges,
                    rev_offsets,
                    rev_edges,
                    &prep,
                    start,
                    goal,
                )
            };
        }
        run_bi_alt_core(
            &mut sc,
            nu,
            fwd_offsets,
            fwd_edges,
            rev_offsets,
            rev_edges,
            start,
            goal,
            |q, s_ptr, s_gen| q.pop_unsettled(|v| unsafe { *s_ptr.add(v as usize) != s_gen }),
            |v| prep.eval_both_portable(v),
        )
    });
    Ok(res)
}

pub(crate) fn shortest_path_bidirectional_alt_csrs(
    fwd_csr: &CsrGraph,
    rev_csr: &CsrGraph,
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    shortest_path_bidirectional_alt_slices(
        fwd_csr.num_nodes(),
        fwd_csr.offsets(),
        fwd_csr.edges(),
        rev_csr.offsets(),
        rev_csr.edges(),
        landmarks,
        start,
        goal,
    )
}

/// Bidirectional ALT shortest path using symmetric Goldberg-Harrelson landmark potentials and
/// full-strength lower-bound pruning (`AVX-512F` 8-wide / `AVX2` 4-wide / `SIMD128` 2-wide).
pub fn shortest_path_bidirectional_alt(
    ws: &mut Workspace,
    g: &BiCsrGraph,
    landmarks: &Landmarks,
    start: u32,
    goal: u32,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let n = g.num_nodes();
    if landmarks.num_landmarks() == 0 || landmarks.num_nodes() != n {
        return backend::shortest_path_bidirectional(ws, g, start, goal);
    }
    shortest_path_bidirectional_alt_csrs(g.forward(), g.reverse(), landmarks, start, goal)
}

// ============================================================================
// 3. Voronoi-Pruned Farthest Point Sampling & Parallel Brandes Betweenness
// ============================================================================

/// Result of Voronoi-pruned geodesic Farthest Point Sampling ([`fps_waypoints`]).
#[derive(Debug, Clone)]
pub struct FpsResult {
    /// Selected farthest-point vertex IDs (`waypoints[0] == root`, length `<= k`).
    pub waypoints: Vec<u32>,
    /// Exact shortest-path distance from `root` to every vertex in the graph.
    pub root_distances: Vec<f64>,
    /// Number of vertices reachable from `root`.
    pub settled_count: u32,
}

/// Geodesic Farthest Point Sampling starting from `root` with `Radix16` Voronoi-pruned
/// incremental Dijkstra (`bpath-rs v0.5.0` `analytics::fps_waypoints`).
pub fn fps_waypoints(
    ws: &mut Workspace,
    g: &CsrGraph,
    root: u32,
    k: u32,
) -> Result<FpsResult, BpathError> {
    let n = g.num_nodes();
    if n == 0 || root >= n {
        return Err(BpathError::BadSource(root));
    }
    if k == 0 {
        return Err(BpathError::NoSeeds);
    }
    let nu = n as usize;
    let w_req = k.min(n) as usize;
    let mut d_root = vec![f64::INFINITY; nu];
    let res0 = backend::solve(
        ws,
        g,
        &[root],
        None,
        &Options::default(),
        &mut d_root,
        None,
        None,
    )?;

    let mut min_d = vec![-1.0_f64; nu];
    let mut max_d = 0.0_f64;
    let mut best_d = -1.0_f64;
    let mut best_v = 0u32;
    for (v, &dv) in d_root.iter().enumerate() {
        if dv.is_finite() {
            if dv > max_d {
                max_d = dv;
            }
            if v as u32 != root {
                min_d[v] = dv;
                if dv > best_d {
                    best_d = dv;
                    best_v = v as u32;
                }
            }
        }
    }

    let mut waypoints = Vec::with_capacity(w_req);
    waypoints.push(root);

    if w_req > 1 && max_d > 0.0 && best_d >= 0.0 {
        let mut rq = Radix16::default();
        let off = g.offsets();
        let edg = g.edges();
        for i in 1..w_req {
            if best_d < 0.0 {
                break;
            }
            let cur = best_v;
            waypoints.push(cur);
            min_d[cur as usize] = -1.0;

            if i + 1 < w_req {
                if best_d > 0.0 {
                    rq.clear(0);
                    for &e in g.neighbors(cur) {
                        let nd = e.w;
                        let vi = e.v as usize;
                        // Unchosen reachable vertices have `min_d[vi] >= 0.0`; chosen ones have `-1.0`.
                        if nd.is_finite() && nd < min_d[vi] {
                            min_d[vi] = nd;
                            rq.push(pos_f64_to_ord64(nd), e.v);
                        }
                    }
                    while let Some((cur_k, u)) = rq.pop_live(|v| {
                        let mv = min_d[v as usize];
                        if mv >= 0.0 {
                            pos_f64_to_ord64(mv)
                        } else {
                            u64::MAX
                        }
                    }) {
                        let ui = u as usize;
                        let du = min_d[ui];
                        for &e in &edg[(off[ui] as usize)..(off[ui + 1] as usize)] {
                            let nd = du + e.w;
                            let vi = e.v as usize;
                            if nd.is_finite() && nd < min_d[vi] {
                                min_d[vi] = nd;
                                rq.push(pos_f64_to_ord64(nd).max(cur_k), e.v);
                            }
                        }
                    }
                }
                best_d = -1.0;
                best_v = 0;
                for (v, &mv) in min_d.iter().enumerate() {
                    if mv > best_d {
                        best_d = mv;
                        best_v = v as u32;
                    }
                }
            }
        }
    }

    Ok(FpsResult {
        waypoints,
        root_distances: d_root,
        settled_count: res0.settled_count,
    })
}

const BRANDES_TILE_SZ: usize = 8;
const BRANDES_MAX_WIN_BYTES: usize = 64 * 1024 * 1024;
const BRANDES_MAX_WIN_TILES: usize = 64;

struct BrandesScratch {
    ws: Workspace,
    sbuf: Vec<SettledEntry>,
    dist: Vec<f64>,
    settle_pos: Vec<u32>,
    sigma: Vec<f64>,
    delta: Vec<f64>,
    pred_head: Vec<i32>,
    pred_u: Vec<i32>,
    pred_next: Vec<i32>,
}

impl BrandesScratch {
    fn new(n: usize, m: usize) -> Self {
        let m_cap = m.max(1);
        Self {
            ws: Workspace::with_capacity(n),
            sbuf: Vec::with_capacity(n.min(4096)),
            dist: vec![f64::INFINITY; n],
            settle_pos: vec![NO_NODE; n],
            sigma: vec![0.0; n],
            delta: vec![0.0; n],
            pred_head: vec![-1; n],
            pred_u: vec![0; m_cap],
            pred_next: vec![-1; m_cap],
        }
    }
}

fn brandes_process_tile(
    sc: &mut BrandesScratch,
    g: &CsrGraph,
    tile_sources: &[u32],
    opts: &Options<'_>,
    endpoints: bool,
    local_bc: &mut [f64],
) -> Result<(), BpathError> {
    let m_cap = sc.pred_u.len();
    for &src in tile_sources {
        backend::query_sparse(&mut sc.ws, g, &[src], None, opts, &mut sc.sbuf)?;
        let n_settled = sc.sbuf.len();
        if n_settled <= 1 {
            continue;
        }
        for (i, e) in sc.sbuf.iter().enumerate() {
            let v = e.v as usize;
            sc.dist[v] = e.d;
            sc.settle_pos[v] = i as u32;
            sc.sigma[v] = 0.0;
            sc.delta[v] = 0.0;
            sc.pred_head[v] = -1;
        }
        sc.sigma[src as usize] = 1.0;

        let mut pred_cnt = 0usize;
        for (i, e) in sc.sbuf.iter().enumerate() {
            let u = e.v;
            let su = sc.sigma[u as usize];
            if su == 0.0 {
                continue;
            }
            let du = sc.dist[u as usize];
            for &arc in g.neighbors(u) {
                let v = arc.v;
                if v == u {
                    continue;
                }
                let vpos = sc.settle_pos[v as usize];
                if vpos <= i as u32 || (vpos as usize) >= n_settled {
                    continue;
                }
                let dv = sc.dist[v as usize];
                let cand = du + arc.w;
                let tol = 1e-12 * dv.max(1.0);
                if (cand - dv).abs() <= tol && pred_cnt < m_cap {
                    sc.sigma[v as usize] += su;
                    sc.pred_u[pred_cnt] = u as i32;
                    sc.pred_next[pred_cnt] = sc.pred_head[v as usize];
                    sc.pred_head[v as usize] = pred_cnt as i32;
                    pred_cnt += 1;
                }
            }
        }

        if endpoints {
            local_bc[src as usize] += (n_settled - 1) as f64;
        }
        for rev in (0..n_settled).rev() {
            let w_node = sc.sbuf[rev].v;
            let sw = sc.sigma[w_node as usize];
            if sw > 0.0 {
                let coeff = (1.0 + sc.delta[w_node as usize]) / sw;
                let mut e_idx = sc.pred_head[w_node as usize];
                while e_idx >= 0 {
                    let vp = sc.pred_u[e_idx as usize] as usize;
                    sc.delta[vp] += sc.sigma[vp] * coeff;
                    e_idx = sc.pred_next[e_idx as usize];
                }
            }
            if w_node != src {
                local_bc[w_node as usize] +=
                    sc.delta[w_node as usize] + if endpoints { 1.0 } else { 0.0 };
            }
        }

        for e in &sc.sbuf {
            let v = e.v as usize;
            sc.dist[v] = f64::INFINITY;
            sc.settle_pos[v] = NO_NODE;
            sc.pred_head[v] = -1;
        }
    }
    Ok(())
}

/// Deterministic parallel Brandes betweenness centrality over [`crate::pool::global_pool`] with
/// windowed fixed-tile reduction (`<= 64 MiB` cap; bit-identical IEEE-754 output across thread
/// counts).
///
/// Requires strictly positive arc weights (`e.w > 0.0`). On symmetric undirected CSRs where each
/// edge is represented by two directed arcs, divide by `2.0` for undirected pair conventions.
pub fn brandes_betweenness(
    g: &CsrGraph,
    sources: &[u32],
    budget: f64,
    endpoints: bool,
    out: &mut [f64],
) -> Result<(), BpathError> {
    if budget.is_nan() || budget < 0.0 {
        return Err(BpathError::BadBudget);
    }
    let n = g.num_nodes();
    let m = g.num_arcs();
    if n > i32::MAX as u32 || m > i32::MAX as usize {
        return Err(BpathError::Truncated);
    }
    let nu = n as usize;
    if out.len() < nu {
        return Err(BpathError::Truncated);
    }
    if g.edges().iter().any(|e| e.w <= 0.0) {
        return Err(BpathError::InvalidWeight);
    }
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }

    let out_slice = &mut out[..nu];
    out_slice.fill(0.0);
    if nu == 0 || sources.is_empty() {
        return Ok(());
    }

    let opts = Options {
        budget,
        ..Options::default()
    };
    let row_bytes = nu
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or(BpathError::Truncated)?;
    let n_tiles = sources.len().div_ceil(BRANDES_TILE_SZ);
    let max_win_tiles = (BRANDES_MAX_WIN_BYTES / row_bytes).clamp(1, BRANDES_MAX_WIN_TILES);
    let win_cap = n_tiles.min(max_win_tiles);
    let use_par = win_cap >= 2 && crate::pool::effective_threads() > 1;

    let mut serial_sc = (!use_par).then(|| BrandesScratch::new(nu, m));
    let mut serial_buf = if use_par {
        Vec::new()
    } else {
        vec![0.0_f64; nu]
    };

    let mut win_lo = 0usize;
    while win_lo < n_tiles {
        let win_cnt = (n_tiles - win_lo).min(win_cap);
        if use_par {
            let tiles =
                crate::pool::global_pool().par_map_indexed(win_cnt, 1, &|local_tile,
                                                                         tls_sc: &mut Option<
                    BrandesScratch,
                >|
                 -> Result<
                    Vec<f64>,
                    BpathError,
                > {
                    let sc = tls_sc.get_or_insert_with(|| BrandesScratch::new(nu, m));
                    let tile_id = win_lo + local_tile;
                    let lo = tile_id * BRANDES_TILE_SZ;
                    let hi = (lo + BRANDES_TILE_SZ).min(sources.len());
                    let mut tile_bc = vec![0.0_f64; nu];
                    brandes_process_tile(sc, g, &sources[lo..hi], &opts, endpoints, &mut tile_bc)?;
                    Ok(tile_bc)
                });
            // Fixed-order deterministic IEEE-754 tile accumulation (`0..win_cnt`).
            for tile_res in tiles {
                let tile_bc = tile_res?;
                for (dst, &v) in out_slice.iter_mut().zip(&tile_bc) {
                    *dst += v;
                }
            }
        } else {
            let sc = serial_sc.as_mut().unwrap();
            for local_tile in 0..win_cnt {
                let tile_id = win_lo + local_tile;
                let lo = tile_id * BRANDES_TILE_SZ;
                let hi = (lo + BRANDES_TILE_SZ).min(sources.len());
                serial_buf.fill(0.0);
                brandes_process_tile(sc, g, &sources[lo..hi], &opts, endpoints, &mut serial_buf)?;
                for (dst, &v) in out_slice.iter_mut().zip(&serial_buf) {
                    *dst += v;
                }
            }
        }
        win_lo += win_cnt;
    }
    Ok(())
}

// ============================================================================
// 4. Tesla Valvular Conduit (Passive Graph Diode & 3-Port Baffle TurnTable)
// ============================================================================

/// Parameters governing passive Tesla valvular conduit reweighting (`bpath-rs v0.5.0` `fluidics`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeslaValveConfig {
    /// Linear reverse-gradient drag coefficient (`>= 0.0`).
    pub alpha_linear: f64,
    /// Quadratic inertial vortex-collision coefficient (`>= 0.0`).
    pub beta_vortex: f64,
    /// Non-negative Stokes denominator regularization (`>= 0.0`).
    pub stokes_eps: f64,
    /// Optional per-arc diodicity ceiling (`>= 1.0`, or `f64::INFINITY` for uncapped).
    pub max_diodicity: f64,
}

impl Default for TeslaValveConfig {
    #[inline]
    fn default() -> Self {
        Self {
            alpha_linear: 0.5,
            beta_vortex: 2.0,
            stokes_eps: 1e-6,
            max_diodicity: f64::INFINITY,
        }
    }
}

impl TeslaValveConfig {
    /// Validate that all valvular conduit coefficients are physical and non-NaN.
    pub fn validate(&self) -> Result<(), BpathError> {
        if !self.alpha_linear.is_finite()
            || self.alpha_linear < 0.0
            || !self.beta_vortex.is_finite()
            || self.beta_vortex < 0.0
            || !self.stokes_eps.is_finite()
            || self.stokes_eps < 0.0
            || self.max_diodicity.is_nan()
            || self.max_diodicity < 1.0
        {
            return Err(BpathError::InvalidWeight);
        }
        Ok(())
    }
}

/// Summary diagnostics emitted by [`tesla_valve_reweight`] and [`build_tesla_valve_graph`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeslaValveStats {
    /// Number of forward or equipotential arcs left at exact baseline weight (`delta == 0`).
    pub transparent_arcs: usize,
    /// Number of reverse-gradient arcs rectified with extra valvular impedance (`delta > 0`).
    pub rectified_arcs: usize,
    /// Peak per-arc diodicity multiplier `w_tv / w0` across positive-weight arcs (`>= 1.0`).
    pub max_arc_diodicity: f64,
    /// Arithmetic mean of `w_tv / w0` across rectified positive-weight arcs (`1.0` if none).
    pub mean_rectified_diodicity: f64,
}

/// Global forward-vs-reverse network diodicity measured between `sources` and `targets`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiodicityResult {
    /// Shortest-path distance `d(sources -> targets)` in the forward direction.
    pub forward_distance: f64,
    /// Shortest-path distance `d(targets -> sources)` in the reverse direction.
    pub reverse_distance: f64,
    /// Dimensionless diodicity ratio `reverse_distance / forward_distance` (`>= 0.0`).
    pub diodicity_ratio: f64,
    /// Normalized rectification efficiency `(d_rev - d_fwd) / (d_rev + d_fwd)` in `[-1.0, 1.0]`.
    pub rectification_efficiency: f64,
}

/// Evaluate non-conservative Tesla valvular conduit weights for every CSR arc in `g` into
/// `weights_out[..g.num_arcs()]`.
pub fn tesla_valve_reweight(
    g: &CsrGraph,
    potentials: &[f64],
    cfg: &TeslaValveConfig,
    weights_out: &mut [f64],
) -> Result<TeslaValveStats, BpathError> {
    cfg.validate()?;
    let n = g.num_nodes() as usize;
    let m = g.num_arcs();
    if potentials.len() < n || weights_out.len() < m {
        return Err(BpathError::Truncated);
    }
    for &p in &potentials[..n] {
        if !p.is_finite() {
            return Err(BpathError::InvalidSeedPotentials);
        }
    }

    let offsets = g.offsets();
    let edges = g.edges();
    let cap_mult = cfg.max_diodicity;
    let has_cap = cap_mult.is_finite();

    let mut transparent_arcs = 0usize;
    let mut rectified_arcs = 0usize;
    let mut max_arc_diodicity = 1.0_f64;
    let mut sum_rect_diodicity = 0.0_f64;
    let mut pos_rect_cnt = 0usize;

    for u in 0..n {
        let phi_u = potentials[u];
        let start = offsets[u] as usize;
        let end = offsets[u + 1] as usize;
        for ei in start..end {
            let e = edges[ei];
            let w0 = e.w;
            let delta = phi_u - potentials[e.v as usize];
            if delta <= 0.0 {
                weights_out[ei] = w0;
                transparent_arcs += 1;
            } else {
                let denom = w0 + cfg.stokes_eps;
                let vortex = if denom > 0.0 {
                    cfg.beta_vortex * (delta * delta) / denom
                } else {
                    0.0
                };
                let mut w_tv = w0 + cfg.alpha_linear * delta + vortex;
                if has_cap && w0 > 0.0 {
                    let ceiling = w0 * cap_mult;
                    if w_tv > ceiling {
                        w_tv = ceiling;
                    }
                }
                if !w_tv.is_finite() {
                    return Err(BpathError::InvalidWeight);
                }
                weights_out[ei] = w_tv;
                rectified_arcs += 1;
                if w0 > 0.0 {
                    let ratio = w_tv / w0;
                    if ratio > max_arc_diodicity {
                        max_arc_diodicity = ratio;
                    }
                    sum_rect_diodicity += ratio;
                    pos_rect_cnt += 1;
                }
            }
        }
    }

    let mean_rectified_diodicity = if pos_rect_cnt > 0 {
        sum_rect_diodicity / (pos_rect_cnt as f64)
    } else {
        1.0
    };

    Ok(TeslaValveStats {
        transparent_arcs,
        rectified_arcs,
        max_arc_diodicity,
        mean_rectified_diodicity,
    })
}

/// Build a new [`CsrGraph`] preserving the exact CSR topology and arc indices of `g` with Tesla
/// valvular conduit weights induced by `potentials`.
pub fn build_tesla_valve_graph(
    g: &CsrGraph,
    potentials: &[f64],
    cfg: &TeslaValveConfig,
) -> Result<(CsrGraph, TeslaValveStats), BpathError> {
    let m = g.num_arcs();
    let mut w_tv = vec![0.0_f64; m];
    let stats = tesla_valve_reweight(g, potentials, cfg, &mut w_tv)?;
    let old_edges = g.edges();
    let mut new_edges = Vec::with_capacity(m);
    for ei in 0..m {
        new_edges.push(Edge {
            w: w_tv[ei],
            v: old_edges[ei].v,
        });
    }
    let out_g = CsrGraph::from_raw_csr(g.num_nodes(), g.offsets().to_vec(), new_edges)?;
    Ok((out_g, stats))
}

/// Synthesize a 3-port Tesla baffle junction [`TurnTable`] over `g` and `potentials`.
pub fn tesla_valve_turns(
    g: &CsrGraph,
    potentials: &[f64],
    head_on_gain: f64,
    u_turn_penalty: f64,
) -> Result<TurnTable, BpathError> {
    let n = g.num_nodes() as usize;
    if potentials.len() < n {
        return Err(BpathError::Truncated);
    }
    if !head_on_gain.is_finite()
        || head_on_gain < 0.0
        || u_turn_penalty.is_nan()
        || u_turn_penalty < 0.0
    {
        return Err(BpathError::InvalidWeight);
    }
    for &p in &potentials[..n] {
        if !p.is_finite() {
            return Err(BpathError::InvalidSeedPotentials);
        }
    }
    if head_on_gain == 0.0 {
        return TurnTable::new(core::iter::empty(), u_turn_penalty);
    }

    let mut in_off = vec![0usize; n + 1];
    for u in 0..n {
        let phi_u = potentials[u];
        for e in g.neighbors(u as u32) {
            if phi_u > potentials[e.v as usize] {
                in_off[e.v as usize] = in_off[e.v as usize]
                    .checked_add(1)
                    .ok_or(BpathError::Truncated)?;
            }
        }
    }
    let mut acc = 0usize;
    for slot in &mut in_off[..n] {
        let deg = *slot;
        *slot = acc;
        acc = acc.checked_add(deg).ok_or(BpathError::Truncated)?;
    }
    in_off[n] = acc;

    let mut in_u = vec![0u32; acc];
    let mut in_delta = vec![0.0_f64; acc];
    for u in 0..n {
        let phi_u = potentials[u];
        for e in g.neighbors(u as u32) {
            let vi = e.v as usize;
            let d_in = phi_u - potentials[vi];
            if d_in > 0.0 {
                let pos = in_off[vi];
                in_off[vi] = pos + 1;
                in_u[pos] = u as u32;
                in_delta[pos] = d_in;
            }
        }
    }
    in_off.copy_within(0..n, 1);
    in_off[0] = 0;

    let mut rules = Vec::new();
    for v in 0..n {
        let s_in = in_off[v];
        let e_in = in_off[v + 1];
        if s_in == e_in {
            continue;
        }
        let phi_v = potentials[v];
        for e_out in g.neighbors(v as u32) {
            let w = e_out.v;
            let d_out = phi_v - potentials[w as usize];
            if d_out <= 0.0 {
                continue;
            }
            for idx in s_in..e_in {
                let u = in_u[idx];
                if u == w {
                    continue;
                }
                let d_in = in_delta[idx];
                let sum = d_in + d_out;
                if sum > 0.0 {
                    let pen = head_on_gain * (2.0 * d_in * d_out / sum);
                    if pen > 0.0 {
                        rules.push(TurnRule::penalty(u, v as u32, w, pen));
                    }
                }
            }
        }
    }
    TurnTable::new(rules, u_turn_penalty)
}

fn dedup_validated_nodes(nodes: &[u32], n: u32, is_source: bool) -> Result<Vec<u32>, BpathError> {
    if nodes.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    let mut out = Vec::with_capacity(nodes.len());
    for &v in nodes {
        if v >= n {
            return Err(if is_source {
                BpathError::BadSource(v)
            } else {
                BpathError::BadTarget(v)
            });
        }
        out.push(v);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Measure exact forward distance `d(sources -> targets)` vs. reverse distance
/// `d(targets -> sources)` and network diodicity on `g`.
pub fn graph_diodicity(
    ws: &mut Workspace,
    g: &CsrGraph,
    sources: &[u32],
    targets: &[u32],
) -> Result<DiodicityResult, BpathError> {
    let n = g.num_nodes();
    let uniq_s = dedup_validated_nodes(sources, n, true)?;
    let uniq_t = dedup_validated_nodes(targets, n, false)?;
    let nu = n as usize;

    let mut dist = vec![f64::INFINITY; nu];
    let opts_fwd = Options {
        targets: &uniq_t,
        target_stop: TargetStop::Any,
        ..Options::default()
    };
    backend::solve(ws, g, &uniq_s, None, &opts_fwd, &mut dist, None, None)?;
    let mut d_fwd = f64::INFINITY;
    for &t in &uniq_t {
        if dist[t as usize] < d_fwd {
            d_fwd = dist[t as usize];
        }
    }

    let opts_rev = Options {
        targets: &uniq_s,
        target_stop: TargetStop::Any,
        ..Options::default()
    };
    backend::solve(ws, g, &uniq_t, None, &opts_rev, &mut dist, None, None)?;
    let mut d_rev = f64::INFINITY;
    for &s in &uniq_s {
        if dist[s as usize] < d_rev {
            d_rev = dist[s as usize];
        }
    }

    let (diodicity_ratio, rectification_efficiency) = match (d_fwd.is_finite(), d_rev.is_finite()) {
        (true, true) => {
            let sum = d_rev + d_fwd;
            let ratio = if d_fwd > 0.0 {
                d_rev / d_fwd
            } else if d_rev > 0.0 {
                f64::INFINITY
            } else {
                1.0
            };
            let eff = if sum > 0.0 {
                (d_rev - d_fwd) / sum
            } else {
                0.0
            };
            (ratio, eff)
        }
        (true, false) => (f64::INFINITY, 1.0),
        (false, true) => (0.0, -1.0),
        (false, false) => (1.0, 0.0),
    };

    Ok(DiodicityResult {
        forward_distance: d_fwd,
        reverse_distance: d_rev,
        diodicity_ratio,
        rectification_efficiency,
    })
}

// ============================================================================
// 5. Venturi Tube: Continuum Throat Cut, König Separator & Parallel Portal Join
// ============================================================================

/// One longitudinal cross-section station along a `sources -> targets` Venturi streamtube.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VenturiStation {
    /// Midpoint geodesic distance `x` from `sources` in `(0, min_distance)`.
    pub position: f64,
    /// Width `dx` of this constant-cut elementary interval.
    pub span: f64,
    /// Total arc capacity crossing the level-set cut `{d_S <= x} -> {d_S > x}`.
    pub cross_section: f64,
}

/// Directed arc `(u -> v)` at forward CSR index `edge_index` straddling the Venturi throat cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VenturiCutArc {
    pub u: u32,
    pub v: u32,
    pub edge_index: usize,
}

/// Exact Venturi constriction geometry, König minimum throat vertex separator, and Bernoulli
/// acceleration/suction metrics between `sources` and `targets`.
#[derive(Debug, Clone, PartialEq)]
pub struct VenturiThroatResult {
    pub min_distance: f64,
    pub throat_position: f64,
    pub throat_capacity: f64,
    pub chamber_capacity: f64,
    pub constriction_ratio: f64,
    pub bernoulli_suction_drop: f64,
    pub throat_arcs: Vec<VenturiCutArc>,
    pub throat_portals: Vec<u32>,
    pub profile: Vec<VenturiStation>,
}

/// Diagnostics returned by [`venturi_throat_join`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VenturiJoinStats {
    pub used_throat_factorization: bool,
    pub throat_portal_count: usize,
    pub graph_solves_executed: usize,
    pub constriction_ratio: f64,
}

/// Summary diagnostics emitted by [`venturi_bernoulli_weights`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VenturiFluxStats {
    pub entrained_arcs: usize,
    pub choked_arcs: usize,
    pub min_suction_factor: f64,
    pub max_shock_factor: f64,
}

fn konig_min_vertex_cover(
    left_nodes: &[u32],
    right_nodes: &[u32],
    edges_lr: &[(usize, usize)],
) -> Vec<u32> {
    let nl = left_nodes.len();
    let nr = right_nodes.len();
    if nl == 0 || nr == 0 || edges_lr.is_empty() {
        return Vec::new();
    }

    let mut off = vec![0usize; nl + 1];
    for &(li, _) in edges_lr {
        off[li] += 1;
    }
    let mut acc = 0usize;
    for slot in &mut off[..nl] {
        let deg = *slot;
        *slot = acc;
        acc += deg;
    }
    off[nl] = acc;
    let mut adj = vec![0usize; acc];
    for &(li, ri) in edges_lr {
        let p = off[li];
        off[li] = p + 1;
        adj[p] = ri;
    }
    off.copy_within(0..nl, 1);
    off[0] = 0;
    for li in 0..nl {
        adj[off[li]..off[li + 1]].sort_unstable();
    }

    let mut match_l = vec![usize::MAX; nl];
    let mut match_r = vec![usize::MAX; nr];
    for li in 0..nl {
        for &ri in &adj[off[li]..off[li + 1]] {
            if match_r[ri] == usize::MAX {
                match_l[li] = ri;
                match_r[ri] = li;
                break;
            }
        }
    }

    let mut vis_r = vec![0u32; nr];
    let mut epoch = 0u32;
    let mut stack_l: Vec<usize> = Vec::new();
    let mut iter_idx: Vec<usize> = Vec::new();
    let mut via_r: Vec<usize> = Vec::new();

    for start_l in 0..nl {
        if match_l[start_l] != usize::MAX {
            continue;
        }
        epoch = epoch.wrapping_add(1);
        if epoch == 0 {
            vis_r.fill(0);
            epoch = 1;
        }
        stack_l.clear();
        iter_idx.clear();
        via_r.clear();
        stack_l.push(start_l);
        iter_idx.push(off[start_l]);
        via_r.push(usize::MAX);

        'dfs: while let Some(&u_l) = stack_l.last() {
            let depth = stack_l.len() - 1;
            let end = off[u_l + 1];
            while iter_idx[depth] < end {
                let ri = adj[iter_idx[depth]];
                iter_idx[depth] += 1;
                if vis_r[ri] == epoch {
                    continue;
                }
                vis_r[ri] = epoch;
                let prev_l = match_r[ri];
                if prev_l == usize::MAX {
                    let mut cur_r = ri;
                    for d in (0..=depth).rev() {
                        let node_l = stack_l[d];
                        match_l[node_l] = cur_r;
                        match_r[cur_r] = node_l;
                        cur_r = via_r[d];
                    }
                    break 'dfs;
                }
                stack_l.push(prev_l);
                iter_idx.push(off[prev_l]);
                via_r.push(ri);
                continue 'dfs;
            }
            stack_l.pop();
            iter_idx.pop();
            via_r.pop();
        }
    }

    let mut z_l = vec![false; nl];
    let mut z_r = vec![false; nr];
    let mut queue = Vec::new();
    for (li, &ml) in match_l.iter().enumerate() {
        if ml == usize::MAX {
            z_l[li] = true;
            queue.push(li);
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let li = queue[head];
        head += 1;
        for &ri in &adj[off[li]..off[li + 1]] {
            if match_l[li] != ri && !z_r[ri] {
                z_r[ri] = true;
                let next_l = match_r[ri];
                if next_l != usize::MAX && !z_l[next_l] {
                    z_l[next_l] = true;
                    queue.push(next_l);
                }
            }
        }
    }

    let mut cover = Vec::new();
    for (li, &in_z) in z_l.iter().enumerate() {
        if !in_z {
            cover.push(left_nodes[li]);
        }
    }
    for (ri, &in_z) in z_r.iter().enumerate() {
        if in_z {
            cover.push(right_nodes[ri]);
        }
    }
    cover.sort_unstable();
    cover
}

pub(crate) fn venturi_throat_analyze_csrs(
    ws: &mut Workspace,
    fwd: &CsrGraph,
    rev: &CsrGraph,
    sources: &[u32],
    targets: &[u32],
    arc_capacities: Option<&[f64]>,
    streamtube_slack: f64,
) -> Result<Option<VenturiThroatResult>, BpathError> {
    let n = fwd.num_nodes();
    let m = fwd.num_arcs();
    if streamtube_slack.is_nan() || streamtube_slack < 0.0 {
        return Err(BpathError::BadBudget);
    }
    if let Some(caps) = arc_capacities {
        if caps.len() < m {
            return Err(BpathError::Truncated);
        }
        for &c in &caps[..m] {
            if !c.is_finite() || c < 0.0 {
                return Err(BpathError::InvalidWeight);
            }
        }
    }

    let uniq_s = dedup_validated_nodes(sources, n, true)?;
    let uniq_t = dedup_validated_nodes(targets, n, false)?;
    let nu = n as usize;

    let mut d_s = vec![f64::INFINITY; nu];
    let mut d_t = vec![f64::INFINITY; nu];
    let opts = Options::default();
    backend::solve(ws, fwd, &uniq_s, None, &opts, &mut d_s, None, None)?;
    backend::solve(ws, rev, &uniq_t, None, &opts, &mut d_t, None, None)?;

    let mut d_min = f64::INFINITY;
    for &t in &uniq_t {
        if d_s[t as usize] < d_min {
            d_min = d_s[t as usize];
        }
    }
    if !d_min.is_finite() || d_min <= 1e-15 {
        return Ok(None);
    }

    let global_tube = !streamtube_slack.is_finite();
    let max_tube_len = if global_tube {
        f64::INFINITY
    } else {
        (1.0 + streamtube_slack) * d_min + 1e-12 * d_min.max(1.0)
    };

    let offsets = fwd.offsets();
    let edges = fwd.edges();
    let mut events: Vec<(f64, f64)> = Vec::new();
    for u in 0..nu {
        let dsu = d_s[u];
        if !dsu.is_finite() || dsu >= d_min {
            continue;
        }
        for ei in (offsets[u] as usize)..(offsets[u + 1] as usize) {
            let e = edges[ei];
            let vi = e.v as usize;
            let dtv = d_t[vi];
            if !dtv.is_finite() || (!global_tube && dsu + e.w + dtv > max_tube_len) {
                continue;
            }
            let dsv = d_s[vi];
            if dsv <= dsu {
                continue;
            }
            let cap = arc_capacities.map_or(1.0, |c| c[ei]);
            events.push((dsu, cap));
            if dsv < d_min {
                events.push((dsv, -cap));
            }
        }
    }
    if events.is_empty() {
        return Ok(None);
    }
    events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let tol_x = 1e-12 * d_min.max(1.0);
    let mut profile: Vec<VenturiStation> = Vec::new();
    let mut cur_x = 0.0_f64;
    let mut cur_cap = 0.0_f64;
    let mut idx = 0usize;

    while cur_x + tol_x < d_min {
        while idx < events.len() && events[idx].0 <= cur_x + tol_x {
            cur_cap += events[idx].1;
            idx += 1;
        }
        if cur_cap < 0.0 {
            cur_cap = 0.0;
        }
        let next_x = if idx < events.len() && events[idx].0 + tol_x < d_min {
            events[idx].0
        } else {
            d_min
        };
        let span = next_x - cur_x;
        if span > tol_x {
            profile.push(VenturiStation {
                position: 0.5 * (cur_x + next_x),
                span,
                cross_section: cur_cap,
            });
        }
        cur_x = next_x;
    }
    if profile.is_empty() {
        return Ok(None);
    }

    let half_d = 0.5 * d_min;
    let mut best_st = profile[0];
    let mut chamber_cap = profile[0].cross_section;
    for &st in &profile[1..] {
        if st.cross_section > chamber_cap {
            chamber_cap = st.cross_section;
        }
        let tol_c = 1e-12 * best_st.cross_section.max(1.0);
        let better = if st.cross_section + tol_c < best_st.cross_section {
            true
        } else if (st.cross_section - best_st.cross_section).abs() <= tol_c {
            if st.span > best_st.span + tol_x {
                true
            } else if (st.span - best_st.span).abs() <= tol_x {
                (st.position - half_d).abs() < (best_st.position - half_d).abs()
            } else {
                false
            }
        } else {
            false
        };
        if better {
            best_st = st;
        }
    }

    let throat_x = best_st.position;
    let mut throat_arcs = Vec::new();
    let mut exact_throat_cap = 0.0_f64;
    let mut left_nodes = Vec::new();
    let mut right_nodes = Vec::new();

    for u in 0..nu {
        let dsu = d_s[u];
        if !dsu.is_finite() || dsu > throat_x {
            continue;
        }
        for ei in (offsets[u] as usize)..(offsets[u + 1] as usize) {
            let e = edges[ei];
            let vi = e.v as usize;
            let dsv = d_s[vi];
            if dsv <= throat_x {
                continue;
            }
            let dtv = d_t[vi];
            if !dtv.is_finite() || (!global_tube && dsu + e.w + dtv > max_tube_len) {
                continue;
            }
            exact_throat_cap += arc_capacities.map_or(1.0, |c| c[ei]);
            throat_arcs.push(VenturiCutArc {
                u: u as u32,
                v: e.v,
                edge_index: ei,
            });
            left_nodes.push(u as u32);
            right_nodes.push(e.v);
        }
    }

    left_nodes.sort_unstable();
    left_nodes.dedup();
    right_nodes.sort_unstable();
    right_nodes.dedup();

    let mut edges_lr = Vec::with_capacity(throat_arcs.len());
    for arc in &throat_arcs {
        let li = left_nodes.binary_search(&arc.u).unwrap();
        let ri = right_nodes.binary_search(&arc.v).unwrap();
        edges_lr.push((li, ri));
    }
    let throat_portals = konig_min_vertex_cover(&left_nodes, &right_nodes, &edges_lr);

    if exact_throat_cap > chamber_cap {
        chamber_cap = exact_throat_cap;
    }
    let constriction_ratio = if exact_throat_cap > 0.0 {
        (chamber_cap / exact_throat_cap).max(1.0)
    } else {
        f64::INFINITY
    };
    let bernoulli_suction_drop = if constriction_ratio.is_finite() {
        0.5 * (constriction_ratio * constriction_ratio - 1.0)
    } else {
        f64::INFINITY
    };

    Ok(Some(VenturiThroatResult {
        min_distance: d_min,
        throat_position: throat_x,
        throat_capacity: exact_throat_cap,
        chamber_capacity: chamber_cap,
        constriction_ratio,
        bernoulli_suction_drop,
        throat_arcs,
        throat_portals,
        profile,
    }))
}

/// Locate the exact minimum-capacity Venturi throat cut and König minimum vertex separator
/// between `sources` and `targets` on `bi` (`bpath-rs v0.5.0` `fluidics::venturi_throat_analyze`).
pub fn venturi_throat_analyze(
    ws: &mut Workspace,
    bi: &BiCsrGraph,
    sources: &[u32],
    targets: &[u32],
    arc_capacities: Option<&[f64]>,
    streamtube_slack: f64,
) -> Result<Option<VenturiThroatResult>, BpathError> {
    venturi_throat_analyze_csrs(
        ws,
        bi.forward(),
        bi.reverse(),
        sources,
        targets,
        arc_capacities,
        streamtube_slack,
    )
}

pub(crate) fn venturi_throat_join_csrs(
    ws: &mut Workspace,
    fwd: &CsrGraph,
    rev: &CsrGraph,
    symmetric: bool,
    sources: &[u32],
    targets: &[u32],
    d_out: &mut [f64],
) -> Result<VenturiJoinStats, BpathError> {
    let n = fwd.num_nodes();
    let ns = sources.len();
    let nt = targets.len();
    if ns == 0 || nt == 0 {
        return Err(BpathError::NoSeeds);
    }
    let total = ns.checked_mul(nt).ok_or(BpathError::Truncated)?;
    if d_out.len() < total {
        return Err(BpathError::Truncated);
    }

    let uniq_s = dedup_validated_nodes(sources, n, true)?;
    let uniq_t = dedup_validated_nodes(targets, n, false)?;
    let direct_budget = uniq_s.len().min(uniq_t.len());
    let nu = n as usize;

    let min_budget_for_probe = if symmetric { 4 } else { 5 };
    if direct_budget >= min_budget_for_probe
        && let Some(throat) =
            venturi_throat_analyze_csrs(ws, fwd, rev, &uniq_s, &uniq_t, None, f64::INFINITY)?
    {
        let kw = throat.throat_portals.len();
        let portal_solves = if symmetric { kw } else { kw.saturating_mul(2) };
        let factored_solves = 2usize.saturating_add(portal_solves);
        if kw > 0 && factored_solves < direct_budget {
            let mut d_sw = vec![f64::INFINITY; ns * kw];
            let mut d_wt = vec![f64::INFINITY; kw * nt];

            if symmetric {
                // On symmetric undirected graphs, ONE SSSP per portal `w` yields BOTH `d(s, w)` and `d(w, t)`!
                let mut all_terms = Vec::with_capacity(uniq_s.len() + uniq_t.len());
                all_terms.extend_from_slice(&uniq_s);
                all_terms.extend_from_slice(&uniq_t);
                all_terms.sort_unstable();
                all_terms.dedup();
                let opts_all = Options {
                    targets: &all_terms,
                    target_stop: TargetStop::All,
                    ..Options::default()
                };
                if kw >= 2 && crate::pool::effective_threads() > 1 {
                    let portals = &throat.throat_portals;
                    let solved = crate::pool::global_pool().par_map_indexed(
                        kw,
                        1,
                        &|wi,
                          tls_ws: &mut Option<Workspace>|
                         -> Result<(Vec<f64>, Vec<f64>), BpathError> {
                            let lws = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                            let mut dist_buf = vec![f64::INFINITY; nu];
                            backend::solve(
                                lws,
                                fwd,
                                &[portals[wi]],
                                None,
                                &opts_all,
                                &mut dist_buf,
                                None,
                                None,
                            )?;
                            let sw_col: Vec<f64> =
                                sources.iter().map(|&s| dist_buf[s as usize]).collect();
                            let wt_row: Vec<f64> =
                                targets.iter().map(|&t| dist_buf[t as usize]).collect();
                            Ok((sw_col, wt_row))
                        },
                    );
                    for (wi, r) in solved.into_iter().enumerate() {
                        let (sw_col, wt_row) = r?;
                        for (si, &val) in sw_col.iter().enumerate() {
                            d_sw[si * kw + wi] = val;
                        }
                        d_wt[wi * nt..(wi + 1) * nt].copy_from_slice(&wt_row);
                    }
                } else {
                    let mut dist_buf = vec![f64::INFINITY; nu];
                    for (wi, &w_node) in throat.throat_portals.iter().enumerate() {
                        backend::solve(
                            ws,
                            fwd,
                            &[w_node],
                            None,
                            &opts_all,
                            &mut dist_buf,
                            None,
                            None,
                        )?;
                        for (si, &s_node) in sources.iter().enumerate() {
                            d_sw[si * kw + wi] = dist_buf[s_node as usize];
                        }
                        let wt_row = &mut d_wt[wi * nt..(wi + 1) * nt];
                        for (ti, &t_node) in targets.iter().enumerate() {
                            wt_row[ti] = dist_buf[t_node as usize];
                        }
                    }
                }
            } else {
                let opts_to_s = Options {
                    targets: &uniq_s,
                    target_stop: TargetStop::All,
                    ..Options::default()
                };
                let opts_to_t = Options {
                    targets: &uniq_t,
                    target_stop: TargetStop::All,
                    ..Options::default()
                };
                if kw * 2 >= 2 && crate::pool::effective_threads() > 1 {
                    let portals = &throat.throat_portals;
                    let solved = crate::pool::global_pool().par_map_indexed(
                        kw * 2,
                        1,
                        &|job, tls_ws: &mut Option<Workspace>| -> Result<Vec<f64>, BpathError> {
                            let lws = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                            let mut dist_buf = vec![f64::INFINITY; nu];
                            let w_node = portals[job >> 1];
                            if (job & 1) == 0 {
                                backend::solve(
                                    lws,
                                    rev,
                                    &[w_node],
                                    None,
                                    &opts_to_s,
                                    &mut dist_buf,
                                    None,
                                    None,
                                )?;
                                Ok(sources.iter().map(|&s| dist_buf[s as usize]).collect())
                            } else {
                                backend::solve(
                                    lws,
                                    fwd,
                                    &[w_node],
                                    None,
                                    &opts_to_t,
                                    &mut dist_buf,
                                    None,
                                    None,
                                )?;
                                Ok(targets.iter().map(|&t| dist_buf[t as usize]).collect())
                            }
                        },
                    );
                    let mut iter = solved.into_iter();
                    for wi in 0..kw {
                        let sw_col = iter.next().unwrap()?;
                        let wt_row = iter.next().unwrap()?;
                        for (si, &val) in sw_col.iter().enumerate() {
                            d_sw[si * kw + wi] = val;
                        }
                        d_wt[wi * nt..(wi + 1) * nt].copy_from_slice(&wt_row);
                    }
                } else {
                    let mut dist_buf = vec![f64::INFINITY; nu];
                    for (wi, &w_node) in throat.throat_portals.iter().enumerate() {
                        backend::solve(
                            ws,
                            rev,
                            &[w_node],
                            None,
                            &opts_to_s,
                            &mut dist_buf,
                            None,
                            None,
                        )?;
                        for (si, &s_node) in sources.iter().enumerate() {
                            d_sw[si * kw + wi] = dist_buf[s_node as usize];
                        }
                        backend::solve(
                            ws,
                            fwd,
                            &[w_node],
                            None,
                            &opts_to_t,
                            &mut dist_buf,
                            None,
                            None,
                        )?;
                        let wt_row = &mut d_wt[wi * nt..(wi + 1) * nt];
                        for (ti, &t_node) in targets.iter().enumerate() {
                            wt_row[ti] = dist_buf[t_node as usize];
                        }
                    }
                }
            }

            d_out[..total].fill(f64::INFINITY);
            for si in 0..ns {
                let out_row = &mut d_out[si * nt..(si + 1) * nt];
                let sw_row = &d_sw[si * kw..(si + 1) * kw];
                for (wi, &dsw) in sw_row.iter().enumerate() {
                    if !dsw.is_finite() {
                        continue;
                    }
                    let wt_row = &d_wt[wi * nt..(wi + 1) * nt];
                    for ti in 0..nt {
                        let cand = dsw + wt_row[ti];
                        if cand < out_row[ti] {
                            out_row[ti] = cand;
                        }
                    }
                }
            }

            return Ok(VenturiJoinStats {
                used_throat_factorization: true,
                throat_portal_count: kw,
                graph_solves_executed: factored_solves,
                constriction_ratio: throat.constriction_ratio,
            });
        }
    }

    // Direct exact fallback (parallelized over `global_pool()` along whichever side is smaller).
    if uniq_s.len() <= uniq_t.len() {
        let opts = Options {
            targets: &uniq_t,
            target_stop: TargetStop::All,
            ..Options::default()
        };
        let uniq_rows: Vec<Vec<f64>> = if uniq_s.len() >= 2 && crate::pool::effective_threads() > 1
        {
            crate::pool::global_pool()
                .par_map_indexed(
                    uniq_s.len(),
                    1,
                    &|ui, tls_ws: &mut Option<Workspace>| -> Result<Vec<f64>, BpathError> {
                        let lws = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                        let mut dist_buf = vec![f64::INFINITY; nu];
                        backend::solve(
                            lws,
                            fwd,
                            &[uniq_s[ui]],
                            None,
                            &opts,
                            &mut dist_buf,
                            None,
                            None,
                        )?;
                        Ok(targets.iter().map(|&t| dist_buf[t as usize]).collect())
                    },
                )
                .into_iter()
                .collect::<Result<_, _>>()?
        } else {
            let mut dist_buf = vec![f64::INFINITY; nu];
            let mut rows = Vec::with_capacity(uniq_s.len());
            for &s_node in &uniq_s {
                backend::solve(ws, fwd, &[s_node], None, &opts, &mut dist_buf, None, None)?;
                rows.push(targets.iter().map(|&t| dist_buf[t as usize]).collect());
            }
            rows
        };
        for (si, &s_node) in sources.iter().enumerate() {
            let ui = uniq_s.binary_search(&s_node).unwrap();
            d_out[si * nt..(si + 1) * nt].copy_from_slice(&uniq_rows[ui]);
        }
        Ok(VenturiJoinStats {
            used_throat_factorization: false,
            throat_portal_count: 0,
            graph_solves_executed: uniq_s.len(),
            constriction_ratio: 1.0,
        })
    } else {
        let opts = Options {
            targets: &uniq_s,
            target_stop: TargetStop::All,
            ..Options::default()
        };
        let uniq_cols: Vec<Vec<f64>> = if uniq_t.len() >= 2 && crate::pool::effective_threads() > 1
        {
            crate::pool::global_pool()
                .par_map_indexed(
                    uniq_t.len(),
                    1,
                    &|uj, tls_ws: &mut Option<Workspace>| -> Result<Vec<f64>, BpathError> {
                        let lws = tls_ws.get_or_insert_with(|| Workspace::with_capacity(nu));
                        let mut dist_buf = vec![f64::INFINITY; nu];
                        backend::solve(
                            lws,
                            rev,
                            &[uniq_t[uj]],
                            None,
                            &opts,
                            &mut dist_buf,
                            None,
                            None,
                        )?;
                        Ok(sources.iter().map(|&s| dist_buf[s as usize]).collect())
                    },
                )
                .into_iter()
                .collect::<Result<_, _>>()?
        } else {
            let mut dist_buf = vec![f64::INFINITY; nu];
            let mut cols = Vec::with_capacity(uniq_t.len());
            for &t_node in &uniq_t {
                backend::solve(ws, rev, &[t_node], None, &opts, &mut dist_buf, None, None)?;
                cols.push(sources.iter().map(|&s| dist_buf[s as usize]).collect());
            }
            cols
        };
        for (ti, &t_node) in targets.iter().enumerate() {
            let uj = uniq_t.binary_search(&t_node).unwrap();
            let col = &uniq_cols[uj];
            for si in 0..ns {
                d_out[si * nt + ti] = col[si];
            }
        }
        Ok(VenturiJoinStats {
            used_throat_factorization: false,
            throat_portal_count: 0,
            graph_solves_executed: uniq_t.len(),
            constriction_ratio: 1.0,
        })
    }
}

/// Compute the exact `sources.len() × targets.len()` row-major shortest-path distance matrix
/// `d_out` on `bi`, automatically factoring through the König minimum Venturi throat separator
/// `W_throat` whenever `2 + 2 * |W_throat| < min(|S_uniq|, |T_uniq|)` (with **zero approximation
/// error** and multi-core portal execution on [`crate::pool::global_pool`]).
pub fn venturi_throat_join(
    ws: &mut Workspace,
    bi: &BiCsrGraph,
    sources: &[u32],
    targets: &[u32],
    d_out: &mut [f64],
) -> Result<VenturiJoinStats, BpathError> {
    venturi_throat_join_csrs(
        ws,
        bi.forward(),
        bi.reverse(),
        false,
        sources,
        targets,
        d_out,
    )
}

/// Compute `C^0`-continuous **Choked Venturi-Bernoulli** effective arc weights into `out_weights`.
pub fn venturi_bernoulli_weights(
    g: &CsrGraph,
    arc_flux: &[f64],
    arc_capacities: &[f64],
    suction_gamma: f64,
    shock_lambda: f64,
    out_weights: &mut [f64],
) -> Result<VenturiFluxStats, BpathError> {
    let m = g.num_arcs();
    if arc_flux.len() < m || arc_capacities.len() < m || out_weights.len() < m {
        return Err(BpathError::Truncated);
    }
    if !suction_gamma.is_finite()
        || suction_gamma < 0.0
        || !shock_lambda.is_finite()
        || shock_lambda < 0.0
    {
        return Err(BpathError::InvalidWeight);
    }

    let edges = g.edges();
    let inv_throat_floor = 1.0 / (1.0 + suction_gamma);
    let mut entrained_arcs = 0usize;
    let mut choked_arcs = 0usize;
    let mut min_suction_factor = 1.0_f64;
    let mut max_shock_factor = 1.0_f64;

    for ei in 0..m {
        let q = arc_flux[ei];
        let a = arc_capacities[ei];
        if !q.is_finite() || q < 0.0 || !a.is_finite() || a <= 0.0 {
            return Err(BpathError::InvalidWeight);
        }
        let mach = q / a;
        let factor = if mach <= 1.0 {
            if q > 0.0 {
                entrained_arcs += 1;
            }
            1.0 / (1.0 + suction_gamma * mach * mach)
        } else {
            choked_arcs += 1;
            let over = mach - 1.0;
            (1.0 + shock_lambda * over * over) * inv_throat_floor
        };
        if factor < min_suction_factor {
            min_suction_factor = factor;
        }
        if factor > max_shock_factor {
            max_shock_factor = factor;
        }
        let w = edges[ei].w * factor;
        if !w.is_finite() {
            return Err(BpathError::InvalidWeight);
        }
        out_weights[ei] = w;
    }

    Ok(VenturiFluxStats {
        entrained_arcs,
        choked_arcs,
        min_suction_factor,
        max_shock_factor,
    })
}
