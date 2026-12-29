// SPDX-License-Identifier: AGPL-3.0-only

//! Breakout combinatorial & congestion-free routing primitives distilled from `bpath-rs` (`breakout.rs`):
//!
//! - [`HorizonVPAWS`]: multi-word 2-bit threshold horizon bitmasks (`ge_cap`, `gt_cap`) with
//!   incremental PAWS constraint weighting.
//! - [`route_capacitated_flows_vpaws`]: negotiated PAWS rip-up & reroute solver over [`CsrGraph`]
//!   for edge-disjoint / capacitated multi-commodity path routing.
//! - [`MicroCDCL`] & [`MicroCdclStats`]: zero-dependency SAT & cardinality solver with `peel_lite`
//!   algebraic preprocessing (`SignedUf`, `AND`-gate folding, bit-packed `3-XOR` RREF Gaussian
//!   elimination), root failed-literal lookahead, `1-UIP` conflict-driven clause learning, and
//!   Binary-Totalizer `encode_at_most_k` / `encode_exact_k` cardinality constraints.
//! - [`fourier_annulus_phase_retrieve`]: exact discrete `{0, +1, -1}` cyclic phase retrieval with
//!   Fourier-annulus pruning.

use super::backend::{BpathError, CsrGraph, Edge};
use super::graph_ext;
use core::f64::consts::PI;

/// 2-bit threshold horizon bitmasks (`ge_cap`, `gt_cap`) with hierarchical `Occ3`-style 64-ary
/// summary words (`gt_occ1`, `wt_gt1`, `wt_occ1`) and PAWS constraint weighting.
///
/// Violations, PAWS weight bumps, and weight decay all execute in strictly sublinear
/// $O(|\text{active}|)$ time via two-level `tzcnt` jumps instead of $O(|E|)$ linear sweeps.
#[derive(Debug, Clone)]
pub struct HorizonVPAWS {
    pub cap: Vec<i64>,
    pub load: Vec<i64>,
    pub weight: Vec<i64>,
    pub ge_cap: Vec<u64>,
    pub gt_cap: Vec<u64>,
    gt_occ1: Vec<u64>,
    wt_gt1: Vec<u64>,
    wt_occ1: Vec<u64>,
    pub raw_excess: i64,
    pub weighted_excess: i64,
}

impl HorizonVPAWS {
    /// Create a new tracker; returns `None` if `caps` is empty or `loads` length mismatches.
    pub fn new(caps: Vec<i64>, loads: Option<&[i64]>) -> Option<Self> {
        if caps.is_empty() {
            return None;
        }
        let n = caps.len();
        let words = n.div_ceil(64);
        let occ1_len = words.div_ceil(64);
        let mut hv = Self {
            cap: caps,
            load: vec![0; n],
            weight: vec![1; n],
            ge_cap: vec![0; words],
            gt_cap: vec![0; words],
            gt_occ1: vec![0; occ1_len],
            wt_gt1: vec![0; words],
            wt_occ1: vec![0; occ1_len],
            raw_excess: 0,
            weighted_excess: 0,
        };
        if let Some(ls) = loads {
            if !hv.rebuild(ls) {
                return None;
            }
        } else {
            let zeros = vec![0; n];
            hv.rebuild(&zeros);
        }
        Some(hv)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.cap.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cap.is_empty()
    }

    pub fn rebuild(&mut self, loads: &[i64]) -> bool {
        if loads.len() != self.cap.len() {
            return false;
        }
        self.ge_cap.fill(0);
        self.gt_cap.fill(0);
        self.gt_occ1.fill(0);
        self.raw_excess = 0;
        self.weighted_excess = 0;
        for (r, &ld) in loads.iter().enumerate() {
            self.load[r] = ld;
            let ex = ld - self.cap[r];
            if ex >= 0 {
                let w = r >> 6;
                let bit = 1u64 << (r & 63);
                self.ge_cap[w] |= bit;
                if ex > 0 {
                    self.gt_cap[w] |= bit;
                    self.gt_occ1[w >> 6] |= 1u64 << (w & 63);
                    self.raw_excess += ex;
                    self.weighted_excess += ex * self.weight[r];
                }
            }
        }
        true
    }

    /// Return exact `(delta_raw, delta_weighted)` for distinct `(id, delta)` moves.
    pub fn eval_delta(&self, moves: &[(usize, i64)]) -> (i64, i64) {
        let mut dr = 0i64;
        let mut dw = 0i64;
        for &(r, dl) in moves {
            let old_ex = self.load[r] - self.cap[r];
            let new_ex = old_ex + dl;
            let diff = new_ex.max(0) - old_ex.max(0);
            dr += diff;
            dw += diff * self.weight[r];
        }
        (dr, dw)
    }

    pub fn apply_delta(&mut self, moves: &[(usize, i64)]) {
        for &(r, dl) in moves {
            let old_ex = self.load[r] - self.cap[r];
            let new_ld = self.load[r] + dl;
            let new_ex = new_ld - self.cap[r];
            let diff = new_ex.max(0) - old_ex.max(0);
            self.load[r] = new_ld;
            self.raw_excess += diff;
            self.weighted_excess += diff * self.weight[r];
            let w = r >> 6;
            let bit = 1u64 << (r & 63);
            if new_ex >= 0 {
                self.ge_cap[w] |= bit;
            } else {
                self.ge_cap[w] &= !bit;
            }
            if new_ex > 0 {
                self.gt_cap[w] |= bit;
                self.gt_occ1[w >> 6] |= 1u64 << (w & 63);
            } else {
                let nw = self.gt_cap[w] & !bit;
                self.gt_cap[w] = nw;
                if nw == 0 {
                    self.gt_occ1[w >> 6] &= !(1u64 << (w & 63));
                }
            }
        }
    }

    /// Sublinear $O(|\text{violated}|)$ extraction of strictly congested constraint indices (`load > cap`).
    pub fn collect_violated(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (o1, &m1_init) in self.gt_occ1.iter().enumerate() {
            let mut m1 = m1_init;
            while m1 != 0 {
                let b1 = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                let w = (o1 << 6) | b1;
                let mut m0 = self.gt_cap[w];
                while m0 != 0 {
                    let tz = m0.trailing_zeros() as usize;
                    out.push((w << 6) | tz);
                    m0 &= m0 - 1;
                }
            }
        }
        out
    }

    /// Sublinear $O(|\text{active}|)$ PAWS weight bump and optional weight decay.
    pub fn paws_bump(&mut self, max_weight: i64, decay: bool) {
        for (o1, &m1_init) in self.gt_occ1.iter().enumerate() {
            let mut m1 = m1_init;
            while m1 != 0 {
                let b1 = m1.trailing_zeros() as usize;
                m1 &= m1 - 1;
                let w = (o1 << 6) | b1;
                let mut m0 = self.gt_cap[w];
                while m0 != 0 {
                    let b0 = m0.trailing_zeros() as usize;
                    m0 &= m0 - 1;
                    let r = (w << 6) | b0;
                    if self.weight[r] < max_weight {
                        self.weight[r] += 1;
                        self.weighted_excess += self.load[r] - self.cap[r];
                        if self.weight[r] > 1 {
                            self.wt_gt1[w] |= 1u64 << b0;
                            self.wt_occ1[o1] |= 1u64 << b1;
                        }
                    }
                }
            }
        }
        if decay {
            for o1 in 0..self.wt_occ1.len() {
                let mut m1 = self.wt_occ1[o1];
                while m1 != 0 {
                    let b1 = m1.trailing_zeros() as usize;
                    m1 &= m1 - 1;
                    let w = (o1 << 6) | b1;
                    let mut m0 = self.wt_gt1[w];
                    while m0 != 0 {
                        let b0 = m0.trailing_zeros() as usize;
                        m0 &= m0 - 1;
                        let r = (w << 6) | b0;
                        if self.weight[r] > 1 {
                            self.weight[r] -= 1;
                            let ex = self.load[r] - self.cap[r];
                            if ex > 0 {
                                self.weighted_excess -= ex;
                            }
                            if self.weight[r] == 1 {
                                self.wt_gt1[w] &= !(1u64 << b0);
                            }
                        }
                    }
                    if self.wt_gt1[w] == 0 {
                        self.wt_occ1[o1] &= !(1u64 << b1);
                    }
                }
            }
        }
    }
}

/// Point-to-point commodity demand `(src -> dst)` with integer load `demand` (`>= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowDemand {
    pub src: u32,
    pub dst: u32,
    pub demand: i64,
}

/// Result of negotiated PAWS multi-flow routing ([`route_capacitated_flows_vpaws`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CapacitatedRoutingResult {
    /// Routed vertex path for each flow (`Empty` if unreachable).
    pub paths: Vec<Vec<u32>>,
    /// Baseline geometric/latency cost of each routed path.
    pub baseline_costs: Vec<f64>,
    /// Final integer arc load for each CSR arc `0..g.num_arcs()`.
    pub arc_loads: Vec<i64>,
    /// Remaining total capacity overflow (`0` when 100% congestion-free / edge-disjoint).
    pub remaining_excess: i64,
    /// Number of negotiated rip-up & reroute iterations executed.
    pub iterations: usize,
    /// `true` iff every flow was routed and `remaining_excess == 0`.
    pub converged: bool,
}

fn find_best_arc_idx(offsets: &[u32], edges: &[Edge], u: u32, v: u32) -> Option<usize> {
    let start = offsets[u as usize] as usize;
    let end = offsets[u as usize + 1] as usize;
    let mut best: Option<(usize, f64)> = None;
    for (ei, e) in edges[start..end].iter().enumerate() {
        if e.v == v && e.w.is_finite() && best.is_none_or(|(_, bw)| e.w < bw) {
            best = Some((start + ei, e.w));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Negotiated PAWS (`HorizonVPAWS`) congestion-free / edge-disjoint multi-flow router over `g`.
///
/// Pass `arc_capacities = None` for unit-capacity (`cap = 1`) **arc-disjoint** routing across
/// `demands`, or explicit integer capacities `Some(&caps)` (`len >= g.num_arcs()`).
pub fn route_capacitated_flows_vpaws(
    g: &CsrGraph,
    demands: &[FlowDemand],
    arc_capacities: Option<&[i64]>,
    max_iters: usize,
    penalty_gain: f64,
) -> Result<CapacitatedRoutingResult, BpathError> {
    let n = g.num_nodes();
    let m = g.num_arcs();
    if let Some(caps) = arc_capacities
        && (caps.len() < m || caps[..m].iter().any(|&c| c < 0))
    {
        return Err(BpathError::InvalidWeight);
    }
    for d in demands {
        if d.src >= n || d.dst >= n {
            return Err(BpathError::VertexOutOfBounds);
        }
        if d.demand <= 0 {
            return Err(BpathError::InvalidWeight);
        }
    }
    if demands.is_empty() || m == 0 {
        let mut paths = Vec::with_capacity(demands.len());
        let mut baseline_costs = Vec::with_capacity(demands.len());
        let mut all_trivial = true;
        for d in demands {
            if d.src == d.dst {
                paths.push(vec![d.src]);
                baseline_costs.push(0.0);
            } else {
                paths.push(Vec::new());
                baseline_costs.push(f64::INFINITY);
                all_trivial = false;
            }
        }
        return Ok(CapacitatedRoutingResult {
            paths,
            baseline_costs,
            arc_loads: vec![0; m],
            remaining_excess: 0,
            iterations: 0,
            converged: all_trivial,
        });
    }

    let caps: Vec<i64> = match arc_capacities {
        Some(c) => c[..m].to_vec(),
        None => vec![1i64; m],
    };
    let mut vpaws = HorizonVPAWS::new(caps, None).unwrap();
    let offsets = g.offsets();
    let base_edges = g.edges();
    let mean_w = g.mean_weight().max(1.0);
    let gain = if penalty_gain.is_finite() && penalty_gain > 0.0 {
        penalty_gain * mean_w
    } else {
        mean_w
    };

    let mut dyn_edges = base_edges.to_vec();
    let mut flow_paths: Vec<Vec<u32>> = vec![Vec::new(); demands.len()];
    let mut flow_arcs: Vec<Vec<usize>> = vec![Vec::new(); demands.len()];
    let mut all_reachable = true;

    // Initial pass on baseline weights (augmenting `dyn_edges` lightly as arcs saturate).
    for (fi, dem) in demands.iter().enumerate() {
        if dem.src == dem.dst {
            flow_paths[fi] = vec![dem.src];
            continue;
        }
        for ei in 0..m {
            let projected = vpaws.load[ei] + dem.demand - vpaws.cap[ei];
            let pen = if projected > 0 {
                gain * (vpaws.weight[ei] as f64) * (projected as f64)
            } else if projected == 0 {
                0.05 * gain
            } else {
                0.0
            };
            dyn_edges[ei].w = base_edges[ei].w + pen;
        }
        if let Some((_, p)) =
            graph_ext::shortest_path_raw_slices(n, offsets, &dyn_edges, dem.src, dem.dst)?
        {
            let mut arcs = Vec::with_capacity(p.len().saturating_sub(1));
            let mut moves = Vec::with_capacity(p.len().saturating_sub(1));
            for w in p.windows(2) {
                if let Some(ei) = find_best_arc_idx(offsets, &dyn_edges, w[0], w[1]) {
                    arcs.push(ei);
                    moves.push((ei, dem.demand));
                }
            }
            vpaws.apply_delta(&moves);
            flow_paths[fi] = p;
            flow_arcs[fi] = arcs;
        } else {
            all_reachable = false;
        }
    }

    let mut iters_done = 0usize;
    let iters_cap = max_iters.max(1);
    while all_reachable && vpaws.raw_excess > 0 && iters_done < iters_cap {
        iters_done += 1;
        vpaws.paws_bump(64, iters_done.is_multiple_of(8));

        for (fi, dem) in demands.iter().enumerate() {
            if dem.src == dem.dst || flow_arcs[fi].is_empty() {
                continue;
            }
            let touches_overflow = flow_arcs[fi]
                .iter()
                .any(|&ei| (vpaws.gt_cap[ei / 64] & (1u64 << (ei % 64))) != 0);
            if !touches_overflow {
                continue;
            }

            // Rip up flow `fi`
            let rip_moves: Vec<(usize, i64)> =
                flow_arcs[fi].iter().map(|&ei| (ei, -dem.demand)).collect();
            vpaws.apply_delta(&rip_moves);

            // Update penalized weights along congested arcs
            for ei in 0..m {
                let projected = vpaws.load[ei] + dem.demand - vpaws.cap[ei];
                let pen = if projected > 0 {
                    gain * (vpaws.weight[ei] as f64)
                        * (projected as f64)
                        * (1.0 + 0.25 * (iters_done as f64))
                } else if vpaws.weight[ei] > 1 {
                    0.1 * gain * ((vpaws.weight[ei] - 1) as f64)
                } else {
                    0.0
                };
                dyn_edges[ei].w = base_edges[ei].w + pen;
            }

            if let Some((_, p)) =
                graph_ext::shortest_path_raw_slices(n, offsets, &dyn_edges, dem.src, dem.dst)?
            {
                let mut arcs = Vec::with_capacity(p.len().saturating_sub(1));
                let mut add_moves = Vec::with_capacity(p.len().saturating_sub(1));
                for w in p.windows(2) {
                    if let Some(ei) = find_best_arc_idx(offsets, &dyn_edges, w[0], w[1]) {
                        arcs.push(ei);
                        add_moves.push((ei, dem.demand));
                    }
                }
                vpaws.apply_delta(&add_moves);
                flow_paths[fi] = p;
                flow_arcs[fi] = arcs;
            } else {
                // Restore previous arcs if disconnected
                let restore: Vec<(usize, i64)> =
                    flow_arcs[fi].iter().map(|&ei| (ei, dem.demand)).collect();
                vpaws.apply_delta(&restore);
            }
        }
    }

    let baseline_costs: Vec<f64> = demands
        .iter()
        .enumerate()
        .map(|(fi, d)| {
            if d.src == d.dst {
                0.0
            } else if flow_paths[fi].is_empty() {
                f64::INFINITY
            } else {
                flow_arcs[fi].iter().map(|&ei| base_edges[ei].w).sum()
            }
        })
        .collect();
    let converged = all_reachable && vpaws.raw_excess == 0;
    Ok(CapacitatedRoutingResult {
        paths: flow_paths,
        baseline_costs,
        arc_loads: vpaws.load,
        remaining_excess: vpaws.raw_excess,
        iterations: iters_done,
        converged,
    })
}

// ============================================================================
// 2. Algebraic `MicroCDCL` (`peel_lite` + 3-XOR RREF + Failed-Literal + 1-UIP)
// ============================================================================

/// Preprocessing and conflict-search telemetry returned by [`MicroCDCL::solve_with_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MicroCdclStats {
    pub deduced_units: usize,
    pub deduced_equalities: usize,
    pub xors_extracted: usize,
    pub ands_extracted: usize,
    pub failed_literals: usize,
    pub conflicts: usize,
    pub decisions: usize,
}

struct SignedUf {
    parent: Vec<u32>,
    sign: Vec<bool>,
}

impl SignedUf {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..=n as u32).collect(),
            sign: vec![false; n + 1],
        }
    }

    fn find(&self, mut v: u32) -> (u32, bool) {
        let mut s = false;
        while self.parent[v as usize] != v {
            s ^= self.sign[v as usize];
            v = self.parent[v as usize];
        }
        (v, s)
    }

    fn union(&mut self, a: u32, b: u32, flip: bool) -> Result<bool, ()> {
        let (ra, sa) = self.find(a);
        let (rb, sb) = self.find(b);
        if ra == rb {
            return if (sa ^ sb) == flip {
                Ok(false)
            } else {
                Err(())
            };
        }
        if ra == 0 {
            self.parent[rb as usize] = 0;
            self.sign[rb as usize] = sa ^ sb ^ flip;
        } else {
            self.parent[ra as usize] = rb;
            self.sign[ra as usize] = sa ^ sb ^ flip;
        }
        Ok(true)
    }

    fn eval_lit(&self, lit: i32) -> (u32, bool) {
        let (r, s) = self.find(lit.unsigned_abs());
        (r, s ^ (lit < 0))
    }
}

/// Zero-dependency SAT solver with algebraic `peel_lite` preprocessing (`SignedUf`, `3-XOR` RREF
/// Gaussian elimination, `And`-gate folding), root failed-literal lookahead, `1-UIP`
/// conflict-driven clause learning, and Binary-Totalizer cardinality encodings.
///
/// Literals are non-zero signed integers (`+v` positive, `-v` negative, `v` in `1..=num_vars()`).
#[derive(Debug, Clone, Default)]
pub struct MicroCDCL {
    n_vars: usize,
    clauses: Vec<Vec<i32>>,
    model: Vec<bool>,
}

impl MicroCDCL {
    #[inline]
    pub const fn new() -> Self {
        Self {
            n_vars: 0,
            clauses: Vec::new(),
            model: Vec::new(),
        }
    }

    #[inline]
    pub fn num_vars(&self) -> usize {
        self.n_vars
    }

    #[inline]
    pub fn new_var(&mut self) -> i32 {
        self.n_vars += 1;
        self.n_vars as i32
    }

    #[inline]
    pub fn add_clause(&mut self, lits: &[i32]) {
        self.clauses.push(lits.to_vec());
    }

    /// Read variable assignment (`1..=num_vars()`) after [`Self::solve`] returns `true`.
    #[inline]
    pub fn var_value(&self, var: i32) -> bool {
        let idx = var.unsigned_abs() as usize;
        self.model.get(idx).copied().unwrap_or(false)
    }

    fn totalizer(&mut self, lits: &[i32], max_cap: usize, both_dirs: bool) -> Vec<i32> {
        let n = lits.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return if max_cap >= 1 {
                vec![lits[0]]
            } else {
                Vec::new()
            };
        }
        let mid = n / 2;
        let left = self.totalizer(&lits[..mid], max_cap, both_dirs);
        let right = self.totalizer(&lits[mid..], max_cap, both_dirs);
        let mlen = (left.len() + right.len()).min(max_cap);
        let out: Vec<i32> = (0..mlen).map(|_| self.new_var()).collect();

        for i in 0..=left.len() {
            for j in 0..=right.len() {
                let s = i + j;
                if (1..=mlen).contains(&s) {
                    let mut cl = Vec::with_capacity(3);
                    if i > 0 {
                        cl.push(-left[i - 1]);
                    }
                    if j > 0 {
                        cl.push(-right[j - 1]);
                    }
                    cl.push(out[s - 1]);
                    self.clauses.push(cl);
                }
            }
        }
        if both_dirs {
            for i in 0..=left.len() {
                for j in 0..=right.len() {
                    let idx = i + j;
                    if idx < mlen {
                        let mut cl = Vec::with_capacity(3);
                        if i < left.len() {
                            cl.push(left[i]);
                        }
                        if j < right.len() {
                            cl.push(right[j]);
                        }
                        cl.push(-out[idx]);
                        self.clauses.push(cl);
                    }
                }
            }
        }
        out
    }

    pub fn encode_at_most_k(&mut self, lits: &[i32], k: isize) {
        if k < 0 {
            self.clauses.push(Vec::new());
            return;
        }
        let ku = k as usize;
        if ku >= lits.len() {
            return;
        }
        if ku == 0 {
            for &lit in lits {
                self.clauses.push(vec![-lit]);
            }
            return;
        }
        let out = self.totalizer(lits, ku + 1, false);
        if ku < out.len() {
            self.clauses.push(vec![-out[ku]]);
        }
    }

    pub fn encode_exact_k(&mut self, lits: &[i32], k: isize) {
        if k < 0 || (k as usize) > lits.len() {
            self.clauses.push(Vec::new());
            return;
        }
        let ku = k as usize;
        let out = self.totalizer(lits, ku + 1, true);
        if ku > 0 {
            self.clauses.push(vec![out[ku - 1]]);
        }
        if ku < out.len() {
            self.clauses.push(vec![-out[ku]]);
        }
    }

    fn preprocess_peel(
        n_vars: usize,
        raw_clauses: &[Vec<i32>],
        stats: &mut MicroCdclStats,
    ) -> Result<(SignedUf, Vec<Vec<i32>>), ()> {
        let mut uf = SignedUf::new(n_vars);
        let mut clean: Vec<Vec<i32>> = Vec::with_capacity(raw_clauses.len());
        let mut bin_clauses: Vec<(i32, i32)> = Vec::new();
        let mut tri_clauses: Vec<([u32; 3], u8)> = Vec::new();

        for raw in raw_clauses {
            if raw.is_empty() {
                return Err(());
            }
            let mut c = raw.clone();
            c.sort_unstable();
            c.dedup();
            if c.iter()
                .any(|&l| l == 0 || (l.unsigned_abs() as usize) > n_vars)
            {
                return Err(());
            }
            if c.iter().any(|&l| c.binary_search(&-l).is_ok()) {
                continue;
            }
            if let &[l] = c.as_slice() {
                if uf.union(l.unsigned_abs(), 0, l > 0)? {
                    stats.deduced_units += 1;
                }
            } else if let &[a, b] = c.as_slice() {
                bin_clauses.push((a.min(b), a.max(b)));
            } else if let &[a, b, d] = c.as_slice() {
                let mut vs = [a.unsigned_abs(), b.unsigned_abs(), d.unsigned_abs()];
                vs.sort_unstable();
                let mut sign_mask = 0u8;
                for (bit, &v) in vs.iter().enumerate() {
                    if [a, b, d].contains(&-(v as i32)) {
                        sign_mask |= 1u8 << bit;
                    }
                }
                tri_clauses.push((vs, sign_mask));
            }
            clean.push(c);
        }

        bin_clauses.sort_unstable();
        bin_clauses.dedup();
        let has_bin = |x: i32, y: i32| -> bool {
            let p = (x.min(y), x.max(y));
            bin_clauses.binary_search(&p).is_ok()
        };

        for &(a, b) in &bin_clauses {
            let (x, y) = (a.abs(), b.abs());
            if x < y {
                if has_bin(-x, y) && has_bin(x, -y) && uf.union(x as u32, y as u32, false)? {
                    stats.deduced_equalities += 1;
                }
                if has_bin(x, y) && has_bin(-x, -y) && uf.union(x as u32, y as u32, true)? {
                    stats.deduced_equalities += 1;
                }
            }
        }

        tri_clauses.sort_unstable();
        tri_clauses.dedup();
        let mut xors: Vec<([u32; 3], bool)> = Vec::new();
        let mut i = 0usize;
        while i < tri_clauses.len() {
            let vs = tri_clauses[i].0;
            let mut mask_union = 0u8;
            while i < tri_clauses.len() && tri_clauses[i].0 == vs {
                mask_union |= 1u8 << tri_clauses[i].1;
                i += 1;
            }
            if (mask_union & 0x69) == 0x69 {
                xors.push((vs, true));
            }
            if (mask_union & 0x96) == 0x96 {
                xors.push((vs, false));
            }
        }
        stats.xors_extracted = xors.len();

        let mut ands: Vec<(i32, i32, i32)> = Vec::new();
        for c in &clean {
            if c.len() == 3 {
                for k in 0..3 {
                    let (z, a, b) = (c[k], -c[(k + 1) % 3], -c[(k + 2) % 3]);
                    if has_bin(-z, a) && has_bin(-z, b) {
                        ands.push((z, a, b));
                    }
                }
            }
        }
        stats.ands_extracted = ands.len();

        for _round in 0..16 {
            let mut changed = true;
            while changed {
                changed = false;
                let mut xor_pairs: Vec<((u32, u32), u32, bool)> = Vec::new();
                for &(vs, rhs) in &xors {
                    for rot in 0..3 {
                        let (w, u, v) = (vs[rot], vs[(rot + 1) % 3], vs[(rot + 2) % 3]);
                        let (ru, su) = uf.find(u);
                        let (rv, sv) = uf.find(v);
                        if ru == rv {
                            if uf.union(w, 0, rhs ^ su ^ sv)? {
                                stats.deduced_units += 1;
                                changed = true;
                            }
                            continue;
                        }
                        if ru == 0 {
                            if uf.union(w, v, rhs ^ su)? {
                                stats.deduced_equalities += 1;
                                changed = true;
                            }
                            continue;
                        }
                        if rv == 0 {
                            if uf.union(w, u, rhs ^ sv)? {
                                stats.deduced_equalities += 1;
                                changed = true;
                            }
                            continue;
                        }
                        let key = (ru.min(rv), ru.max(rv));
                        xor_pairs.push((key, w, rhs ^ su ^ sv));
                    }
                }
                if xor_pairs.len() > 1 {
                    xor_pairs.sort_unstable_by_key(|e| e.0);
                    for win in xor_pairs.windows(2) {
                        if win[0].0 == win[1].0
                            && uf.union(win[0].1, win[1].1, win[0].2 ^ win[1].2)?
                        {
                            stats.deduced_equalities += 1;
                            changed = true;
                        }
                    }
                }

                type AndPairKey = ((u32, bool), (u32, bool));
                let mut and_pairs: Vec<(AndPairKey, i32)> = Vec::new();
                for &(z, a, b) in &ands {
                    let kz = uf.eval_lit(z);
                    let ka = uf.eval_lit(a);
                    let kb = uf.eval_lit(b);
                    if kz == (0, true) {
                        if uf.union(a.unsigned_abs(), 0, a > 0)? {
                            stats.deduced_units += 1;
                            changed = true;
                        }
                        if uf.union(b.unsigned_abs(), 0, b > 0)? {
                            stats.deduced_units += 1;
                            changed = true;
                        }
                        continue;
                    }
                    if ka == (0, false) || kb == (0, false) {
                        if uf.union(z.unsigned_abs(), 0, z < 0)? {
                            stats.deduced_units += 1;
                            changed = true;
                        }
                        continue;
                    }
                    if ka == (0, true) {
                        if uf.union(z.unsigned_abs(), b.unsigned_abs(), (z < 0) ^ (b < 0))? {
                            stats.deduced_equalities += 1;
                            changed = true;
                        }
                        continue;
                    }
                    if kb == (0, true) {
                        if uf.union(z.unsigned_abs(), a.unsigned_abs(), (z < 0) ^ (a < 0))? {
                            stats.deduced_equalities += 1;
                            changed = true;
                        }
                        continue;
                    }
                    if ka.0 == kb.0 {
                        if ka.1 == kb.1 {
                            if uf.union(z.unsigned_abs(), a.unsigned_abs(), (z < 0) ^ (a < 0))? {
                                stats.deduced_equalities += 1;
                                changed = true;
                            }
                        } else if uf.union(z.unsigned_abs(), 0, z < 0)? {
                            stats.deduced_units += 1;
                            changed = true;
                        }
                        continue;
                    }
                    let key = (ka.min(kb), ka.max(kb));
                    and_pairs.push((key, z));
                }
                if and_pairs.len() > 1 {
                    and_pairs.sort_unstable_by_key(|e| e.0);
                    for win in and_pairs.windows(2) {
                        if win[0].0 == win[1].0 {
                            let (z1, z2) = (win[0].1, win[1].1);
                            if uf.union(
                                z1.unsigned_abs(),
                                z2.unsigned_abs(),
                                (z1 < 0) ^ (z2 < 0),
                            )? {
                                stats.deduced_equalities += 1;
                                changed = true;
                            }
                        }
                    }
                }
            }

            let mut gauss_progressed = false;
            if !xors.is_empty() {
                let mut xor_roots: Vec<u32> = Vec::new();
                for &(vs, _) in &xors {
                    for v in vs {
                        let (r, _) = uf.find(v);
                        if r != 0 {
                            xor_roots.push(r);
                        }
                    }
                }
                xor_roots.sort_unstable();
                xor_roots.dedup();
                if !xor_roots.is_empty() {
                    let words = xor_roots.len().div_ceil(64);
                    let mut basis: Vec<(usize, Vec<u64>, bool)> = Vec::new();
                    for &(vs, mut rhs) in &xors {
                        let mut row = vec![0u64; words];
                        for v in vs {
                            let (r, s) = uf.find(v);
                            rhs ^= s;
                            if r != 0 {
                                let idx = xor_roots.binary_search(&r).unwrap();
                                row[idx / 64] ^= 1u64 << (idx % 64);
                            }
                        }
                        for &(piv, ref brow, brhs) in &basis {
                            if (row[piv / 64] >> (piv % 64)) & 1 == 1 {
                                for (a, b) in row.iter_mut().zip(brow.iter()) {
                                    *a ^= *b;
                                }
                                rhs ^= brhs;
                            }
                        }
                        if let Some(w) = row.iter().position(|&x| x != 0) {
                            let piv = w * 64 + row[w].trailing_zeros() as usize;
                            for &mut (_, ref mut brow, ref mut brhs) in &mut basis {
                                if (brow[piv / 64] >> (piv % 64)) & 1 == 1 {
                                    for (a, b) in brow.iter_mut().zip(row.iter()) {
                                        *a ^= *b;
                                    }
                                    *brhs ^= rhs;
                                }
                            }
                            basis.push((piv, row, rhs));
                        } else if rhs {
                            return Err(());
                        }
                    }
                    for &(_, ref brow, brhs) in &basis {
                        let mut ones = [0usize; 3];
                        let mut cnt = 0usize;
                        'scan: for (wi, &word) in brow.iter().enumerate() {
                            let mut m = word;
                            while m != 0 {
                                if cnt < 3 {
                                    ones[cnt] = wi * 64 + m.trailing_zeros() as usize;
                                }
                                cnt += 1;
                                if cnt > 2 {
                                    break 'scan;
                                }
                                m &= m - 1;
                            }
                        }
                        if cnt == 1 {
                            if uf.union(xor_roots[ones[0]], 0, brhs)? {
                                stats.deduced_units += 1;
                                gauss_progressed = true;
                            }
                        } else if cnt == 2
                            && uf.union(xor_roots[ones[0]], xor_roots[ones[1]], brhs)?
                        {
                            stats.deduced_equalities += 1;
                            gauss_progressed = true;
                        }
                    }
                }
            }

            let mut clause_unit = false;
            for c in &clean {
                let mut sat = false;
                let mut rem_lit = 0i32;
                let mut rem_cnt = 0usize;
                for &l in c {
                    let (r, s) = uf.eval_lit(l);
                    if r == 0 {
                        if s {
                            sat = true;
                            break;
                        }
                        continue;
                    }
                    let mapped = if s { -(r as i32) } else { r as i32 };
                    if rem_cnt == 1 && rem_lit == -mapped {
                        sat = true;
                        break;
                    }
                    if rem_cnt == 0 || rem_lit != mapped {
                        rem_lit = mapped;
                        rem_cnt += 1;
                    }
                }
                if sat {
                    continue;
                }
                if rem_cnt == 0 {
                    return Err(());
                }
                if rem_cnt == 1 && uf.union(rem_lit.unsigned_abs(), 0, rem_lit > 0)? {
                    stats.deduced_units += 1;
                    clause_unit = true;
                }
            }

            if !gauss_progressed && !clause_unit {
                break;
            }
        }

        let mut reduced = Vec::with_capacity(clean.len());
        for c in &clean {
            let mut rc = Vec::with_capacity(c.len());
            let mut sat = false;
            for &l in c {
                let (r, s) = uf.eval_lit(l);
                if r == 0 {
                    if s {
                        sat = true;
                        break;
                    }
                    continue;
                }
                let mapped = if s { -(r as i32) } else { r as i32 };
                rc.push(mapped);
            }
            if sat {
                continue;
            }
            rc.sort_unstable();
            rc.dedup();
            if rc.iter().any(|&l| rc.binary_search(&-l).is_ok()) {
                continue;
            }
            if rc.is_empty() {
                return Err(());
            }
            reduced.push(rc);
        }
        reduced.sort_unstable();
        reduced.dedup();
        Ok((uf, reduced))
    }

    #[allow(clippy::too_many_arguments)]
    fn bcp_with_reasons(
        clauses: &[Vec<i32>],
        occ: &[Vec<usize>],
        n_vars: usize,
        assign: &mut [i8],
        level: &mut [u32],
        reason: &mut [u32],
        cur_level: u32,
        trail: &mut Vec<i32>,
        mut q: usize,
    ) -> Option<usize> {
        while q < trail.len() {
            let lit = trail[q];
            q += 1;
            let neg_idx = (-lit + n_vars as i32) as usize;
            for &ci in &occ[neg_idx] {
                let cl = &clauses[ci];
                let mut sat = false;
                let mut undef_lit = 0i32;
                let mut undef_cnt = 0usize;
                for &lk in cl {
                    let av = assign[lk.unsigned_abs() as usize];
                    if av == 0 {
                        undef_cnt += 1;
                        undef_lit = lk;
                        if undef_cnt >= 2 {
                            break;
                        }
                    } else if (av > 0) == (lk > 0) {
                        sat = true;
                        break;
                    }
                }
                if sat {
                    continue;
                }
                if undef_cnt == 0 {
                    return Some(ci);
                }
                if undef_cnt == 1 {
                    let uv = undef_lit.unsigned_abs() as usize;
                    assign[uv] = if undef_lit > 0 { 1 } else { -1 };
                    level[uv] = cur_level;
                    reason[uv] = ci as u32;
                    trail.push(undef_lit);
                }
            }
        }
        None
    }

    /// Solve the formula and return `(sat, stats)`.
    pub fn solve_with_stats(&mut self) -> (bool, MicroCdclStats) {
        let mut stats = MicroCdclStats::default();
        let n_vars = self.n_vars;
        if self.clauses.is_empty() {
            self.model = vec![false; n_vars + 1];
            return (true, stats);
        }

        let Ok((uf, mut clauses)) = Self::preprocess_peel(n_vars, &self.clauses, &mut stats) else {
            return (false, stats);
        };
        if clauses.is_empty() {
            let mut model = vec![false; n_vars + 1];
            for (v, slot) in model.iter_mut().enumerate().skip(1) {
                let (_, s) = uf.find(v as u32);
                *slot = s;
            }
            self.model = model;
            return (true, stats);
        }

        let mut active = vec![false; n_vars + 1];
        let mut activity = vec![0u32; n_vars + 1];
        let mut occ = vec![Vec::new(); 2 * n_vars + 2];
        for (ci, cl) in clauses.iter().enumerate() {
            for &lit in cl {
                let v = lit.unsigned_abs() as usize;
                active[v] = true;
                activity[v] = activity[v].saturating_add(1);
                occ[(lit + n_vars as i32) as usize].push(ci);
            }
        }

        let mut assign = vec![0i8; n_vars + 1];
        let mut level = vec![0u32; n_vars + 1];
        let mut reason = vec![u32::MAX; n_vars + 1];
        let mut trail: Vec<i32> = Vec::new();
        let mut q_head = 0usize;

        for (ci, cl) in clauses.iter().enumerate() {
            if let &[lk] = cl.as_slice() {
                let uv = lk.unsigned_abs() as usize;
                let want = if lk > 0 { 1i8 } else { -1i8 };
                if assign[uv] == -want {
                    return (false, stats);
                }
                if assign[uv] == 0 {
                    assign[uv] = want;
                    level[uv] = 0;
                    reason[uv] = ci as u32;
                    trail.push(lk);
                }
            }
        }
        if Self::bcp_with_reasons(
            &clauses,
            &occ,
            n_vars,
            &mut assign,
            &mut level,
            &mut reason,
            0,
            &mut trail,
            q_head,
        )
        .is_some()
        {
            return (false, stats);
        }
        q_head = trail.len();

        let active_vars: Vec<usize> = (1..=n_vars).filter(|&v| active[v]).collect();
        if active_vars.len() <= 512 {
            let mut fl_changed = true;
            let mut fl_rounds = 0usize;
            while fl_changed && fl_rounds < 4 {
                fl_changed = false;
                fl_rounds += 1;
                for &v in &active_vars {
                    if assign[v] != 0 {
                        continue;
                    }
                    let mut a_pos = assign.clone();
                    let mut l_pos = level.clone();
                    let mut r_pos = reason.clone();
                    let mut t_pos = trail.clone();
                    let base_t = t_pos.len();
                    a_pos[v] = 1;
                    l_pos[v] = 1;
                    t_pos.push(v as i32);
                    if Self::bcp_with_reasons(
                        &clauses, &occ, n_vars, &mut a_pos, &mut l_pos, &mut r_pos, 1, &mut t_pos,
                        base_t,
                    )
                    .is_some()
                    {
                        assign[v] = -1;
                        level[v] = 0;
                        trail.push(-(v as i32));
                        stats.failed_literals += 1;
                        if Self::bcp_with_reasons(
                            &clauses,
                            &occ,
                            n_vars,
                            &mut assign,
                            &mut level,
                            &mut reason,
                            0,
                            &mut trail,
                            q_head,
                        )
                        .is_some()
                        {
                            return (false, stats);
                        }
                        q_head = trail.len();
                        fl_changed = true;
                        continue;
                    }

                    let mut a_neg = assign.clone();
                    let mut l_neg = level.clone();
                    let mut r_neg = reason.clone();
                    let mut t_neg = trail.clone();
                    a_neg[v] = -1;
                    l_neg[v] = 1;
                    t_neg.push(-(v as i32));
                    if Self::bcp_with_reasons(
                        &clauses, &occ, n_vars, &mut a_neg, &mut l_neg, &mut r_neg, 1, &mut t_neg,
                        base_t,
                    )
                    .is_some()
                    {
                        assign[v] = 1;
                        level[v] = 0;
                        trail.push(v as i32);
                        stats.failed_literals += 1;
                        if Self::bcp_with_reasons(
                            &clauses,
                            &occ,
                            n_vars,
                            &mut assign,
                            &mut level,
                            &mut reason,
                            0,
                            &mut trail,
                            q_head,
                        )
                        .is_some()
                        {
                            return (false, stats);
                        }
                        q_head = trail.len();
                        fl_changed = true;
                        continue;
                    }

                    for &lit_p in &t_pos[(base_t + 1)..] {
                        let u = lit_p.unsigned_abs() as usize;
                        if assign[u] == 0 && a_pos[u] == a_neg[u] {
                            assign[u] = a_pos[u];
                            level[u] = 0;
                            trail.push(lit_p);
                            stats.failed_literals += 1;
                            fl_changed = true;
                        }
                    }
                    if q_head < trail.len() {
                        if Self::bcp_with_reasons(
                            &clauses,
                            &occ,
                            n_vars,
                            &mut assign,
                            &mut level,
                            &mut reason,
                            0,
                            &mut trail,
                            q_head,
                        )
                        .is_some()
                        {
                            return (false, stats);
                        }
                        q_head = trail.len();
                    }
                }
            }
        }

        let mut trail_lim: Vec<usize> = Vec::new();
        let mut phase_pref = vec![true; n_vars + 1];
        let mut seen = vec![false; n_vars + 1];

        loop {
            let cur_dl = trail_lim.len() as u32;
            if let Some(conf_ci) = Self::bcp_with_reasons(
                &clauses,
                &occ,
                n_vars,
                &mut assign,
                &mut level,
                &mut reason,
                cur_dl,
                &mut trail,
                q_head,
            ) {
                stats.conflicts += 1;
                if cur_dl == 0 {
                    return (false, stats);
                }

                let mut learnt: Vec<i32> = Vec::new();
                let mut path_c = 0usize;
                let mut p_lit: Option<i32> = None;
                let mut c_idx = conf_ci;
                let mut tr_idx = trail.len();

                loop {
                    for &q_lit in &clauses[c_idx] {
                        if Some(q_lit) == p_lit || Some(-q_lit) == p_lit {
                            continue;
                        }
                        let qv = q_lit.unsigned_abs() as usize;
                        let qlv = level[qv];
                        if !seen[qv] && qlv > 0 {
                            seen[qv] = true;
                            activity[qv] = activity[qv].saturating_add(2);
                            if qlv == cur_dl {
                                path_c += 1;
                            } else {
                                learnt.push(q_lit);
                            }
                        }
                    }

                    let next_lit = loop {
                        tr_idx -= 1;
                        let tl = trail[tr_idx];
                        if seen[tl.unsigned_abs() as usize] {
                            break tl;
                        }
                    };
                    let nv_u = next_lit.unsigned_abs() as usize;
                    seen[nv_u] = false;
                    path_c -= 1;
                    if path_c == 0 {
                        learnt.insert(0, -next_lit);
                        break;
                    }
                    p_lit = Some(next_lit);
                    c_idx = reason[nv_u] as usize;
                }

                let mut bt_level = 0u32;
                for &l in learnt.iter().skip(1) {
                    let lv = level[l.unsigned_abs() as usize];
                    seen[l.unsigned_abs() as usize] = false;
                    if lv > bt_level {
                        bt_level = lv;
                    }
                }
                seen[learnt[0].unsigned_abs() as usize] = false;

                let target_trail = trail_lim[bt_level as usize];
                while trail.len() > target_trail {
                    let popped = trail.pop().unwrap();
                    let pv = popped.unsigned_abs() as usize;
                    phase_pref[pv] = popped > 0;
                    assign[pv] = 0;
                    level[pv] = 0;
                    reason[pv] = u32::MAX;
                }
                trail_lim.truncate(bt_level as usize);

                let assert_lit = learnt[0];
                let learned_ci = clauses.len();
                for &l in &learnt {
                    occ[(l + n_vars as i32) as usize].push(learned_ci);
                }
                clauses.push(learnt);

                let av = assert_lit.unsigned_abs() as usize;
                assign[av] = if assert_lit > 0 { 1 } else { -1 };
                level[av] = bt_level;
                reason[av] = learned_ci as u32;
                q_head = trail.len();
                trail.push(assert_lit);
                continue;
            }

            let mut next_var = None;
            let mut best_act = 0u32;
            for &v in &active_vars {
                if assign[v] == 0 && (next_var.is_none() || activity[v] > best_act) {
                    best_act = activity[v];
                    next_var = Some(v);
                }
            }
            let Some(dv) = next_var else {
                let mut model = vec![false; n_vars + 1];
                for &v in &active_vars {
                    model[v] = assign[v] > 0;
                }
                for (v, slot) in model.iter_mut().enumerate().skip(1) {
                    let (r, s) = uf.find(v as u32);
                    let r_val = if r == 0 {
                        false
                    } else {
                        *slot_at_root(r, &assign)
                    };
                    *slot = r_val ^ s;
                }
                self.model = model;
                return (true, stats);
            };

            stats.decisions += 1;
            trail_lim.push(trail.len());
            let new_dl = trail_lim.len() as u32;
            let d_lit = if phase_pref[dv] {
                dv as i32
            } else {
                -(dv as i32)
            };
            assign[dv] = if d_lit > 0 { 1 } else { -1 };
            level[dv] = new_dl;
            reason[dv] = u32::MAX;
            q_head = trail.len();
            trail.push(d_lit);
        }
    }

    pub fn solve(&mut self) -> bool {
        self.solve_with_stats().0
    }
}

#[inline]
fn slot_at_root(root: u32, assign: &[i8]) -> &bool {
    if assign.get(root as usize).copied().unwrap_or(0) > 0 {
        &true
    } else {
        &false
    }
}

// ============================================================================
// 3. Fourier-Annulus Discrete `{0, +1, -1}` Cyclic Phase Retrieval
// ============================================================================

/// Exact discrete `{0, +1, -1}` cyclic phase retrieval with Fourier-annulus pruning.
pub fn fourier_annulus_phase_retrieve(
    p: usize,
    n_pos: usize,
    n_neg: usize,
    need_ac: &[i64],
    target_mag: Option<&[f64]>,
    node_cap: usize,
) -> Option<Vec<i8>> {
    if p < 3 || p.is_multiple_of(2) || n_pos + n_neg > p {
        return None;
    }
    let h = (p - 1) / 2;
    if need_ac.len() < h + 1 || target_mag.is_some_and(|tm| tm.len() < h + 1) {
        return None;
    }

    let two_pi_p = 2.0 * PI / (p as f64);
    let mut cos_fx = vec![vec![0.0; p]; h + 1];
    let mut sin_fx = vec![vec![0.0; p]; h + 1];
    for f in 0..=h {
        for x in 0..p {
            let (s, c) = (two_pi_p * (((f * x) % p) as f64)).sin_cos();
            sin_fx[f][x] = s;
            cos_fx[f][x] = c;
        }
    }

    let tot_nz = n_pos + n_neg;
    let mut lo_sq = vec![vec![0.0; h + 1]; tot_nz + 1];
    let mut hi_sq = vec![vec![0.0; h + 1]; tot_nz + 1];
    for f in 1..=h {
        let mag_f = if let Some(tm) = target_mag {
            tm[f]
        } else {
            let mut pwr = tot_nz as f64;
            for d in 1..=h {
                pwr += 2.0 * (need_ac[d] as f64) * cos_fx[f][d];
            }
            if pwr > 0.0 { pwr.sqrt() } else { 0.0 }
        };
        for r in 0..=tot_nz {
            let lo = mag_f - (r as f64) - 2.0e-3;
            let hi = mag_f + (r as f64) + 2.0e-3;
            lo_sq[r][f] = if lo > 0.0 { lo * lo } else { 0.0 };
            hi_sq[r][f] = hi * hi;
        }
    }

    struct Ctx<'a> {
        p: usize,
        h: usize,
        need_ac: &'a [i64],
        cos_fx: &'a [Vec<f64>],
        sin_fx: &'a [Vec<f64>],
        lo_sq: &'a [Vec<f64>],
        hi_sq: &'a [Vec<f64>],
        node_cap: usize,
        nodes: usize,
        vec: Vec<i8>,
        cur_ac: Vec<i64>,
        b_avail: Vec<i64>,
        found: Option<Vec<i8>>,
    }

    fn dfs(ctx: &mut Ctx<'_>, idx: usize, rem_p: usize, rem_n: usize, re: &[f64], im: &[f64]) {
        if ctx.found.is_some() || ctx.nodes >= ctx.node_cap {
            return;
        }
        ctx.nodes += 1;
        let rem_nz = rem_p + rem_n;
        let rem_slots = ctx.p - idx;
        if rem_nz > rem_slots {
            return;
        }
        if rem_nz == 0 {
            for d in 1..=ctx.h {
                if ctx.cur_ac[d] != ctx.need_ac[d] {
                    return;
                }
            }
            ctx.found = Some(ctx.vec.clone());
            return;
        }
        for d in 1..=ctx.h {
            let b = ctx.b_avail[d];
            let md = if b == 0 {
                (rem_nz as i64) - 1
            } else {
                (rem_nz as i64) + (rem_nz as i64).min(b / 2)
            };
            let diff = ctx.need_ac[d] - ctx.cur_ac[d];
            if diff > md || diff < -md {
                return;
            }
        }

        let r_after = rem_nz - 1;
        let x = idx;
        let mut db_z = vec![0i64; ctx.h + 1];
        let mut db_nz = vec![0i64; ctx.h + 1];
        let mut v_nb = vec![0i64; ctx.h + 1];
        for d in 1..=ctx.h {
            let xp = if x + d < ctx.p { x + d } else { x + d - ctx.p };
            let xm = if x >= d { x - d } else { x + ctx.p - d };
            let old_t = i64::from(ctx.vec[xp] != 0) + i64::from(ctx.vec[xm] != 0);
            let fut_t = i64::from(xp > idx) + i64::from(xm > idx);
            db_z[d] = -old_t;
            db_nz[d] = fut_t - old_t;
            v_nb[d] = i64::from(ctx.vec[xp]) + i64::from(ctx.vec[xm]);
        }

        let mut nre = re.to_vec();
        let mut nim = im.to_vec();
        for (val, rp_ok, rp2, rn2) in [
            (1i8, rem_p > 0, rem_p.saturating_sub(1), rem_n),
            (-1i8, rem_n > 0, rem_p, rem_n.saturating_sub(1)),
        ] {
            if !rp_ok {
                continue;
            }
            let vf = f64::from(val);
            let mut ok = true;
            for f in 1..=ctx.h {
                let nr = re[f] + vf * ctx.cos_fx[f][x];
                let ni = im[f] + vf * ctx.sin_fx[f][x];
                let m2 = nr * nr + ni * ni;
                if m2 < ctx.lo_sq[r_after][f] || m2 > ctx.hi_sq[r_after][f] {
                    ok = false;
                    break;
                }
                nre[f] = nr;
                nim[f] = ni;
            }
            if ok {
                for d in 1..=ctx.h {
                    ctx.cur_ac[d] += i64::from(val) * v_nb[d];
                    ctx.b_avail[d] += db_nz[d];
                }
                ctx.vec[x] = val;
                dfs(ctx, idx + 1, rp2, rn2, &nre, &nim);
                if ctx.found.is_some() {
                    return;
                }
                ctx.vec[x] = 0;
                for d in 1..=ctx.h {
                    ctx.cur_ac[d] -= i64::from(val) * v_nb[d];
                    ctx.b_avail[d] -= db_nz[d];
                }
            }
        }

        if rem_slots > rem_nz {
            for d in 1..=ctx.h {
                ctx.b_avail[d] += db_z[d];
            }
            dfs(ctx, idx + 1, rem_p, rem_n, re, im);
            for d in 1..=ctx.h {
                ctx.b_avail[d] -= db_z[d];
            }
        }
    }

    let mut ctx = Ctx {
        p,
        h,
        need_ac,
        cos_fx: &cos_fx,
        sin_fx: &sin_fx,
        lo_sq: &lo_sq,
        hi_sq: &hi_sq,
        node_cap,
        nodes: 0,
        vec: vec![0; p],
        cur_ac: vec![0; h + 1],
        b_avail: vec![0; h + 1],
        found: None,
    };

    let mut ire = vec![0.0; h + 1];
    let mut iim = vec![0.0; h + 1];
    if n_pos > 0 {
        ctx.vec[0] = 1;
        for f in 1..=h {
            ire[f] = cos_fx[f][0];
            iim[f] = sin_fx[f][0];
        }
        for slot in ctx.b_avail.iter_mut().take(h + 1).skip(1) {
            *slot = 2;
        }
        dfs(&mut ctx, 1, n_pos - 1, n_neg, &ire, &iim);
    } else {
        dfs(&mut ctx, 0, 0, n_neg, &ire, &iim);
    }
    ctx.found
}
