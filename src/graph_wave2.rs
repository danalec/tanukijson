// SPDX-License-Identifier: AGPL-3.0-only

//! Wave 2 `bpath-rs` (`v0.5.0` + local upstream updates) engines for `tanukijson::graph`:
//!
//! 1. **SPFA Bellman-Ford Potentials & Johnson Reweighting**: [`SpfaWorkspace`],
//!    [`bellman_ford_potentials`], [`johnson_reweight`], and [`SignedJsonGraph`] for negative-weight
//!    NDJSON / [`VenturiStore`] graphs with deterministic $O(V)$ negative-cycle detection.
//! 2. **Zero-Allocation Work-Stealing Batch Solvers & Sparse/$k$-NN CSR**: [`solve_batch`],
//!    [`solve_batch_compact`], [`SparseBatchCsr`], and [`sparse_batch_csr`] running directly on
//!    [`crate::pool::global_pool`] (WASM-safe, zero OS thread-spawn overhead, zero row allocations).
//! 3. **Theorem-52 Sparse Bidirectional Hub-Rendezvous Join**: [`HubRendezvousResult`],
//!    [`hub_rendezvous_join`], and bounded parallel [`od_rendezvous_sparse_csrs`] (`B / 2` forward
//!    and reverse sparse cones with exact discrete bridge-arc verification).
//! 4. **Scale-Invariant Calibrated Tesla Valve & Radial Escape Field**:
//!    [`calibrate_tesla_potentials`], [`build_calibrated_tesla_valve_graph`],
//!    [`build_tesla_escape_graph`], and [`route_tesla_escape`].
//! 5. **Explicit Bi-MitM & Callback-Driven Lazy Implicit `RCSPP`**: [`RcsppSolution`],
//!    [`adaptive_mitm_rcspp`], [`ImplicitNeighbor`], [`ImplicitRcsppOptions`],
//!    [`ImplicitRcsppSolution`], and [`implicit_bidir_rcspp`].

use super::backend::{
    self, BoundMode, BpathError, CompactGraph, CompactWorkspace, CsrGraph, NO_NODE, Options,
    SettledEntry, SolveResult, Workspace,
};
use super::graph_ext::{self, Landmarks, TeslaValveConfig, TeslaValveStats};
use super::{
    GraphError, JsonGraph, NodeNameIndex, build_csr_from_chunks, extract_weight,
    intern_column_cell, is_valid_bit,
};
use crate::ParserScratch;
use crate::venturi::{
    ColKind, ColSpec, ColumnBatch, ColumnData, ProjectionPlan, ProjectorConfig, VenturiStore,
    project_ndjson, project_ndjson_bytes, project_ndjson_par, project_ndjson_par_bytes,
};
use core::cmp::Ordering;

#[derive(Clone, Copy)]
struct DisjointMutPtr<T>(*mut T);
// SAFETY: Used strictly for non-overlapping row bands `[row * stride .. (row + 1) * stride]`
// where `row` is uniquely claimed once per task inside `WorkerPool::par_map_indexed`.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

impl<T> DisjointMutPtr<T> {
    #[inline(always)]
    unsafe fn row_slice(self, row: usize, stride: usize) -> &'static mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.0.add(row * stride), stride) }
    }
}

// ============================================================================
// 1. SPFA Bellman-Ford Vertex Potentials, Johnson Reweighting & SignedJsonGraph
// ============================================================================

/// Reusable scratch buffers for repeated [`bellman_ford_potentials`] calls.
#[derive(Debug, Clone, Default)]
pub struct SpfaWorkspace {
    off: Vec<usize>,
    cur_off: Vec<usize>,
    csr_v: Vec<u32>,
    csr_w: Vec<f64>,
    queue: Vec<u32>,
    in_q: Vec<u8>,
    cnt: Vec<u32>,
    pred: Vec<i32>,
    pred_w: Vec<f64>,
    vis: Vec<u32>,
}

impl SpfaWorkspace {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

fn spfa_has_neg_cycle(
    n: usize,
    pred: &[i32],
    pred_w: &[f64],
    vis: &mut [u32],
    epoch_io: &mut u32,
) -> bool {
    let mut base_ep = epoch_io.wrapping_add(1);
    if base_ep == 0 || base_ep.checked_add(n as u32).is_none() {
        vis[..n].fill(0);
        base_ep = 1;
    }
    let mut ep = base_ep;
    for s in 0..n {
        if vis[s] >= base_ep || pred[s] < 0 {
            continue;
        }
        let cur_ep = ep;
        ep = ep.wrapping_add(1);
        let mut cur = s as i32;
        while cur >= 0 && vis[cur as usize] < base_ep {
            vis[cur as usize] = cur_ep;
            cur = pred[cur as usize];
        }
        if cur >= 0 && vis[cur as usize] == cur_ep {
            let mut sum = 0.0_f64;
            let mut scale = 1.0_f64;
            let mut v = cur;
            for _ in 0..=n {
                let ew = pred_w[v as usize];
                sum += ew;
                let aew = ew.abs();
                if aew > scale {
                    scale = aew;
                }
                v = pred[v as usize];
                if v == cur || v < 0 {
                    break;
                }
            }
            if v == cur && sum < -1e-13 * scale {
                *epoch_io = ep;
                return true;
            }
        }
    }
    *epoch_io = ep;
    false
}

/// Compute SPFA Bellman-Ford vertex potentials `h_out[..n]` (Small-Label-First circular deque +
/// periodic $O(V)$ predecessor-cycle check) for directed edges `(u[i], v[i], w[i])` where negative
/// weights are permitted.
///
/// Satisfies `w[i] + h_out[u[i]] - h_out[v[i]] >= 0` up to floating-point tolerance, or returns
/// [`GraphError::NegativeCycle`] if a negative-weight cycle exists.
pub fn bellman_ford_potentials(
    ws: &mut SpfaWorkspace,
    n: u32,
    u: &[u32],
    v: &[u32],
    w: &[f64],
    h_out: &mut [f64],
) -> Result<(), GraphError> {
    if n > i32::MAX as u32 {
        return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
    }
    let n_us = n as usize;
    if u.len() != v.len() || u.len() != w.len() || h_out.len() < n_us {
        return Err(GraphError::InvalidSpec(
            "mismatched edge arrays or h_out shorter than n",
        ));
    }
    let m = u.len();
    for i in 0..m {
        if u[i] >= n || v[i] >= n {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        if !w[i].is_finite() {
            return Err(GraphError::Bpath(BpathError::InvalidWeight));
        }
        if u[i] == v[i] && w[i] < 0.0 {
            return Err(GraphError::NegativeCycle);
        }
    }

    let h = &mut h_out[..n_us];
    h.fill(0.0);
    if n_us == 0 || m == 0 {
        return Ok(());
    }

    let min_cap = n_us
        .checked_add(2)
        .ok_or(GraphError::InvalidSpec("SPFA queue capacity overflow"))?;
    let q_cap = min_cap
        .checked_next_power_of_two()
        .ok_or(GraphError::InvalidSpec("SPFA queue capacity overflow"))?;
    let q_mask = q_cap - 1;

    ws.off.clear();
    ws.off.resize(n_us + 1, 0);
    ws.cur_off.resize(n_us, 0);
    ws.csr_v.resize(m, 0);
    ws.csr_w.resize(m, 0.0);
    ws.queue.resize(q_cap, 0);
    ws.in_q.clear();
    ws.in_q.resize(n_us, 1);
    ws.cnt.clear();
    ws.cnt.resize(n_us, 0);
    ws.pred.clear();
    ws.pred.resize(n_us, -1);
    ws.pred_w.clear();
    ws.pred_w.resize(n_us, 0.0);
    ws.vis.clear();
    ws.vis.resize(n_us, 0);

    for &ui in u {
        ws.off[ui as usize + 1] += 1;
    }
    for i in 0..n_us {
        ws.off[i + 1] += ws.off[i];
    }
    ws.cur_off[..n_us].copy_from_slice(&ws.off[..n_us]);
    for i in 0..m {
        let ui = u[i] as usize;
        let pos = ws.cur_off[ui];
        ws.cur_off[ui] = pos + 1;
        ws.csr_v[pos] = v[i];
        ws.csr_w[pos] = w[i];
    }

    for (i, slot) in ws.queue.iter_mut().enumerate().take(n_us) {
        *slot = i as u32;
    }
    let mut head = 0usize;
    let mut tail = n_us;
    let mut relax_ops = 0usize;
    let check_period = n_us.saturating_mul(2).max(1);
    let mut epoch = 0u32;

    while head != tail {
        let u_node = ws.queue[head] as usize;
        head = (head + 1) & q_mask;
        ws.in_q[u_node] = 0;
        let hu = h[u_node];

        for ei in ws.off[u_node]..ws.off[u_node + 1] {
            let v_node = ws.csr_v[ei] as usize;
            let wt = ws.csr_w[ei];
            let hv = h[v_node];
            let cand = hu + wt;
            let tol = 1e-13 * hv.abs().max(1.0);
            if cand < hv - tol {
                h[v_node] = cand;
                ws.pred[v_node] = u_node as i32;
                ws.pred_w[v_node] = wt;
                if ws.in_q[v_node] == 0 {
                    ws.cnt[v_node] += 1;
                    if ws.cnt[v_node] >= n {
                        return Err(GraphError::NegativeCycle);
                    }
                    if head != tail && cand < h[ws.queue[head] as usize] {
                        head = head.wrapping_sub(1) & q_mask;
                        ws.queue[head] = v_node as u32;
                    } else {
                        ws.queue[tail] = v_node as u32;
                        tail = (tail + 1) & q_mask;
                    }
                    ws.in_q[v_node] = 1;
                }
                relax_ops += 1;
                if relax_ops >= check_period {
                    relax_ops = 0;
                    if spfa_has_neg_cycle(n_us, &ws.pred, &ws.pred_w, &mut ws.vis, &mut epoch) {
                        return Err(GraphError::NegativeCycle);
                    }
                }
            }
        }
    }

    if spfa_has_neg_cycle(n_us, &ws.pred, &ws.pred_w, &mut ws.vis, &mut epoch) {
        return Err(GraphError::NegativeCycle);
    }
    Ok(())
}

/// Apply Johnson potential reweighting `out[i] = (w[i] + potentials[u[i]] - potentials[v[i]]).max(0.0)`.
pub fn johnson_reweight(
    potentials: &[f64],
    u: &[u32],
    v: &[u32],
    w: &[f64],
    out: &mut [f64],
) -> Result<(), GraphError> {
    let m = u.len();
    if v.len() != m || w.len() != m || out.len() < m {
        return Err(GraphError::InvalidSpec(
            "mismatched edge slices in johnson_reweight",
        ));
    }
    let n = potentials.len();
    for i in 0..m {
        let (ui, vi) = (u[i] as usize, v[i] as usize);
        if ui >= n || vi >= n {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        let rw = w[i] + potentials[ui] - potentials[vi];
        if !rw.is_finite() {
            return Err(GraphError::Bpath(BpathError::InvalidWeight));
        }
        out[i] = if rw < 0.0 { 0.0 } else { rw };
    }
    Ok(())
}

/// Directed JSON graph supporting negative arc weights via SPFA Bellman-Ford potentials and
/// Johnson reduced-cost reweighting ($w'(u, v) = w(u, v) + h(u) - h(v) \ge 0$).
///
/// Once built (or rejected with [`GraphError::NegativeCycle`]), every point-to-point, `ALT`,
/// `SSSP`, and parallel `OD` query executes at full non-negative `bpath-simd` / `Radix16` speed
/// and restores exact signed path lengths via $d(s, t) = d'(s, t) - h(s) + h(t)$.
#[derive(Clone, Debug)]
pub struct SignedJsonGraph {
    reweighted: JsonGraph,
    potentials: Vec<f64>,
    has_negative_arcs: bool,
}

impl SignedJsonGraph {
    fn from_named_parts(
        n: u32,
        node_names: Vec<String>,
        name_to_id: NodeNameIndex,
        arcs: &[(u32, u32, f64)],
    ) -> Result<Self, GraphError> {
        let has_neg = arcs.iter().any(|a| a.2 < 0.0);
        let mut potentials = vec![0.0_f64; n as usize];
        let csr = if !has_neg {
            build_csr_from_chunks(n, &[arcs.to_vec()], true)?
        } else {
            let m = arcs.len();
            let mut u = Vec::with_capacity(m);
            let mut v = Vec::with_capacity(m);
            let mut w = Vec::with_capacity(m);
            for &(ui, vi, wi) in arcs {
                u.push(ui);
                v.push(vi);
                w.push(wi);
            }
            let mut spfa = SpfaWorkspace::new();
            bellman_ford_potentials(&mut spfa, n, &u, &v, &w, &mut potentials)?;
            let mut rw = vec![0.0_f64; m];
            johnson_reweight(&potentials, &u, &v, &w, &mut rw)?;
            let mut reweighted_arcs = Vec::with_capacity(m);
            for i in 0..m {
                reweighted_arcs.push((u[i], v[i], rw[i]));
            }
            build_csr_from_chunks(n, &[reweighted_arcs], true)?
        };
        Ok(Self {
            reweighted: JsonGraph::from_named_csr_internal(csr, node_names, name_to_id, true),
            potentials,
            has_negative_arcs: has_neg,
        })
    }

    /// Build a [`SignedJsonGraph`] from explicit directed triples `(u, v, w)` (`w` may be `< 0`).
    pub fn from_directed_edges(n: u32, edges: &[(u32, u32, f64)]) -> Result<Self, GraphError> {
        Self::from_named_parts(n, Vec::new(), NodeNameIndex::with_capacity(0), edges)
    }

    /// Ingest a signed-weight NDJSON edge list (`{"src":"A","dst":"B","w":-2.5}`).
    pub fn from_ndjson_edges(
        input: &str,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_edges_impl(input.as_bytes(), true, src_ptr, dst_ptr, weight_ptr)
    }

    /// Byte-slice variant of [`SignedJsonGraph::from_ndjson_edges`].
    pub fn from_ndjson_edges_bytes(
        bytes: &[u8],
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_edges_impl(bytes, false, src_ptr, dst_ptr, weight_ptr)
    }

    fn from_ndjson_edges_impl(
        input: &[u8],
        prevalidated_utf8: bool,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        let mut specs = vec![
            ColSpec {
                pointer: src_ptr,
                kind: ColKind::RawStr,
            },
            ColSpec {
                pointer: dst_ptr,
                kind: ColKind::RawStr,
            },
        ];
        if let Some(wp) = weight_ptr {
            specs.push(ColSpec {
                pointer: wp,
                kind: ColKind::F64,
            });
        }
        let plan = ProjectionPlan::compile(&specs)?;
        let mut node_names = Vec::new();
        let mut name_to_id = NodeNameIndex::with_capacity(256);
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut scratch = ParserScratch::for_tokens(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan, 2048);
        let mut sbuf = String::with_capacity(32);
        let mut src_lut = Vec::new();
        let mut dst_lut = Vec::new();
        let mut build_err: Option<GraphError> = None;

        let mut on_batch = |b: &ColumnBatch| {
            if build_err.is_some() {
                return;
            }
            src_lut.clear();
            dst_lut.clear();
            let w_col = b.cols.get(2);
            let w_val = b.validity.get(2).map(Vec::as_slice);
            for row in 0..b.len() {
                let u = match intern_column_cell(
                    &b.cols[0],
                    &b.validity[0],
                    row,
                    &mut sbuf,
                    &mut src_lut,
                    &mut node_names,
                    &mut name_to_id,
                ) {
                    Ok(Some(id)) => id,
                    Ok(None) => continue,
                    Err(e) => {
                        build_err = Some(e);
                        return;
                    }
                };
                let v = match intern_column_cell(
                    &b.cols[1],
                    &b.validity[1],
                    row,
                    &mut sbuf,
                    &mut dst_lut,
                    &mut node_names,
                    &mut name_to_id,
                ) {
                    Ok(Some(id)) => id,
                    Ok(None) => continue,
                    Err(e) => {
                        build_err = Some(e);
                        return;
                    }
                };
                arcs.push((u, v, extract_weight(w_col, w_val, row)));
            }
        };
        if prevalidated_utf8 {
            let s = unsafe { core::str::from_utf8_unchecked(input) };
            project_ndjson(s, &plan, &mut scratch, &mut batch, &mut on_batch)?;
        } else {
            project_ndjson_bytes(input, &plan, &mut scratch, &mut batch, &mut on_batch)?;
        }
        if let Some(e) = build_err {
            return Err(e);
        }
        let n = node_names.len() as u32;
        Self::from_named_parts(n, node_names, name_to_id, &arcs)
    }

    /// Parallel integer-ID NDJSON constructor supporting negative edge weights.
    pub fn from_ndjson_u32_edges(
        input: &str,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_u32_edges_impl(input.as_bytes(), true, src_ptr, dst_ptr, weight_ptr)
    }

    /// Byte-slice variant of [`SignedJsonGraph::from_ndjson_u32_edges`].
    pub fn from_ndjson_u32_edges_bytes(
        bytes: &[u8],
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_u32_edges_impl(bytes, false, src_ptr, dst_ptr, weight_ptr)
    }

    fn from_ndjson_u32_edges_impl(
        input: &[u8],
        prevalidated_utf8: bool,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        let mut specs = vec![
            ColSpec {
                pointer: src_ptr,
                kind: ColKind::U64,
            },
            ColSpec {
                pointer: dst_ptr,
                kind: ColKind::U64,
            },
        ];
        if let Some(wp) = weight_ptr {
            specs.push(ColSpec {
                pointer: wp,
                kind: ColKind::F64,
            });
        }
        type ArcChunk = (Vec<(u32, u32, f64)>, Option<u32>);
        let plan = ProjectionPlan::compile(&specs)?;
        let extract_batch = |b: &ColumnBatch| -> Result<ArcChunk, BpathError> {
            let mut local = Vec::with_capacity(b.len());
            let mut hi_node: Option<u32> = None;
            let (ColumnData::U64(us), ColumnData::U64(vs)) = (&b.cols[0], &b.cols[1]) else {
                return Ok((local, hi_node));
            };
            let (uv, vv) = (&b.validity[0], &b.validity[1]);
            let w_col = b.cols.get(2);
            let w_val = b.validity.get(2).map(Vec::as_slice);
            for row in 0..b.len() {
                if !is_valid_bit(uv, row) || !is_valid_bit(vv, row) {
                    continue;
                }
                let u = u32::try_from(us[row]).map_err(|_| BpathError::VertexOutOfBounds)?;
                let v = u32::try_from(vs[row]).map_err(|_| BpathError::VertexOutOfBounds)?;
                if u == NO_NODE || v == NO_NODE {
                    return Err(BpathError::VertexOutOfBounds);
                }
                let hi = u.max(v);
                hi_node = Some(hi_node.map_or(hi, |m| m.max(hi)));
                local.push((u, v, extract_weight(w_col, w_val, row)));
            }
            Ok((local, hi_node))
        };

        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut max_node: Option<u32> = None;
        if input.len() >= 256 * 1024 && crate::pool::effective_threads() > 1 {
            let chunks = if prevalidated_utf8 {
                let s = unsafe { core::str::from_utf8_unchecked(input) };
                project_ndjson_par(s, &plan, &ProjectorConfig::default(), extract_batch)?
            } else {
                project_ndjson_par_bytes(input, &plan, &ProjectorConfig::default(), extract_batch)?
            };
            for r in chunks {
                let (part, hi) = r?;
                if let Some(h) = hi {
                    max_node = Some(max_node.map_or(h, |m| m.max(h)));
                }
                arcs.extend_from_slice(&part);
            }
        } else {
            let mut scratch = ParserScratch::for_tokens(16 * 1024);
            let mut batch = ColumnBatch::with_capacity(&plan, 4096);
            let mut err: Option<BpathError> = None;
            let mut on_batch = |b: &ColumnBatch| {
                if err.is_some() {
                    return;
                }
                match extract_batch(b) {
                    Ok((part, hi)) => {
                        if let Some(h) = hi {
                            max_node = Some(max_node.map_or(h, |m| m.max(h)));
                        }
                        arcs.extend_from_slice(&part);
                    }
                    Err(e) => err = Some(e),
                }
            };
            if prevalidated_utf8 {
                let s = unsafe { core::str::from_utf8_unchecked(input) };
                project_ndjson(s, &plan, &mut scratch, &mut batch, &mut on_batch)?;
            } else {
                project_ndjson_bytes(input, &plan, &mut scratch, &mut batch, &mut on_batch)?;
            }
            if let Some(e) = err {
                return Err(GraphError::Bpath(e));
            }
        }

        let n = max_node
            .map(|m| {
                m.checked_add(1)
                    .ok_or(GraphError::Bpath(BpathError::VertexOutOfBounds))
            })
            .transpose()?
            .unwrap_or(0);
        Self::from_directed_edges(n, &arcs)
    }

    /// Build a [`SignedJsonGraph`] directly from a shredded [`VenturiStore`].
    pub fn from_venturi_store(
        store: &VenturiStore,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
    ) -> Result<Self, GraphError> {
        let mut specs = vec![(src_ptr, ColKind::RawStr), (dst_ptr, ColKind::RawStr)];
        if let Some(wp) = weight_ptr {
            specs.push((wp, ColKind::F64));
        }
        let mut node_names = Vec::new();
        let mut name_to_id = NodeNameIndex::with_capacity(256);
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut sbuf = String::with_capacity(32);
        let mut src_lut = Vec::new();
        let mut dst_lut = Vec::new();
        let mut build_err: Option<GraphError> = None;

        store.for_each_projected_stripe(&specs, |n_rows, cols, vals| {
            if build_err.is_some() {
                return Ok(());
            }
            src_lut.clear();
            dst_lut.clear();
            let w_col = cols.get(2);
            let w_val = vals.get(2).map(Vec::as_slice);
            for row in 0..n_rows {
                let u = match intern_column_cell(
                    &cols[0],
                    &vals[0],
                    row,
                    &mut sbuf,
                    &mut src_lut,
                    &mut node_names,
                    &mut name_to_id,
                ) {
                    Ok(Some(id)) => id,
                    Ok(None) => continue,
                    Err(e) => {
                        build_err = Some(e);
                        return Ok(());
                    }
                };
                let v = match intern_column_cell(
                    &cols[1],
                    &vals[1],
                    row,
                    &mut sbuf,
                    &mut dst_lut,
                    &mut node_names,
                    &mut name_to_id,
                ) {
                    Ok(Some(id)) => id,
                    Ok(None) => continue,
                    Err(e) => {
                        build_err = Some(e);
                        return Ok(());
                    }
                };
                arcs.push((u, v, extract_weight(w_col, w_val, row)));
            }
            Ok(())
        })?;
        if let Some(e) = build_err {
            return Err(e);
        }
        let n = node_names.len() as u32;
        Self::from_named_parts(n, node_names, name_to_id, &arcs)
    }

    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.reweighted.num_nodes()
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.reweighted.num_edges()
    }

    #[inline]
    pub fn has_negative_arcs(&self) -> bool {
        self.has_negative_arcs
    }

    /// Bellman-Ford vertex potentials `h[0..num_nodes()]` used to form reduced costs.
    #[inline]
    pub fn potentials(&self) -> &[f64] {
        &self.potentials
    }

    /// Underlying non-negative Johnson-reweighted [`JsonGraph`].
    #[inline]
    pub fn reweighted_graph(&self) -> &JsonGraph {
        &self.reweighted
    }

    #[inline]
    pub fn node_id(&self, name: &str) -> Option<u32> {
        self.reweighted.node_id(name)
    }

    #[inline]
    pub fn node_name(&self, id: u32) -> Option<&str> {
        self.reweighted.node_name(id)
    }

    /// Precompute ALT [`Landmarks`] over the non-negative Johnson-reweighted graph.
    pub fn build_landmarks(&self, k: usize) -> Result<Landmarks, GraphError> {
        self.reweighted.build_landmarks(k)
    }

    #[inline]
    fn unshift_cost(&self, src: u32, dst: u32, reduced_cost: f64) -> f64 {
        if self.has_negative_arcs {
            reduced_cost - self.potentials[src as usize] + self.potentials[dst as usize]
        } else {
            reduced_cost
        }
    }

    /// Exact point-to-point shortest path restoring true signed path cost.
    pub fn shortest_path(&self, src: u32, dst: u32) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        Ok(self
            .reweighted
            .shortest_path_bidirectional(src, dst)?
            .map(|(c, p)| (self.unshift_cost(src, dst, c), p)))
    }

    /// Named point-to-point shortest path restoring true signed path cost.
    pub fn shortest_path_by_name(
        &self,
        src: &str,
        dst: &str,
    ) -> Result<Option<(f64, Vec<String>)>, GraphError> {
        let u = self
            .node_id(src)
            .ok_or_else(|| GraphError::UnknownNode(src.to_owned()))?;
        let v = self
            .node_id(dst)
            .ok_or_else(|| GraphError::UnknownNode(dst.to_owned()))?;
        let Some((cost, ids)) = self.shortest_path(u, v)? else {
            return Ok(None);
        };
        let names = ids
            .into_iter()
            .map(|id| {
                self.node_name(id)
                    .map(str::to_owned)
                    .unwrap_or_else(|| id.to_string())
            })
            .collect();
        Ok(Some((cost, names)))
    }

    /// Unidirectional 512-bit ALT shortest path restoring true signed path cost.
    pub fn shortest_path_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        Ok(self
            .reweighted
            .shortest_path_alt(landmarks, src, dst)?
            .map(|(c, p)| (self.unshift_cost(src, dst, c), p)))
    }

    /// Bidirectional 512-bit ALT shortest path restoring true signed path cost.
    pub fn shortest_path_bidirectional_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        Ok(self
            .reweighted
            .shortest_path_bidirectional_alt(landmarks, src, dst)?
            .map(|(c, p)| (self.unshift_cost(src, dst, c), p)))
    }

    /// Full single-source shortest paths restoring true signed distances `d(src, v)`.
    pub fn sssp(&self, src: u32) -> Result<(SolveResult, Vec<f64>, Vec<u32>), GraphError> {
        let (res, mut d, pr) = self.reweighted.sssp(src)?;
        if self.has_negative_arcs {
            let hs = self.potentials[src as usize];
            for (v, slot) in d.iter_mut().enumerate() {
                if slot.is_finite() {
                    *slot = *slot - hs + self.potentials[v];
                }
            }
        }
        Ok((res, d, pr))
    }

    /// Parallel all-pairs Origin-Destination signed distance matrix into flat row-major `d_out`.
    pub fn od_cost_matrix_flat_into(
        &self,
        sources: &[u32],
        targets: &[u32],
        d_out: &mut [f64],
    ) -> Result<(), GraphError> {
        self.reweighted
            .od_cost_matrix_flat_into(sources, targets, f64::INFINITY, d_out)?;
        if self.has_negative_arcs {
            let nt = targets.len();
            for (si, &s) in sources.iter().enumerate() {
                let hs = self.potentials[s as usize];
                let row = &mut d_out[si * nt..(si + 1) * nt];
                for (ti, &t) in targets.iter().enumerate() {
                    if row[ti].is_finite() {
                        row[ti] = row[ti] - hs + self.potentials[t as usize];
                    }
                }
            }
        }
        Ok(())
    }

    /// Parallel Origin-Destination signed cost matrix (`sources.len() × targets.len()`).
    pub fn od_cost_matrix_par(
        &self,
        sources: &[u32],
        targets: &[u32],
    ) -> Result<Vec<Vec<f64>>, GraphError> {
        let mut rows = self
            .reweighted
            .od_cost_matrix_par(sources, targets, f64::INFINITY)?;
        if self.has_negative_arcs {
            for (si, row) in rows.iter_mut().enumerate() {
                let hs = self.potentials[sources[si] as usize];
                for (ti, val) in row.iter_mut().enumerate() {
                    if val.is_finite() {
                        *val = *val - hs + self.potentials[targets[ti] as usize];
                    }
                }
            }
        }
        Ok(rows)
    }
}

// ============================================================================
// 2. Work-Stealing Zero-Allocation Batch Solvers & Sparse / k-NN CSR Builder
// ============================================================================

/// Multi-threaded dense/bounded batch solver writing row-major `(sources.len(), g.num_nodes())`
/// into `d_out` and optional `pr_out` (filling root/unreached slots with `no_pred_sentinel`),
/// executing directly on [`crate::pool::global_pool`] with zero per-row heap allocations.
pub fn solve_batch(
    g: &CsrGraph,
    sources: &[u32],
    opts: &Options<'_>,
    no_pred_sentinel: i32,
    d_out: &mut [f64],
    mut pr_out: Option<&mut [i32]>,
) -> Result<(), BpathError> {
    let n = g.num_nodes();
    let n_us = n as usize;
    let k = sources.len();
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }
    let total = k.checked_mul(n_us).ok_or(BpathError::Truncated)?;
    if d_out.len() < total || pr_out.as_ref().is_some_and(|p| p.len() < total) {
        return Err(BpathError::Truncated);
    }
    if k == 0 || n_us == 0 {
        return Ok(());
    }

    if k == 1 || crate::pool::effective_threads() <= 1 {
        let mut ws = Workspace::with_capacity(n_us);
        let mut pr_u32 = if pr_out.is_some() {
            vec![NO_NODE; n_us]
        } else {
            Vec::new()
        };
        for (i, &src) in sources.iter().enumerate() {
            let d_row = &mut d_out[i * n_us..(i + 1) * n_us];
            if let Some(pb) = pr_out.as_deref_mut() {
                backend::solve(
                    &mut ws,
                    g,
                    &[src],
                    None,
                    opts,
                    d_row,
                    Some(&mut pr_u32),
                    None,
                )?;
                let p_row = &mut pb[i * n_us..(i + 1) * n_us];
                for v in 0..n_us {
                    p_row[v] = if pr_u32[v] == NO_NODE {
                        no_pred_sentinel
                    } else {
                        pr_u32[v] as i32
                    };
                }
            } else {
                backend::solve(&mut ws, g, &[src], None, opts, d_row, None, None)?;
            }
        }
        return Ok(());
    }

    let d_ptr = DisjointMutPtr(d_out.as_mut_ptr());
    let p_ptr = pr_out.as_mut().map(|p| DisjointMutPtr(p.as_mut_ptr()));
    let results =
        crate::pool::global_pool().par_map_indexed(k, 2, &|i,
                                                           tls: &mut Option<(
            Workspace,
            Vec<u32>,
        )>|
         -> Result<(), BpathError> {
            let (ws, pr_u32) = tls.get_or_insert_with(|| {
                (
                    Workspace::with_capacity(n_us),
                    if p_ptr.is_some() {
                        vec![NO_NODE; n_us]
                    } else {
                        Vec::new()
                    },
                )
            });
            let d_row = unsafe { d_ptr.row_slice(i, n_us) };
            if let Some(pp) = p_ptr {
                if pr_u32.len() < n_us {
                    pr_u32.resize(n_us, NO_NODE);
                }
                backend::solve(
                    ws,
                    g,
                    &[sources[i]],
                    None,
                    opts,
                    d_row,
                    Some(&mut pr_u32[..n_us]),
                    None,
                )?;
                let p_row = unsafe { pp.row_slice(i, n_us) };
                for v in 0..n_us {
                    p_row[v] = if pr_u32[v] == NO_NODE {
                        no_pred_sentinel
                    } else {
                        pr_u32[v] as i32
                    };
                }
            } else {
                backend::solve(ws, g, &[sources[i]], None, opts, d_row, None, None)?;
            }
            Ok(())
        });
    for r in results {
        r?;
    }
    Ok(())
}

/// Multi-threaded `8 B/arc` `f32` batch solver for [`CompactGraph`] writing row-major
/// `(sources.len(), cg.num_nodes())` directly into `d_out` and optional `pr_out`.
pub fn solve_batch_compact(
    cg: &CompactGraph,
    sources: &[u32],
    no_pred_sentinel: i32,
    d_out: &mut [f32],
    mut pr_out: Option<&mut [i32]>,
) -> Result<(), BpathError> {
    let n = cg.num_nodes();
    let n_us = n as usize;
    let k = sources.len();
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }
    let total = k.checked_mul(n_us).ok_or(BpathError::Truncated)?;
    if d_out.len() < total || pr_out.as_ref().is_some_and(|p| p.len() < total) {
        return Err(BpathError::Truncated);
    }
    if k == 0 || n_us == 0 {
        return Ok(());
    }

    if k == 1 || crate::pool::effective_threads() <= 1 {
        let mut cws = CompactWorkspace::new();
        let mut pr_u32 = if pr_out.is_some() {
            vec![NO_NODE; n_us]
        } else {
            Vec::new()
        };
        for (i, &src) in sources.iter().enumerate() {
            let d_row = &mut d_out[i * n_us..(i + 1) * n_us];
            if let Some(pb) = pr_out.as_deref_mut() {
                backend::sssp_compact(&mut cws, cg, src, d_row, Some(&mut pr_u32))?;
                let p_row = &mut pb[i * n_us..(i + 1) * n_us];
                for v in 0..n_us {
                    p_row[v] = if pr_u32[v] == NO_NODE {
                        no_pred_sentinel
                    } else {
                        pr_u32[v] as i32
                    };
                }
            } else {
                backend::sssp_compact(&mut cws, cg, src, d_row, None)?;
            }
        }
        return Ok(());
    }

    let d_ptr = DisjointMutPtr(d_out.as_mut_ptr());
    let p_ptr = pr_out.as_mut().map(|p| DisjointMutPtr(p.as_mut_ptr()));
    let results =
        crate::pool::global_pool().par_map_indexed(k, 2, &|i,
                                                           tls: &mut Option<(
            CompactWorkspace,
            Vec<u32>,
        )>|
         -> Result<(), BpathError> {
            let (cws, pr_u32) = tls.get_or_insert_with(|| {
                (
                    CompactWorkspace::new(),
                    if p_ptr.is_some() {
                        vec![NO_NODE; n_us]
                    } else {
                        Vec::new()
                    },
                )
            });
            let d_row = unsafe { d_ptr.row_slice(i, n_us) };
            if let Some(pp) = p_ptr {
                if pr_u32.len() < n_us {
                    pr_u32.resize(n_us, NO_NODE);
                }
                backend::sssp_compact(cws, cg, sources[i], d_row, Some(&mut pr_u32[..n_us]))?;
                let p_row = unsafe { pp.row_slice(i, n_us) };
                for v in 0..n_us {
                    p_row[v] = if pr_u32[v] == NO_NODE {
                        no_pred_sentinel
                    } else {
                        pr_u32[v] as i32
                    };
                }
            } else {
                backend::sssp_compact(cws, cg, sources[i], d_row, None)?;
            }
            Ok(())
        });
    for r in results {
        r?;
    }
    Ok(())
}

/// Canonical row-sorted sparse / $k$-NN neighborhood CSR produced by [`sparse_batch_csr`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseBatchCsr {
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub data: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn fill_sparse_row(
    ws: &mut Workspace,
    g: &CsrGraph,
    src: u32,
    opts: &Options<'_>,
    keep_k: usize,
    include_self: bool,
    sbuf: &mut Vec<SettledEntry>,
    pairs: &mut Vec<(u32, f64)>,
) -> Result<(), BpathError> {
    backend::query_sparse(ws, g, &[src], None, opts, sbuf)?;
    pairs.clear();
    for e in sbuf.iter() {
        if !include_self && e.v == src {
            continue;
        }
        pairs.push((e.v, e.d));
    }
    if keep_k > 0 && pairs.len() > keep_k {
        pairs.select_nth_unstable_by(keep_k, |a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        pairs.truncate(keep_k);
    }
    pairs.sort_unstable_by_key(|p| p.0);
    Ok(())
}

/// Multi-threaded sparse / $k$-NN CSR builder returning canonical row-sorted `(indptr, indices, data)`.
/// Uses zero-fragmentation flat preallocation with in-place compaction when `keep_k > 0`.
pub fn sparse_batch_csr(
    g: &CsrGraph,
    sources: &[u32],
    opts: &Options<'_>,
    keep_k: usize,
    include_self: bool,
) -> Result<SparseBatchCsr, BpathError> {
    let n = g.num_nodes();
    let n_us = n as usize;
    let k_src = sources.len();
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }
    if k_src == 0 {
        return Ok(SparseBatchCsr {
            indptr: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        });
    }

    const FLAT_MAX_ELEMS: usize = 67_108_864;
    let use_flat = keep_k > 0
        && keep_k <= n_us
        && k_src
            .checked_mul(keep_k)
            .is_some_and(|c| c <= FLAT_MAX_ELEMS);

    if use_flat {
        let flat_cap = k_src * keep_k;
        let mut flat_cols = vec![0u32; flat_cap];
        let mut flat_vals = vec![0.0_f64; flat_cap];
        let mut row_lens = vec![0usize; k_src];

        if k_src == 1 || crate::pool::effective_threads() <= 1 {
            let mut ws = Workspace::with_capacity(n_us);
            let mut sbuf = Vec::new();
            let mut pairs = Vec::new();
            for (i, &src) in sources.iter().enumerate() {
                fill_sparse_row(
                    &mut ws,
                    g,
                    src,
                    opts,
                    keep_k,
                    include_self,
                    &mut sbuf,
                    &mut pairs,
                )?;
                let len_i = pairs.len().min(keep_k);
                let base = i * keep_k;
                for (j, &(col, val)) in pairs.iter().take(len_i).enumerate() {
                    flat_cols[base + j] = col;
                    flat_vals[base + j] = val;
                }
                row_lens[i] = len_i;
            }
        } else {
            let c_ptr = DisjointMutPtr(flat_cols.as_mut_ptr());
            let v_ptr = DisjointMutPtr(flat_vals.as_mut_ptr());
            type SparseTls = Option<(Workspace, Vec<SettledEntry>, Vec<(u32, f64)>)>;
            let lens =
                crate::pool::global_pool().par_map_indexed(k_src, 2, &|i,
                                                                       tls: &mut SparseTls|
                 -> Result<
                    usize,
                    BpathError,
                > {
                    let (ws, sbuf, pairs) = tls.get_or_insert_with(|| {
                        (Workspace::with_capacity(n_us), Vec::new(), Vec::new())
                    });
                    fill_sparse_row(ws, g, sources[i], opts, keep_k, include_self, sbuf, pairs)?;
                    let len_i = pairs.len().min(keep_k);
                    let c_row = unsafe { c_ptr.row_slice(i, keep_k) };
                    let v_row = unsafe { v_ptr.row_slice(i, keep_k) };
                    for (j, &(col, val)) in pairs.iter().take(len_i).enumerate() {
                        c_row[j] = col;
                        v_row[j] = val;
                    }
                    Ok(len_i)
                });
            for (i, r) in lens.into_iter().enumerate() {
                row_lens[i] = r?;
            }
        }

        let mut indptr = Vec::with_capacity(k_src + 1);
        indptr.push(0);
        let mut cursor = 0usize;
        for (i, &len_i) in row_lens.iter().enumerate() {
            let src_off = i * keep_k;
            if len_i > 0 && cursor != src_off {
                flat_cols.copy_within(src_off..src_off + len_i, cursor);
                flat_vals.copy_within(src_off..src_off + len_i, cursor);
            }
            cursor += len_i;
            indptr.push(cursor);
        }
        flat_cols.truncate(cursor);
        flat_vals.truncate(cursor);
        return Ok(SparseBatchCsr {
            indptr,
            indices: flat_cols,
            data: flat_vals,
        });
    }

    let rows: Vec<Vec<(u32, f64)>> = if k_src == 1 || crate::pool::effective_threads() <= 1 {
        let mut ws = Workspace::with_capacity(n_us);
        let mut sbuf = Vec::new();
        let mut out_rows = Vec::with_capacity(k_src);
        for &src in sources {
            let mut pairs = Vec::new();
            fill_sparse_row(
                &mut ws,
                g,
                src,
                opts,
                keep_k,
                include_self,
                &mut sbuf,
                &mut pairs,
            )?;
            out_rows.push(pairs);
        }
        out_rows
    } else {
        type DynTls = Option<(Workspace, Vec<SettledEntry>)>;
        crate::pool::global_pool()
            .par_map_indexed(
                k_src,
                2,
                &|i, tls: &mut DynTls| -> Result<Vec<(u32, f64)>, BpathError> {
                    let (ws, sbuf) =
                        tls.get_or_insert_with(|| (Workspace::with_capacity(n_us), Vec::new()));
                    let mut pairs = Vec::new();
                    fill_sparse_row(
                        ws,
                        g,
                        sources[i],
                        opts,
                        keep_k,
                        include_self,
                        sbuf,
                        &mut pairs,
                    )?;
                    Ok(pairs)
                },
            )
            .into_iter()
            .collect::<Result<_, _>>()?
    };

    let total_nnz: usize = rows.iter().map(Vec::len).sum();
    let mut indptr = Vec::with_capacity(k_src + 1);
    let mut indices = Vec::with_capacity(total_nnz);
    let mut data = Vec::with_capacity(total_nnz);
    indptr.push(0);
    for row in rows {
        for (c, v) in row {
            indices.push(c);
            data.push(v);
        }
        indptr.push(indices.len());
    }
    Ok(SparseBatchCsr {
        indptr,
        indices,
        data,
    })
}

// ============================================================================
// 3. Sparse Bidirectional Hub-Rendezvous Tropical (min, +) Join (Theorem 52)
// ============================================================================

/// Sparse COO matrix `(rows[k], cols[k], vals[k])` of reachable Origin-Destination pairs within
/// `b_tot` discovered by [`hub_rendezvous_join`].
#[derive(Debug, Clone, PartialEq)]
pub struct HubRendezvousResult {
    pub rows: Vec<u32>,
    pub cols: Vec<u32>,
    pub vals: Vec<f64>,
}

/// Sparse bidirectional Hub-Rendezvous tropical `(min, +)` join with exact discrete bridge-arc
/// check across split `b_l` (Theorem 52).
///
/// - `f_indptr` / `f_indices` / `f_data`: forward sparse cones for origins `0..n_orig`.
/// - `rc_indptr` / `rc_indices` / `rc_data`: reverse cone CSR indexed by vertex `u in 0..g.num_nodes()`,
///   storing destination indices `j` and distances `d(u, dest_j)`.
/// - `g`: ambient directed graph used to evaluate bridge arcs `(u -> v)` straddling `b_l`.
#[allow(clippy::too_many_arguments)]
pub fn hub_rendezvous_join(
    f_indptr: &[usize],
    f_indices: &[u32],
    f_data: &[f64],
    rc_indptr: &[usize],
    rc_indices: &[u32],
    rc_data: &[f64],
    g: &CsrGraph,
    b_l: f64,
    b_tot: f64,
) -> Result<HubRendezvousResult, BpathError> {
    let n_nodes = g.num_nodes() as usize;
    if f_indptr.is_empty()
        || f_indices.len() != f_data.len()
        || rc_indptr.len() != n_nodes + 1
        || rc_indices.len() != rc_data.len()
        || *f_indptr.last().unwrap() > f_indices.len()
        || *rc_indptr.last().unwrap() > rc_indices.len()
    {
        return Err(BpathError::Truncated);
    }
    if !b_l.is_finite() || !b_tot.is_finite() || b_l < 0.0 || b_tot < 0.0 {
        return Err(BpathError::BadBudget);
    }

    let mut rc_has = vec![0u64; n_nodes.div_ceil(64)];
    for u in 0..n_nodes {
        if rc_indptr[u] < rc_indptr[u + 1] {
            rc_has[u >> 6] |= 1u64 << (u & 63);
        }
    }

    let n_orig = f_indptr.len() - 1;
    let join_one_row = |i: usize,
                        best_d: &mut Vec<f64>,
                        stamp: &mut Vec<u32>,
                        touched: &mut Vec<u32>,
                        epoch: u32|
     -> Result<Vec<(u32, f64)>, BpathError> {
        let (fp0, fp1) = (f_indptr[i], f_indptr[i + 1]);
        if fp0 > fp1 || fp1 > f_indices.len() {
            return Err(BpathError::Truncated);
        }
        touched.clear();
        for p in fp0..fp1 {
            let u = f_indices[p] as usize;
            if u >= n_nodes {
                return Err(BpathError::VertexOutOfBounds);
            }
            let du = f_data[p];

            if ((rc_has[u >> 6] >> (u & 63)) & 1) != 0 {
                for q in rc_indptr[u]..rc_indptr[u + 1] {
                    let tot = du + rc_data[q];
                    if tot <= b_tot + 1e-12 {
                        record_sparse_hit(rc_indices[q], tot, epoch, best_d, stamp, touched);
                    }
                }
            }

            for &edge in g.neighbors(u as u32) {
                let v = edge.v as usize;
                if ((rc_has[v >> 6] >> (v & 63)) & 1) == 0 {
                    continue;
                }
                let duv = du + edge.w;
                if duv <= b_l + 1e-12 || duv > b_tot + 1e-12 {
                    continue;
                }
                let rem = b_tot - duv;
                for q in rc_indptr[v]..rc_indptr[v + 1] {
                    let dv = rc_data[q];
                    if dv <= rem + 1e-12 {
                        record_sparse_hit(rc_indices[q], duv + dv, epoch, best_d, stamp, touched);
                    }
                }
            }
        }
        touched.sort_unstable();
        Ok(touched
            .iter()
            .map(|&j| (j, best_d[j as usize]))
            .collect::<Vec<_>>())
    };

    if n_orig >= 16 && crate::pool::effective_threads() > 1 {
        type JoinTls = (Vec<f64>, Vec<u32>, Vec<u32>, u32);
        let row_vecs = crate::pool::global_pool()
            .par_map_indexed(
                n_orig,
                4,
                &|i, tls: &mut JoinTls| -> Result<Vec<(u32, f64)>, BpathError> {
                    tls.3 = tls.3.wrapping_add(1);
                    if tls.3 == 0 {
                        tls.1.fill(0);
                        tls.3 = 1;
                    }
                    let ep = tls.3;
                    join_one_row(i, &mut tls.0, &mut tls.1, &mut tls.2, ep)
                },
            )
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let total: usize = row_vecs.iter().map(Vec::len).sum();
        let mut rows = Vec::with_capacity(total);
        let mut cols = Vec::with_capacity(total);
        let mut vals = Vec::with_capacity(total);
        for (i, rv) in row_vecs.into_iter().enumerate() {
            let iu = i as u32;
            for (c, v) in rv {
                rows.push(iu);
                cols.push(c);
                vals.push(v);
            }
        }
        return Ok(HubRendezvousResult { rows, cols, vals });
    }

    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    let mut best_d: Vec<f64> = Vec::new();
    let mut stamp: Vec<u32> = Vec::new();
    let mut touched: Vec<u32> = Vec::new();

    for i in 0..n_orig {
        let epoch = (i as u32).wrapping_add(1);
        if epoch == 0 {
            stamp.fill(0);
        }
        let eff_epoch = if epoch == 0 { 1 } else { epoch };
        let rv = join_one_row(i, &mut best_d, &mut stamp, &mut touched, eff_epoch)?;
        let iu = i as u32;
        for (c, v) in rv {
            rows.push(iu);
            cols.push(c);
            vals.push(v);
        }
    }

    Ok(HubRendezvousResult { rows, cols, vals })
}

#[inline]
fn record_sparse_hit(
    j: u32,
    tot: f64,
    epoch: u32,
    best_d: &mut Vec<f64>,
    stamp: &mut Vec<u32>,
    touched: &mut Vec<u32>,
) {
    let ju = j as usize;
    if ju >= best_d.len() {
        let new_len = (ju + 1).next_power_of_two().max(256);
        best_d.resize(new_len, f64::INFINITY);
        stamp.resize(new_len, 0);
    }
    if stamp[ju] != epoch {
        stamp[ju] = epoch;
        best_d[ju] = tot;
        touched.push(j);
    } else if tot < best_d[ju] {
        best_d[ju] = tot;
    }
}

struct ReverseConeIndex {
    r_cones: Vec<Vec<SettledEntry>>,
    rc_has: Vec<u64>,
    rc_indptr: Vec<usize>,
    rc_indices: Vec<u32>,
    rc_data: Vec<f64>,
}

fn build_reverse_cone_index(
    rev: &CsrGraph,
    targets: &[u32],
    b_r: f64,
    keep_cones: bool,
) -> Result<ReverseConeIndex, BpathError> {
    let n_nodes = rev.num_nodes() as usize;
    let opts_r = Options {
        budget: b_r,
        bound_mode: BoundMode::Inclusive,
        ..Options::default()
    };
    let r_cones: Vec<Vec<SettledEntry>> =
        if targets.len() == 1 || crate::pool::effective_threads() <= 1 {
            let mut ws = Workspace::with_capacity(n_nodes);
            let mut out = Vec::with_capacity(targets.len());
            for &t in targets {
                let mut sbuf = Vec::new();
                backend::query_sparse(&mut ws, rev, &[t], None, &opts_r, &mut sbuf)?;
                out.push(sbuf);
            }
            out
        } else {
            crate::pool::global_pool()
                .par_map_indexed(targets.len(), 2, &|j,
                                                     tls: &mut Option<Workspace>|
                 -> Result<
                    Vec<SettledEntry>,
                    BpathError,
                > {
                    let ws = tls.get_or_insert_with(|| Workspace::with_capacity(n_nodes));
                    let mut sbuf = Vec::new();
                    backend::query_sparse(ws, rev, &[targets[j]], None, &opts_r, &mut sbuf)?;
                    Ok(sbuf)
                })
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?
        };

    let nnz_r: usize = r_cones.iter().map(Vec::len).sum();
    let mut rc_has = vec![0u64; n_nodes.div_ceil(64)];
    let mut rc_indptr = vec![0usize; n_nodes + 1];
    for cone in &r_cones {
        for e in cone {
            let u = e.v as usize;
            rc_indptr[u] += 1;
            rc_has[u >> 6] |= 1u64 << (u & 63);
        }
    }
    let mut sum = 0usize;
    for deg in rc_indptr.iter_mut().take(n_nodes) {
        let d = *deg;
        *deg = sum;
        sum += d;
    }
    rc_indptr[n_nodes] = sum;
    let mut rc_indices = vec![0u32; nnz_r];
    let mut rc_data = vec![0.0_f64; nnz_r];
    for (j, cone) in r_cones.iter().enumerate() {
        let ju = j as u32;
        for e in cone {
            let u = e.v as usize;
            let pos = rc_indptr[u];
            rc_indptr[u] = pos + 1;
            rc_indices[pos] = ju;
            rc_data[pos] = e.d;
        }
    }
    rc_indptr.copy_within(0..n_nodes, 1);
    rc_indptr[0] = 0;

    Ok(ReverseConeIndex {
        r_cones: if keep_cones { r_cones } else { Vec::new() },
        rc_has,
        rc_indptr,
        rc_indices,
        rc_data,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn join_settled_cone_to_dense_row(
    cone: &[SettledEntry],
    fwd: &CsrGraph,
    rc_has: &[u64],
    rc_indptr: &[usize],
    rc_indices: &[u32],
    rc_data: &[f64],
    b_l: f64,
    b_tot: f64,
    row_out: &mut [f64],
) {
    row_out.fill(f64::INFINITY);
    for e in cone {
        let u = e.v as usize;
        let du = e.d;
        if ((rc_has[u >> 6] >> (u & 63)) & 1) != 0 {
            for q in rc_indptr[u]..rc_indptr[u + 1] {
                let tot = du + rc_data[q];
                if tot <= b_tot + 1e-12 {
                    let slot = &mut row_out[rc_indices[q] as usize];
                    if tot < *slot {
                        *slot = tot;
                    }
                }
            }
        }
        for &edge in fwd.neighbors(e.v) {
            let v = edge.v as usize;
            if ((rc_has[v >> 6] >> (v & 63)) & 1) == 0 {
                continue;
            }
            let duv = du + edge.w;
            if duv <= b_l + 1e-12 || duv > b_tot + 1e-12 {
                continue;
            }
            let rem = b_tot - duv;
            for q in rc_indptr[v]..rc_indptr[v + 1] {
                let dv = rc_data[q];
                if dv <= rem + 1e-12 {
                    let tot = duv + dv;
                    let slot = &mut row_out[rc_indices[q] as usize];
                    if tot < *slot {
                        *slot = tot;
                    }
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn join_settled_cone_to_sparse_row(
    cone: &[SettledEntry],
    fwd: &CsrGraph,
    rc_has: &[u64],
    rc_indptr: &[usize],
    rc_indices: &[u32],
    rc_data: &[f64],
    b_l: f64,
    b_tot: f64,
    epoch: u32,
    best_d: &mut Vec<f64>,
    stamp: &mut Vec<u32>,
    touched: &mut Vec<u32>,
) -> Vec<(u32, f64)> {
    touched.clear();
    for e in cone {
        let u = e.v as usize;
        let du = e.d;
        if ((rc_has[u >> 6] >> (u & 63)) & 1) != 0 {
            for q in rc_indptr[u]..rc_indptr[u + 1] {
                let tot = du + rc_data[q];
                if tot <= b_tot + 1e-12 {
                    record_sparse_hit(rc_indices[q], tot, epoch, best_d, stamp, touched);
                }
            }
        }
        for &edge in fwd.neighbors(e.v) {
            let v = edge.v as usize;
            if ((rc_has[v >> 6] >> (v & 63)) & 1) == 0 {
                continue;
            }
            let duv = du + edge.w;
            if duv <= b_l + 1e-12 || duv > b_tot + 1e-12 {
                continue;
            }
            let rem = b_tot - duv;
            for q in rc_indptr[v]..rc_indptr[v + 1] {
                let dv = rc_data[q];
                if dv <= rem + 1e-12 {
                    record_sparse_hit(rc_indices[q], duv + dv, epoch, best_d, stamp, touched);
                }
            }
        }
    }
    touched.sort_unstable();
    touched.iter().map(|&j| (j, best_d[j as usize])).collect()
}

/// Execute a parallel Theorem-52 sparse bidirectional Hub-Rendezvous OD join on `(fwd, rev)`:
/// expands reverse cones up to `budget - budget / 2` into a transposed CSR + `1 bit/vertex` L1D
/// presence bitset, then streams forward cones up to `budget / 2` directly in thread-local L1
/// cache (or reuses the reverse cones outright when `fwd == rev && sources == targets`).
pub(crate) fn od_rendezvous_sparse_csrs(
    fwd: &CsrGraph,
    rev: &CsrGraph,
    sources: &[u32],
    targets: &[u32],
    budget: f64,
) -> Result<HubRendezvousResult, BpathError> {
    if !budget.is_finite() || budget < 0.0 {
        return Err(BpathError::BadBudget);
    }
    let n = fwd.num_nodes();
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }
    for &t in targets {
        if t >= n {
            return Err(BpathError::BadTarget(t));
        }
    }
    if sources.is_empty() || targets.is_empty() {
        return Ok(HubRendezvousResult {
            rows: Vec::new(),
            cols: Vec::new(),
            vals: Vec::new(),
        });
    }

    let b_l = 0.5 * budget;
    let b_r = budget - b_l;
    let same_cones = core::ptr::eq(fwd, rev) && sources == targets;
    let r_idx = build_reverse_cone_index(rev, targets, b_r, same_cones)?;
    let n_nodes = n as usize;
    let opts_l = Options {
        budget: b_l,
        bound_mode: BoundMode::Inclusive,
        ..Options::default()
    };

    let row_vecs: Vec<Vec<(u32, f64)>> = if same_cones {
        if sources.len() >= 16 && crate::pool::effective_threads() > 1 {
            type SymTls = (Vec<f64>, Vec<u32>, Vec<u32>, u32);
            crate::pool::global_pool().par_map_indexed(sources.len(), 4, &|i, tls: &mut SymTls| {
                tls.3 = tls.3.wrapping_add(1);
                if tls.3 == 0 {
                    tls.1.fill(0);
                    tls.3 = 1;
                }
                let ep = tls.3;
                join_settled_cone_to_sparse_row(
                    &r_idx.r_cones[i],
                    fwd,
                    &r_idx.rc_has,
                    &r_idx.rc_indptr,
                    &r_idx.rc_indices,
                    &r_idx.rc_data,
                    b_l,
                    budget,
                    ep,
                    &mut tls.0,
                    &mut tls.1,
                    &mut tls.2,
                )
            })
        } else {
            let mut best_d = Vec::new();
            let mut stamp = Vec::new();
            let mut touched = Vec::new();
            let mut out = Vec::with_capacity(sources.len());
            for (i, cone) in r_idx.r_cones.iter().enumerate() {
                let ep = (i as u32) + 1;
                out.push(join_settled_cone_to_sparse_row(
                    cone,
                    fwd,
                    &r_idx.rc_has,
                    &r_idx.rc_indptr,
                    &r_idx.rc_indices,
                    &r_idx.rc_data,
                    b_l,
                    budget,
                    ep,
                    &mut best_d,
                    &mut stamp,
                    &mut touched,
                ));
            }
            out
        }
    } else if sources.len() == 1 || crate::pool::effective_threads() <= 1 {
        let mut ws = Workspace::with_capacity(n_nodes);
        let mut sbuf = Vec::new();
        let mut best_d = Vec::new();
        let mut stamp = Vec::new();
        let mut touched = Vec::new();
        let mut out = Vec::with_capacity(sources.len());
        for (i, &s) in sources.iter().enumerate() {
            backend::query_sparse(&mut ws, fwd, &[s], None, &opts_l, &mut sbuf)?;
            let ep = (i as u32) + 1;
            out.push(join_settled_cone_to_sparse_row(
                &sbuf,
                fwd,
                &r_idx.rc_has,
                &r_idx.rc_indptr,
                &r_idx.rc_indices,
                &r_idx.rc_data,
                b_l,
                budget,
                ep,
                &mut best_d,
                &mut stamp,
                &mut touched,
            ));
        }
        out
    } else {
        type StreamTls = Option<(
            Workspace,
            Vec<SettledEntry>,
            Vec<f64>,
            Vec<u32>,
            Vec<u32>,
            u32,
        )>;
        crate::pool::global_pool()
            .par_map_indexed(sources.len(), 2, &|i,
                                                 tls: &mut StreamTls|
             -> Result<
                Vec<(u32, f64)>,
                BpathError,
            > {
                let st = tls.get_or_insert_with(|| {
                    (
                        Workspace::with_capacity(n_nodes),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        Vec::new(),
                        0,
                    )
                });
                backend::query_sparse(&mut st.0, fwd, &[sources[i]], None, &opts_l, &mut st.1)?;
                st.5 = st.5.wrapping_add(1);
                if st.5 == 0 {
                    st.3.fill(0);
                    st.5 = 1;
                }
                let ep = st.5;
                Ok(join_settled_cone_to_sparse_row(
                    &st.1,
                    fwd,
                    &r_idx.rc_has,
                    &r_idx.rc_indptr,
                    &r_idx.rc_indices,
                    &r_idx.rc_data,
                    b_l,
                    budget,
                    ep,
                    &mut st.2,
                    &mut st.3,
                    &mut st.4,
                ))
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?
    };

    let total: usize = row_vecs.iter().map(Vec::len).sum();
    let mut rows = Vec::with_capacity(total);
    let mut cols = Vec::with_capacity(total);
    let mut vals = Vec::with_capacity(total);
    for (i, rv) in row_vecs.into_iter().enumerate() {
        let iu = i as u32;
        for (c, v) in rv {
            rows.push(iu);
            cols.push(c);
            vals.push(v);
        }
    }
    Ok(HubRendezvousResult { rows, cols, vals })
}

/// Zero-COO-allocation dense `sources.len() × targets.len()` Hub-Rendezvous OD join writing
/// directly into caller buffer `d_out` in parallel across [`crate::pool::global_pool`].
pub(crate) fn od_rendezvous_dense_csrs_into(
    fwd: &CsrGraph,
    rev: &CsrGraph,
    sources: &[u32],
    targets: &[u32],
    budget: f64,
    d_out: &mut [f64],
) -> Result<(), BpathError> {
    if !budget.is_finite() || budget < 0.0 {
        return Err(BpathError::BadBudget);
    }
    let ns = sources.len();
    let nt = targets.len();
    let total = ns.checked_mul(nt).ok_or(BpathError::Truncated)?;
    if d_out.len() < total {
        return Err(BpathError::Truncated);
    }
    let n = fwd.num_nodes();
    for &s in sources {
        if s >= n {
            return Err(BpathError::BadSource(s));
        }
    }
    for &t in targets {
        if t >= n {
            return Err(BpathError::BadTarget(t));
        }
    }
    if total == 0 {
        return Ok(());
    }

    let b_l = 0.5 * budget;
    let b_r = budget - b_l;
    let same_cones = core::ptr::eq(fwd, rev) && sources == targets;
    let r_idx = build_reverse_cone_index(rev, targets, b_r, same_cones)?;
    let n_nodes = n as usize;
    let opts_l = Options {
        budget: b_l,
        bound_mode: BoundMode::Inclusive,
        ..Options::default()
    };

    if same_cones {
        if ns >= 8 && crate::pool::effective_threads() > 1 {
            let ptr = DisjointMutPtr(d_out.as_mut_ptr());
            crate::pool::global_pool().par_map_indexed(ns, 2, &|i, _: &mut ()| {
                let row = unsafe { ptr.row_slice(i, nt) };
                join_settled_cone_to_dense_row(
                    &r_idx.r_cones[i],
                    fwd,
                    &r_idx.rc_has,
                    &r_idx.rc_indptr,
                    &r_idx.rc_indices,
                    &r_idx.rc_data,
                    b_l,
                    budget,
                    row,
                );
            });
        } else {
            for (i, cone) in r_idx.r_cones.iter().enumerate() {
                join_settled_cone_to_dense_row(
                    cone,
                    fwd,
                    &r_idx.rc_has,
                    &r_idx.rc_indptr,
                    &r_idx.rc_indices,
                    &r_idx.rc_data,
                    b_l,
                    budget,
                    &mut d_out[i * nt..(i + 1) * nt],
                );
            }
        }
        return Ok(());
    }

    if ns == 1 || crate::pool::effective_threads() <= 1 {
        let mut ws = Workspace::with_capacity(n_nodes);
        let mut sbuf = Vec::new();
        for (i, &s) in sources.iter().enumerate() {
            backend::query_sparse(&mut ws, fwd, &[s], None, &opts_l, &mut sbuf)?;
            join_settled_cone_to_dense_row(
                &sbuf,
                fwd,
                &r_idx.rc_has,
                &r_idx.rc_indptr,
                &r_idx.rc_indices,
                &r_idx.rc_data,
                b_l,
                budget,
                &mut d_out[i * nt..(i + 1) * nt],
            );
        }
    } else {
        let ptr = DisjointMutPtr(d_out.as_mut_ptr());
        type DenseTls = Option<(Workspace, Vec<SettledEntry>)>;
        let res = crate::pool::global_pool().par_map_indexed(ns, 2, &|i,
                                                                      tls: &mut DenseTls|
         -> Result<
            (),
            BpathError,
        > {
            let (ws, sbuf) =
                tls.get_or_insert_with(|| (Workspace::with_capacity(n_nodes), Vec::new()));
            backend::query_sparse(ws, fwd, &[sources[i]], None, &opts_l, sbuf)?;
            let row = unsafe { ptr.row_slice(i, nt) };
            join_settled_cone_to_dense_row(
                sbuf,
                fwd,
                &r_idx.rc_has,
                &r_idx.rc_indptr,
                &r_idx.rc_indices,
                &r_idx.rc_data,
                b_l,
                budget,
                row,
            );
            Ok(())
        });
        for r in res {
            r?;
        }
    }
    Ok(())
}

// ============================================================================
// 4. Scale-Calibrated Tesla Valve & Automatic Radial Tesla Escape Field
// ============================================================================

/// Rescale `potentials[..csr.num_nodes()]` linearly so the mean non-zero per-arc potential delta
/// `|phi[v] - phi[u]|` equals `csr.mean_weight()`, making [`TeslaValveConfig`] (`alpha_linear`,
/// `beta_vortex`) invariant to arbitrary potential units (Unix ms timestamps, `[0, 1]` scores,
/// or Haversine meters).
pub fn calibrate_tesla_potentials(
    csr: &CsrGraph,
    potentials: &[f64],
) -> Result<Vec<f64>, BpathError> {
    let n = csr.num_nodes() as usize;
    if potentials.len() < n {
        return Err(BpathError::Truncated);
    }
    if !potentials[..n].iter().all(|x| x.is_finite()) {
        return Err(BpathError::InvalidSeedPotentials);
    }
    if csr.num_arcs() == 0 {
        return Ok(potentials[..n].to_vec());
    }
    let mut sum_dp = 0.0_f64;
    let mut cnt_dp = 0usize;
    let mut sum_w = 0.0_f64;
    let mut cnt_w = 0usize;
    for u in 0..csr.num_nodes() {
        let pu = potentials[u as usize];
        for e in csr.neighbors(u) {
            if e.w.is_finite() {
                sum_w += e.w;
                cnt_w += 1;
            }
            let dp = (potentials[e.v as usize] - pu).abs();
            if dp > 1e-15 {
                sum_dp += dp;
                cnt_dp += 1;
            }
        }
    }
    let mean_w = if cnt_w > 0 {
        sum_w / (cnt_w as f64)
    } else {
        0.0
    };
    if cnt_dp > 0 && mean_w > 0.0 {
        let scale = mean_w / (sum_dp / (cnt_dp as f64));
        Ok(potentials[..n].iter().map(|&p| p * scale).collect())
    } else {
        Ok(potentials[..n].to_vec())
    }
}

/// Build a scale-calibrated Tesla valvular conduit [`CsrGraph`], returning
/// `(graph, calibrated_potentials, stats)`.
pub fn build_calibrated_tesla_valve_graph(
    csr: &CsrGraph,
    potentials: &[f64],
    cfg: &TeslaValveConfig,
) -> Result<(CsrGraph, Vec<f64>, TeslaValveStats), BpathError> {
    let cal = calibrate_tesla_potentials(csr, potentials)?;
    let (tv_g, stats) = graph_ext::build_tesla_valve_graph(csr, &cal, cfg)?;
    Ok((tv_g, cal, stats))
}

/// Build a passive Tesla-valvular escape graph radiating outward from `core_seeds` (`phi[v] = d(core_seeds -> v)`).
///
/// Outward and equipotential transitions pay zero extra impedance (`w_tv == w0`), whereas inward
/// backflow diving back toward `core_seeds` incurs quadratic vortex baffle drag while staying
/// finite for local obstacle U-jogs.
pub fn build_tesla_escape_graph(
    ws: &mut Workspace,
    csr: &CsrGraph,
    core_seeds: &[u32],
    cfg: &TeslaValveConfig,
) -> Result<(CsrGraph, Vec<f64>, TeslaValveStats), BpathError> {
    if core_seeds.is_empty() {
        return Err(BpathError::NoSeeds);
    }
    let n = csr.num_nodes();
    let nu = n as usize;
    let mut uniq = Vec::with_capacity(core_seeds.len());
    for &p in core_seeds {
        if p >= n {
            return Err(BpathError::BadSource(p));
        }
        uniq.push(p);
    }
    uniq.sort_unstable();
    uniq.dedup();

    let mut phi = vec![f64::INFINITY; nu];
    backend::solve(
        ws,
        csr,
        &uniq,
        None,
        &Options::default(),
        &mut phi,
        None,
        None,
    )?;
    for val in &mut phi {
        if !val.is_finite() {
            *val = 0.0;
        }
    }
    let (tv_g, stats) = graph_ext::build_tesla_valve_graph(csr, &phi, cfg)?;
    Ok((tv_g, phi, stats))
}

/// Route an escape path `start -> goal` across a passive Tesla-valvular escape field radiating
/// outward from `core_seeds`.
pub fn route_tesla_escape(
    ws: &mut Workspace,
    csr: &CsrGraph,
    core_seeds: &[u32],
    start: u32,
    goal: u32,
    cfg: &TeslaValveConfig,
) -> Result<Option<(f64, Vec<u32>)>, BpathError> {
    let (tv_g, _, _) = build_tesla_escape_graph(ws, csr, core_seeds, cfg)?;
    backend::shortest_path(ws, &tv_g, start, goal)
}

// ============================================================================
// 5. Explicit Bi-MitM RCSPP & Callback-Driven Lazy Implicit Bidirectional RCSPP
// ============================================================================

/// Exact resource-constrained shortest path discovered by [`adaptive_mitm_rcspp`].
#[derive(Debug, Clone, PartialEq)]
pub struct RcsppSolution {
    pub cost: f64,
    pub resource: f64,
    pub path: Vec<u32>,
    pub corridor_nodes: usize,
    pub labels_expanded: usize,
}

#[derive(Clone, Copy)]
struct ParetoLabel {
    res: f64,
    cost: f64,
    pred_node: u32,
    pred_hid: u32,
}

#[derive(Clone, Copy)]
struct HeapItem {
    f_est: f64,
    cost: f64,
    res: f64,
    node: u32,
    hid: u32,
}

fn rcspp_heap_push(h: &mut Vec<HeapItem>, it: HeapItem) {
    let mut i = h.len();
    h.push(it);
    while i > 0 {
        let p = (i - 1) >> 1;
        if h[p].f_est <= it.f_est {
            break;
        }
        h[i] = h[p];
        i = p;
    }
    h[i] = it;
}

fn rcspp_heap_pop(h: &mut Vec<HeapItem>) -> Option<HeapItem> {
    if h.is_empty() {
        return None;
    }
    let top = h[0];
    let last = h.pop().unwrap();
    if !h.is_empty() {
        let n = h.len();
        let mut i = 0usize;
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let s = if r < n && h[r].f_est < h[l].f_est {
                r
            } else {
                l
            };
            if last.f_est <= h[s].f_est {
                break;
            }
            h[i] = h[s];
            i = s;
        }
        h[i] = last;
    }
    Some(top)
}

#[inline]
fn pareto_min_cost_under(pv: &[ParetoLabel], max_res: f64) -> Option<usize> {
    if pv.is_empty() || pv[0].res > max_res + 1e-12 {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = pv.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if pv[mid].res <= max_res + 1e-12 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Some(lo - 1)
}

fn pareto_insert(
    pv: &mut Vec<ParetoLabel>,
    res_val: f64,
    cost_val: f64,
    pred_node: u32,
    hid: u32,
) -> bool {
    let mut lo = 0usize;
    let mut hi = pv.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if pv[mid].res <= res_val + 1e-12 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo > 0 && pv[lo - 1].cost <= cost_val + 1e-12 {
        return false;
    }
    let mut end = lo;
    while end < pv.len() && pv[end].cost >= cost_val - 1e-12 {
        end += 1;
    }
    let start = if lo > 0 && (pv[lo - 1].res - res_val).abs() <= 1e-12 {
        lo - 1
    } else {
        lo
    };
    pv.splice(
        start..end,
        [ParetoLabel {
            res: res_val,
            cost: cost_val,
            pred_node,
            pred_hid: hid,
        }],
    );
    true
}

fn corr_dijkstra(
    m_corr: usize,
    off: &[u32],
    nbr: &[u32],
    w_pri: &[f64],
    w_sec: Option<&[f64]>,
    src: usize,
) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let mut d_pri = vec![f64::INFINITY; m_corr];
    let mut d_sec = vec![f64::INFINITY; m_corr];
    let mut pred = vec![NO_NODE; m_corr];
    let mut pq = Vec::new();
    d_pri[src] = 0.0;
    d_sec[src] = 0.0;
    rcspp_heap_push(
        &mut pq,
        HeapItem {
            f_est: 0.0,
            cost: 0.0,
            res: 0.0,
            node: src as u32,
            hid: 0,
        },
    );
    while let Some(top) = rcspp_heap_pop(&mut pq) {
        let u = top.node as usize;
        if top.f_est > d_pri[u] + 1e-13 {
            continue;
        }
        let du_s = d_sec[u];
        for e in (off[u] as usize)..(off[u + 1] as usize) {
            let v = nbr[e] as usize;
            let np = top.f_est + w_pri[e];
            let ns = w_sec.map_or(0.0, |ws| du_s + ws[e]);
            let better = np < d_pri[v] - 1e-12
                || (w_sec.is_some() && (np - d_pri[v]).abs() <= 1e-12 && ns < d_sec[v] - 1e-12);
            if better {
                d_pri[v] = np;
                d_sec[v] = ns;
                pred[v] = u as u32;
                rcspp_heap_push(
                    &mut pq,
                    HeapItem {
                        f_est: np,
                        cost: np,
                        res: ns,
                        node: v as u32,
                        hid: 0,
                    },
                );
            }
        }
    }
    (d_pri, d_sec, pred)
}

fn trace_corr_tree(
    s_loc: usize,
    t_loc: usize,
    pred: &[u32],
    corr_nodes: &[u32],
) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    let mut cur = t_loc;
    let mut steps = 0usize;
    while cur != s_loc {
        if steps > corr_nodes.len() {
            return None;
        }
        out.push(corr_nodes[cur]);
        let p = pred[cur];
        if p == NO_NODE {
            return None;
        }
        cur = p as usize;
        steps += 1;
    }
    out.push(corr_nodes[s_loc]);
    out.reverse();
    Some(out)
}

/// Exact Resource-Constrained Shortest Path (`RCSPP`) via dual sublinear `query_sparse` resource
/// cones, adaptive horizon split `min(2|L| + |R|)`, two-sided resource envelope (`Theorem 47`),
/// and bridge-arc complete Pareto horizon join (`Theorem 52`).
pub fn adaptive_mitm_rcspp(
    ws: &mut Workspace,
    cost_graph: &CsrGraph,
    res_graph: &CsrGraph,
    rev_res_graph: &CsrGraph,
    start: u32,
    goal: u32,
    max_resource: f64,
) -> Result<Option<RcsppSolution>, BpathError> {
    let n = cost_graph.num_nodes();
    if res_graph.num_nodes() != n || rev_res_graph.num_nodes() != n {
        return Err(BpathError::VertexOutOfBounds);
    }
    if start >= n {
        return Err(BpathError::BadSource(start));
    }
    if goal >= n {
        return Err(BpathError::BadTarget(goal));
    }
    if !max_resource.is_finite() || max_resource < 0.0 {
        return Err(BpathError::BadBudget);
    }
    if start == goal {
        return Ok(Some(RcsppSolution {
            cost: 0.0,
            resource: 0.0,
            path: vec![start],
            corridor_nodes: 1,
            labels_expanded: 1,
        }));
    }

    let cone_opts = Options {
        budget: max_resource,
        bound_mode: BoundMode::Inclusive,
        ..Options::default()
    };
    let mut hits_f: Vec<SettledEntry> = Vec::new();
    let mut hits_b: Vec<SettledEntry> = Vec::new();
    backend::query_sparse(ws, res_graph, &[start], None, &cone_opts, &mut hits_f)?;
    backend::query_sparse(ws, rev_res_graph, &[goal], None, &cone_opts, &mut hits_b)?;
    if hits_f.is_empty() || hits_b.is_empty() {
        return Ok(None);
    }
    hits_f.sort_unstable_by_key(|e| e.v);
    hits_b.sort_unstable_by_key(|e| e.v);

    let mut corr_nodes = Vec::new();
    let mut dr_f = Vec::new();
    let mut dr_b = Vec::new();
    let (mut i_f, mut i_b) = (0usize, 0usize);
    while i_f < hits_f.len() && i_b < hits_b.len() {
        match hits_f[i_f].v.cmp(&hits_b[i_b].v) {
            Ordering::Less => i_f += 1,
            Ordering::Greater => i_b += 1,
            Ordering::Equal => {
                if hits_f[i_f].d + hits_b[i_b].d <= max_resource + 1e-12 {
                    corr_nodes.push(hits_f[i_f].v);
                    dr_f.push(hits_f[i_f].d);
                    dr_b.push(hits_b[i_b].d);
                }
                i_f += 1;
                i_b += 1;
            }
        }
    }
    let m_corr = corr_nodes.len();
    if m_corr == 0 {
        return Ok(None);
    }
    let Ok(s_loc) = corr_nodes.binary_search(&start) else {
        return Ok(None);
    };
    let Ok(t_loc) = corr_nodes.binary_search(&goal) else {
        return Ok(None);
    };

    let mut arcs: Vec<(u32, u32, f64, f64)> = Vec::new();
    for (u_loc, &u_glob) in corr_nodes.iter().enumerate() {
        let ru_f = dr_f[u_loc];
        let c_nbrs = cost_graph.neighbors(u_glob);
        let r_nbrs = res_graph.neighbors(u_glob);
        for (idx, ce) in c_nbrs.iter().enumerate() {
            let Ok(v_loc) = corr_nodes.binary_search(&ce.v) else {
                continue;
            };
            let rw = if idx < r_nbrs.len() && r_nbrs[idx].v == ce.v {
                r_nbrs[idx].w
            } else {
                r_nbrs.iter().find(|re| re.v == ce.v).map_or(0.0, |re| re.w)
            };
            if ce.w.is_finite() && rw.is_finite() && ru_f + rw + dr_b[v_loc] <= max_resource + 1e-12
            {
                arcs.push((u_loc as u32, v_loc as u32, ce.w, rw));
            }
        }
    }
    if arcs.is_empty() {
        return Ok(None);
    }

    arcs.sort_unstable_by_key(|a| (a.0, a.1));
    let mut f_off = vec![0u32; m_corr + 1];
    let mut f_v = Vec::with_capacity(arcs.len());
    let mut f_c = Vec::with_capacity(arcs.len());
    let mut f_r = Vec::with_capacity(arcs.len());
    for &(u, v, c, r) in &arcs {
        f_off[u as usize + 1] += 1;
        f_v.push(v);
        f_c.push(c);
        f_r.push(r);
    }
    for i in 0..m_corr {
        f_off[i + 1] += f_off[i];
    }

    arcs.sort_unstable_by_key(|a| (a.1, a.0));
    let mut b_off = vec![0u32; m_corr + 1];
    let mut b_u = Vec::with_capacity(arcs.len());
    let mut b_c = Vec::with_capacity(arcs.len());
    let mut b_r = Vec::with_capacity(arcs.len());
    for &(u, v, c, r) in &arcs {
        b_off[v as usize + 1] += 1;
        b_u.push(u);
        b_c.push(c);
        b_r.push(r);
    }
    for i in 0..m_corr {
        b_off[i + 1] += b_off[i];
    }

    let (dc_f, dsec_c, pred_c) = corr_dijkstra(m_corr, &f_off, &f_v, &f_c, Some(&f_r), s_loc);
    if !dc_f[t_loc].is_finite() {
        return Ok(None);
    }
    if dsec_c[t_loc] <= max_resource + 1e-12
        && let Some(p) = trace_corr_tree(s_loc, t_loc, &pred_c, &corr_nodes)
    {
        return Ok(Some(RcsppSolution {
            cost: dc_f[t_loc],
            resource: dsec_c[t_loc],
            path: p,
            corridor_nodes: m_corr,
            labels_expanded: 0,
        }));
    }

    let (dc_b, _, _) = corr_dijkstra(m_corr, &b_off, &b_u, &b_c, None, t_loc);
    let (dr_tr, dsec_r, pred_r) = corr_dijkstra(m_corr, &f_off, &f_v, &f_r, Some(&f_c), s_loc);
    let mut best_cost = f64::INFINITY;
    let mut best_res = f64::INFINITY;
    let mut ub_path = None;
    if dr_tr[t_loc] <= max_resource + 1e-12 && dsec_r[t_loc].is_finite() {
        ub_path = trace_corr_tree(s_loc, t_loc, &pred_r, &corr_nodes);
        if ub_path.is_some() {
            best_cost = dsec_r[t_loc];
            best_res = dr_tr[t_loc];
        }
    }

    let mut r_mid = 0.5 * max_resource;
    let mut best_sc = usize::MAX;
    for q in [0.30, 0.40, 0.50, 0.60, 0.70] {
        let rm = q * max_resource;
        let cl = dr_f.iter().filter(|&&d| d <= rm + 1e-12).count();
        let cr = dr_b
            .iter()
            .filter(|&&d| d <= (max_resource - rm) + 1e-12)
            .count();
        let sc = 2 * cl + cr;
        if sc < best_sc {
            best_sc = sc;
            r_mid = rm;
        }
    }

    let mut pareto_l: Vec<Vec<ParetoLabel>> = vec![Vec::new(); m_corr];
    let mut hist_l: Vec<Vec<ParetoLabel>> = vec![Vec::new(); m_corr];
    let mut pareto_r: Vec<Vec<ParetoLabel>> = vec![Vec::new(); m_corr];
    let mut hist_r: Vec<Vec<ParetoLabel>> = vec![Vec::new(); m_corr];
    let mut pq_l = Vec::new();
    let mut pq_r = Vec::new();
    let mut expanded = 0usize;
    type WinJoin = (usize, u32, Option<(usize, u32)>);
    let mut win_join: Option<WinJoin> = None;

    pareto_insert(&mut pareto_l[s_loc], 0.0, 0.0, NO_NODE, 0);
    hist_l[s_loc].push(ParetoLabel {
        res: 0.0,
        cost: 0.0,
        pred_node: NO_NODE,
        pred_hid: 0,
    });
    rcspp_heap_push(
        &mut pq_l,
        HeapItem {
            f_est: dc_b[s_loc],
            cost: 0.0,
            res: 0.0,
            node: s_loc as u32,
            hid: 0,
        },
    );

    let mut min_left_res = f64::INFINITY;
    let mut min_left_cost = f64::INFINITY;

    while let Some(cur) = rcspp_heap_pop(&mut pq_l) {
        if cur.f_est >= best_cost - 1e-12 {
            break;
        }
        let u = cur.node as usize;
        if let Some(id) = pareto_min_cost_under(&pareto_l[u], cur.res)
            && pareto_l[u][id].cost < cur.cost - 1e-12
        {
            continue;
        }
        expanded += 1;
        if cur.res < min_left_res {
            min_left_res = cur.res;
        }
        if cur.cost < min_left_cost {
            min_left_cost = cur.cost;
        }
        if u == t_loc && cur.cost < best_cost - 1e-12 {
            best_cost = cur.cost;
            best_res = cur.res;
            win_join = Some((t_loc, cur.hid, None));
            continue;
        }
        for e in (f_off[u] as usize)..(f_off[u + 1] as usize) {
            let v = f_v[e] as usize;
            let nr = cur.res + f_r[e];
            if nr > r_mid + 1e-12 || nr + dr_b[v] > max_resource + 1e-12 {
                continue;
            }
            let nc = cur.cost + f_c[e];
            let nf = nc + dc_b[v];
            if nf >= best_cost - 1e-12 {
                continue;
            }
            let nhid = hist_l[v].len() as u32;
            if pareto_insert(&mut pareto_l[v], nr, nc, u as u32, nhid) {
                hist_l[v].push(ParetoLabel {
                    res: nr,
                    cost: nc,
                    pred_node: u as u32,
                    pred_hid: cur.hid,
                });
                rcspp_heap_push(
                    &mut pq_l,
                    HeapItem {
                        f_est: nf,
                        cost: nc,
                        res: nr,
                        node: v as u32,
                        hid: nhid,
                    },
                );
            }
        }
    }

    let r_rem_cap = max_resource - r_mid;
    pareto_insert(&mut pareto_r[t_loc], 0.0, 0.0, NO_NODE, 0);
    hist_r[t_loc].push(ParetoLabel {
        res: 0.0,
        cost: 0.0,
        pred_node: NO_NODE,
        pred_hid: 0,
    });
    rcspp_heap_push(
        &mut pq_r,
        HeapItem {
            f_est: dc_f[t_loc],
            cost: 0.0,
            res: 0.0,
            node: t_loc as u32,
            hid: 0,
        },
    );

    while let Some(cur) = rcspp_heap_pop(&mut pq_r) {
        if cur.f_est >= best_cost - 1e-12 {
            break;
        }
        let v = cur.node as usize;
        if let Some(id) = pareto_min_cost_under(&pareto_r[v], cur.res)
            && pareto_r[v][id].cost < cur.cost - 1e-12
        {
            continue;
        }
        if cur.res + min_left_res > max_resource + 1e-12
            || cur.cost + min_left_cost >= best_cost - 1e-12
        {
            continue;
        }
        expanded += 1;

        if let Some(li) = pareto_min_cost_under(&pareto_l[v], max_resource - cur.res) {
            let tot_c = pareto_l[v][li].cost + cur.cost;
            if tot_c < best_cost - 1e-12 {
                best_cost = tot_c;
                best_res = pareto_l[v][li].res + cur.res;
                win_join = Some((v, pareto_l[v][li].pred_hid, Some((v, cur.hid))));
            }
        }

        for e in (b_off[v] as usize)..(b_off[v + 1] as usize) {
            let u = b_u[e] as usize;
            let (rw, cw) = (b_r[e], b_c[e]);
            let rem_u = max_resource - cur.res - rw;
            if rem_u >= -1e-12
                && let Some(li) = pareto_min_cost_under(&pareto_l[u], rem_u)
            {
                let tot_c = pareto_l[u][li].cost + cw + cur.cost;
                if tot_c < best_cost - 1e-12 {
                    best_cost = tot_c;
                    best_res = pareto_l[u][li].res + rw + cur.res;
                    win_join = Some((u, pareto_l[u][li].pred_hid, Some((v, cur.hid))));
                }
            }
            let nr = cur.res + rw;
            if nr > r_rem_cap + 1e-12 || nr + dr_f[u] > max_resource + 1e-12 {
                continue;
            }
            let nc = cur.cost + cw;
            let nb = nc + dc_f[u];
            if nb >= best_cost - 1e-12 {
                continue;
            }
            let nrhid = hist_r[u].len() as u32;
            if pareto_insert(&mut pareto_r[u], nr, nc, v as u32, nrhid) {
                hist_r[u].push(ParetoLabel {
                    res: nr,
                    cost: nc,
                    pred_node: v as u32,
                    pred_hid: cur.hid,
                });
                rcspp_heap_push(
                    &mut pq_r,
                    HeapItem {
                        f_est: nb,
                        cost: nc,
                        res: nr,
                        node: u as u32,
                        hid: nrhid,
                    },
                );
            }
        }
    }

    if let Some((ju, lh, r_opt)) = win_join {
        let mut path_l = Vec::new();
        let (mut cu, mut ch) = (ju, lh as usize);
        path_l.push(corr_nodes[cu]);
        while cu != s_loc && ch < hist_l[cu].len() && path_l.len() <= m_corr {
            let lb = hist_l[cu][ch];
            if lb.pred_node == NO_NODE {
                break;
            }
            cu = lb.pred_node as usize;
            ch = lb.pred_hid as usize;
            path_l.push(corr_nodes[cu]);
        }
        path_l.reverse();

        if let Some((jv, rh)) = r_opt {
            let mut path_r = Vec::new();
            let (mut cv, mut crh) = (jv, rh as usize);
            path_r.push(corr_nodes[cv]);
            while cv != t_loc && crh < hist_r[cv].len() && path_r.len() <= m_corr {
                let lb = hist_r[cv][crh];
                if lb.pred_node == NO_NODE {
                    break;
                }
                cv = lb.pred_node as usize;
                crh = lb.pred_hid as usize;
                path_r.push(corr_nodes[cv]);
            }
            let skip = usize::from(path_l.last() == path_r.first());
            path_l.extend_from_slice(&path_r[skip..]);
        }
        return Ok(Some(RcsppSolution {
            cost: best_cost,
            resource: best_res,
            path: path_l,
            corridor_nodes: m_corr,
            labels_expanded: expanded,
        }));
    }

    if let Some(p) = ub_path {
        return Ok(Some(RcsppSolution {
            cost: best_cost,
            resource: best_res,
            path: p,
            corridor_nodes: m_corr,
            labels_expanded: expanded,
        }));
    }
    Ok(None)
}

/// Single-pass dual-attribute NDJSON edge extractor producing two co-indexed [`JsonGraph`]s
/// `(cost_graph, resource_graph)` sharing the exact same vertex IDs and node labels.
pub(crate) fn from_ndjson_dual_edges_impl(
    input: &[u8],
    prevalidated_utf8: bool,
    src_ptr: &str,
    dst_ptr: &str,
    cost_ptr: &str,
    resource_ptr: &str,
    directed: bool,
) -> Result<(JsonGraph, JsonGraph), GraphError> {
    let specs = [
        ColSpec {
            pointer: src_ptr,
            kind: ColKind::RawStr,
        },
        ColSpec {
            pointer: dst_ptr,
            kind: ColKind::RawStr,
        },
        ColSpec {
            pointer: cost_ptr,
            kind: ColKind::F64,
        },
        ColSpec {
            pointer: resource_ptr,
            kind: ColKind::F64,
        },
    ];
    let plan = ProjectionPlan::compile(&specs)?;
    let mut node_names = Vec::new();
    let mut name_to_id = NodeNameIndex::with_capacity(256);
    let mut cost_arcs: Vec<(u32, u32, f64)> = Vec::new();
    let mut res_arcs: Vec<(u32, u32, f64)> = Vec::new();
    let mut scratch = ParserScratch::for_tokens(16 * 1024);
    let mut batch = ColumnBatch::with_capacity(&plan, 2048);
    let mut sbuf = String::with_capacity(32);
    let mut src_lut = Vec::new();
    let mut dst_lut = Vec::new();
    let mut build_err: Option<GraphError> = None;

    let mut on_batch = |b: &ColumnBatch| {
        if build_err.is_some() {
            return;
        }
        src_lut.clear();
        dst_lut.clear();
        let c_col = b.cols.get(2);
        let c_val = b.validity.get(2).map(Vec::as_slice);
        let r_col = b.cols.get(3);
        let r_val = b.validity.get(3).map(Vec::as_slice);
        for row in 0..b.len() {
            let u = match intern_column_cell(
                &b.cols[0],
                &b.validity[0],
                row,
                &mut sbuf,
                &mut src_lut,
                &mut node_names,
                &mut name_to_id,
            ) {
                Ok(Some(id)) => id,
                Ok(None) => continue,
                Err(e) => {
                    build_err = Some(e);
                    return;
                }
            };
            let v = match intern_column_cell(
                &b.cols[1],
                &b.validity[1],
                row,
                &mut sbuf,
                &mut dst_lut,
                &mut node_names,
                &mut name_to_id,
            ) {
                Ok(Some(id)) => id,
                Ok(None) => continue,
                Err(e) => {
                    build_err = Some(e);
                    return;
                }
            };
            let cw = extract_weight(c_col, c_val, row);
            let rw = extract_weight(r_col, r_val, row);
            cost_arcs.push((u, v, cw));
            res_arcs.push((u, v, rw));
        }
    };
    if prevalidated_utf8 {
        let s = unsafe { core::str::from_utf8_unchecked(input) };
        project_ndjson(s, &plan, &mut scratch, &mut batch, &mut on_batch)?;
    } else {
        project_ndjson_bytes(input, &plan, &mut scratch, &mut batch, &mut on_batch)?;
    }
    if let Some(e) = build_err {
        return Err(e);
    }
    let n = node_names.len() as u32;
    let cost_csr = build_csr_from_chunks(n, &[cost_arcs], directed)?;
    let res_csr = build_csr_from_chunks(n, &[res_arcs], directed)?;
    let g_cost = JsonGraph::from_named_csr_internal(
        cost_csr,
        node_names.clone(),
        name_to_id.clone(),
        directed,
    );
    let g_res = JsonGraph::from_named_csr_internal(res_csr, node_names, name_to_id, directed);
    Ok((g_cost, g_res))
}

/// Transition yielded during lazy forward or backward state expansion in [`implicit_bidir_rcspp`].
#[derive(Debug, Clone)]
pub struct ImplicitNeighbor<K> {
    pub state: K,
    /// Non-negative step cost (`>= 0.0`).
    pub edge_cost: f64,
    /// Non-negative additive resource consumed by traversing this transition.
    pub edge_resource: f64,
    /// Bottleneck resource of `state`, gated against `max_peak`.
    pub node_peak: f64,
}

/// Resource, peak, and memory budgets for [`implicit_bidir_rcspp`].
#[derive(Debug, Clone, Copy)]
pub struct ImplicitRcsppOptions {
    /// Bottleneck cap (`node_peak <= max_peak`). Set `f64::INFINITY` if unconstrained.
    pub max_peak: f64,
    /// Additive resource cap (`sum edge_resource <= max_resource`). Set `f64::INFINITY` if unconstrained.
    pub max_resource: f64,
    /// Maximum distinct states interned across both wavefronts.
    pub max_states: usize,
}

impl Default for ImplicitRcsppOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_peak: f64::INFINITY,
            max_resource: f64::INFINITY,
            max_states: 250_000,
        }
    }
}

/// Shortest (or resource-constrained shortest) path discovered by [`implicit_bidir_rcspp`].
#[derive(Debug, Clone)]
pub struct ImplicitRcsppSolution<K> {
    pub cost: f64,
    pub resource: f64,
    pub peak: f64,
    pub path: Vec<K>,
    pub states_interned: usize,
    pub states_expanded: usize,
    pub capped: bool,
}

#[derive(Clone, Copy)]
struct ImplicitHeapItem {
    cost: f64,
    peak: f64,
    res: f64,
    node: u32,
    hid: u32,
}

#[inline]
fn imp_item_less(a: &ImplicitHeapItem, b: &ImplicitHeapItem) -> bool {
    if (a.cost - b.cost).abs() > 1e-12 {
        a.cost < b.cost
    } else if (a.peak - b.peak).abs() > 1e-12 {
        a.peak < b.peak
    } else {
        a.res < b.res
    }
}

fn imp_heap_push(h: &mut Vec<ImplicitHeapItem>, item: ImplicitHeapItem) {
    let mut i = h.len();
    h.push(item);
    while i > 0 {
        let p = (i - 1) >> 1;
        if !imp_item_less(&item, &h[p]) {
            break;
        }
        h[i] = h[p];
        i = p;
    }
    h[i] = item;
}

fn imp_heap_pop(h: &mut Vec<ImplicitHeapItem>) -> Option<ImplicitHeapItem> {
    if h.is_empty() {
        return None;
    }
    let top = h[0];
    let last = h.pop().unwrap();
    if !h.is_empty() {
        let n = h.len();
        let mut i = 0usize;
        loop {
            let l = (i << 1) + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let s = if r < n && imp_item_less(&h[r], &h[l]) {
                r
            } else {
                l
            };
            if !imp_item_less(&h[s], &last) {
                break;
            }
            h[i] = h[s];
            i = s;
        }
        h[i] = last;
    }
    Some(top)
}

struct ImplicitInterner<K> {
    states: Vec<K>,
    hashes: Vec<u64>,
    peaks: Vec<f64>,
    buckets: Vec<u32>,
    mask: usize,
}

impl<K: Eq> ImplicitInterner<K> {
    fn with_capacity(cap_hint: usize) -> Self {
        let cap = cap_hint.clamp(16, 1 << 20).next_power_of_two();
        Self {
            states: Vec::new(),
            hashes: Vec::new(),
            peaks: Vec::new(),
            buckets: vec![NO_NODE; cap],
            mask: cap - 1,
        }
    }

    fn rehash(&mut self) {
        let new_cap = (self.buckets.len() << 1).max(16);
        let new_mask = new_cap - 1;
        let mut nb = vec![NO_NODE; new_cap];
        for (id, &h) in self.hashes.iter().enumerate() {
            let mut slot = (h as usize) & new_mask;
            while nb[slot] != NO_NODE {
                slot = (slot + 1) & new_mask;
            }
            nb[slot] = id as u32;
        }
        self.buckets = nb;
        self.mask = new_mask;
    }

    fn intern(
        &mut self,
        state: K,
        hash: u64,
        peak: f64,
        max_states: usize,
        capped_side: &mut bool,
    ) -> Option<(u32, bool)> {
        let mixed = hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (hash >> 32);
        let mut slot = (mixed as usize) & self.mask;
        loop {
            let entry = self.buckets[slot];
            if entry == NO_NODE {
                break;
            }
            let idx = entry as usize;
            if self.hashes[idx] == mixed && self.states[idx] == state {
                return Some((entry, false));
            }
            slot = (slot + 1) & self.mask;
        }
        if self.states.len() >= max_states {
            *capped_side = true;
            return None;
        }
        if (self.states.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.rehash();
            slot = (mixed as usize) & self.mask;
            while self.buckets[slot] != NO_NODE {
                slot = (slot + 1) & self.mask;
            }
        }
        let id = self.states.len() as u32;
        self.states.push(state);
        self.hashes.push(mixed);
        self.peaks.push(peak);
        self.buckets[slot] = id;
        Some((id, true))
    }
}

/// Callback-driven lazy bidirectional search and resource-constrained shortest-path solver (`RCSPP`)
/// supporting simultaneous bottleneck (`node_peak <= max_peak`) and additive
/// (`sum edge_resource <= max_resource`) budgets without upfront [`CsrGraph`] materialization.
#[allow(clippy::too_many_arguments)]
pub fn implicit_bidir_rcspp<C, K, H, Fwd, Bwd>(
    ctx: &mut C,
    start: K,
    start_peak: f64,
    goal: K,
    goal_peak: f64,
    opts: ImplicitRcsppOptions,
    hash_state: H,
    mut expand_fwd: Fwd,
    mut expand_bwd: Bwd,
) -> Result<Option<ImplicitRcsppSolution<K>>, BpathError>
where
    K: Clone + Eq,
    H: Fn(&K) -> u64,
    Fwd: FnMut(&mut C, &K, &mut Vec<ImplicitNeighbor<K>>),
    Bwd: FnMut(&mut C, &K, &mut Vec<ImplicitNeighbor<K>>),
{
    if opts.max_states == 0
        || opts.max_peak < 0.0
        || opts.max_resource < 0.0
        || opts.max_peak.is_nan()
        || opts.max_resource.is_nan()
    {
        return Err(BpathError::BadBudget);
    }
    if start_peak > opts.max_peak + 1e-12 || goal_peak > opts.max_peak + 1e-12 {
        return Ok(None);
    }
    if start == goal {
        return Ok(Some(ImplicitRcsppSolution {
            cost: 0.0,
            resource: 0.0,
            peak: start_peak.max(goal_peak),
            path: vec![start],
            states_interned: 1,
            states_expanded: 0,
            capped: false,
        }));
    }
    if opts.max_states < 2 {
        return Ok(None);
    }

    let mut interner = ImplicitInterner::with_capacity(opts.max_states.min(4096));
    let mut capped_f = false;
    let mut capped_b = false;
    let h_s = hash_state(&start);
    let h_t = hash_state(&goal);
    let (s_id, _) = interner
        .intern(start, h_s, start_peak, opts.max_states, &mut capped_f)
        .unwrap();
    let (t_id, _) = interner
        .intern(goal, h_t, goal_peak, opts.max_states, &mut capped_b)
        .unwrap();

    let mut nbr_buf: Vec<ImplicitNeighbor<K>> = Vec::new();
    let mut expanded_count = 0usize;

    if !opts.max_resource.is_finite() {
        let mut dist_f = vec![f64::INFINITY, f64::INFINITY];
        let mut res_f = vec![f64::INFINITY, f64::INFINITY];
        let mut pred_f = vec![NO_NODE, NO_NODE];
        let mut settled_f = vec![false, false];

        let mut dist_b = vec![f64::INFINITY, f64::INFINITY];
        let mut res_b = vec![f64::INFINITY, f64::INFINITY];
        let mut pred_b = vec![NO_NODE, NO_NODE];
        let mut settled_b = vec![false, false];

        dist_f[s_id as usize] = 0.0;
        res_f[s_id as usize] = 0.0;
        dist_b[t_id as usize] = 0.0;
        res_b[t_id as usize] = 0.0;

        let mut pq_f = Vec::new();
        let mut pq_b = Vec::new();
        imp_heap_push(
            &mut pq_f,
            ImplicitHeapItem {
                cost: 0.0,
                peak: start_peak,
                res: 0.0,
                node: s_id,
                hid: 0,
            },
        );
        imp_heap_push(
            &mut pq_b,
            ImplicitHeapItem {
                cost: 0.0,
                peak: goal_peak,
                res: 0.0,
                node: t_id,
                hid: 0,
            },
        );

        let mut best_cost = f64::INFINITY;
        let mut best_res = f64::INFINITY;
        let mut meet_node: Option<u32> = None;

        loop {
            if capped_f || capped_b || pq_f.is_empty() || pq_b.is_empty() {
                break;
            }
            if pq_f[0].cost + pq_b[0].cost >= best_cost - 1e-12 {
                break;
            }
            let do_fwd = pq_f.len() <= pq_b.len();
            if do_fwd {
                let cur = imp_heap_pop(&mut pq_f).unwrap();
                let u = cur.node as usize;
                if settled_f[u] {
                    continue;
                }
                settled_f[u] = true;
                expanded_count += 1;

                nbr_buf.clear();
                let u_state = interner.states[u].clone();
                expand_fwd(ctx, &u_state, &mut nbr_buf);

                for nb in nbr_buf.drain(..) {
                    if !nb.edge_cost.is_finite()
                        || nb.edge_cost < 0.0
                        || !nb.edge_resource.is_finite()
                        || nb.edge_resource < 0.0
                        || nb.node_peak > opts.max_peak + 1e-12
                    {
                        continue;
                    }
                    let nc = dist_f[u] + nb.edge_cost;
                    if nc >= best_cost - 1e-12 {
                        continue;
                    }
                    let nr = res_f[u] + nb.edge_resource;
                    let h = hash_state(&nb.state);
                    let npk = nb.node_peak;
                    let Some((v_id, is_new)) =
                        interner.intern(nb.state, h, npk, opts.max_states, &mut capped_f)
                    else {
                        continue;
                    };
                    if is_new {
                        dist_f.push(f64::INFINITY);
                        res_f.push(f64::INFINITY);
                        pred_f.push(NO_NODE);
                        settled_f.push(false);
                        dist_b.push(f64::INFINITY);
                        res_b.push(f64::INFINITY);
                        pred_b.push(NO_NODE);
                        settled_b.push(false);
                    }
                    let v = v_id as usize;
                    let better = nc < dist_f[v] - 1e-12
                        || ((nc - dist_f[v]).abs() <= 1e-12 && nr < res_f[v] - 1e-12);
                    if better {
                        dist_f[v] = nc;
                        res_f[v] = nr;
                        pred_f[v] = u as u32;
                        imp_heap_push(
                            &mut pq_f,
                            ImplicitHeapItem {
                                cost: nc,
                                peak: interner.peaks[v],
                                res: nr,
                                node: v_id,
                                hid: 0,
                            },
                        );
                        if dist_b[v].is_finite() {
                            let tot_c = nc + dist_b[v];
                            let tot_r = nr + res_b[v];
                            if tot_c < best_cost - 1e-12
                                || ((tot_c - best_cost).abs() <= 1e-12 && tot_r < best_res - 1e-12)
                            {
                                best_cost = tot_c;
                                best_res = tot_r;
                                meet_node = Some(v_id);
                            }
                        }
                    }
                }
            } else {
                let cur = imp_heap_pop(&mut pq_b).unwrap();
                let v = cur.node as usize;
                if settled_b[v] {
                    continue;
                }
                settled_b[v] = true;
                expanded_count += 1;

                nbr_buf.clear();
                let v_state = interner.states[v].clone();
                expand_bwd(ctx, &v_state, &mut nbr_buf);

                for nb in nbr_buf.drain(..) {
                    if !nb.edge_cost.is_finite()
                        || nb.edge_cost < 0.0
                        || !nb.edge_resource.is_finite()
                        || nb.edge_resource < 0.0
                        || nb.node_peak > opts.max_peak + 1e-12
                    {
                        continue;
                    }
                    let nc = dist_b[v] + nb.edge_cost;
                    if nc >= best_cost - 1e-12 {
                        continue;
                    }
                    let nr = res_b[v] + nb.edge_resource;
                    let h = hash_state(&nb.state);
                    let npk = nb.node_peak;
                    let Some((u_id, is_new)) =
                        interner.intern(nb.state, h, npk, opts.max_states, &mut capped_b)
                    else {
                        continue;
                    };
                    if is_new {
                        dist_f.push(f64::INFINITY);
                        res_f.push(f64::INFINITY);
                        pred_f.push(NO_NODE);
                        settled_f.push(false);
                        dist_b.push(f64::INFINITY);
                        res_b.push(f64::INFINITY);
                        pred_b.push(NO_NODE);
                        settled_b.push(false);
                    }
                    let u = u_id as usize;
                    let better = nc < dist_b[u] - 1e-12
                        || ((nc - dist_b[u]).abs() <= 1e-12 && nr < res_b[u] - 1e-12);
                    if better {
                        dist_b[u] = nc;
                        res_b[u] = nr;
                        pred_b[u] = v as u32;
                        imp_heap_push(
                            &mut pq_b,
                            ImplicitHeapItem {
                                cost: nc,
                                peak: interner.peaks[u],
                                res: nr,
                                node: u_id,
                                hid: 0,
                            },
                        );
                        if dist_f[u].is_finite() {
                            let tot_c = dist_f[u] + nc;
                            let tot_r = res_f[u] + nr;
                            if tot_c < best_cost - 1e-12
                                || ((tot_c - best_cost).abs() <= 1e-12 && tot_r < best_res - 1e-12)
                            {
                                best_cost = tot_c;
                                best_res = tot_r;
                                meet_node = Some(u_id);
                            }
                        }
                    }
                }
            }
        }

        let Some(mid) = meet_node else {
            return Ok(None);
        };
        let total_interned = interner.states.len();
        let mut path_ids = Vec::new();
        let mut cur = mid;
        while cur != NO_NODE && path_ids.len() <= total_interned {
            path_ids.push(cur);
            if cur == s_id {
                break;
            }
            cur = pred_f[cur as usize];
        }
        path_ids.reverse();
        let mut cur_r = pred_b[mid as usize];
        while cur_r != NO_NODE && path_ids.len() <= total_interned {
            path_ids.push(cur_r);
            if cur_r == t_id {
                break;
            }
            cur_r = pred_b[cur_r as usize];
        }
        let peak = path_ids
            .iter()
            .map(|&id| interner.peaks[id as usize])
            .fold(0.0f64, f64::max);
        let path = path_ids
            .into_iter()
            .map(|id| interner.states[id as usize].clone())
            .collect();
        return Ok(Some(ImplicitRcsppSolution {
            cost: best_cost,
            resource: best_res,
            peak,
            path,
            states_interned: total_interned,
            states_expanded: expanded_count,
            capped: capped_f || capped_b,
        }));
    }

    let mut pareto_f: Vec<Vec<ParetoLabel>> = vec![Vec::new(), Vec::new()];
    let mut hist_f: Vec<Vec<ParetoLabel>> = vec![Vec::new(), Vec::new()];
    let mut pareto_b: Vec<Vec<ParetoLabel>> = vec![Vec::new(), Vec::new()];
    let mut hist_b: Vec<Vec<ParetoLabel>> = vec![Vec::new(), Vec::new()];

    pareto_insert(&mut pareto_f[s_id as usize], 0.0, 0.0, NO_NODE, 0);
    hist_f[s_id as usize].push(ParetoLabel {
        res: 0.0,
        cost: 0.0,
        pred_node: NO_NODE,
        pred_hid: 0,
    });
    pareto_insert(&mut pareto_b[t_id as usize], 0.0, 0.0, NO_NODE, 0);
    hist_b[t_id as usize].push(ParetoLabel {
        res: 0.0,
        cost: 0.0,
        pred_node: NO_NODE,
        pred_hid: 0,
    });

    let mut pq_f = Vec::new();
    let mut pq_b = Vec::new();
    imp_heap_push(
        &mut pq_f,
        ImplicitHeapItem {
            cost: 0.0,
            peak: start_peak,
            res: 0.0,
            node: s_id,
            hid: 0,
        },
    );
    imp_heap_push(
        &mut pq_b,
        ImplicitHeapItem {
            cost: 0.0,
            peak: goal_peak,
            res: 0.0,
            node: t_id,
            hid: 0,
        },
    );

    let mut best_cost = f64::INFINITY;
    let mut best_res = f64::INFINITY;
    let mut best_join: Option<(u32, u32, u32)> = None;

    loop {
        if capped_f || capped_b || pq_f.is_empty() || pq_b.is_empty() {
            break;
        }
        if pq_f[0].cost + pq_b[0].cost >= best_cost - 1e-12 {
            break;
        }
        let do_fwd = pq_f.len() <= pq_b.len();
        if do_fwd {
            let cur = imp_heap_pop(&mut pq_f).unwrap();
            let u = cur.node as usize;
            if let Some(id) = pareto_min_cost_under(&pareto_f[u], cur.res)
                && pareto_f[u][id].cost < cur.cost - 1e-12
            {
                continue;
            }
            expanded_count += 1;

            nbr_buf.clear();
            let u_state = interner.states[u].clone();
            expand_fwd(ctx, &u_state, &mut nbr_buf);

            for nb in nbr_buf.drain(..) {
                if !nb.edge_cost.is_finite()
                    || nb.edge_cost < 0.0
                    || !nb.edge_resource.is_finite()
                    || nb.edge_resource < 0.0
                    || nb.node_peak > opts.max_peak + 1e-12
                {
                    continue;
                }
                let nr = cur.res + nb.edge_resource;
                if nr > opts.max_resource + 1e-12 {
                    continue;
                }
                let nc = cur.cost + nb.edge_cost;
                if nc >= best_cost - 1e-12 {
                    continue;
                }
                let h = hash_state(&nb.state);
                let npk = nb.node_peak;
                let Some((v_id, is_new)) =
                    interner.intern(nb.state, h, npk, opts.max_states, &mut capped_f)
                else {
                    continue;
                };
                if is_new {
                    pareto_f.push(Vec::new());
                    hist_f.push(Vec::new());
                    pareto_b.push(Vec::new());
                    hist_b.push(Vec::new());
                }
                let v = v_id as usize;
                let nhid = hist_f[v].len() as u32;
                if pareto_insert(&mut pareto_f[v], nr, nc, u as u32, nhid) {
                    hist_f[v].push(ParetoLabel {
                        res: nr,
                        cost: nc,
                        pred_node: u as u32,
                        pred_hid: cur.hid,
                    });
                    imp_heap_push(
                        &mut pq_f,
                        ImplicitHeapItem {
                            cost: nc,
                            peak: interner.peaks[v],
                            res: nr,
                            node: v_id,
                            hid: nhid,
                        },
                    );
                    if let Some(bi) = pareto_min_cost_under(&pareto_b[v], opts.max_resource - nr) {
                        let tot_c = nc + pareto_b[v][bi].cost;
                        let tot_r = nr + pareto_b[v][bi].res;
                        if tot_c < best_cost - 1e-12
                            || ((tot_c - best_cost).abs() <= 1e-12 && tot_r < best_res - 1e-12)
                        {
                            best_cost = tot_c;
                            best_res = tot_r;
                            best_join = Some((v_id, nhid, pareto_b[v][bi].pred_hid));
                        }
                    }
                }
            }
        } else {
            let cur = imp_heap_pop(&mut pq_b).unwrap();
            let v = cur.node as usize;
            if let Some(id) = pareto_min_cost_under(&pareto_b[v], cur.res)
                && pareto_b[v][id].cost < cur.cost - 1e-12
            {
                continue;
            }
            expanded_count += 1;

            nbr_buf.clear();
            let v_state = interner.states[v].clone();
            expand_bwd(ctx, &v_state, &mut nbr_buf);

            for nb in nbr_buf.drain(..) {
                if !nb.edge_cost.is_finite()
                    || nb.edge_cost < 0.0
                    || !nb.edge_resource.is_finite()
                    || nb.edge_resource < 0.0
                    || nb.node_peak > opts.max_peak + 1e-12
                {
                    continue;
                }
                let nr = cur.res + nb.edge_resource;
                if nr > opts.max_resource + 1e-12 {
                    continue;
                }
                let nc = cur.cost + nb.edge_cost;
                if nc >= best_cost - 1e-12 {
                    continue;
                }
                let h = hash_state(&nb.state);
                let npk = nb.node_peak;
                let Some((u_id, is_new)) =
                    interner.intern(nb.state, h, npk, opts.max_states, &mut capped_b)
                else {
                    continue;
                };
                if is_new {
                    pareto_f.push(Vec::new());
                    hist_f.push(Vec::new());
                    pareto_b.push(Vec::new());
                    hist_b.push(Vec::new());
                }
                let u = u_id as usize;
                let nhid = hist_b[u].len() as u32;
                if pareto_insert(&mut pareto_b[u], nr, nc, v as u32, nhid) {
                    hist_b[u].push(ParetoLabel {
                        res: nr,
                        cost: nc,
                        pred_node: v as u32,
                        pred_hid: cur.hid,
                    });
                    imp_heap_push(
                        &mut pq_b,
                        ImplicitHeapItem {
                            cost: nc,
                            peak: interner.peaks[u],
                            res: nr,
                            node: u_id,
                            hid: nhid,
                        },
                    );
                    if let Some(fi) = pareto_min_cost_under(&pareto_f[u], opts.max_resource - nr) {
                        let tot_c = pareto_f[u][fi].cost + nc;
                        let tot_r = pareto_f[u][fi].res + nr;
                        if tot_c < best_cost - 1e-12
                            || ((tot_c - best_cost).abs() <= 1e-12 && tot_r < best_res - 1e-12)
                        {
                            best_cost = tot_c;
                            best_res = tot_r;
                            best_join = Some((u_id, pareto_f[u][fi].pred_hid, nhid));
                        }
                    }
                }
            }
        }
    }

    let Some((mid, fh, bh)) = best_join else {
        return Ok(None);
    };
    let total_interned = interner.states.len();
    let mut path_ids = Vec::new();
    let (mut cu, mut ch) = (mid as usize, fh as usize);
    path_ids.push(mid);
    while cu != s_id as usize && ch < hist_f[cu].len() && path_ids.len() <= total_interned {
        let lb = hist_f[cu][ch];
        if lb.pred_node == NO_NODE {
            break;
        }
        cu = lb.pred_node as usize;
        ch = lb.pred_hid as usize;
        path_ids.push(cu as u32);
    }
    path_ids.reverse();

    let (mut cv, mut crh) = (mid as usize, bh as usize);
    while cv != t_id as usize && crh < hist_b[cv].len() && path_ids.len() <= total_interned {
        let lb = hist_b[cv][crh];
        if lb.pred_node == NO_NODE {
            break;
        }
        cv = lb.pred_node as usize;
        crh = lb.pred_hid as usize;
        path_ids.push(cv as u32);
    }

    let peak = path_ids
        .iter()
        .map(|&id| interner.peaks[id as usize])
        .fold(0.0f64, f64::max);
    let path = path_ids
        .into_iter()
        .map(|id| interner.states[id as usize].clone())
        .collect();
    Ok(Some(ImplicitRcsppSolution {
        cost: best_cost,
        resource: best_res,
        peak,
        path,
        states_interned: total_interned,
        states_expanded: expanded_count,
        capped: capped_f || capped_b,
    }))
}
