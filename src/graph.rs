// SPDX-License-Identifier: AGPL-3.0-only

//! Zero-DOM JSON / GeoJSON / Venturi graph engine powered by `bpath-simd` / `bpath`.
//!
//! Enabled by default via `graph-simd` (`bpath-simd` with runtime auto-detection across
//! `AVX-512` -> `AVX2` -> `SSE2`/`NEON` -> `SWAR` and zero third-party dependencies):
//! - `graph-simd` (default): adaptive runtime SIMD auto-detecting `bpath-simd`
//! - `graph` (`--no-default-features --features graph`): portable AVX2-free `bpath`
//!
//! When both features are enabled simultaneously (e.g. `--all-features`), `bpath-simd` is
//! selected automatically.

#[cfg(all(not(feature = "graph-simd"), feature = "graph"))]
pub use bpath as backend;
#[cfg(all(feature = "graph-simd", feature = "graph"))]
use bpath as _;
#[cfg(feature = "graph-simd")]
pub use bpath_simd as backend;

#[cfg(feature = "graph-simd")]
pub use bpath_simd::{Kernel, detected_kernel};

#[path = "graph_breakout.rs"]
mod graph_breakout;
#[path = "graph_ext.rs"]
mod graph_ext;
#[path = "graph_wave2.rs"]
mod graph_wave2;
#[path = "graph_wave3.rs"]
mod graph_wave3;

pub use crate::bpath_prim::{
    Csa64HorizonSieve, EpochSparseMap, OCC3_SLOTS, Occ3Tree, csa64_horizon_sieve,
    csa64_horizon_sieve_batch, csa64_popcnt_words,
};
pub use backend::{
    BiCsrGraph, BoundMode, BpathError, CompactGraph, CompactSettledEntry, CompactWorkspace,
    CsrGraph, Edge, Executor, Landmarks as RawBpathLandmarks, NO_NODE, Options,
    PiecewiseLinearProfile, SettledEntry, SolveResult, TargetStop, TurnRule, TurnTable, Workspace,
    driving_distance_compact, shortest_path_astar, shortest_path_bidirectional,
    shortest_path_compact, shortest_path_time_dependent, shortest_path_with_turns, solve,
    solve_compact, solve_time_dependent, sssp_compact, voronoi_compact,
};
pub use graph_breakout::{
    CapacitatedRoutingResult, FlowDemand, HorizonVPAWS, MicroCDCL, MicroCdclStats,
    fourier_annulus_phase_retrieve, route_capacitated_flows_vpaws,
};
pub use graph_ext::{
    DiodicityResult, FpsResult, Landmarks, TeslaValveConfig, TeslaValveStats, VenturiCutArc,
    VenturiFluxStats, VenturiJoinStats, VenturiStation, VenturiThroatResult, brandes_betweenness,
    build_tesla_valve_graph, fps_waypoints, graph_diodicity, shortest_path_alt,
    shortest_path_bidirectional_alt, tesla_valve_reweight, tesla_valve_turns,
    venturi_bernoulli_weights, venturi_throat_analyze, venturi_throat_join,
};
pub use graph_wave2::{
    HubRendezvousResult, ImplicitNeighbor, ImplicitRcsppOptions, ImplicitRcsppSolution,
    RcsppSolution, SignedJsonGraph, SparseBatchCsr, SpfaWorkspace, adaptive_mitm_rcspp,
    bellman_ford_potentials, build_calibrated_tesla_valve_graph, build_tesla_escape_graph,
    calibrate_tesla_potentials, hub_rendezvous_join, implicit_bidir_rcspp, johnson_reweight,
    route_tesla_escape, solve_batch, solve_batch_compact, sparse_batch_csr,
};
pub use graph_wave3::{
    BalancedPartitionResult, DistrictMode, ElasticDistrictStats, GRAPH6_MAX_VERTICES,
    GraphMotifAudit, KantorovichArena, MultiPortalSolution, Occ3PeelResult, PortalSpec,
    PseudotimePrecision, PseudotimeResult, WassersteinOtResult, audit_motifs_bitparallel,
    balanced_graph_partition, bitmatrix_fnv1a64, elastic_horizon_switch, graph6_decode,
    graph6_encode, kantorovich_gs_potentials, multi_portal_laguerre_solve, occ3_singleton_peel,
    pseudotime_solve, wasserstein1_ot_solve, waypoint_pseudotime_refine,
};

use crate::tesla::ngram::{JsonSig512, build_sig512};
use crate::tesla::store::PackBuilder;
use crate::token_ondemand::{ArrayCursor, TokenOndemand, TokenValue};
use crate::venturi::{
    ColKind, ColSpec, ColumnBatch, ColumnData, PlanError, ProjectionPlan, ProjectorConfig,
    StoreError, VenturiStore, project_ndjson, project_ndjson_bytes, project_ndjson_par,
    project_ndjson_par_bytes,
};
use crate::{JsonParseError, ParserScratch};
use std::cell::RefCell;
use std::fmt;
use std::sync::OnceLock;

#[derive(Default)]
struct TlsGraphBuffers {
    ws: Workspace,
    cws: CompactWorkspace,
    d: Vec<f64>,
    pr: Vec<u32>,
    root: Vec<u32>,
}

std::thread_local! {
    static TLS_BPATH_WS: RefCell<TlsGraphBuffers> = RefCell::new(TlsGraphBuffers::default());
}

/// Name of the active `bpath` backend crate (`"bpath-simd"` or `"bpath"`).
pub const fn backend_name() -> &'static str {
    #[cfg(feature = "graph-simd")]
    {
        "bpath-simd"
    }
    #[cfg(all(not(feature = "graph-simd"), feature = "graph"))]
    {
        "bpath"
    }
}

/// Name of the runtime-detected SIMD kernel (`"avx512"`, `"avx2"`, `"simd128"`, `"swar"`, or
/// `"portable"` when using the non-SIMD `graph` feature).
pub fn detected_kernel_name() -> &'static str {
    #[cfg(feature = "graph-simd")]
    {
        bpath_simd::detected_kernel().as_str()
    }
    #[cfg(all(not(feature = "graph-simd"), feature = "graph"))]
    {
        "portable"
    }
}

/// Borrow the current thread's reusable generation-stamped [`Workspace`].
#[inline]
pub fn with_workspace<R>(f: impl FnOnce(&mut Workspace) -> R) -> R {
    TLS_BPATH_WS.with(|cell| f(&mut cell.borrow_mut().ws))
}

/// Borrow the current thread's reusable 8-byte/arc `f32` [`CompactWorkspace`].
#[inline]
pub fn with_compact_workspace<R>(f: impl FnOnce(&mut CompactWorkspace) -> R) -> R {
    TLS_BPATH_WS.with(|cell| f(&mut cell.borrow_mut().cws))
}

#[inline]
fn with_dense_tls<R>(
    n: usize,
    f: impl FnOnce(&mut Workspace, &mut [f64], &mut [u32], &mut [u32]) -> R,
) -> R {
    TLS_BPATH_WS.with(|cell| {
        let mut g = cell.borrow_mut();
        if g.d.len() < n {
            g.d.resize(n, f64::INFINITY);
        }
        if g.pr.len() < n {
            g.pr.resize(n, NO_NODE);
        }
        if g.root.len() < n {
            g.root.resize(n, NO_NODE);
        }
        let g = &mut *g;
        f(&mut g.ws, &mut g.d[..n], &mut g.pr[..n], &mut g.root[..n])
    })
}

/// Release memory held by the current thread's reusable [`Workspace`] and dense TLS buffers.
pub fn clear_tls_workspace() {
    TLS_BPATH_WS.with(|cell| {
        *cell.borrow_mut() = TlsGraphBuffers::default();
    });
    graph_ext::clear_alt_tls();
}

/// Error type returned by [`JsonGraph`] builders and queries.
#[derive(Debug)]
pub enum GraphError {
    Parse(JsonParseError),
    Bpath(BpathError),
    Store(StoreError),
    Plan(PlanError),
    InvalidSpec(&'static str),
    UnknownNode(String),
    /// Negative-weight cycle detected during SPFA Bellman-Ford potential computation.
    NegativeCycle,
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(e) => write!(f, "JSON parse error: {e}"),
            Self::Bpath(e) => write!(f, "bpath error: {e:?}"),
            Self::Store(e) => write!(f, "Venturi store error: {e}"),
            Self::Plan(e) => write!(f, "projection plan error: {e}"),
            Self::InvalidSpec(s) => f.write_str(s),
            Self::UnknownNode(s) => write!(f, "unknown node: {s}"),
            Self::NegativeCycle => f.write_str("negative-weight cycle detected"),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<JsonParseError> for GraphError {
    fn from(e: JsonParseError) -> Self {
        Self::Parse(e)
    }
}
impl From<BpathError> for GraphError {
    fn from(e: BpathError) -> Self {
        Self::Bpath(e)
    }
}
impl From<StoreError> for GraphError {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}
impl From<PlanError> for GraphError {
    fn from(e: PlanError) -> Self {
        Self::Plan(e)
    }
}

/// Edge-weight metric used when ingesting GeoJSON `LineString` / `MultiLineString` geometries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GeoMetric {
    /// Planar Euclidean distance in input coordinate units (`sqrt(dx^2 + dy^2)`).
    Euclidean,
    /// Great-circle Haversine distance in meters (`f64`).
    #[default]
    HaversineMeters,
    /// Great-circle Haversine distance rounded to exact integer meters (activates `bpath`'s
    /// zero-float `Dial2` integer fast path when edge lengths fit in `u32`).
    HaversineMetersInt,
}

/// 16-way SIMD SwissTable string index (`crate::intern::StringIndex` + 128-bit folded multiply
/// hash) referencing `node_names: &[String]` with zero duplicate `String` clones.
#[derive(Clone, Debug)]
pub(super) struct NodeNameIndex {
    idx: crate::intern::StringIndex,
    seeds: (u64, u64),
}

impl Default for NodeNameIndex {
    #[inline]
    fn default() -> Self {
        Self::with_capacity(64)
    }
}

impl NodeNameIndex {
    #[inline]
    fn with_capacity(expected: usize) -> Self {
        let mut idx = crate::intern::StringIndex::default();
        if expected > 0 {
            idx.reset_with_cap(expected);
        }
        Self {
            idx,
            seeds: crate::intern::process_seeds(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    #[inline(always)]
    fn hash(&self, name: &str) -> u64 {
        crate::intern::hash_bytes_seeded_mode::<false>(name.as_bytes(), self.seeds)
    }

    #[inline]
    fn get(&self, name: &str, names: &[String]) -> Option<u32> {
        let h = self.hash(name);
        self.idx
            .lookup_with(h, name.as_bytes(), |i| unsafe {
                names.get_unchecked(i).as_bytes()
            })
            .map(|i| i as u32)
    }

    #[inline(always)]
    fn intern(&mut self, name: &str, names: &mut Vec<String>) -> Result<u32, GraphError> {
        let h = self.hash(name);
        let next_idx = names.len();
        let (id, existed) = {
            let names_slice = names.as_slice();
            self.idx
                .intern_with(h, name.as_bytes(), next_idx, |i| unsafe {
                    names_slice.get_unchecked(i).as_bytes()
                })
        };
        if !existed {
            let id32 =
                u32::try_from(id).map_err(|_| GraphError::Bpath(BpathError::VertexOutOfBounds))?;
            if id32 == NO_NODE {
                return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
            }
            names.push(name.to_owned());
            return Ok(id32);
        }
        Ok(id as u32)
    }

    #[inline]
    fn insert_unique_known(&mut self, id: u32, name: &str) {
        let h = self.hash(name);
        self.idx.insert(h, id as usize);
    }
}

#[inline(always)]
fn hash_coord_pair(qlon: i64, qlat: i64) -> u64 {
    let mut h = (qlon as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (qlat as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h.wrapping_mul(0x94D0_49BB_1331_11EB)
}

/// Flat open-addressed spatial quantized coordinate table (`1e-6` degree / unit resolution),
/// replacing `std::collections::HashMap<(i64, i64), u32>` with L2-resident `u32` slots.
#[derive(Clone, Debug, Default)]
struct CoordIndex {
    quant: Vec<(i64, i64)>,
    slots: Vec<u32>,
}

impl CoordIndex {
    fn new() -> Self {
        Self {
            quant: Vec::with_capacity(256),
            slots: vec![NO_NODE; 512],
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(512);
        let mask = new_cap - 1;
        let mut new_slots = vec![NO_NODE; new_cap];
        for (i, &(qlon, qlat)) in self.quant.iter().enumerate() {
            let mut pos = (hash_coord_pair(qlon, qlat) as usize) & mask;
            while new_slots[pos] != NO_NODE {
                pos = (pos + 1) & mask;
            }
            new_slots[pos] = i as u32;
        }
        self.slots = new_slots;
    }

    #[inline]
    fn get(&self, key: (i64, i64)) -> Option<u32> {
        if self.quant.is_empty() {
            return None;
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash_coord_pair(key.0, key.1) as usize) & mask;
        loop {
            let id = unsafe { *self.slots.get_unchecked(pos) };
            if id == NO_NODE {
                return None;
            }
            if unsafe { *self.quant.get_unchecked(id as usize) } == key {
                return Some(id);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline(always)]
    fn intern_or_insert(&mut self, key: (i64, i64)) -> Result<(u32, bool), GraphError> {
        if (self.quant.len() + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let mask = self.slots.len() - 1;
        let mut pos = (hash_coord_pair(key.0, key.1) as usize) & mask;
        loop {
            let id = unsafe { *self.slots.get_unchecked(pos) };
            if id == NO_NODE {
                let new_id = u32::try_from(self.quant.len())
                    .map_err(|_| GraphError::Bpath(BpathError::VertexOutOfBounds))?;
                if new_id == NO_NODE {
                    return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
                }
                self.quant.push(key);
                unsafe { *self.slots.get_unchecked_mut(pos) = new_id };
                return Ok((new_id, true));
            }
            if unsafe { *self.quant.get_unchecked(id as usize) } == key {
                return Ok((id, false));
            }
            pos = (pos + 1) & mask;
        }
    }
}

#[derive(Clone, Debug)]
struct ReverseDynamicOverlay {
    offsets: Vec<u32>,
    edges: Vec<Edge>,
    fwd_to_rev: Vec<u32>,
}

#[derive(Clone, Debug)]
struct DynamicOverlay {
    edges: Vec<Edge>,
    open_arcs: usize,
    asymmetric_mutated: bool,
    rev: OnceLock<ReverseDynamicOverlay>,
    pruned_csr: OnceLock<CsrGraph>,
    pruned_bi: OnceLock<BiCsrGraph>,
    pruned_compact: OnceLock<Result<CompactGraph, BpathError>>,
}

impl DynamicOverlay {
    fn from_base(csr: &CsrGraph) -> Self {
        let edges = csr.edges().to_vec();
        let open_arcs = edges.iter().filter(|e| e.w.is_finite()).count();
        Self {
            edges,
            open_arcs,
            asymmetric_mutated: false,
            rev: OnceLock::new(),
            pruned_csr: OnceLock::new(),
            pruned_bi: OnceLock::new(),
            pruned_compact: OnceLock::new(),
        }
    }

    #[inline]
    fn invalidate_pruned(&mut self) {
        self.pruned_csr = OnceLock::new();
        self.pruned_bi = OnceLock::new();
        self.pruned_compact = OnceLock::new();
    }

    #[inline]
    fn mutate_arc_raw(&mut self, arc_id: usize, new_w: f64) -> f64 {
        let old_w = self.edges[arc_id].w;
        if old_w.to_bits() == new_w.to_bits() {
            return old_w;
        }
        if old_w.is_finite() && !new_w.is_finite() {
            self.open_arcs = self.open_arcs.saturating_sub(1);
        } else if !old_w.is_finite() && new_w.is_finite() {
            self.open_arcs += 1;
        }
        self.edges[arc_id].w = new_w;
        if let Some(rev) = self.rev.get_mut() {
            let ri = rev.fwd_to_rev[arc_id] as usize;
            rev.edges[ri].w = new_w;
        }
        self.invalidate_pruned();
        old_w
    }

    fn ensure_rev(&self, n: u32, fwd_offsets: &[u32]) -> &ReverseDynamicOverlay {
        self.rev.get_or_init(|| {
            let nu = n as usize;
            let m = self.edges.len();
            let mut rev_off = vec![0u32; nu + 1];
            for e in &self.edges {
                rev_off[e.v as usize] += 1;
            }
            let mut acc = 0u32;
            for slot in &mut rev_off[..nu] {
                let d = *slot;
                *slot = acc;
                acc += d;
            }
            rev_off[nu] = acc;
            let mut rev_edges = vec![Edge { w: 0.0, v: 0 }; m];
            let mut fwd_to_rev = vec![0u32; m];
            for u in 0..nu {
                let s = fwd_offsets[u] as usize;
                let e = fwd_offsets[u + 1] as usize;
                for (ei, arc) in self.edges[s..e].iter().enumerate() {
                    let fwd_idx = s + ei;
                    let dst = arc.v as usize;
                    let rpos = rev_off[dst] as usize;
                    rev_off[dst] += 1;
                    rev_edges[rpos] = Edge {
                        w: arc.w,
                        v: u as u32,
                    };
                    fwd_to_rev[fwd_idx] = rpos as u32;
                }
            }
            rev_off.copy_within(0..nu, 1);
            rev_off[0] = 0;
            ReverseDynamicOverlay {
                offsets: rev_off,
                edges: rev_edges,
                fwd_to_rev,
            }
        })
    }
}

#[inline]
fn canon_dynamic_weight(w: f64) -> Result<f64, BpathError> {
    if w.is_nan() || w < 0.0 {
        return Err(BpathError::InvalidWeight);
    }
    Ok(if w == 0.0 { 0.0 } else { w })
}

fn build_pruned_csr(n: u32, base_offsets: &[u32], edges: &[Edge]) -> CsrGraph {
    let nu = n as usize;
    let mut off = Vec::with_capacity(nu + 1);
    let mut out_edges = Vec::with_capacity(edges.len());
    off.push(0);
    for u in 0..nu {
        let s = base_offsets[u] as usize;
        let e = base_offsets[u + 1] as usize;
        for &arc in &edges[s..e] {
            if arc.w.is_finite() {
                out_edges.push(arc);
            }
        }
        off.push(out_edges.len() as u32);
    }
    CsrGraph::from_raw_csr(n, off, out_edges).expect("finite non-negative dynamic arcs valid")
}

/// CSR graph projected directly from NDJSON, [`VenturiStore`], or GeoJSON without building an
/// intermediate DOM, supporting `O(1)` in-place dynamic arc weight updates and street closures
/// (`w = f64::INFINITY`) with `0 ns` [`Landmarks`] preservation on weight increases/closures.
#[derive(Clone, Debug)]
pub struct JsonGraph {
    csr: CsrGraph,
    node_names: Vec<String>,
    name_to_id: NodeNameIndex,
    directed: bool,
    coords: Option<Vec<(f64, f64)>>,
    coord_index: Option<CoordIndex>,
    geo_metric: Option<GeoMetric>,
    geo_h_scale: f64,
    lazy_geo_names: OnceLock<(Vec<String>, NodeNameIndex)>,
    bi_csr: OnceLock<BiCsrGraph>,
    compact_csr: OnceLock<Result<CompactGraph, BpathError>>,
    dyn_overlay: Option<DynamicOverlay>,
}

/// `bpath-rs v0.5.0` single-buffer zero-`memset` in-place prefix-sum CSR constructor:
/// eliminates both the auxiliary `head: Vec<u32>` allocation and the `16 * m`-byte zero-fill of
/// `edges`, scattering directly into `Vec::with_capacity(m)` and shifting `offset` in L1/L2.
pub(super) fn build_csr_from_chunks(
    n: u32,
    chunks: &[Vec<(u32, u32, f64)>],
    directed: bool,
) -> Result<CsrGraph, BpathError> {
    if n == 0 {
        return CsrGraph::from_raw_csr(0, vec![0], Vec::new());
    }
    if n == NO_NODE {
        return Err(BpathError::VertexOutOfBounds);
    }
    let nu = n as usize;
    let mut offset = vec![0u32; nu + 1];
    for chunk in chunks {
        for &(u, v, _) in chunk {
            if u >= n || v >= n {
                return Err(BpathError::VertexOutOfBounds);
            }
            let du = unsafe { offset.get_unchecked_mut(u as usize) };
            *du = du.checked_add(1).ok_or(BpathError::VertexOutOfBounds)?;
            if !directed {
                let dv = unsafe { offset.get_unchecked_mut(v as usize) };
                *dv = dv.checked_add(1).ok_or(BpathError::VertexOutOfBounds)?;
            }
        }
    }
    let mut acc = 0u32;
    for slot in &mut offset[..nu] {
        let deg = *slot;
        *slot = acc;
        acc = acc.checked_add(deg).ok_or(BpathError::VertexOutOfBounds)?;
    }
    offset[nu] = acc;

    let mut edges: Vec<Edge> = Vec::with_capacity(acc as usize);
    let edg_ptr = edges.as_mut_ptr();
    let off_ptr = offset.as_mut_ptr();
    // SAFETY: Pass 1 verified `u < n && v < n` for every arc and partitioned `0..acc` into exact
    // disjoint degree ranges; pass 2 writes every slot in `0..acc` exactly once (`Edge: Copy`).
    unsafe {
        if directed {
            for chunk in chunks {
                for &(u, v, w) in chunk {
                    let pu = *off_ptr.add(u as usize);
                    *off_ptr.add(u as usize) = pu + 1;
                    edg_ptr.add(pu as usize).write(Edge { w, v });
                }
            }
        } else {
            for chunk in chunks {
                for &(u, v, w) in chunk {
                    let pu = *off_ptr.add(u as usize);
                    *off_ptr.add(u as usize) = pu + 1;
                    edg_ptr.add(pu as usize).write(Edge { w, v });
                    let pv = *off_ptr.add(v as usize);
                    *off_ptr.add(v as usize) = pv + 1;
                    edg_ptr.add(pv as usize).write(Edge { w, v: u });
                }
            }
        }
        edges.set_len(acc as usize);
    }
    offset.copy_within(0..nu, 1);
    offset[0] = 0;
    CsrGraph::from_raw_csr(n, offset, edges)
}

#[inline]
pub(super) fn is_valid_bit(valid: &[u64], row: usize) -> bool {
    let wi = row >> 6;
    wi < valid.len() && ((valid[wi] >> (row & 63)) & 1) != 0
}

/// Intern a column cell at `row` directly into `(node_names, name_to_id)` without intermediate
/// `String` copying on `DictStr`/`RawStr`/`Bool`, using `dict_lut` for $O(1)$ dictionary code hits.
#[inline]
pub(super) fn intern_column_cell(
    col: &ColumnData,
    valid: &[u64],
    row: usize,
    buf: &mut String,
    dict_lut: &mut Vec<u32>,
    node_names: &mut Vec<String>,
    name_to_id: &mut NodeNameIndex,
) -> Result<Option<u32>, GraphError> {
    if !is_valid_bit(valid, row) {
        return Ok(None);
    }
    match col {
        ColumnData::DictStr { codes, dict, .. } => {
            if dict_lut.len() < dict.len() {
                dict_lut.resize(dict.len(), NO_NODE);
            }
            let code = codes.get_usize(row);
            let cached = dict_lut[code];
            if cached != NO_NODE {
                return Ok(Some(cached));
            }
            let id = name_to_id.intern(&dict[code], node_names)?;
            dict_lut[code] = id;
            Ok(Some(id))
        }
        ColumnData::RawStr { spans, bytes } => {
            let (s, e) = spans[row];
            let raw = &bytes[s as usize..e as usize];
            let stripped = if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
                &raw[1..raw.len() - 1]
            } else {
                raw
            };
            let Ok(label) = core::str::from_utf8(stripped) else {
                return Ok(None);
            };
            Ok(Some(name_to_id.intern(label, node_names)?))
        }
        ColumnData::Bool(words) => {
            let b = ((words[row >> 6] >> (row & 63)) & 1) != 0;
            Ok(Some(
                name_to_id.intern(if b { "true" } else { "false" }, node_names)?,
            ))
        }
        ColumnData::U64(v) => {
            use fmt::Write;
            buf.clear();
            let _ = write!(buf, "{}", v[row]);
            Ok(Some(name_to_id.intern(buf, node_names)?))
        }
        ColumnData::I64(v) => {
            use fmt::Write;
            buf.clear();
            let _ = write!(buf, "{}", v[row]);
            Ok(Some(name_to_id.intern(buf, node_names)?))
        }
        ColumnData::F64(v) => {
            use fmt::Write;
            buf.clear();
            let _ = write!(buf, "{}", v[row]);
            Ok(Some(name_to_id.intern(buf, node_names)?))
        }
    }
}

#[inline]
pub(super) fn extract_weight(col: Option<&ColumnData>, valid: Option<&[u64]>, row: usize) -> f64 {
    let (Some(c), Some(v)) = (col, valid) else {
        return 1.0;
    };
    if !is_valid_bit(v, row) {
        return 1.0;
    }
    match c {
        ColumnData::F64(vals) => vals[row],
        ColumnData::U64(vals) => vals[row] as f64,
        ColumnData::I64(vals) => vals[row] as f64,
        _ => 1.0,
    }
}

#[inline(always)]
fn haversine_meters_with_cos(
    lon1: f64,
    lat1: f64,
    cos_lat1: f64,
    lon2: f64,
    lat2: f64,
    cos_lat2: f64,
) -> f64 {
    const EARTH_R: f64 = 6_371_008.8;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let s1 = (dlat * 0.5).sin();
    let s2 = (dlon * 0.5).sin();
    let a = (s1 * s1 + cos_lat1 * cos_lat2 * s2 * s2).clamp(0.0, 1.0);
    2.0 * EARTH_R * a.sqrt().asin()
}

#[inline]
fn haversine_meters(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    haversine_meters_with_cos(
        lon1,
        lat1,
        lat1.to_radians().cos(),
        lon2,
        lat2,
        lat2.to_radians().cos(),
    )
}

#[inline]
fn geo_exact_distance(a: (f64, f64), b: (f64, f64), metric: GeoMetric) -> f64 {
    match metric {
        GeoMetric::Euclidean => (b.0 - a.0).hypot(b.1 - a.1),
        GeoMetric::HaversineMeters | GeoMetric::HaversineMetersInt => {
            haversine_meters(a.0, a.1, b.0, b.1)
        }
    }
}

#[derive(Clone, Copy)]
struct GeoPt {
    lon: f64,
    lat: f64,
    cos_lat: f64,
}

impl GeoPt {
    #[inline(always)]
    fn new(lon: f64, lat: f64, metric: GeoMetric) -> Self {
        let cos_lat = match metric {
            GeoMetric::Euclidean => 0.0,
            GeoMetric::HaversineMeters | GeoMetric::HaversineMetersInt => lat.to_radians().cos(),
        };
        Self { lon, lat, cos_lat }
    }
}

#[inline(always)]
fn geo_edge_weight_pts(a: GeoPt, b: GeoPt, metric: GeoMetric) -> (f64, f64) {
    let exact = match metric {
        GeoMetric::Euclidean => (b.lon - a.lon).hypot(b.lat - a.lat),
        GeoMetric::HaversineMeters | GeoMetric::HaversineMetersInt => {
            haversine_meters_with_cos(a.lon, a.lat, a.cos_lat, b.lon, b.lat, b.cos_lat)
        }
    };
    let w = match metric {
        GeoMetric::Euclidean | GeoMetric::HaversineMeters => exact,
        GeoMetric::HaversineMetersInt => exact.round().max(0.0),
    };
    (w, exact)
}

struct GeoBuilder {
    coord_to_id: CoordIndex,
    coords: Vec<(f64, f64)>,
    arcs: Vec<(u32, u32, f64)>,
    metric: GeoMetric,
    h_scale: f64,
}

impl GeoBuilder {
    fn new(metric: GeoMetric) -> Self {
        Self {
            coord_to_id: CoordIndex::new(),
            coords: Vec::new(),
            arcs: Vec::new(),
            metric,
            h_scale: 1.0 - 1e-12,
        }
    }

    #[inline]
    fn push_geo_arc(&mut self, u: u32, a: GeoPt, v: u32, b: GeoPt) {
        let (w, exact) = geo_edge_weight_pts(a, b, self.metric);
        if self.metric == GeoMetric::HaversineMetersInt && exact > 0.0 {
            let ratio = (w / exact) * (1.0 - 1e-12);
            if ratio < self.h_scale {
                self.h_scale = ratio;
            }
        }
        crate::bpath_prim::fast_push(&mut self.arcs, (u, v, w));
    }

    #[inline]
    fn intern_coord(&mut self, lon: f64, lat: f64) -> Result<u32, GraphError> {
        if !lon.is_finite() || !lat.is_finite() {
            return Err(GraphError::Bpath(BpathError::InvalidWeight));
        }
        let key = ((lon * 1e6).round() as i64, (lat * 1e6).round() as i64);
        let (id, is_new) = self.coord_to_id.intern_or_insert(key)?;
        if is_new {
            self.coords.push((lon, lat));
        }
        Ok(id)
    }

    fn ingest_linestring_coords(
        &mut self,
        arr: &mut ArrayCursor<'_, '_, '_>,
    ) -> Result<(), GraphError> {
        let metric = self.metric;
        let mut prev: Option<(u32, GeoPt)> = None;
        let mut err: Option<GraphError> = None;
        arr.for_each_f64_pair(|lon, lat| {
            if err.is_some() {
                return;
            }
            match self.intern_coord(lon, lat) {
                Ok(id) => {
                    let pt = GeoPt::new(lon, lat, metric);
                    if let Some((pu, pc)) = prev
                        && pu != id
                    {
                        self.push_geo_arc(pu, pc, id, pt);
                    }
                    prev = Some((id, pt));
                }
                Err(e) => err = Some(e),
            }
        })?;
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    fn ingest_geometry(
        &mut self,
        val: TokenValue<'_, '_, '_>,
        kbuf: &mut Vec<u8>,
        vbuf: &mut Vec<u8>,
    ) -> Result<(), GraphError> {
        if val.peek_byte()? != b'{' {
            val.skip();
            return Ok(());
        }
        let mut obj = val.object()?;
        let mut geom_type: u8 = 0; // 1 = LineString, 2 = MultiLineString
        while let Some((k, v)) = obj.next_field_in(kbuf)? {
            match k {
                "type" => {
                    if let Some(s) = v.as_str_in(vbuf)? {
                        geom_type = match s {
                            "LineString" => 1,
                            "MultiLineString" => 2,
                            _ => 0,
                        };
                    }
                }
                "coordinates" => {
                    if v.peek_byte()? == b'[' {
                        let mut outer = v.array()?;
                        if geom_type == 2 {
                            while let Some(sub) = outer.next_value()? {
                                if sub.peek_byte()? == b'[' {
                                    let mut line_arr = sub.array()?;
                                    self.ingest_linestring_coords(&mut line_arr)?;
                                } else {
                                    sub.skip();
                                }
                            }
                        } else if geom_type == 1 {
                            self.ingest_linestring_coords(&mut outer)?;
                        } else {
                            // "coordinates" appeared before "type": inspect nesting depth of
                            // the first element, drop it, then stream the remaining elements.
                            enum FirstKind {
                                Empty,
                                MultiLine,
                                LineFirst(u32, GeoPt),
                            }
                            let metric = self.metric;
                            let first_kind = {
                                if let Some(elem) = outer.next_value()? {
                                    if elem.peek_byte()? == b'[' {
                                        let mut sub = elem.array()?;
                                        enum SubHead {
                                            Empty,
                                            Multi(f64, f64),
                                            Lon(f64),
                                        }
                                        let sub_head = {
                                            if let Some(first) = sub.next_value()? {
                                                if first.peek_byte()? == b'[' {
                                                    let mut p = first.array()?;
                                                    match (p.next_f64()?, p.next_f64()?) {
                                                        (Some(a), Some(b)) => SubHead::Multi(a, b),
                                                        _ => SubHead::Empty,
                                                    }
                                                } else {
                                                    let lon0 = first.as_f64()?.ok_or(
                                                        GraphError::InvalidSpec(
                                                            "GeoJSON coordinate pair missing longitude",
                                                        ),
                                                    )?;
                                                    SubHead::Lon(lon0)
                                                }
                                            } else {
                                                SubHead::Empty
                                            }
                                        };
                                        match sub_head {
                                            SubHead::Empty => FirstKind::Empty,
                                            SubHead::Multi(lon0, lat0) => {
                                                let id0 = self.intern_coord(lon0, lat0)?;
                                                let mut prev =
                                                    (id0, GeoPt::new(lon0, lat0, metric));
                                                let mut err: Option<GraphError> = None;
                                                sub.for_each_f64_pair(|lon, lat| {
                                                    if err.is_some() {
                                                        return;
                                                    }
                                                    match self.intern_coord(lon, lat) {
                                                        Ok(id) => {
                                                            let pt = GeoPt::new(lon, lat, metric);
                                                            if prev.0 != id {
                                                                self.push_geo_arc(
                                                                    prev.0, prev.1, id, pt,
                                                                );
                                                            }
                                                            prev = (id, pt);
                                                        }
                                                        Err(e) => err = Some(e),
                                                    }
                                                })?;
                                                if let Some(e) = err {
                                                    return Err(e);
                                                }
                                                FirstKind::MultiLine
                                            }
                                            SubHead::Lon(lon0) => {
                                                let lat0 = sub.next_f64()?.ok_or(
                                                    GraphError::InvalidSpec(
                                                        "GeoJSON coordinate pair missing latitude",
                                                    ),
                                                )?;
                                                let id0 = self.intern_coord(lon0, lat0)?;
                                                FirstKind::LineFirst(
                                                    id0,
                                                    GeoPt::new(lon0, lat0, metric),
                                                )
                                            }
                                        }
                                    } else {
                                        elem.skip();
                                        FirstKind::Empty
                                    }
                                } else {
                                    FirstKind::Empty
                                }
                            };
                            match first_kind {
                                FirstKind::Empty => {}
                                FirstKind::MultiLine => {
                                    while let Some(next_line) = outer.next_value()? {
                                        if next_line.peek_byte()? == b'[' {
                                            let mut la = next_line.array()?;
                                            self.ingest_linestring_coords(&mut la)?;
                                        } else {
                                            next_line.skip();
                                        }
                                    }
                                }
                                FirstKind::LineFirst(id0, c0) => {
                                    let mut prev = (id0, c0);
                                    let mut err: Option<GraphError> = None;
                                    outer.for_each_f64_pair(|lon, lat| {
                                        if err.is_some() {
                                            return;
                                        }
                                        match self.intern_coord(lon, lat) {
                                            Ok(id) => {
                                                let pt = GeoPt::new(lon, lat, metric);
                                                if prev.0 != id {
                                                    self.push_geo_arc(prev.0, prev.1, id, pt);
                                                }
                                                prev = (id, pt);
                                            }
                                            Err(e) => err = Some(e),
                                        }
                                    })?;
                                    if let Some(e) = err {
                                        return Err(e);
                                    }
                                }
                            }
                        }
                    } else {
                        v.skip();
                    }
                }
                _ => v.skip(),
            }
        }
        Ok(())
    }

    fn ingest_feature_or_doc(
        &mut self,
        val: TokenValue<'_, '_, '_>,
        kbuf: &mut Vec<u8>,
        vbuf: &mut Vec<u8>,
    ) -> Result<(), GraphError> {
        if val.peek_byte()? != b'{' {
            val.skip();
            return Ok(());
        }
        let mut obj = val.object()?;
        let mut top_type = 0u8;
        while let Some((k, v)) = obj.next_field_in(kbuf)? {
            match k {
                "type" => {
                    if let Some(s) = v.as_str_in(vbuf)? {
                        top_type = match s {
                            "FeatureCollection" => 1,
                            "Feature" => 2,
                            "LineString" => 3,
                            "MultiLineString" => 4,
                            _ => 0,
                        };
                    }
                }
                "features" => {
                    if v.peek_byte()? == b'[' {
                        let mut arr = v.array()?;
                        while let Some(feat) = arr.next_value()? {
                            self.ingest_feature_or_doc(feat, kbuf, vbuf)?;
                        }
                    } else {
                        v.skip();
                    }
                }
                "geometry" => {
                    self.ingest_geometry(v, kbuf, vbuf)?;
                }
                "coordinates" => {
                    if v.peek_byte()? == b'[' {
                        let mut outer = v.array()?;
                        if top_type == 4 {
                            while let Some(sub) = outer.next_value()? {
                                if sub.peek_byte()? == b'[' {
                                    let mut la = sub.array()?;
                                    self.ingest_linestring_coords(&mut la)?;
                                } else {
                                    sub.skip();
                                }
                            }
                        } else {
                            self.ingest_linestring_coords(&mut outer)?;
                        }
                    } else {
                        v.skip();
                    }
                }
                _ => v.skip(),
            }
        }
        Ok(())
    }

    fn finish(self, directed: bool) -> Result<JsonGraph, GraphError> {
        let n = self.coords.len() as u32;
        let csr = build_csr_from_chunks(n, &[self.arcs], directed)?;
        Ok(JsonGraph {
            csr,
            node_names: Vec::new(),
            name_to_id: NodeNameIndex::with_capacity(0),
            directed,
            coords: Some(self.coords),
            coord_index: Some(self.coord_to_id),
            geo_metric: Some(self.metric),
            geo_h_scale: self.h_scale.max(0.0),
            lazy_geo_names: OnceLock::new(),
            bi_csr: OnceLock::new(),
            compact_csr: OnceLock::new(),
            dyn_overlay: None,
        })
    }
}

impl JsonGraph {
    pub(super) fn from_named_csr_internal(
        csr: CsrGraph,
        node_names: Vec<String>,
        name_to_id: NodeNameIndex,
        directed: bool,
    ) -> Self {
        Self {
            csr,
            node_names,
            name_to_id,
            directed,
            coords: None,
            coord_index: None,
            geo_metric: None,
            geo_h_scale: 0.0,
            lazy_geo_names: OnceLock::new(),
            bi_csr: OnceLock::new(),
            compact_csr: OnceLock::new(),
            dyn_overlay: None,
        }
    }

    #[inline]
    fn active_csr(&self) -> &CsrGraph {
        match &self.dyn_overlay {
            None => &self.csr,
            Some(ov) => ov.pruned_csr.get_or_init(|| {
                build_pruned_csr(self.csr.num_nodes(), self.csr.offsets(), &ov.edges)
            }),
        }
    }

    #[inline]
    fn is_effectively_symmetric(&self) -> bool {
        !self.directed
            && self
                .dyn_overlay
                .as_ref()
                .is_none_or(|ov| !ov.asymmetric_mutated)
    }

    fn ensure_geo_names(&self) -> Option<&(Vec<String>, NodeNameIndex)> {
        let coords = self.coords.as_ref()?;
        Some(self.lazy_geo_names.get_or_init(|| {
            let mut names = Vec::with_capacity(coords.len());
            let mut map = NodeNameIndex::with_capacity(coords.len());
            for (i, &(lon, lat)) in coords.iter().enumerate() {
                let label = format!("{lon:.6},{lat:.6}");
                map.insert_unique_known(i as u32, &label);
                names.push(label);
            }
            (names, map)
        }))
    }

    /// Wrap a pre-built [`CsrGraph`] directly with numeric string node labels (`"0"`, `"1"`, ...).
    pub fn from_csr(csr: CsrGraph, directed: bool) -> Self {
        let n = csr.num_nodes() as usize;
        let mut node_names = Vec::with_capacity(n);
        let mut name_to_id = NodeNameIndex::with_capacity(n);
        for i in 0..n {
            let s = i.to_string();
            name_to_id.insert_unique_known(i as u32, &s);
            node_names.push(s);
        }
        Self::from_named_csr_internal(csr, node_names, name_to_id, directed)
    }

    /// Build a [`JsonGraph`] directly from an NDJSON edge list using Venturi's zero-DOM
    /// columnar projector (no DOM or intermediate `Value` allocation).
    ///
    /// Both string endpoints (`{"src":"A","dst":"B","w":1.5}`) and integer endpoints
    /// (`{"src":10,"dst":20,"w":1.5}`) are supported seamlessly. When `weight_ptr` is `None`
    /// or a row omits the weight field, unit weight `1.0` is used.
    pub fn from_ndjson_edges(
        input: &str,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_edges_impl(
            input.as_bytes(),
            true,
            src_ptr,
            dst_ptr,
            weight_ptr,
            directed,
        )
    }

    /// Single-pass UTF-8-validated `&[u8]` variant of [`JsonGraph::from_ndjson_edges`].
    pub fn from_ndjson_edges_bytes(
        bytes: &[u8],
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_edges_impl(bytes, false, src_ptr, dst_ptr, weight_ptr, directed)
    }

    fn from_ndjson_edges_impl(
        input: &[u8],
        prevalidated_utf8: bool,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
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

        if input.len() >= 256 * 1024 && crate::pool::effective_threads() > 1 {
            type NamedChunk = Result<(Vec<String>, Vec<(u32, u32, f64)>), GraphError>;
            let extract_batch = |b: &ColumnBatch| -> NamedChunk {
                let mut l_names = Vec::with_capacity(128);
                let mut l_idx = NodeNameIndex::with_capacity(256);
                let mut l_arcs = Vec::with_capacity(b.len());
                let mut sbuf = String::with_capacity(32);
                let mut src_lut = Vec::new();
                let mut dst_lut = Vec::new();
                let w_col = b.cols.get(2);
                let w_val = b.validity.get(2).map(Vec::as_slice);
                for row in 0..b.len() {
                    let Some(u) = intern_column_cell(
                        &b.cols[0],
                        &b.validity[0],
                        row,
                        &mut sbuf,
                        &mut src_lut,
                        &mut l_names,
                        &mut l_idx,
                    )?
                    else {
                        continue;
                    };
                    let Some(v) = intern_column_cell(
                        &b.cols[1],
                        &b.validity[1],
                        row,
                        &mut sbuf,
                        &mut dst_lut,
                        &mut l_names,
                        &mut l_idx,
                    )?
                    else {
                        continue;
                    };
                    l_arcs.push((u, v, extract_weight(w_col, w_val, row)));
                }
                Ok((l_names, l_arcs))
            };
            let chunks = if prevalidated_utf8 {
                let s = unsafe { core::str::from_utf8_unchecked(input) };
                project_ndjson_par(s, &plan, &ProjectorConfig::default(), extract_batch)?
            } else {
                project_ndjson_par_bytes(input, &plan, &ProjectorConfig::default(), extract_batch)?
            };
            let mut chunk_vecs = Vec::with_capacity(chunks.len());
            let mut remap = Vec::new();
            for chunk_res in chunks {
                let (l_names, mut l_arcs) = chunk_res?;
                if l_arcs.is_empty() {
                    continue;
                }
                remap.clear();
                remap.reserve(l_names.len());
                for name in &l_names {
                    remap.push(name_to_id.intern(name, &mut node_names)?);
                }
                for arc in &mut l_arcs {
                    arc.0 = unsafe { *remap.get_unchecked(arc.0 as usize) };
                    arc.1 = unsafe { *remap.get_unchecked(arc.1 as usize) };
                }
                chunk_vecs.push(l_arcs);
            }
            let n = node_names.len() as u32;
            let csr = build_csr_from_chunks(n, &chunk_vecs, directed)?;
            return Ok(Self::from_named_csr_internal(
                csr, node_names, name_to_id, directed,
            ));
        }

        let mut scratch = ParserScratch::for_tokens(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan, 4096);
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut sbuf = String::with_capacity(32);
        let mut src_lut: Vec<u32> = Vec::new();
        let mut dst_lut: Vec<u32> = Vec::new();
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
                crate::bpath_prim::fast_push(&mut arcs, (u, v, extract_weight(w_col, w_val, row)));
            }
        };
        if prevalidated_utf8 {
            // SAFETY: caller passed `&str`.
            let s = unsafe { core::str::from_utf8_unchecked(input) };
            project_ndjson(s, &plan, &mut scratch, &mut batch, &mut on_batch)?;
        } else {
            project_ndjson_bytes(input, &plan, &mut scratch, &mut batch, &mut on_batch)?;
        }
        if let Some(e) = build_err {
            return Err(e);
        }
        let n = node_names.len() as u32;
        let csr = build_csr_from_chunks(n, &[arcs], directed)?;
        Ok(Self::from_named_csr_internal(
            csr, node_names, name_to_id, directed,
        ))
    }

    /// Ultra-fast parallel zero-hash constructor for dense integer-ID NDJSON edge lists
    /// (`{"u":0,"v":1,"w":5}`). Uses Venturi's multi-core `project_ndjson_par` on inputs
    /// `>= 256 KiB` and writes directly into [`CsrGraph`] without string interning.
    pub fn from_ndjson_u32_edges(
        input: &str,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_u32_edges_impl(
            input.as_bytes(),
            true,
            src_ptr,
            dst_ptr,
            weight_ptr,
            directed,
        )
    }

    /// Single-pass UTF-8-validated `&[u8]` variant of [`JsonGraph::from_ndjson_u32_edges`].
    pub fn from_ndjson_u32_edges_bytes(
        bytes: &[u8],
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_ndjson_u32_edges_impl(bytes, false, src_ptr, dst_ptr, weight_ptr, directed)
    }

    fn from_ndjson_u32_edges_impl(
        input: &[u8],
        prevalidated_utf8: bool,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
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

        let mut chunk_vecs: Vec<Vec<(u32, u32, f64)>> = Vec::new();
        let mut max_node: Option<u32> = None;
        if input.len() >= 256 * 1024 && crate::pool::effective_threads() > 1 {
            let chunks = if prevalidated_utf8 {
                // SAFETY: caller passed `&str`.
                let s = unsafe { core::str::from_utf8_unchecked(input) };
                project_ndjson_par(s, &plan, &ProjectorConfig::default(), extract_batch)?
            } else {
                project_ndjson_par_bytes(input, &plan, &ProjectorConfig::default(), extract_batch)?
            };
            chunk_vecs.reserve(chunks.len());
            for r in chunks {
                let (part, hi) = r?;
                if let Some(h) = hi {
                    max_node = Some(max_node.map_or(h, |m| m.max(h)));
                }
                if !part.is_empty() {
                    chunk_vecs.push(part);
                }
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
                        if !part.is_empty() {
                            chunk_vecs.push(part);
                        }
                    }
                    Err(e) => err = Some(e),
                }
            };
            if prevalidated_utf8 {
                // SAFETY: caller passed `&str`.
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
        let csr = build_csr_from_chunks(n, &chunk_vecs, directed)?;
        Ok(Self::from_named_csr_internal(
            csr,
            Vec::new(),
            NodeNameIndex::with_capacity(0),
            directed,
        ))
    }

    /// Build a [`JsonGraph`] directly from a shredded [`VenturiStore`], reading ONLY the
    /// `src_ptr`, `dst_ptr`, and optional `weight_ptr` columns from `.tvs` stripes (plus
    /// `hot_tail`) while skipping all untouched columns in the store.
    pub fn from_venturi_store(
        store: &VenturiStore,
        src_ptr: &str,
        dst_ptr: &str,
        weight_ptr: Option<&str>,
        directed: bool,
    ) -> Result<Self, GraphError> {
        let mut specs = vec![(src_ptr, ColKind::RawStr), (dst_ptr, ColKind::RawStr)];
        if let Some(wp) = weight_ptr {
            specs.push((wp, ColKind::F64));
        }
        let mut node_names = Vec::new();
        let mut name_to_id = NodeNameIndex::with_capacity(256);
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut sbuf = String::with_capacity(32);
        let mut src_lut: Vec<u32> = Vec::new();
        let mut dst_lut: Vec<u32> = Vec::new();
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
                crate::bpath_prim::fast_push(&mut arcs, (u, v, extract_weight(w_col, w_val, row)));
            }
            Ok(())
        })?;
        if let Some(e) = build_err {
            return Err(e);
        }
        let n = node_names.len() as u32;
        let csr = build_csr_from_chunks(n, &[arcs], directed)?;
        Ok(Self::from_named_csr_internal(
            csr, node_names, name_to_id, directed,
        ))
    }

    /// Build two co-indexed [`JsonGraph`]s `(cost_graph, resource_graph)` in a single pass over
    /// an NDJSON edge stream (`{"src":"A","dst":"B","cost":1.5,"latency":12.0}`), sharing identical
    /// dense `u32` vertex IDs for [`JsonGraph::shortest_path_rcspp`].
    pub fn from_ndjson_dual_edges(
        input: &str,
        src_ptr: &str,
        dst_ptr: &str,
        cost_ptr: &str,
        resource_ptr: &str,
        directed: bool,
    ) -> Result<(Self, Self), GraphError> {
        graph_wave2::from_ndjson_dual_edges_impl(
            input.as_bytes(),
            true,
            src_ptr,
            dst_ptr,
            cost_ptr,
            resource_ptr,
            directed,
        )
    }

    /// Single-pass UTF-8-validated `&[u8]` variant of [`JsonGraph::from_ndjson_dual_edges`].
    pub fn from_ndjson_dual_edges_bytes(
        bytes: &[u8],
        src_ptr: &str,
        dst_ptr: &str,
        cost_ptr: &str,
        resource_ptr: &str,
        directed: bool,
    ) -> Result<(Self, Self), GraphError> {
        graph_wave2::from_ndjson_dual_edges_impl(
            bytes,
            false,
            src_ptr,
            dst_ptr,
            cost_ptr,
            resource_ptr,
            directed,
        )
    }

    /// Build a spatial routing graph directly from GeoJSON (`FeatureCollection`, `Feature`,
    /// `LineString`, `MultiLineString`, or newline-delimited GeoJSON features) using
    /// [`TokenOndemand`] + [`ArrayCursor::for_each_f64_pair`] (zero-DOM).
    ///
    /// Vertices are deduplicated at `1e-6` degree (~11 cm) resolution.
    pub fn from_geojson_linestrings(
        input: &str,
        metric: GeoMetric,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_geojson_linestrings_impl(input.as_bytes(), true, metric, directed)
    }

    /// Single-pass UTF-8-validated `&[u8]` variant of [`JsonGraph::from_geojson_linestrings`].
    pub fn from_geojson_linestrings_bytes(
        bytes: &[u8],
        metric: GeoMetric,
        directed: bool,
    ) -> Result<Self, GraphError> {
        Self::from_geojson_linestrings_impl(bytes, false, metric, directed)
    }

    fn from_geojson_linestrings_impl(
        input: &[u8],
        prevalidated_utf8: bool,
        metric: GeoMetric,
        directed: bool,
    ) -> Result<Self, GraphError> {
        let mut builder = GeoBuilder::new(metric);
        let mut kbuf = Vec::with_capacity(64);
        let mut vbuf = Vec::with_capacity(64);
        let trimmed = input.trim_ascii();
        if trimmed.is_empty() {
            return builder.finish(directed);
        }
        let mut scratch = ParserScratch::for_tokens(trimmed.len().min(64 * 1024));
        let mut ingest_one = |b: &mut GeoBuilder, raw: &[u8]| -> Result<(), GraphError> {
            let mut inner_err: Option<GraphError> = None;
            let mut cb = |doc: &mut TokenOndemand<'_, '_>| -> Result<(), JsonParseError> {
                let root = doc.root()?;
                if let Err(e) = b.ingest_feature_or_doc(root, &mut kbuf, &mut vbuf) {
                    inner_err = Some(e);
                }
                Ok(())
            };
            if prevalidated_utf8 {
                // SAFETY: caller passed `&str`.
                let text = unsafe { core::str::from_utf8_unchecked(raw) };
                TokenOndemand::with_scratch(text, &mut scratch, &mut cb)?;
            } else {
                TokenOndemand::with_bytes_scratch(raw, &mut scratch, &mut cb)?;
            }
            if let Some(e) = inner_err {
                return Err(e);
            }
            Ok(())
        };

        if let Some(first_nl) = crate::byte_scan::memchr_newline(trimmed)
            && !trimmed[first_nl + 1..].trim_ascii().is_empty()
        {
            if ingest_one(&mut builder, trimmed).is_err() {
                builder = GeoBuilder::new(metric);
                let mut pos = 0usize;
                while pos < trimmed.len() {
                    let nl = crate::byte_scan::memchr_newline(&trimmed[pos..])
                        .map_or(trimmed.len(), |r| pos + r);
                    let line = trimmed[pos..nl].trim_ascii();
                    if !line.is_empty() {
                        ingest_one(&mut builder, line)?;
                    }
                    pos = nl + 1;
                }
            }
        } else {
            ingest_one(&mut builder, trimmed)?;
        }
        builder.finish(directed)
    }

    /// Access the active `bpath` [`CsrGraph`] (reflecting any dynamic weight updates and filtering
    /// out closed `+inf` arcs when mutated).
    #[inline]
    pub fn csr(&self) -> &CsrGraph {
        self.active_csr()
    }

    /// Access the original unpruned structural [`CsrGraph`] (preserving base CSR `arc_id` slots).
    #[inline]
    pub fn base_csr(&self) -> &CsrGraph {
        &self.csr
    }

    /// Lazily build and cache a bidirectional [`BiCsrGraph`] (forward + transposed reverse CSR)
    /// for bidirectional Dijkstra and ALT (`A*` + Landmarks + Triangle inequality) queries.
    #[inline]
    pub fn bi_csr(&self) -> &BiCsrGraph {
        match &self.dyn_overlay {
            None => self
                .bi_csr
                .get_or_init(|| BiCsrGraph::from_csr(self.csr.clone())),
            Some(ov) => ov
                .pruned_bi
                .get_or_init(|| BiCsrGraph::from_csr(self.active_csr().clone())),
        }
    }

    /// Lazily build and cache an 8-byte/arc `f32` [`CompactGraph`] (`50%` lower arc memory
    /// footprint than [`CsrGraph`]).
    #[inline]
    pub fn compact_csr(&self) -> Result<&CompactGraph, GraphError> {
        let res = match &self.dyn_overlay {
            None => self
                .compact_csr
                .get_or_init(|| CompactGraph::from_csr(&self.csr)),
            Some(ov) => ov
                .pruned_compact
                .get_or_init(|| CompactGraph::from_csr(self.active_csr())),
        };
        match res {
            Ok(cg) => Ok(cg),
            Err(e) => Err(GraphError::Bpath(e.clone())),
        }
    }

    /// Precompute `k` farthest-point ALT [`Landmarks`] using Voronoi-pruned `Radix16` selection,
    /// multi-core parallel tree construction on [`crate::pool::global_pool`], and vertex-major
    /// cache-local tables (`[v * k + l]`) for 512-bit `AVX-512F` / 256-bit `AVX2` / 128-bit
    /// `SIMD128` lower-bound reductions.
    ///
    /// On undirected graphs (`!self.is_directed()`), skips reverse CSR transposition and stores
    /// a single symmetric table (`50%` lower memory footprint).
    pub fn build_landmarks(&self, k: usize) -> Result<Landmarks, GraphError> {
        if self.is_effectively_symmetric() {
            let csr = self.active_csr();
            with_workspace(|ws| Ok(Landmarks::build_symmetric(ws, csr, k)?))
        } else {
            let bi = self.bi_csr();
            with_workspace(|ws| Ok(Landmarks::build(ws, bi, k)?))
        }
    }

    /// Precompute ALT [`Landmarks`] for an explicit slice of landmark vertex IDs.
    pub fn build_landmarks_with_selected(
        &self,
        landmarks: &[u32],
    ) -> Result<Landmarks, GraphError> {
        if self.is_effectively_symmetric() {
            let csr = self.active_csr();
            with_workspace(|ws| {
                Ok(Landmarks::build_symmetric_with_selected(
                    ws, csr, landmarks,
                )?)
            })
        } else {
            let bi = self.bi_csr();
            with_workspace(|ws| Ok(Landmarks::build_with_selected(ws, bi, landmarks)?))
        }
    }

    /// GeoJSON edge-weight metric used to construct this graph (`None` for non-GeoJSON graphs).
    #[inline]
    pub fn geo_metric(&self) -> Option<GeoMetric> {
        self.geo_metric
    }

    /// Number of vertices in the graph.
    #[inline]
    pub fn num_nodes(&self) -> u32 {
        self.csr.num_nodes()
    }

    /// Number of directed CSR arcs (twice the undirected edge count when `directed == false`).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.csr.num_arcs()
    }

    /// Whether the graph was constructed as directed.
    #[inline]
    pub fn is_directed(&self) -> bool {
        self.directed
    }

    /// Look up the dense `u32` vertex ID for a string node name.
    #[inline]
    pub fn node_id(&self, name: &str) -> Option<u32> {
        if !self.name_to_id.is_empty() {
            return self.name_to_id.get(name, &self.node_names);
        }
        self.ensure_geo_names()
            .and_then(|(names, map)| map.get(name, names))
    }

    /// Look up the original string node name for a vertex ID (when built with named nodes).
    #[inline]
    pub fn node_name(&self, id: u32) -> Option<&str> {
        if !self.node_names.is_empty() {
            return self.node_names.get(id as usize).map(String::as_str);
        }
        self.ensure_geo_names()
            .and_then(|(names, _)| names.get(id as usize).map(String::as_str))
    }

    /// Look up `(lon, lat)` coordinates for a vertex ID (populated by GeoJSON constructors).
    #[inline]
    pub fn node_coord(&self, id: u32) -> Option<(f64, f64)> {
        self.coords
            .as_ref()
            .and_then(|c| c.get(id as usize).copied())
    }

    /// $O(1)$ lookup of the vertex ID quantized at `(lon, lat)` (`1e-6` degree resolution) for
    /// GeoJSON graphs without materializing string labels.
    #[inline]
    pub fn node_at_coord(&self, lon: f64, lat: f64) -> Option<u32> {
        if !lon.is_finite() || !lat.is_finite() {
            return None;
        }
        let key = ((lon * 1e6).round() as i64, (lat * 1e6).round() as i64);
        self.coord_index.as_ref().and_then(|m| m.get(key))
    }

    /// Exact shortest path between two `(lon, lat)` coordinates on a GeoJSON graph without
    /// formatting or allocating string node names.
    #[allow(clippy::type_complexity)]
    pub fn shortest_path_coords(
        &self,
        src: (f64, f64),
        dst: (f64, f64),
    ) -> Result<Option<(f64, Vec<(f64, f64)>)>, GraphError> {
        let u = self
            .node_at_coord(src.0, src.1)
            .ok_or_else(|| GraphError::UnknownNode(format!("{:.6},{:.6}", src.0, src.1)))?;
        let v = self
            .node_at_coord(dst.0, dst.1)
            .ok_or_else(|| GraphError::UnknownNode(format!("{:.6},{:.6}", dst.0, dst.1)))?;
        let Some((cost, ids)) = self.shortest_path(u, v)? else {
            return Ok(None);
        };
        let coords = self.coords.as_deref().unwrap_or(&[]);
        let path_coords = ids
            .into_iter()
            .filter_map(|id| coords.get(id as usize).copied())
            .collect();
        Ok(Some((cost, path_coords)))
    }

    /// Exact shortest path between two vertex IDs (`O(|V_B| + |E_B|)` generation-stamped sparse
    /// search using the thread-local [`Workspace`], or zero-rebuild `Radix16` slice scan when
    /// dynamic arc mutations/closures are active).
    pub fn shortest_path(&self, src: u32, dst: u32) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        if let Some(ov) = &self.dyn_overlay {
            return Ok(graph_ext::shortest_path_raw_slices(
                self.csr.num_nodes(),
                self.csr.offsets(),
                &ov.edges,
                src,
                dst,
            )?);
        }
        with_workspace(|ws| Ok(backend::shortest_path(ws, &self.csr, src, dst)?))
    }

    /// Sublinear generation-stamped bidirectional Dijkstra over [`JsonGraph::bi_csr`] (or
    /// zero-rebuild `Radix16` dynamic slices after `O(1)` street closures/mutations).
    pub fn shortest_path_bidirectional(
        &self,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        if let Some(ov) = &self.dyn_overlay {
            let n = self.csr.num_nodes();
            let fwd_off = self.csr.offsets();
            if self.is_effectively_symmetric() {
                return Ok(graph_ext::shortest_path_bidirectional_raw_slices(
                    n, fwd_off, &ov.edges, fwd_off, &ov.edges, src, dst,
                )?);
            }
            let rev = ov.ensure_rev(n, fwd_off);
            return Ok(graph_ext::shortest_path_bidirectional_raw_slices(
                n,
                fwd_off,
                &ov.edges,
                &rev.offsets,
                &rev.edges,
                src,
                dst,
            )?);
        }
        let bi = self.bi_csr();
        with_workspace(|ws| Ok(backend::shortest_path_bidirectional(ws, bi, src, dst)?))
    }

    /// Unidirectional ALT (`A*` + [`Landmarks`] + Triangle inequality) point-to-point shortest
    /// path using precomputed landmarks from [`JsonGraph::build_landmarks`].
    ///
    /// Executes directly over in-place dynamic edge weights (`0 ns` CSR or landmark rebuild after
    /// street closures or traffic congestion increases).
    pub fn shortest_path_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        if let Some(ov) = &self.dyn_overlay {
            return Ok(graph_ext::shortest_path_alt_slices(
                self.csr.num_nodes(),
                self.csr.offsets(),
                &ov.edges,
                landmarks,
                src,
                dst,
            )?);
        }
        with_workspace(|ws| {
            Ok(graph_ext::shortest_path_alt(
                ws, &self.csr, landmarks, src, dst,
            )?)
        })
    }

    /// Full-strength front-to-end bidirectional ALT point-to-point shortest path over
    /// [`Landmarks`] (`512-bit AVX-512F` / `256-bit AVX2` / `SIMD128`).
    ///
    /// On undirected graphs (and dynamically mutated graphs), operates directly over raw CSR
    /// slices with `0 ns` `BiCsrGraph` reconstruction overhead.
    pub fn shortest_path_bidirectional_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        if let Some(ov) = &self.dyn_overlay {
            let n = self.csr.num_nodes();
            let fwd_off = self.csr.offsets();
            if self.is_effectively_symmetric() {
                return Ok(graph_ext::shortest_path_bidirectional_alt_slices(
                    n, fwd_off, &ov.edges, fwd_off, &ov.edges, landmarks, src, dst,
                )?);
            }
            let rev = ov.ensure_rev(n, fwd_off);
            return Ok(graph_ext::shortest_path_bidirectional_alt_slices(
                n,
                fwd_off,
                &ov.edges,
                &rev.offsets,
                &rev.edges,
                landmarks,
                src,
                dst,
            )?);
        }
        if !self.directed
            && landmarks.num_landmarks() > 0
            && landmarks.num_nodes() == self.num_nodes()
        {
            return Ok(graph_ext::shortest_path_bidirectional_alt_csrs(
                &self.csr, &self.csr, landmarks, src, dst,
            )?);
        }
        let bi = self.bi_csr();
        with_workspace(|ws| {
            Ok(graph_ext::shortest_path_bidirectional_alt(
                ws, bi, landmarks, src, dst,
            )?)
        })
    }

    /// Goal-directed A\* point-to-point shortest path using a caller-supplied consistent,
    /// admissible heuristic `h(v) <= d(v, dst)`.
    pub fn shortest_path_astar(
        &self,
        src: u32,
        dst: u32,
        heuristic: impl FnMut(u32) -> f64,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| Ok(backend::shortest_path_astar(ws, csr, src, dst, heuristic)?))
    }

    /// Exact spatial A\* point-to-point shortest path on GeoJSON graphs using an automatically
    /// admissible lower-bound heuristic derived from vertex coordinates and [`GeoMetric`].
    ///
    /// Falls back to [`JsonGraph::shortest_path_bidirectional`] on non-GeoJSON graphs.
    pub fn shortest_path_geo_astar(
        &self,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let (Some(coords), Some(metric)) = (self.coords.as_deref(), self.geo_metric) else {
            return self.shortest_path_bidirectional(src, dst);
        };
        let n = self.csr.num_nodes();
        if src >= n {
            return Err(GraphError::Bpath(BpathError::BadSource(src)));
        }
        if dst >= n {
            return Err(GraphError::Bpath(BpathError::BadTarget(dst)));
        }
        let goal_c = coords[dst as usize];
        let scale = self.geo_h_scale;
        self.shortest_path_astar(src, dst, |v| {
            scale * geo_exact_distance(coords[v as usize], goal_c, metric)
        })
    }

    /// Exact spatial A\* shortest path between two `(lon, lat)` coordinates on a GeoJSON graph
    /// without formatting or allocating string node names.
    #[allow(clippy::type_complexity)]
    pub fn shortest_path_coords_astar(
        &self,
        src: (f64, f64),
        dst: (f64, f64),
    ) -> Result<Option<(f64, Vec<(f64, f64)>)>, GraphError> {
        let u = self
            .node_at_coord(src.0, src.1)
            .ok_or_else(|| GraphError::UnknownNode(format!("{:.6},{:.6}", src.0, src.1)))?;
        let v = self
            .node_at_coord(dst.0, dst.1)
            .ok_or_else(|| GraphError::UnknownNode(format!("{:.6},{:.6}", dst.0, dst.1)))?;
        let Some((cost, ids)) = self.shortest_path_geo_astar(u, v)? else {
            return Ok(None);
        };
        let coords = self.coords.as_deref().unwrap_or(&[]);
        let path_coords = ids
            .into_iter()
            .filter_map(|id| coords.get(id as usize).copied())
            .collect();
        Ok(Some((cost, path_coords)))
    }

    /// Point-to-point shortest path over the 8-byte/arc `f32` [`CompactGraph`] using the
    /// thread-local [`CompactWorkspace`].
    pub fn shortest_path_compact(
        &self,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f32, Vec<u32>)>, GraphError> {
        let cg = self.compact_csr()?;
        with_compact_workspace(|cws| Ok(backend::shortest_path_compact(cws, cg, src, dst)?))
    }

    /// Bounded multi-source driving distance / isochrone over the 8-byte/arc `f32`
    /// [`CompactGraph`] (`d(v) <= budget`).
    pub fn driving_distance_compact(
        &self,
        seeds: &[u32],
        budget: f32,
    ) -> Result<(SolveResult, Vec<CompactSettledEntry>), GraphError> {
        let cg = self.compact_csr()?;
        let mut out = Vec::new();
        let res = with_compact_workspace(|cws| {
            backend::driving_distance_compact(cws, cg, seeds, budget, &mut out)
        })?;
        Ok((res, out))
    }

    /// Sublinear multi-source network Voronoi partition over the 8-byte/arc `f32`
    /// [`CompactGraph`] (`d(v) <= max_cost`).
    pub fn voronoi_compact(
        &self,
        seeds: &[u32],
        max_cost: f32,
    ) -> Result<(SolveResult, Vec<CompactSettledEntry>), GraphError> {
        let cg = self.compact_csr()?;
        let mut out = Vec::new();
        let res = with_compact_workspace(|cws| {
            backend::voronoi_compact(cws, cg, seeds, max_cost, &mut out)
        })?;
        Ok((res, out))
    }

    /// Full single-source shortest paths over the 8-byte/arc `f32` [`CompactGraph`] writing
    /// directly into caller-owned `dist_out` (`len >= num_nodes()`).
    pub fn sssp_compact_into(
        &self,
        src: u32,
        dist_out: &mut [f32],
        pr_out: Option<&mut [u32]>,
    ) -> Result<SolveResult, GraphError> {
        let n = self.csr.num_nodes() as usize;
        if dist_out.len() < n || pr_out.as_ref().is_some_and(|p| p.len() < n) {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        let cg = self.compact_csr()?;
        with_compact_workspace(|cws| {
            Ok(backend::sssp_compact(
                cws,
                cg,
                src,
                &mut dist_out[..n],
                pr_out.map(|p| &mut p[..n]),
            )?)
        })
    }

    /// Full single-source shortest paths over the 8-byte/arc `f32` [`CompactGraph`] returning
    /// `(SolveResult, distances_f32, predecessors)`.
    pub fn sssp_compact(&self, src: u32) -> Result<(SolveResult, Vec<f32>, Vec<u32>), GraphError> {
        let n = self.csr.num_nodes() as usize;
        let mut d = vec![f32::INFINITY; n];
        let mut pr = vec![NO_NODE; n];
        let res = self.sssp_compact_into(src, &mut d, Some(&mut pr))?;
        Ok((res, d, pr))
    }

    /// Edge-based point-to-point shortest path honoring [`TurnTable`] turn restrictions and
    /// penalties without materializing a line graph.
    pub fn shortest_path_with_turns(
        &self,
        turns: &TurnTable,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| Ok(backend::shortest_path_with_turns(ws, csr, turns, src, dst)?))
    }

    /// Sublinear point-to-point FIFO time-dependent earliest-arrival path.
    ///
    /// `travel_time_fn(arc_idx, depart_t)` receives the CSR arc index in `0..num_edges()` and
    /// the departure timestamp at the arc's source vertex.
    pub fn shortest_path_time_dependent(
        &self,
        src: u32,
        dst: u32,
        departure_time: f64,
        travel_time_fn: impl FnMut(usize, f64) -> f64,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| {
            Ok(backend::shortest_path_time_dependent(
                ws,
                csr,
                src,
                dst,
                departure_time,
                travel_time_fn,
            )?)
        })
    }

    /// Multi-source FIFO time-dependent earliest-arrival solver writing directly into
    /// caller-owned `arrival_out` (`len >= num_nodes()`).
    pub fn solve_time_dependent_into(
        &self,
        seeds: &[u32],
        departure_time: f64,
        travel_time_fn: impl FnMut(usize, f64) -> f64,
        arrival_out: &mut [f64],
        pr_out: Option<&mut [u32]>,
    ) -> Result<SolveResult, GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes() as usize;
        if arrival_out.len() < n || pr_out.as_ref().is_some_and(|p| p.len() < n) {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::solve_time_dependent(
                ws,
                csr,
                seeds,
                departure_time,
                travel_time_fn,
                &mut arrival_out[..n],
                pr_out.map(|p| &mut p[..n]),
            )?)
        })
    }

    /// Exact shortest path between two named nodes, returning `(total_cost, node_names)`.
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

    /// Bounded multi-source driving distance / isochrone (`d(v) <= budget`).
    pub fn driving_distance(
        &self,
        seeds: &[u32],
        budget: f64,
    ) -> Result<(SolveResult, Vec<SettledEntry>), GraphError> {
        let csr = self.active_csr();
        let mut out = Vec::new();
        let res = with_workspace(|ws| backend::driving_distance(ws, csr, seeds, budget, &mut out))?;
        Ok((res, out))
    }

    /// Exact `k`-nearest reachable nodes from `seeds` within optional `budget` (`f64::INFINITY`
    /// for unbounded `k`-NN), stopping immediately once `k` vertices are settled.
    pub fn k_nearest(
        &self,
        seeds: &[u32],
        k: u32,
        budget: f64,
    ) -> Result<(SolveResult, Vec<SettledEntry>), GraphError> {
        let csr = self.active_csr();
        let mut out = Vec::with_capacity(k as usize);
        let opts = Options {
            budget,
            max_settled: k,
            ..Options::default()
        };
        let res =
            with_workspace(|ws| backend::query_sparse(ws, csr, seeds, None, &opts, &mut out))?;
        Ok((res, out))
    }

    /// Multi-source Voronoi partition (with optional signed `seed_potentials` for additively
    /// weighted Voronoi diagrams) bounded by `max_cost`.
    ///
    /// On unbounded integer graphs (`!max_cost.is_finite()`, exact `u32` weights and
    /// non-negative integer potentials), this dispatches `bpath-simd`'s `Dial2` dense SIMD
    /// (`AVX-512` / `AVX2`) kernel via thread-local SoA buffers instead of sparse `f64`.
    pub fn voronoi(
        &self,
        seeds: &[u32],
        seed_potentials: Option<&[f64]>,
        max_cost: f64,
    ) -> Result<(SolveResult, Vec<SettledEntry>), GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes() as usize;
        let can_dense_u32 = !max_cost.is_finite()
            && csr.all_integer_weights()
            && csr.max_weight() <= u32::MAX as f64
            && seed_potentials.is_none_or(|sd| {
                sd.iter().all(|&x| {
                    x.is_finite() && x >= 0.0 && x <= u32::MAX as f64 && (x as u32 as f64) == x
                })
            });
        if can_dense_u32 {
            return with_dense_tls(n, |ws, d, pr, root| {
                let res = backend::solve(
                    ws,
                    csr,
                    seeds,
                    seed_potentials,
                    &Options::default(),
                    d,
                    Some(pr),
                    Some(root),
                )?;
                let mut out = Vec::with_capacity(res.settled_count as usize);
                for i in 0..n {
                    if d[i].is_finite() {
                        out.push(SettledEntry {
                            v: i as u32,
                            pr: pr[i],
                            root: root[i],
                            d: d[i],
                        });
                    }
                }
                Ok((res, out))
            });
        }
        let mut out = Vec::new();
        let opts = Options {
            budget: max_cost,
            bound_mode: BoundMode::Inclusive,
            ..Options::default()
        };
        let res = with_workspace(|ws| {
            backend::query_sparse(ws, csr, seeds, seed_potentials, &opts, &mut out)
        })?;
        Ok((res, out))
    }

    /// Zero-allocation multi-source Voronoi into caller-provided `d_out` and `root_out` slices
    /// (`len >= num_nodes()`). Uses `bpath-simd`'s `Dial2` dense `AVX-512` / `AVX2` kernel on
    /// exact integer graphs without pushing `SettledEntry` items.
    pub fn voronoi_into(
        &self,
        seeds: &[u32],
        seed_potentials: Option<&[f64]>,
        d_out: &mut [f64],
        root_out: &mut [u32],
    ) -> Result<SolveResult, GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes() as usize;
        if d_out.len() < n || root_out.len() < n {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::solve(
                ws,
                csr,
                seeds,
                seed_potentials,
                &Options::default(),
                &mut d_out[..n],
                None,
                Some(&mut root_out[..n]),
            )?)
        })
    }

    /// Allocating SoA Voronoi partition returning `(SolveResult, distances, roots)` across
    /// `0..num_nodes()` using [`JsonGraph::voronoi_into`].
    pub fn voronoi_partitions(
        &self,
        seeds: &[u32],
        seed_potentials: Option<&[f64]>,
    ) -> Result<(SolveResult, Vec<f64>, Vec<u32>), GraphError> {
        let n = self.csr.num_nodes() as usize;
        let mut d = vec![f64::INFINITY; n];
        let mut roots = vec![NO_NODE; n];
        let res = self.voronoi_into(seeds, seed_potentials, &mut d, &mut roots)?;
        Ok((res, d, roots))
    }

    /// Full single-source shortest paths writing directly into caller-owned slices
    /// (`len >= num_nodes()`).
    pub fn sssp_into(
        &self,
        src: u32,
        d_out: &mut [f64],
        pr_out: Option<&mut [u32]>,
    ) -> Result<SolveResult, GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes() as usize;
        if d_out.len() < n || pr_out.as_ref().is_some_and(|p| p.len() < n) {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::sssp(
                ws,
                csr,
                src,
                &mut d_out[..n],
                pr_out.map(|p| &mut p[..n]),
            )?)
        })
    }

    /// Full single-source shortest paths returning `(SolveResult, distances, predecessors)`.
    pub fn sssp(&self, src: u32) -> Result<(SolveResult, Vec<f64>, Vec<u32>), GraphError> {
        let n = self.csr.num_nodes() as usize;
        let mut d = vec![f64::INFINITY; n];
        let mut pr = vec![NO_NODE; n];
        let res = self.sssp_into(src, &mut d, Some(&mut pr))?;
        Ok((res, d, pr))
    }

    /// Multi-source earliest-arrival query: find the closest vertex among `seeds` to `goal`
    /// within `budget`, stopping on first settlement (`TargetStop::Any`) and returning
    /// `Some((winning_seed, total_cost, path))`.
    pub fn nearest_seed(
        &self,
        seeds: &[u32],
        goal: u32,
        budget: f64,
    ) -> Result<Option<(u32, f64, Vec<u32>)>, GraphError> {
        let csr = self.active_csr();
        if goal >= csr.num_nodes() {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        if seeds.is_empty() {
            return Ok(None);
        }
        if seeds.contains(&goal) {
            return Ok(Some((goal, 0.0, vec![goal])));
        }
        let targets = [goal];
        let opts = Options {
            budget,
            bound_mode: BoundMode::Inclusive,
            targets: &targets,
            target_stop: TargetStop::Any,
            ..Options::default()
        };
        with_workspace(|ws| {
            let mut settled = Vec::new();
            backend::query_sparse(ws, csr, seeds, None, &opts, &mut settled)?;
            let Some((total, _, root)) = ws.sparse_node(goal) else {
                return Ok(None);
            };
            let mut path = Vec::new();
            let mut cur = goal;
            while let Some((_, pr, _)) = ws.sparse_node(cur) {
                path.push(cur);
                if cur == root || pr == NO_NODE {
                    break;
                }
                cur = pr;
            }
            path.reverse();
            Ok(Some((root, total, path)))
        })
    }

    /// Single-source exact costs to multiple `targets` in order, returning `f64::INFINITY` for
    /// unreachable or over-budget targets.
    pub fn multi_target_costs(
        &self,
        src: u32,
        targets: &[u32],
        budget: f64,
    ) -> Result<Vec<f64>, GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes();
        if src >= n || targets.iter().any(|&t| t >= n) {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let can_dense_u32 =
            !budget.is_finite() && csr.all_integer_weights() && csr.max_weight() <= u32::MAX as f64;
        if can_dense_u32 {
            with_dense_tls(n as usize, |ws, d_buf, _, _| {
                backend::solve(
                    ws,
                    csr,
                    &[src],
                    None,
                    &Options::default(),
                    d_buf,
                    None,
                    None,
                )?;
                Ok(targets.iter().map(|&t| d_buf[t as usize]).collect())
            })
        } else {
            let opts = Options {
                budget,
                bound_mode: BoundMode::Inclusive,
                targets,
                target_stop: TargetStop::All,
                ..Options::default()
            };
            with_workspace(|ws| {
                let mut settled = Vec::new();
                backend::query_sparse(ws, csr, &[src], None, &opts, &mut settled)?;
                Ok(targets
                    .iter()
                    .map(|&t| ws.sparse_node(t).map_or(f64::INFINITY, |(d, _, _)| d))
                    .collect())
            })
        }
    }

    /// Low-level sparse query with caller-owned [`Workspace`] and full [`Options`] control
    /// (custom [`Executor`], [`TargetStop`], signed `seed_d`, etc.).
    pub fn query_sparse_with(
        &self,
        ws: &mut Workspace,
        seeds: &[u32],
        seed_d: Option<&[f64]>,
        opts: &Options<'_>,
        out: &mut Vec<SettledEntry>,
    ) -> Result<SolveResult, GraphError> {
        let csr = self.active_csr();
        Ok(backend::query_sparse(ws, csr, seeds, seed_d, opts, out)?)
    }

    /// Compute an exact `sources.len() x targets.len()` Origin-Destination cost matrix in
    /// parallel across [`crate::pool::global_pool()`], using one reusable [`Workspace`] per
    /// worker thread and `TargetStop::All` early termination (or `bpath-simd`'s dense SIMD
    /// `Dial2` kernel when `!budget.is_finite()` on exact integer graphs).
    ///
    /// Unreachable or over-budget `(src, dst)` pairs are reported as `f64::INFINITY`.
    pub fn od_cost_matrix_par(
        &self,
        sources: &[u32],
        targets: &[u32],
        budget: f64,
    ) -> Result<Vec<Vec<f64>>, GraphError> {
        if sources.is_empty() {
            return Ok(Vec::new());
        }
        if targets.is_empty() {
            return Ok(vec![Vec::new(); sources.len()]);
        }
        let csr = self.active_csr();
        let n = csr.num_nodes();
        for &t in targets {
            if t >= n {
                return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
            }
        }
        let nu = n as usize;
        let can_dense_u32 =
            !budget.is_finite() && csr.all_integer_weights() && csr.max_weight() <= u32::MAX as f64;
        let solve_one = |src: u32,
                         ws: &mut Workspace,
                         buf: &mut Vec<SettledEntry>,
                         d_buf: &mut Vec<f64>|
         -> Result<Vec<f64>, GraphError> {
            if can_dense_u32 {
                if d_buf.len() < nu {
                    d_buf.resize(nu, f64::INFINITY);
                }
                backend::solve(
                    ws,
                    csr,
                    &[src],
                    None,
                    &Options::default(),
                    &mut d_buf[..nu],
                    None,
                    None,
                )?;
                return Ok(targets.iter().map(|&t| d_buf[t as usize]).collect());
            }
            let opts = Options {
                budget,
                bound_mode: BoundMode::Inclusive,
                targets,
                target_stop: TargetStop::All,
                ..Options::default()
            };
            backend::query_sparse(ws, csr, &[src], None, &opts, buf)?;
            let mut row = Vec::with_capacity(targets.len());
            for &t in targets {
                let cost = ws.sparse_node(t).map_or(f64::INFINITY, |(d, _, _)| d);
                row.push(cost);
            }
            Ok(row)
        };

        if sources.len() >= 2 && crate::pool::effective_threads() > 1 {
            let results = crate::pool::global_pool().par_map_indexed(
                sources.len(),
                1,
                &|i, tls: &mut Option<(Workspace, Vec<SettledEntry>, Vec<f64>)>| {
                    let (ws, buf, d_buf) = tls.get_or_insert_with(|| {
                        (Workspace::with_capacity(nu), Vec::new(), Vec::new())
                    });
                    solve_one(sources[i], ws, buf, d_buf)
                },
            );
            results.into_iter().collect()
        } else {
            with_workspace(|ws| {
                let mut buf = Vec::new();
                let mut d_buf = Vec::new();
                sources
                    .iter()
                    .map(|&s| solve_one(s, ws, &mut buf, &mut d_buf))
                    .collect()
            })
        }
    }

    fn clone_topology_with_csr(&self, csr: CsrGraph, directed: bool) -> Self {
        Self {
            csr,
            node_names: self.node_names.clone(),
            name_to_id: self.name_to_id.clone(),
            directed,
            coords: self.coords.clone(),
            coord_index: self.coord_index.clone(),
            geo_metric: self.geo_metric,
            geo_h_scale: 0.0,
            lazy_geo_names: OnceLock::new(),
            bi_csr: OnceLock::new(),
            compact_csr: OnceLock::new(),
            dyn_overlay: None,
        }
    }

    /// Geodesic Farthest Point Sampling from `root` with `Radix16` Voronoi-pruned incremental
    /// Dijkstra (`bpath-rs v0.5.0` `analytics::fps_waypoints`).
    pub fn fps_waypoints(&self, root: u32, k: u32) -> Result<FpsResult, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| Ok(graph_ext::fps_waypoints(ws, csr, root, k)?))
    }

    /// Deterministic parallel Brandes betweenness centrality writing into `out[..num_nodes()]`
    /// (`<= 64 MiB` windowed tile reduction; bit-identical IEEE-754 output across thread counts).
    pub fn brandes_betweenness_into(
        &self,
        sources: &[u32],
        budget: f64,
        endpoints: bool,
        out: &mut [f64],
    ) -> Result<(), GraphError> {
        let csr = self.active_csr();
        let n = csr.num_nodes() as usize;
        if out.len() < n {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        Ok(graph_ext::brandes_betweenness(
            csr,
            sources,
            budget,
            endpoints,
            &mut out[..n],
        )?)
    }

    /// Deterministic parallel Brandes betweenness centrality over `sources` (`d(s, v) <= budget`).
    pub fn brandes_betweenness(
        &self,
        sources: &[u32],
        budget: f64,
        endpoints: bool,
    ) -> Result<Vec<f64>, GraphError> {
        let mut out = vec![0.0_f64; self.csr.num_nodes() as usize];
        self.brandes_betweenness_into(sources, budget, endpoints, &mut out)?;
        Ok(out)
    }

    /// Exact full-graph Brandes betweenness centrality across all vertices `0..num_nodes()`.
    pub fn brandes_betweenness_all(
        &self,
        budget: f64,
        endpoints: bool,
    ) -> Result<Vec<f64>, GraphError> {
        let all_sources: Vec<u32> = (0..self.csr.num_nodes()).collect();
        self.brandes_betweenness(&all_sources, budget, endpoints)
    }

    /// Evaluate non-conservative Tesla valvular conduit arc weights into `weights_out[..csr().num_arcs()]`.
    pub fn tesla_valve_reweight(
        &self,
        potentials: &[f64],
        cfg: &TeslaValveConfig,
        weights_out: &mut [f64],
    ) -> Result<TeslaValveStats, GraphError> {
        let csr = self.active_csr();
        if potentials.len() < csr.num_nodes() as usize || weights_out.len() < csr.num_arcs() {
            return Err(GraphError::InvalidSpec(
                "potentials or weights_out slice shorter than graph dimensions",
            ));
        }
        Ok(graph_ext::tesla_valve_reweight(
            csr,
            potentials,
            cfg,
            weights_out,
        )?)
    }

    /// Build a directed [`JsonGraph`] preserving vertex labels, coordinates, and CSR arc order
    /// with passive Tesla valvular conduit weights induced by `potentials`.
    pub fn tesla_valve_graph(
        &self,
        potentials: &[f64],
        cfg: &TeslaValveConfig,
    ) -> Result<(Self, TeslaValveStats), GraphError> {
        let csr = self.active_csr();
        if potentials.len() < csr.num_nodes() as usize {
            return Err(GraphError::InvalidSpec("potentials.len() < num_nodes"));
        }
        let (tv_csr, stats) = graph_ext::build_tesla_valve_graph(csr, potentials, cfg)?;
        Ok((self.clone_topology_with_csr(tv_csr, true), stats))
    }

    /// Synthesize a 3-port Tesla baffle junction [`TurnTable`] over `self` and `potentials`.
    pub fn tesla_valve_turns(
        &self,
        potentials: &[f64],
        head_on_gain: f64,
        u_turn_penalty: f64,
    ) -> Result<TurnTable, GraphError> {
        let csr = self.active_csr();
        if potentials.len() < csr.num_nodes() as usize {
            return Err(GraphError::InvalidSpec("potentials.len() < num_nodes"));
        }
        Ok(graph_ext::tesla_valve_turns(
            csr,
            potentials,
            head_on_gain,
            u_turn_penalty,
        )?)
    }

    /// Measure exact forward distance `d(sources -> targets)` vs. reverse distance
    /// `d(targets -> sources)` and network diodicity on `self`.
    pub fn diodicity(
        &self,
        sources: &[u32],
        targets: &[u32],
    ) -> Result<DiodicityResult, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| Ok(graph_ext::graph_diodicity(ws, csr, sources, targets)?))
    }

    /// Locate the exact minimum-capacity Venturi throat cut and König minimum vertex separator
    /// between `sources` and `targets`.
    pub fn venturi_throat_analyze(
        &self,
        sources: &[u32],
        targets: &[u32],
        arc_capacities: Option<&[f64]>,
        streamtube_slack: f64,
    ) -> Result<Option<VenturiThroatResult>, GraphError> {
        let csr = self.active_csr();
        if let Some(caps) = arc_capacities
            && caps.len() < csr.num_arcs()
        {
            return Err(GraphError::InvalidSpec("arc_capacities.len() < num_edges"));
        }
        if self.is_effectively_symmetric() {
            with_workspace(|ws| {
                Ok(graph_ext::venturi_throat_analyze_csrs(
                    ws,
                    csr,
                    csr,
                    sources,
                    targets,
                    arc_capacities,
                    streamtube_slack,
                )?)
            })
        } else {
            let bi = self.bi_csr();
            with_workspace(|ws| {
                Ok(graph_ext::venturi_throat_analyze(
                    ws,
                    bi,
                    sources,
                    targets,
                    arc_capacities,
                    streamtube_slack,
                )?)
            })
        }
    }

    /// Compute the exact `sources.len() × targets.len()` row-major shortest-path distance matrix
    /// into `d_out`, automatically factoring through the König minimum Venturi throat separator
    /// `W_throat` whenever `2 + portal_solves < min(|S_uniq|, |T_uniq|)`.
    pub fn venturi_throat_join_into(
        &self,
        sources: &[u32],
        targets: &[u32],
        d_out: &mut [f64],
    ) -> Result<VenturiJoinStats, GraphError> {
        let need = sources
            .len()
            .checked_mul(targets.len())
            .ok_or(GraphError::InvalidSpec("sources * targets overflow"))?;
        if d_out.len() < need {
            return Err(GraphError::InvalidSpec("d_out.len() < sources * targets"));
        }
        if self.is_effectively_symmetric() {
            let csr = self.active_csr();
            with_workspace(|ws| {
                Ok(graph_ext::venturi_throat_join_csrs(
                    ws, csr, csr, true, sources, targets, d_out,
                )?)
            })
        } else {
            let bi = self.bi_csr();
            with_workspace(|ws| {
                Ok(graph_ext::venturi_throat_join_csrs(
                    ws,
                    bi.forward(),
                    bi.reverse(),
                    false,
                    sources,
                    targets,
                    d_out,
                )?)
            })
        }
    }

    /// Convenience wrapper around [`JsonGraph::venturi_throat_join_into`] returning the flat
    /// row-major `sources.len() × targets.len()` matrix and [`VenturiJoinStats`].
    pub fn venturi_throat_join(
        &self,
        sources: &[u32],
        targets: &[u32],
    ) -> Result<(Vec<f64>, VenturiJoinStats), GraphError> {
        let need = sources
            .len()
            .checked_mul(targets.len())
            .ok_or(GraphError::InvalidSpec("sources * targets overflow"))?;
        let mut d_out = vec![f64::INFINITY; need];
        let stats = self.venturi_throat_join_into(sources, targets, &mut d_out)?;
        Ok((d_out, stats))
    }

    /// Build a new [`JsonGraph`] with `C^0`-continuous Choked Venturi-Bernoulli effective arc
    /// weights induced by `arc_flux` and `arc_capacities`.
    pub fn venturi_bernoulli_graph(
        &self,
        arc_flux: &[f64],
        arc_capacities: &[f64],
        suction_gamma: f64,
        shock_lambda: f64,
    ) -> Result<(Self, VenturiFluxStats), GraphError> {
        let csr = self.active_csr();
        let m = csr.num_arcs();
        if arc_flux.len() < m || arc_capacities.len() < m {
            return Err(GraphError::InvalidSpec(
                "arc_flux or arc_capacities shorter than num_edges",
            ));
        }
        let mut w_vb = vec![0.0_f64; m];
        let stats = graph_ext::venturi_bernoulli_weights(
            csr,
            arc_flux,
            arc_capacities,
            suction_gamma,
            shock_lambda,
            &mut w_vb,
        )?;
        let old_edges = csr.edges();
        let mut new_edges = Vec::with_capacity(m);
        for ei in 0..m {
            new_edges.push(Edge {
                w: w_vb[ei],
                v: old_edges[ei].v,
            });
        }
        let out_csr = CsrGraph::from_raw_csr(csr.num_nodes(), csr.offsets().to_vec(), new_edges)?;
        Ok((self.clone_topology_with_csr(out_csr, true), stats))
    }

    // ========================================================================
    // Wave 2: O(1) Dynamic Arc Mutations / Street Closures (`0 ns` ALT Rebuild)
    // ========================================================================

    /// Whether any dynamic arc weight update or street closure is currently active.
    #[inline]
    pub fn has_dynamic_mutations(&self) -> bool {
        self.dyn_overlay.is_some()
    }

    /// Number of currently open (finite-weight) directed CSR arcs.
    #[inline]
    pub fn open_arc_count(&self) -> usize {
        self.dyn_overlay
            .as_ref()
            .map_or_else(|| self.csr.num_arcs(), |ov| ov.open_arcs)
    }

    /// Read the current effective weight of `arc_id` in `0..base_csr().num_arcs()`
    /// (`Some(f64::INFINITY)` when dynamically closed).
    #[inline]
    pub fn arc_weight(&self, arc_id: usize) -> Option<f64> {
        match &self.dyn_overlay {
            Some(ov) => ov.edges.get(arc_id).map(|e| e.w),
            None => self.csr.edges().get(arc_id).map(|e| e.w),
        }
    }

    /// Reset all dynamic arc closures and weight edits back to the original baseline CSR in `O(1)`.
    #[inline]
    pub fn reset_dynamic_weights(&mut self) {
        self.dyn_overlay = None;
    }

    #[inline]
    fn ensure_dyn_overlay(&mut self) -> &mut DynamicOverlay {
        let base = &self.csr;
        self.dyn_overlay
            .get_or_insert_with(|| DynamicOverlay::from_base(base))
    }

    /// Update `arc_id` in place (`f64::INFINITY` closes the arc) in `O(1)`, returning the
    /// previous weight.
    ///
    /// Weight increases and street closures (`new_w >= old_w` or `new_w == f64::INFINITY`)
    /// preserve 100% admissibility of any precomputed [`Landmarks`] with **`0 ns` update cost**.
    pub fn set_arc_weight(&mut self, arc_id: usize, new_w: f64) -> Result<f64, GraphError> {
        if arc_id >= self.csr.num_arcs() {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        let w = canon_dynamic_weight(new_w)?;
        let directed = self.directed;
        let ov = self.ensure_dyn_overlay();
        if !directed {
            ov.asymmetric_mutated = true;
        }
        Ok(ov.mutate_arc_raw(arc_id, w))
    }

    /// Close `arc_id` in place (`w = f64::INFINITY`) in `O(1)`, returning its previous weight.
    #[inline]
    pub fn close_arc(&mut self, arc_id: usize) -> Result<f64, GraphError> {
        self.set_arc_weight(arc_id, f64::INFINITY)
    }

    /// Update every parallel directed arc `u -> v` to `new_w`, returning how many arcs matched.
    pub fn set_edge_weight(&mut self, u: u32, v: u32, new_w: f64) -> Result<usize, GraphError> {
        let n = self.csr.num_nodes();
        if u >= n || v >= n {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        let w = canon_dynamic_weight(new_w)?;
        let s = self.csr.offsets()[u as usize] as usize;
        let e = self.csr.offsets()[u as usize + 1] as usize;
        let directed = self.directed;
        let ov = self.ensure_dyn_overlay();
        let mut count = 0usize;
        for ei in s..e {
            if ov.edges[ei].v == v {
                ov.mutate_arc_raw(ei, w);
                count += 1;
            }
        }
        if count > 0 && !directed && u != v {
            ov.asymmetric_mutated = true;
        }
        Ok(count)
    }

    /// Close every directed arc `u -> v` (`w = f64::INFINITY`) in `O(deg(u))`, returning matches.
    #[inline]
    pub fn close_edge(&mut self, u: u32, v: u32) -> Result<usize, GraphError> {
        self.set_edge_weight(u, v, f64::INFINITY)
    }

    /// Update both `u -> v` and `v -> u` directed arcs to `new_w`, preserving symmetry on
    /// undirected graphs and returning total arcs updated.
    pub fn set_undirected_edge_weight(
        &mut self,
        u: u32,
        v: u32,
        new_w: f64,
    ) -> Result<usize, GraphError> {
        let n = self.csr.num_nodes();
        if u >= n || v >= n {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        let w = canon_dynamic_weight(new_w)?;
        let su = self.csr.offsets()[u as usize] as usize;
        let eu = self.csr.offsets()[u as usize + 1] as usize;
        let sv = self.csr.offsets()[v as usize] as usize;
        let ev = self.csr.offsets()[v as usize + 1] as usize;
        let ov = self.ensure_dyn_overlay();
        let mut count = 0usize;
        for ei in su..eu {
            if ov.edges[ei].v == v {
                ov.mutate_arc_raw(ei, w);
                count += 1;
            }
        }
        if u != v {
            for ei in sv..ev {
                if ov.edges[ei].v == u {
                    ov.mutate_arc_raw(ei, w);
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    /// Close both `u -> v` and `v -> u` (`w = f64::INFINITY`) in place, preserving undirected
    /// symmetry and 100% [`Landmarks`] admissibility (`0 ns` landmark update).
    #[inline]
    pub fn close_undirected_edge(&mut self, u: u32, v: u32) -> Result<usize, GraphError> {
        self.set_undirected_edge_weight(u, v, f64::INFINITY)
    }

    /// Apply a batch of `(arc_id, new_w)` dynamic updates in place.
    pub fn update_arc_weights<I: IntoIterator<Item = (usize, f64)>>(
        &mut self,
        updates: I,
    ) -> Result<usize, GraphError> {
        let m = self.csr.num_arcs();
        let directed = self.directed;
        let ov = self.ensure_dyn_overlay();
        let mut count = 0usize;
        for (arc_id, raw_w) in updates {
            if arc_id >= m {
                return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
            }
            let w = canon_dynamic_weight(raw_w)?;
            ov.mutate_arc_raw(arc_id, w);
            count += 1;
        }
        if count > 0 && !directed {
            ov.asymmetric_mutated = true;
        }
        Ok(count)
    }

    /// Update undirected edge `(u, v)` to `new_w` and keep `landmarks` exact/admissible:
    /// - When `new_w >= old_w` (including street closure `f64::INFINITY`), performs **zero**
    ///   landmark work (`0 ns`) and returns `(updated_arcs, 0)`.
    /// - When `new_w < old_w`, triggers 64-lane incremental [`Landmarks::repair_undirected_edge_decrease`]
    ///   and returns `(updated_arcs, landmark_nodes_settled)`.
    pub fn set_undirected_edge_weight_with_landmarks(
        &mut self,
        landmarks: &mut Landmarks,
        u: u32,
        v: u32,
        new_w: f64,
    ) -> Result<(usize, usize), GraphError> {
        let n = self.csr.num_nodes();
        if u >= n || v >= n {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        let su = self.csr.offsets()[u as usize] as usize;
        let eu = self.csr.offsets()[u as usize + 1] as usize;
        let mut min_old = f64::INFINITY;
        for ei in su..eu {
            let e = match &self.dyn_overlay {
                Some(ov) => ov.edges[ei],
                None => self.csr.edges()[ei],
            };
            if e.v == v && e.w < min_old {
                min_old = e.w;
            }
        }
        let updated = self.set_undirected_edge_weight(u, v, new_w)?;
        if updated > 0 && new_w.is_finite() && new_w < min_old {
            let settled = if self.is_effectively_symmetric()
                && landmarks.is_symmetric()
                && landmarks.num_landmarks() <= 64
            {
                let edges = match &self.dyn_overlay {
                    Some(ov) => ov.edges.as_slice(),
                    None => self.csr.edges(),
                };
                landmarks.repair_symmetric_slices_decrease(
                    self.csr.offsets(),
                    edges,
                    u,
                    v,
                    new_w,
                )? as usize
            } else {
                let bi = self.bi_csr();
                with_workspace(|ws| landmarks.repair_undirected_edge_decrease(ws, bi, u, v, new_w))?
                    as usize
            };
            return Ok((updated, settled));
        }
        Ok((updated, 0))
    }

    // ========================================================================
    // Wave 2: Flat Batch Solvers, Hub-Rendezvous Join, Fluidics, RCSPP & VPAWS
    // ========================================================================

    /// Zero-fragmentation parallel Origin-Destination cost matrix writing row-major
    /// `sources.len() × targets.len()` directly into caller-owned `d_out` (zero `Vec<f64>` per-row
    /// heap allocations).
    pub fn od_cost_matrix_flat_into(
        &self,
        sources: &[u32],
        targets: &[u32],
        budget: f64,
        d_out: &mut [f64],
    ) -> Result<(), GraphError> {
        let ns = sources.len();
        let nt = targets.len();
        let total = ns
            .checked_mul(nt)
            .ok_or(GraphError::InvalidSpec("sources * targets overflow"))?;
        if d_out.len() < total {
            return Err(GraphError::InvalidSpec("d_out.len() < sources * targets"));
        }
        if ns == 0 || nt == 0 {
            return Ok(());
        }
        let csr = self.active_csr();
        let n = csr.num_nodes();
        for &s in sources {
            if s >= n {
                return Err(GraphError::Bpath(BpathError::BadSource(s)));
            }
        }
        for &t in targets {
            if t >= n {
                return Err(GraphError::Bpath(BpathError::BadTarget(t)));
            }
        }
        let nu = n as usize;
        let can_dense_u32 =
            !budget.is_finite() && csr.all_integer_weights() && csr.max_weight() <= u32::MAX as f64;

        let fill_row = |src: u32,
                        ws: &mut Workspace,
                        buf: &mut Vec<SettledEntry>,
                        d_buf: &mut Vec<f64>,
                        out_row: &mut [f64]|
         -> Result<(), BpathError> {
            if can_dense_u32 {
                if d_buf.len() < nu {
                    d_buf.resize(nu, f64::INFINITY);
                }
                backend::solve(
                    ws,
                    csr,
                    &[src],
                    None,
                    &Options::default(),
                    &mut d_buf[..nu],
                    None,
                    None,
                )?;
                for (ti, &t) in targets.iter().enumerate() {
                    out_row[ti] = d_buf[t as usize];
                }
                return Ok(());
            }
            let opts = Options {
                budget,
                bound_mode: BoundMode::Inclusive,
                targets,
                target_stop: TargetStop::All,
                ..Options::default()
            };
            backend::query_sparse(ws, csr, &[src], None, &opts, buf)?;
            for (ti, &t) in targets.iter().enumerate() {
                out_row[ti] = ws.sparse_node(t).map_or(f64::INFINITY, |(d, _, _)| d);
            }
            Ok(())
        };

        if ns >= 2 && crate::pool::effective_threads() > 1 {
            #[derive(Clone, Copy)]
            struct RowPtr(*mut f64);
            unsafe impl Send for RowPtr {}
            unsafe impl Sync for RowPtr {}
            impl RowPtr {
                #[inline(always)]
                unsafe fn row_slice(self, row: usize, stride: usize) -> &'static mut [f64] {
                    unsafe { core::slice::from_raw_parts_mut(self.0.add(row * stride), stride) }
                }
            }
            let ptr = RowPtr(d_out.as_mut_ptr());
            let res = crate::pool::global_pool().par_map_indexed(ns, 2, &|i,
                                                                          tls: &mut Option<(
                Workspace,
                Vec<SettledEntry>,
                Vec<f64>,
            )>| {
                let (ws, buf, d_buf) = tls
                    .get_or_insert_with(|| (Workspace::with_capacity(nu), Vec::new(), Vec::new()));
                let row = unsafe { ptr.row_slice(i, nt) };
                fill_row(sources[i], ws, buf, d_buf, row)
            });
            for r in res {
                r?;
            }
            Ok(())
        } else {
            with_workspace(|ws| {
                let mut buf = Vec::new();
                let mut d_buf = Vec::new();
                for (i, &s) in sources.iter().enumerate() {
                    fill_row(
                        s,
                        ws,
                        &mut buf,
                        &mut d_buf,
                        &mut d_out[i * nt..(i + 1) * nt],
                    )?;
                }
                Ok(())
            })
        }
    }

    /// Multi-threaded dense/bounded batch SSSP writing `(sources.len(), num_nodes())` directly into
    /// `d_out` and optional `pr_out` on [`crate::pool::global_pool`].
    pub fn solve_batch_into(
        &self,
        sources: &[u32],
        opts: &Options<'_>,
        no_pred_sentinel: i32,
        d_out: &mut [f64],
        pr_out: Option<&mut [i32]>,
    ) -> Result<(), GraphError> {
        Ok(graph_wave2::solve_batch(
            self.active_csr(),
            sources,
            opts,
            no_pred_sentinel,
            d_out,
            pr_out,
        )?)
    }

    /// Multi-threaded `8 B/arc` `f32` batch SSSP over [`JsonGraph::compact_csr`] writing
    /// `(sources.len(), num_nodes())` directly into `d_out` and optional `pr_out`.
    pub fn solve_batch_compact_into(
        &self,
        sources: &[u32],
        no_pred_sentinel: i32,
        d_out: &mut [f32],
        pr_out: Option<&mut [i32]>,
    ) -> Result<(), GraphError> {
        let cg = self.compact_csr()?;
        Ok(graph_wave2::solve_batch_compact(
            cg,
            sources,
            no_pred_sentinel,
            d_out,
            pr_out,
        )?)
    }

    /// Build a canonical row-sorted sparse / $k$-NN neighborhood CSR (`indptr`, `indices`, `data`)
    /// in parallel across `sources` within optional `budget`.
    pub fn knn_csr(
        &self,
        sources: &[u32],
        k: usize,
        budget: f64,
        include_self: bool,
    ) -> Result<SparseBatchCsr, GraphError> {
        let max_settled = if k > 0 {
            u32::try_from(k.saturating_add(usize::from(!include_self))).unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        let opts = Options {
            budget,
            bound_mode: BoundMode::Inclusive,
            max_settled,
            ..Options::default()
        };
        Ok(graph_wave2::sparse_batch_csr(
            self.active_csr(),
            sources,
            &opts,
            k,
            include_self,
        )?)
    }

    /// Sparse bidirectional Hub-Rendezvous Origin-Destination join (Theorem 52) within finite
    /// `budget`, expanding forward cones from `sources` up to `budget / 2` and reverse cones from
    /// `targets` up to `budget - budget / 2` in parallel with exact discrete bridge-arc checking.
    pub fn od_rendezvous_sparse(
        &self,
        sources: &[u32],
        targets: &[u32],
        budget: f64,
    ) -> Result<HubRendezvousResult, GraphError> {
        if self.is_effectively_symmetric() {
            let csr = self.active_csr();
            Ok(graph_wave2::od_rendezvous_sparse_csrs(
                csr, csr, sources, targets, budget,
            )?)
        } else {
            let bi = self.bi_csr();
            Ok(graph_wave2::od_rendezvous_sparse_csrs(
                bi.forward(),
                bi.reverse(),
                sources,
                targets,
                budget,
            )?)
        }
    }

    /// Dense `sources.len() × targets.len()` row-major bounded Origin-Destination distance matrix
    /// written directly into caller buffer `d_out` via Theorem-52 Hub-Rendezvous cones with zero
    /// intermediate COO allocations (unreachable/over-budget pairs filled with `f64::INFINITY`).
    pub fn od_cost_matrix_rendezvous_into(
        &self,
        sources: &[u32],
        targets: &[u32],
        budget: f64,
        d_out: &mut [f64],
    ) -> Result<(), GraphError> {
        if self.is_effectively_symmetric() {
            let csr = self.active_csr();
            Ok(graph_wave2::od_rendezvous_dense_csrs_into(
                csr, csr, sources, targets, budget, d_out,
            )?)
        } else {
            let bi = self.bi_csr();
            Ok(graph_wave2::od_rendezvous_dense_csrs_into(
                bi.forward(),
                bi.reverse(),
                sources,
                targets,
                budget,
                d_out,
            )?)
        }
    }

    /// Dense `sources.len() × targets.len()` row-major bounded Origin-Destination distance matrix
    /// powered by Theorem-52 [`JsonGraph::od_cost_matrix_rendezvous_into`] (unreachable/over-budget
    /// pairs filled with `f64::INFINITY`).
    pub fn od_cost_matrix_rendezvous(
        &self,
        sources: &[u32],
        targets: &[u32],
        budget: f64,
    ) -> Result<Vec<f64>, GraphError> {
        let total = sources
            .len()
            .checked_mul(targets.len())
            .ok_or(GraphError::InvalidSpec("sources * targets overflow"))?;
        let mut out = vec![f64::INFINITY; total];
        self.od_cost_matrix_rendezvous_into(sources, targets, budget, &mut out)?;
        Ok(out)
    }

    /// Build a scale-calibrated directed Tesla valvular conduit [`JsonGraph`] where `potentials`
    /// is linearly normalized so mean `|phi[v] - phi[u]|` matches `mean_weight()`.
    pub fn tesla_valve_calibrated_graph(
        &self,
        potentials: &[f64],
        cfg: &TeslaValveConfig,
    ) -> Result<(Self, Vec<f64>, TeslaValveStats), GraphError> {
        let csr = self.active_csr();
        if potentials.len() < csr.num_nodes() as usize {
            return Err(GraphError::InvalidSpec("potentials.len() < num_nodes"));
        }
        let (tv_csr, cal, stats) =
            graph_wave2::build_calibrated_tesla_valve_graph(csr, potentials, cfg)?;
        Ok((self.clone_topology_with_csr(tv_csr, true), cal, stats))
    }

    /// Build an automatic passive Tesla-valvular radial escape [`JsonGraph`] radiating outward
    /// from `core_seeds` (`phi[v] = d(core_seeds -> v)`).
    pub fn tesla_escape_graph(
        &self,
        core_seeds: &[u32],
        cfg: &TeslaValveConfig,
    ) -> Result<(Self, Vec<f64>, TeslaValveStats), GraphError> {
        let csr = self.active_csr();
        let (tv_csr, phi, stats) =
            with_workspace(|ws| graph_wave2::build_tesla_escape_graph(ws, csr, core_seeds, cfg))?;
        Ok((self.clone_topology_with_csr(tv_csr, true), phi, stats))
    }

    /// Route an escape path `src -> dst` across the passive Tesla-valvular escape field radiating
    /// outward from `core_seeds`.
    pub fn route_tesla_escape(
        &self,
        core_seeds: &[u32],
        src: u32,
        dst: u32,
        cfg: &TeslaValveConfig,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| {
            Ok(graph_wave2::route_tesla_escape(
                ws, csr, core_seeds, src, dst, cfg,
            )?)
        })
    }

    // ========================================================================
    // Wave 3: Occ3 Peeling, Wasserstein-1 OT, Multi-Portal Laguerre, 2/3-Switch
    //         Districting, `graph6` + `POPCNT` Motif Audit, Pseudotime & Geo GJK
    // ========================================================================

    /// Single-pass $O(|V| + |E|)$ `Occ3Tree` XOR-leaf degree-1 tree peeling, isolating the
    /// cyclic $\ge 2$-core and leaf-to-root parent tree hierarchy.
    #[must_use]
    pub fn peel_leaf_trees(&self) -> Occ3PeelResult {
        graph_wave3::occ3_singleton_peel(self.active_csr())
    }

    /// Solve semi-discrete Wasserstein-1 Optimal Transport between `sites` (`site_target_masses`)
    /// and vertex measure `vertex_masses` (`len == num_nodes()`).
    pub fn wasserstein1_ot(
        &self,
        sites: &[u32],
        site_target_masses: &[f64],
        vertex_masses: &[f64],
        max_sweeps: usize,
    ) -> Result<WassersteinOtResult, GraphError> {
        Ok(graph_wave3::wasserstein1_ot_solve(
            self.active_csr(),
            sites,
            site_target_masses,
            vertex_masses,
            max_sweeps,
        )?)
    }

    /// Project multi-anchor facilities or GeoJSON polygon portals simultaneously in a single
    /// signed-seed wavefront, eliminating 1-edge point-snap detour distortion.
    pub fn multi_portal_laguerre(
        &self,
        portals: &[PortalSpec<'_>],
        node_demand: Option<&[f64]>,
        budget: Option<f64>,
        point_snap_only: bool,
    ) -> Result<MultiPortalSolution, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| {
            Ok(graph_wave3::multi_portal_laguerre_solve(
                ws,
                csr,
                portals,
                node_demand,
                budget,
                point_snap_only,
            )?)
        })
    }

    /// Partition `self` into `k` capacity-balanced territories via `solve_batch` +
    /// [`kantorovich_gs_potentials`] + Critical-Horizon `2-switch` / Kempe `3-switch` relays.
    pub fn balanced_partition(
        &self,
        sites: Option<&[u32]>,
        k: usize,
        vertex_weights: Option<&[f64]>,
        capacities: Option<&[f64]>,
        mode: DistrictMode,
    ) -> Result<BalancedPartitionResult, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| {
            Ok(graph_wave3::balanced_graph_partition(
                ws,
                csr,
                sites,
                k,
                vertex_weights,
                capacities,
                mode,
            )?)
        })
    }

    /// Export this graph's active undirected simple topology into canonical Brendan McKay `graph6`
    /// ASCII format (`num_nodes() <= 258,047`).
    pub fn to_graph6(&self) -> Result<String, GraphError> {
        Ok(graph_wave3::graph6_encode(self.active_csr())?)
    }

    /// Construct an undirected unit-weight [`JsonGraph`] from a Brendan McKay `graph6` ASCII string.
    pub fn from_graph6(g6: &str) -> Result<Self, GraphError> {
        let csr = graph_wave3::graph6_decode(g6)?;
        Ok(Self::from_csr(csr, false))
    }

    /// Bit-parallel 64-bit `POPCNT` / `CSA64` structural motif & FNV-1a64 certificate audit
    /// (exact triangles, 4-cycles, and maximum common neighbors).
    #[must_use]
    pub fn audit_motifs_bitparallel(&self) -> GraphMotifAudit {
        graph_wave3::audit_motifs_bitparallel(self.active_csr())
    }

    /// Multi-waypoint Wanderlust/Palantir geodesic pseudotime ordering anchored at `root`.
    pub fn pseudotime(
        &self,
        root: u32,
        num_waypoints: usize,
        precision: PseudotimePrecision,
        max_iter: usize,
        tol: f64,
    ) -> Result<PseudotimeResult, GraphError> {
        let csr = self.active_csr();
        with_workspace(|ws| {
            Ok(graph_wave3::pseudotime_solve(
                ws,
                csr,
                root,
                num_waypoints,
                precision,
                max_iter,
                tol,
            )?)
        })
    }

    /// Filter GeoJSON graph vertices inside an arbitrary (convex or non-convex) polygon `ring`
    /// using zero-heap Shewchuk/Dekker [`crate::geo_exact::point_in_polygon_exact`].
    pub fn nodes_in_polygon_exact(
        &self,
        ring: &[[f64; 2]],
        include_boundary: bool,
    ) -> Result<Vec<u32>, GraphError> {
        let coords = self.coords.as_ref().ok_or(GraphError::InvalidSpec(
            "nodes_in_polygon_exact requires a GeoJSON spatial graph with vertex coordinates",
        ))?;
        let mut out = Vec::new();
        for (i, &(lon, lat)) in coords.iter().enumerate() {
            let cls = crate::geo_exact::point_in_polygon_exact([lon, lat], ring);
            if cls > 0 || (include_boundary && cls == 0) {
                out.push(i as u32);
            }
        }
        Ok(out)
    }

    /// Filter GeoJSON graph vertices within planar Euclidean distance `<= max_distance` of a
    /// convex polygon/corridor `convex_poly` using `SV-GJK++` with a persistent 48-byte `DSS`
    /// separating-hyperplane warm-start cache (`95%+` 1-probe early exits on coherent streets),
    /// returning `(node_id, exact_planar_distance)` pairs alongside total `dss_early_exits`.
    pub fn nodes_within_convex_polygon_gjk(
        &self,
        convex_poly: &[[f64; 2]],
        max_distance: f64,
    ) -> Result<(Vec<(u32, f64)>, usize), GraphError> {
        let coords = self.coords.as_ref().ok_or(GraphError::InvalidSpec(
            "nodes_within_convex_polygon_gjk requires a GeoJSON spatial graph",
        ))?;
        if convex_poly.is_empty() || !max_distance.is_finite() || max_distance < 0.0 {
            return Err(GraphError::InvalidSpec(
                "convex_poly must be non-empty and max_distance >= 0.0",
            ));
        }
        let mut cache = crate::geo_exact::SimplexCache48::default();
        let mut hits = Vec::new();
        let mut dss_exits = 0usize;
        for (i, &(lon, lat)) in coords.iter().enumerate() {
            let pt = [[lon, lat]];
            // When max_distance == 0, DSS separating hyperplane immediately prunes in 1 dot-product probe!
            let use_cache = if max_distance == 0.0 {
                Some(&mut cache)
            } else {
                None
            };
            if let Some(cert) =
                crate::geo_exact::sv_gjk_convex_polygons_2d(convex_poly, &pt, 1e-9, 32, use_cache)
            {
                if cert.dss_early_exit {
                    dss_exits += 1;
                }
                if cert.distance <= max_distance + 1e-9 {
                    hits.push((i as u32, cert.distance));
                }
            }
        }
        Ok((hits, dss_exits))
    }

    /// Exact Resource-Constrained Shortest Path (`RCSPP`) minimizing `self` (cost) subject to
    /// cumulative `resource_graph` weight `<= max_resource`, using dual sublinear resource cones
    /// and adaptive Meet-in-the-Middle Pareto join ([`adaptive_mitm_rcspp`]).
    pub fn shortest_path_rcspp(
        &self,
        resource_graph: &JsonGraph,
        src: u32,
        dst: u32,
        max_resource: f64,
    ) -> Result<Option<RcsppSolution>, GraphError> {
        let cost_csr = self.active_csr();
        if resource_graph.is_effectively_symmetric() {
            let res_csr = resource_graph.active_csr();
            with_workspace(|ws| {
                Ok(graph_wave2::adaptive_mitm_rcspp(
                    ws,
                    cost_csr,
                    res_csr,
                    res_csr,
                    src,
                    dst,
                    max_resource,
                )?)
            })
        } else {
            let res_bi = resource_graph.bi_csr();
            with_workspace(|ws| {
                Ok(graph_wave2::adaptive_mitm_rcspp(
                    ws,
                    cost_csr,
                    res_bi.forward(),
                    res_bi.reverse(),
                    src,
                    dst,
                    max_resource,
                )?)
            })
        }
    }

    /// Negotiated PAWS ([`HorizonVPAWS`]) congestion-free / capacitated multi-flow router over
    /// `self`.
    pub fn route_capacitated_flows_vpaws(
        &self,
        demands: &[FlowDemand],
        arc_capacities: Option<&[i64]>,
        max_iters: usize,
        penalty_gain: f64,
    ) -> Result<CapacitatedRoutingResult, GraphError> {
        Ok(graph_breakout::route_capacitated_flows_vpaws(
            self.active_csr(),
            demands,
            arc_capacities,
            max_iters,
            penalty_gain,
        )?)
    }

    /// Route unit-demand **arc-disjoint** paths for `pairs` `(src, dst)` using negotiated
    /// `HorizonVPAWS` rip-up & reroute.
    pub fn route_disjoint_paths_vpaws(
        &self,
        pairs: &[(u32, u32)],
        max_iters: usize,
    ) -> Result<CapacitatedRoutingResult, GraphError> {
        let demands: Vec<FlowDemand> = pairs
            .iter()
            .map(|&(src, dst)| FlowDemand {
                src,
                dst,
                demand: 1,
            })
            .collect();
        self.route_capacitated_flows_vpaws(&demands, None, max_iters, 2.0)
    }
}

const AUTO_KNN_NBR: usize = 4;

/// Fold a 512-bit [`JsonSig512`] into a locality-preserving 64-bit Gray-coded key via SIMD/SWAR
/// byte-nonzero detection across all eight `u64` words.
#[inline(always)]
fn fold_sig_gray64(sig: &JsonSig512) -> u64 {
    crate::bpath_prim::fold_sig_gray64_words(sig.as_words())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn scatter_knn_hamming_avx512(
    sigs: &[JsonSig512],
    pairs: &[(u64, u32)],
    off_ptr: *mut u32,
    edg_ptr: *mut Edge,
) {
    use core::arch::x86_64::*;
    let n = pairs.len();
    let mut ring = [[0u64; 8]; AUTO_KNN_NBR];
    for q in 0..n {
        let cur = unsafe {
            *sigs
                .get_unchecked(pairs.get_unchecked(q).1 as usize)
                .as_words()
        };
        let v_cur = unsafe { _mm512_loadu_si512(cur.as_ptr().cast::<__m512i>()) };
        let lo = q.saturating_sub(AUTO_KNN_NBR);
        for p in lo..q {
            let v_prev = unsafe { _mm512_loadu_si512(ring[p & 3].as_ptr().cast::<__m512i>()) };
            let d = (_mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(v_prev, v_cur)))
                as u32) as f64;
            unsafe {
                let hp = *off_ptr.add(p);
                *off_ptr.add(p) = hp + 1;
                edg_ptr.add(hp as usize).write(Edge { w: d, v: q as u32 });
                let hq = *off_ptr.add(q);
                *off_ptr.add(q) = hq + 1;
                edg_ptr.add(hq as usize).write(Edge { w: d, v: p as u32 });
            }
        }
        ring[q & 3] = cur;
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "popcnt")]
unsafe fn scatter_knn_hamming_popcnt(
    sigs: &[JsonSig512],
    pairs: &[(u64, u32)],
    off_ptr: *mut u32,
    edg_ptr: *mut Edge,
) {
    let n = pairs.len();
    let mut ring = [[0u64; 8]; AUTO_KNN_NBR];
    for q in 0..n {
        let cur = unsafe {
            *sigs
                .get_unchecked(pairs.get_unchecked(q).1 as usize)
                .as_words()
        };
        let lo = q.saturating_sub(AUTO_KNN_NBR);
        for p in lo..q {
            let d = crate::bpath_prim::sig512_hamming_words_scalar(&ring[p & 3], &cur) as f64;
            unsafe {
                let hp = *off_ptr.add(p);
                *off_ptr.add(p) = hp + 1;
                edg_ptr.add(hp as usize).write(Edge { w: d, v: q as u32 });
                let hq = *off_ptr.add(q);
                *off_ptr.add(q) = hq + 1;
                edg_ptr.add(hq as usize).write(Edge { w: d, v: p as u32 });
            }
        }
        ring[q & 3] = cur;
    }
}

unsafe fn scatter_knn_hamming_portable(
    sigs: &[JsonSig512],
    pairs: &[(u64, u32)],
    off_ptr: *mut u32,
    edg_ptr: *mut Edge,
) {
    let n = pairs.len();
    let mut ring = [[0u64; 8]; AUTO_KNN_NBR];
    for q in 0..n {
        let cur = unsafe {
            *sigs
                .get_unchecked(pairs.get_unchecked(q).1 as usize)
                .as_words()
        };
        let lo = q.saturating_sub(AUTO_KNN_NBR);
        for p in lo..q {
            let d = crate::bpath_prim::sig512_hamming_words(&ring[p & 3], &cur) as f64;
            unsafe {
                let hp = *off_ptr.add(p);
                *off_ptr.add(p) = hp + 1;
                edg_ptr.add(hp as usize).write(Edge { w: d, v: q as u32 });
                let hq = *off_ptr.add(q);
                *off_ptr.add(q) = hq + 1;
                edg_ptr.add(hq as usize).write(Edge { w: d, v: p as u32 });
            }
        }
        ring[q & 3] = cur;
    }
}

impl PackBuilder {
    /// Automatically cluster an NDJSON stream into signature-coherent `.tvj` blocks WITHOUT a
    /// manual `route_key` function, using `bpath-simd`'s `Dial2` dense SIMD Voronoi partitioning
    /// over a cache-sequential Hamming-distance CSR graph of 512-bit [`JsonSig512`] signatures.
    ///
    /// Returns the number of Voronoi clusters created.
    pub fn add_ndjson_auto_clustered(
        &mut self,
        ndjson: &[u8],
        target_block_bytes: usize,
    ) -> Result<usize, GraphError> {
        let target = target_block_bytes.max(4096);
        let base_ptr = ndjson.as_ptr() as usize;
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity((ndjson.len() / 96).max(64));
        let mut pos = 0usize;
        let mut total_bytes = 0usize;
        while pos < ndjson.len() {
            let nl =
                crate::byte_scan::memchr_newline(&ndjson[pos..]).map_or(ndjson.len(), |r| pos + r);
            let mut line = &ndjson[pos..nl];
            if line.last() == Some(&b'\r') {
                line = &line[..line.len() - 1];
            }
            if !line.is_empty() {
                let off = (line.as_ptr() as usize) - base_ptr;
                spans.push((off, line.len()));
                total_bytes += line.len() + 1;
            }
            pos = if nl < ndjson.len() {
                nl + 1
            } else {
                ndjson.len()
            };
        }
        let n = spans.len();
        if n == 0 {
            return Ok(0);
        }
        if n == 1 {
            let mut arena = crate::bpath_prim::SwarBucketArena::with_buckets(1, 1);
            arena.push_fifo(0, 0);
            self.commit_clustered_spans(ndjson, &spans, &arena, &[0], target);
            return Ok(1);
        }
        let nu32 =
            u32::try_from(n).map_err(|_| GraphError::Bpath(BpathError::VertexOutOfBounds))?;
        if nu32 == NO_NODE {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }

        let mut sigs: Vec<JsonSig512> = Vec::with_capacity(n);
        let mut pairs: Vec<(u64, u32)> = Vec::with_capacity(n);
        if n >= 2048 && crate::pool::effective_threads() > 1 {
            let s_ref = spans.as_slice();
            let built = crate::pool::global_pool().par_map_indexed(n, 256, &|i, _: &mut ()| {
                let (off, len) = s_ref[i];
                let sig = build_sig512(&ndjson[off..off + len]);
                let key = fold_sig_gray64(&sig);
                (sig, key)
            });
            for (i, (sig, key)) in built.into_iter().enumerate() {
                sigs.push(sig);
                pairs.push((key, i as u32));
            }
        } else {
            for (i, &(off, len)) in spans.iter().enumerate() {
                let sig = build_sig512(&ndjson[off..off + len]);
                let key = fold_sig_gray64(&sig);
                sigs.push(sig);
                pairs.push((key, i as u32));
            }
        }

        let mut radix_scratch: Vec<(u64, u32)> = Vec::with_capacity(if n >= 64 { n } else { 0 });
        crate::bpath_prim::radix_sort_u64_u32(&mut pairs, &mut radix_scratch);
        drop(radix_scratch);

        // Single-buffer exclusive prefix sum + zero-memset CSR edge scatter (`bpath-rs v0.5.0`).
        let mut offset = Vec::with_capacity(n + 1);
        let mut acc = 0u32;
        for p in 0..n {
            offset.push(acc);
            let deg = (p.min(AUTO_KNN_NBR) + (n - 1 - p).min(AUTO_KNN_NBR)) as u32;
            acc = acc
                .checked_add(deg)
                .ok_or(GraphError::Bpath(BpathError::VertexOutOfBounds))?;
        }
        offset.push(acc);

        let mut edges: Vec<Edge> = Vec::with_capacity(acc as usize);
        // SAFETY: `offset[0..n]` holds exact disjoint write cursors summing to `acc`, and every
        // `(p, q)` pair with `0 < q - p <= AUTO_KNN_NBR` writes one forward and one reverse slot.
        unsafe {
            let off_ptr = offset.as_mut_ptr();
            let edg_ptr = edges.as_mut_ptr();
            #[cfg(target_arch = "x86_64")]
            if crate::detect::avx512vpopcntdq() {
                scatter_knn_hamming_avx512(&sigs, &pairs, off_ptr, edg_ptr);
            } else if crate::detect::bmi2_popcnt() {
                scatter_knn_hamming_popcnt(&sigs, &pairs, off_ptr, edg_ptr);
            } else {
                scatter_knn_hamming_portable(&sigs, &pairs, off_ptr, edg_ptr);
            }
            #[cfg(target_arch = "x86")]
            if crate::detect::bmi2_popcnt() {
                scatter_knn_hamming_popcnt(&sigs, &pairs, off_ptr, edg_ptr);
            } else {
                scatter_knn_hamming_portable(&sigs, &pairs, off_ptr, edg_ptr);
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
            {
                scatter_knn_hamming_portable(&sigs, &pairs, off_ptr, edg_ptr);
            }
            edges.set_len(acc as usize);
        }
        drop(sigs);
        offset.copy_within(0..n, 1);
        offset[0] = 0;
        let csr = CsrGraph::from_raw_csr(nu32, offset, edges)?;

        let k_clusters = (total_bytes.div_ceil(target)).clamp(1, n);
        let mut seeds: Vec<u32> = Vec::with_capacity(k_clusters);
        let mut root_to_cluster = vec![u32::MAX; n];
        for c in 0..k_clusters {
            let s = (((c * n + n / 2) / k_clusters).min(n - 1)) as u32;
            if root_to_cluster[s as usize] == u32::MAX {
                root_to_cluster[s as usize] = seeds.len() as u32;
                seeds.push(s);
            }
        }
        let num_clusters = seeds.len();
        let total_buckets = num_clusters + 1;
        let mut arena = crate::bpath_prim::SwarBucketArena::with_buckets(total_buckets, n);
        with_dense_tls(n, |ws, d_buf, _, root_buf| -> Result<(), BpathError> {
            backend::solve(
                ws,
                &csr,
                &seeds,
                None,
                &Options::default(),
                d_buf,
                None,
                Some(root_buf),
            )?;
            for (p, &(_, doc_idx)) in pairs.iter().enumerate() {
                let r = root_buf[p] as usize;
                let cid = if r < n && root_to_cluster[r] != u32::MAX {
                    root_to_cluster[r] as usize
                } else {
                    num_clusters
                };
                arena.push_fifo(cid, doc_idx);
            }
            Ok(())
        })?;
        let ordered: Vec<usize> = (0..total_buckets).collect();
        self.commit_clustered_spans(ndjson, &spans, &arena, &ordered, target);
        Ok(num_clusters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tesla::JsonMask;
    use std::fmt::Write as _;

    #[test]
    fn ndjson_edges_and_venturi_store_graph_queries_and_od_matrix() {
        let ndjson = concat!(
            "{\"src\":\"A\",\"dst\":\"B\",\"w\":4.0,\"meta\":\"x\"}\n",
            "{\"src\":\"A\",\"dst\":\"C\",\"w\":2.0,\"meta\":\"y\"}\n",
            "{\"src\":\"C\",\"dst\":\"B\",\"w\":1.0,\"meta\":\"z\"}\n",
            "{\"src\":\"B\",\"dst\":\"D\",\"w\":5.0,\"meta\":\"w\"}\n",
            "{\"src\":\"C\",\"dst\":\"D\",\"w\":8.0,\"meta\":\"v\"}\n",
            "{\"src\":\"D\",\"dst\":\"E\",\"w\":1.0,\"meta\":\"u\"}\n",
        );

        let g = JsonGraph::from_ndjson_edges(ndjson, "/src", "/dst", Some("/w"), true).unwrap();
        assert_eq!(g.num_nodes(), 5);
        assert_eq!(g.num_edges(), 6);
        assert!(g.is_directed());

        let (cost, path) = g.shortest_path_by_name("A", "E").unwrap().unwrap();
        assert_eq!(cost, 9.0);
        assert_eq!(path, vec!["A", "C", "B", "D", "E"]);

        let a = g.node_id("A").unwrap();
        let e = g.node_id("E").unwrap();
        let (res, dd) = g.driving_distance(&[a], 3.5).unwrap();
        assert_eq!(res.settled_count, 3);
        assert_eq!(dd.len(), 3);

        let (kres, knn) = g.k_nearest(&[a], 2, f64::INFINITY).unwrap();
        assert_eq!(kres.settled_count, 2);
        assert_eq!(knn[0].v, a);
        assert_eq!(knn[1].v, g.node_id("C").unwrap());

        let gu = JsonGraph::from_ndjson_edges(ndjson, "/src", "/dst", Some("/w"), false).unwrap();
        let au = gu.node_id("A").unwrap();
        let eu = gu.node_id("E").unwrap();
        let du = gu.node_id("D").unwrap();
        let (_, vor) = gu
            .voronoi(&[au, eu], Some(&[0.0, -3.0]), f64::INFINITY)
            .unwrap();
        let d_entry = vor.iter().find(|x| x.v == du).unwrap();
        assert_eq!(d_entry.root, eu);
        assert_eq!(d_entry.d, -2.0); // -3.0 + 1.0

        let mat = g
            .od_cost_matrix_par(&[a, e], &[a, e], f64::INFINITY)
            .unwrap();
        assert_eq!(mat[0][0], 0.0);
        assert_eq!(mat[0][1], 9.0);
        assert_eq!(mat[1][0], f64::INFINITY);
        assert_eq!(mat[1][1], 0.0);

        let mut store = VenturiStore::new();
        store.ingest_ndjson(ndjson).unwrap();
        let gv = JsonGraph::from_venturi_store(&store, "/src", "/dst", Some("/w"), true).unwrap();
        let (vcost, vpath) = gv.shortest_path_by_name("A", "E").unwrap().unwrap();
        assert_eq!(vcost, cost);
        assert_eq!(vpath, path);

        let u32_nd =
            "{\"u\":0,\"v\":1,\"w\":3}\n{\"u\":1,\"v\":2,\"w\":4}\n{\"u\":0,\"v\":2,\"w\":10}\n";
        let gi = JsonGraph::from_ndjson_u32_edges(u32_nd, "/u", "/v", Some("/w"), true).unwrap();
        let (ic, ip) = gi.shortest_path(0, 2).unwrap().unwrap();
        assert_eq!(ic, 7.0);
        assert_eq!(ip, vec![0, 1, 2]);
    }

    #[test]
    fn geojson_linestrings_and_auto_clustered_pack_pruning() {
        let geojson = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"name": "main_st"},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"name": "branch_ave"},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[1.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
                    }
                }
            ]
        }"#;
        let gg = JsonGraph::from_geojson_linestrings(geojson, GeoMetric::Euclidean, false).unwrap();
        assert_eq!(gg.num_nodes(), 4);
        let p0 = gg.node_id("0.000000,0.000000").unwrap();
        let p3 = gg.node_id("1.000000,1.000000").unwrap();
        let (dist, path) = gg.shortest_path(p0, p3).unwrap().unwrap();
        assert!((dist - 2.0).abs() < 1e-9);
        assert_eq!(path.len(), 3);
        assert_eq!(gg.node_coord(p3), Some((1.0, 1.0)));

        let g_hav =
            JsonGraph::from_geojson_linestrings(geojson, GeoMetric::HaversineMetersInt, false)
                .unwrap();
        let (hdist, _) = g_hav
            .shortest_path(
                g_hav.node_id("0.000000,0.000000").unwrap(),
                g_hav.node_id("2.000000,0.000000").unwrap(),
            )
            .unwrap()
            .unwrap();
        assert!(hdist > 200_000.0 && hdist < 230_000.0);

        let mut nd = String::new();
        for i in 0..4000usize {
            let (svc, msg) = match i % 20 {
                0 => ("billing_critical_alert", "payment_gateway_timeout_xyz"),
                k => (
                    "telemetry_routine",
                    if k % 2 == 0 {
                        "heartbeat_ok_alpha"
                    } else {
                        "metrics_flush_beta"
                    },
                ),
            };
            let _ = writeln!(
                nd,
                "{{\"id\":{i},\"service\":\"{svc}\",\"msg\":\"{msg}\",\"seq\":{}}}",
                i * 13
            );
        }
        let mut unclustered = PackBuilder::new();
        unclustered.add_ndjson_blocks(nd.as_bytes(), 16 * 1024);
        let store_un = unclustered.finish();

        let mut auto_b = PackBuilder::new();
        let clusters = auto_b
            .add_ndjson_auto_clustered(nd.as_bytes(), 16 * 1024)
            .unwrap();
        assert!(clusters >= 2);
        let store_auto = auto_b.finish();

        let qsig = build_sig512(b"payment_gateway_timeout_xyz");
        let mask = JsonMask::literal(b"payment_gateway_timeout_xyz").unwrap();
        let (hits_un, st_un) = store_un
            .block_query(Some(&qsig), Some(&mask), |_, _, _, _| Some(()))
            .unwrap();
        let (hits_auto, st_auto) = store_auto
            .block_query(Some(&qsig), Some(&mask), |_, _, _, _| Some(()))
            .unwrap();
        assert_eq!(hits_un.len(), 200);
        assert_eq!(hits_auto.len(), 200);
        assert!(
            st_auto.pruned_docs > st_un.pruned_docs,
            "auto-clustered Voronoi blocks should prune strictly more blocks: auto={st_auto:?} vs un={st_un:?}"
        );
        clear_tls_workspace();
    }

    #[test]
    fn bytes_constructors_dense_voronoi_coords_and_gray_swar() {
        let nd_lbl = concat!(
            "{\"src\":\"S\",\"dst\":\"A\",\"w\":3}\n",
            "{\"src\":\"A\",\"dst\":\"T\",\"w\":4}\n",
            "{\"src\":\"S\",\"dst\":\"T\",\"w\":12}\n",
        );
        let gl =
            JsonGraph::from_ndjson_edges_bytes(nd_lbl.as_bytes(), "/src", "/dst", Some("/w"), true)
                .unwrap();
        let (lc, lp) = gl.shortest_path_by_name("S", "T").unwrap().unwrap();
        assert_eq!(lc, 7.0);
        assert_eq!(lp, vec!["S", "A", "T"]);

        let nd_u32 = "{\"u\":0,\"v\":1,\"w\":5}\n{\"u\":1,\"v\":2,\"w\":6}\n{\"u\":2,\"v\":3,\"w\":2}\n{\"u\":0,\"v\":3,\"w\":99}\n";
        let gu = JsonGraph::from_ndjson_u32_edges_bytes(
            nd_u32.as_bytes(),
            "/u",
            "/v",
            Some("/w"),
            false,
        )
        .unwrap();

        let (res_s, d_s, pr_s) = gu.sssp(0).unwrap();
        let mut d_into = vec![0.0; gu.num_nodes() as usize];
        let mut pr_into = vec![NO_NODE; gu.num_nodes() as usize];
        let res_into = gu.sssp_into(0, &mut d_into, Some(&mut pr_into)).unwrap();
        assert_eq!(res_into.settled_count, res_s.settled_count);
        assert_eq!(d_into, d_s);
        assert_eq!(pr_into, pr_s);
        assert!(gu.sssp_into(0, &mut [0.0; 2], None).is_err());

        let (vres, vlist) = gu.voronoi(&[0, 3], None, f64::INFINITY).unwrap();
        let (pres, pd, proot) = gu.voronoi_partitions(&[0, 3], None).unwrap();
        assert_eq!(vres.settled_count, pres.settled_count);
        for e in &vlist {
            assert_eq!(pd[e.v as usize], e.d);
            assert_eq!(proot[e.v as usize], e.root);
        }

        let (win, ncost, npath) = gu.nearest_seed(&[0, 3], 2, f64::INFINITY).unwrap().unwrap();
        assert_eq!(win, 3);
        assert_eq!(ncost, 2.0);
        assert_eq!(npath, vec![3, 2]);
        let mt = gu.multi_target_costs(0, &[1, 2, 3], f64::INFINITY).unwrap();
        assert_eq!(mt, vec![5.0, 11.0, 13.0]);

        let geo = r#"{"type":"LineString","coordinates":[[0.0,0.0],[1.0,0.0],[1.0,1.0]]}"#;
        let gg =
            JsonGraph::from_geojson_linestrings_bytes(geo.as_bytes(), GeoMetric::Euclidean, false)
                .unwrap();
        let p0 = gg.node_at_coord(0.0, 0.0).unwrap();
        assert_eq!(p0, gg.node_id("0.000000,0.000000").unwrap());
        assert_eq!(gg.node_name(p0), Some("0.000000,0.000000"));
        let (gc, gcoords) = gg
            .shortest_path_coords((0.0, 0.0), (1.0, 1.0))
            .unwrap()
            .unwrap();
        assert!((gc - 2.0).abs() < 1e-9);
        assert_eq!(gcoords, vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]);

        let lm = gu.build_landmarks(2).unwrap();
        let (c_uni, p_uni) = gu.shortest_path(0, 3).unwrap().unwrap();
        let (c_bi, p_bi) = gu.shortest_path_bidirectional(0, 3).unwrap().unwrap();
        let (c_alt, p_alt) = gu.shortest_path_alt(&lm, 0, 3).unwrap().unwrap();
        let (c_bialt, p_bialt) = gu
            .shortest_path_bidirectional_alt(&lm, 0, 3)
            .unwrap()
            .unwrap();
        assert_eq!((c_bi, p_bi.as_slice()), (c_uni, p_uni.as_slice()));
        assert_eq!((c_alt, p_alt.as_slice()), (c_uni, p_uni.as_slice()));
        assert_eq!((c_bialt, p_bialt.as_slice()), (c_uni, p_uni.as_slice()));

        let (c_geo_astar, gcoords_astar) = gg
            .shortest_path_coords_astar((0.0, 0.0), (1.0, 1.0))
            .unwrap()
            .unwrap();
        assert!((c_geo_astar - gc).abs() < 1e-9);
        assert_eq!(gcoords_astar, gcoords);

        let cg = gu.compact_csr().unwrap();
        assert!(cg.memory_bytes() > 0);
        let (ccost, cpath) = gu.shortest_path_compact(0, 3).unwrap().unwrap();
        assert_eq!(ccost, c_uni as f32);
        assert_eq!(cpath, p_uni);
        let (cres, cdist, cpr) = gu.sssp_compact(0).unwrap();
        assert_eq!(cres.settled_count, res_s.settled_count);
        assert_eq!(cdist[3], 13.0_f32);
        assert_eq!(cpr[3], 2);
        let (_, cdd) = gu.driving_distance_compact(&[0], 11.0).unwrap();
        assert_eq!(cdd.len(), 3);
        let (_, cvor) = gu.voronoi_compact(&[0, 3], f32::INFINITY).unwrap();
        assert_eq!(cvor.len(), 4);

        let turns = TurnTable::new([TurnRule::forbidden(0, 1, 2)], f64::INFINITY).unwrap();
        let (tcost, tpath) = gu.shortest_path_with_turns(&turns, 0, 3).unwrap().unwrap();
        assert_eq!(tcost, 99.0);
        assert_eq!(tpath, vec![0, 3]);

        let rush = PiecewiseLinearProfile::new([(0.0, 5.0), (10.0, 15.0)], Some(24.0)).unwrap();
        let edges = gu.csr().edges();
        let (arr, td_path) = gu
            .shortest_path_time_dependent(0, 3, 5.0, |ei, t| {
                if ei == 0 { rush.eval(t) } else { edges[ei].w }
            })
            .unwrap()
            .unwrap();
        assert_eq!(td_path, vec![0, 1, 2, 3]);
        assert!((arr - (5.0 + 10.0 + 6.0 + 2.0)).abs() < 1e-9);
        let mut arr_out = vec![f64::INFINITY; gu.num_nodes() as usize];
        gu.solve_time_dependent_into(
            &[0],
            5.0,
            |ei, t| if ei == 0 { rush.eval(t) } else { edges[ei].w },
            &mut arr_out,
            None,
        )
        .unwrap();
        assert!((arr_out[3] - arr).abs() < 1e-9);

        for pat in [0x00u8, 0x01, 0x7F, 0x80, 0xFF] {
            for bidx in 0..8usize {
                let w = u64::from(pat) << (bidx * 8);
                let hi = ((w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | w;
                let bits8 =
                    (((hi >> 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
                let want = if pat == 0 { 0 } else { 1u64 << bidx };
                assert_eq!(bits8, want, "pat={pat:#x} bidx={bidx}");
            }
        }
        clear_tls_workspace();
    }

    #[test]
    fn bpath_v05_symmetric_alt_fps_brandes_tesla_valve_and_venturi_throat_exact() {
        // Hourglass network: two 6x6 chambers (0..36 and 36..72) joined by a single Venturi bridge `35 <-> 36`.
        let mut nd = String::new();
        let side = 6u32;
        for chamber in 0..2u32 {
            let base = chamber * 36;
            for r in 0..side {
                for c in 0..side {
                    let u = base + r * side + c;
                    if c + 1 < side {
                        let w = 2 + ((u * 7 + 3) % 9);
                        let _ = writeln!(nd, "{{\"u\":{u},\"v\":{},\"w\":{w}}}", u + 1);
                    }
                    if r + 1 < side {
                        let w = 3 + ((u * 11 + 5) % 9);
                        let _ = writeln!(nd, "{{\"u\":{u},\"v\":{},\"w\":{w}}}", u + side);
                    }
                }
            }
        }
        let _ = writeln!(nd, "{{\"u\":35,\"v\":36,\"w\":15}}");
        let g =
            JsonGraph::from_ndjson_u32_edges_bytes(nd.as_bytes(), "/u", "/v", Some("/w"), false)
                .unwrap();
        assert_eq!(g.num_nodes(), 72);

        // Exercise 512-bit (8-wide), 256-bit (4-wide), 128-bit (2-wide), and scalar tail lanes!
        let (want_cost, _) = g.shortest_path(0, 71).unwrap().unwrap();
        for k in [1usize, 3, 8, 16, 19] {
            let lm = g.build_landmarks(k).unwrap();
            assert!(lm.is_symmetric());
            assert_eq!(lm.num_landmarks(), k);
            let (ca, pa) = g.shortest_path_alt(&lm, 0, 71).unwrap().unwrap();
            let (cb, pb) = g
                .shortest_path_bidirectional_alt(&lm, 0, 71)
                .unwrap()
                .unwrap();
            assert_eq!(ca, want_cost, "ALT k={k}");
            assert_eq!(cb, want_cost, "Bi-ALT k={k}");
            assert_eq!((pa.first(), pa.last()), (Some(&0), Some(&71)));
            assert_eq!((pb.first(), pb.last()), (Some(&0), Some(&71)));
        }

        // Directed Landmarks + dynamic weight-decrease repair.
        let gd =
            JsonGraph::from_ndjson_u32_edges_bytes(nd.as_bytes(), "/u", "/v", Some("/w"), true)
                .unwrap();
        let mut lmd = gd.build_landmarks(11).unwrap();
        assert!(!lmd.is_symmetric());
        let (cd_want, _) = gd.shortest_path(0, 71).unwrap().unwrap();
        assert_eq!(
            gd.shortest_path_alt(&lmd, 0, 71).unwrap().unwrap().0,
            cd_want
        );
        assert_eq!(
            gd.shortest_path_bidirectional_alt(&lmd, 0, 71)
                .unwrap()
                .unwrap()
                .0,
            cd_want
        );
        let tightened = with_workspace(|ws| {
            lmd.repair_decreased_triples(ws, gd.bi_csr(), &[(35, 36, 1.0)])
                .unwrap()
        });
        assert!(tightened > 0);

        // Voronoi-pruned Farthest Point Sampling.
        let fps = g.fps_waypoints(0, 8).unwrap();
        assert_eq!(fps.waypoints.len(), 8);
        assert_eq!(fps.waypoints[0], 0);
        assert_eq!(fps.settled_count, 72);

        // Deterministic parallel Brandes betweenness: bridge endpoints `35` and `36` must dominate!
        let bc = g.brandes_betweenness_all(f64::INFINITY, false).unwrap();
        assert_eq!(bc.len(), 72);
        let max_bc = bc.iter().copied().fold(0.0_f64, f64::max);
        assert!((bc[35] - max_bc).abs() < 1e-9 || (bc[36] - max_bc).abs() < 1e-9);
        assert!(bc[35] > bc[0] * 10.0);

        // Venturi throat continuum cut + König minimum separator (`|W_throat| == 1` at the bridge!)
        // + exact tropical portal matrix factorization!
        let left_s: Vec<u32> = (0..12).collect();
        let right_t: Vec<u32> = (60..72).collect();
        let throat = g
            .venturi_throat_analyze(&left_s, &right_t, None, f64::INFINITY)
            .unwrap()
            .unwrap();
        assert_eq!(throat.throat_portals.len(), 1);
        assert!(throat.throat_portals[0] == 35 || throat.throat_portals[0] == 36);
        assert!(throat.constriction_ratio > 1.5);

        let (joined, jstats) = g.venturi_throat_join(&left_s, &right_t).unwrap();
        assert!(jstats.used_throat_factorization);
        assert_eq!(jstats.throat_portal_count, 1);
        let exact_mat = g
            .od_cost_matrix_par(&left_s, &right_t, f64::INFINITY)
            .unwrap();
        for (si, row) in exact_mat.iter().enumerate() {
            for (ti, &want_d) in row.iter().enumerate() {
                let got_d = joined[si * right_t.len() + ti];
                assert!(
                    (got_d - want_d).abs() < 1e-9,
                    "mismatch at ({si},{ti}): got={got_d} want={want_d}"
                );
            }
        }

        // Tesla valvular conduit reweighting & network diodicity: forward geodesic preserved,
        // reverse impedance strictly amplified (`diodicity_ratio > 1.0`).
        let (_, phi, _) = g.sssp(0).unwrap();
        let (gtv, tv_stats) = g
            .tesla_valve_graph(&phi, &TeslaValveConfig::default())
            .unwrap();
        assert!(tv_stats.rectified_arcs > 0);
        assert!(tv_stats.transparent_arcs > 0);
        let dio = gtv.diodicity(&[0], &[71]).unwrap();
        assert!((dio.forward_distance - want_cost).abs() < 1e-9);
        assert!(dio.reverse_distance > dio.forward_distance);
        assert!(dio.diodicity_ratio > 1.5);
        assert!(dio.rectification_efficiency > 0.2);

        let tv_turns = g.tesla_valve_turns(&phi, 1.5, 50.0).unwrap();
        let (turn_fwd, _) = g
            .shortest_path_with_turns(&tv_turns, 0, 71)
            .unwrap()
            .unwrap();
        let (turn_rev, _) = g
            .shortest_path_with_turns(&tv_turns, 71, 0)
            .unwrap()
            .unwrap();
        assert!((turn_fwd - want_cost).abs() < 1e-9);
        assert!(turn_rev >= turn_fwd);

        // Choked Venturi-Bernoulli reweighting.
        let m = g.num_edges();
        let flux: Vec<f64> = (0..m).map(|i| if i % 5 == 0 { 2.0 } else { 0.5 }).collect();
        let caps = vec![1.0_f64; m];
        let (gvb, fstats) = g.venturi_bernoulli_graph(&flux, &caps, 0.5, 3.0).unwrap();
        assert!(fstats.entrained_arcs > 0 && fstats.choked_arcs > 0);
        assert!(fstats.min_suction_factor < 1.0 && fstats.max_shock_factor > 1.0);
        assert!(gvb.shortest_path(0, 71).unwrap().is_some());
        clear_tls_workspace();
    }

    #[test]
    fn wave2_dynamic_closures_alt_signed_johnson_batch_rendezvous_rcspp_and_cdcl() {
        use std::fmt::Write as _;

        // 1. Dynamic O(1) street closures + 0 ns Landmarks preservation + 64-lane weight-decrease repair.
        let mut nd = String::new();
        for r in 0..8u32 {
            for c in 0..8u32 {
                let u = r * 8 + c;
                if c + 1 < 8 {
                    let _ = writeln!(nd, "{{\"u\":{u},\"v\":{},\"w\":10.0}}", u + 1);
                }
                if r + 1 < 8 {
                    let _ = writeln!(nd, "{{\"u\":{u},\"v\":{},\"w\":10.0}}", u + 8);
                }
            }
        }
        let mut g = JsonGraph::from_ndjson_u32_edges(&nd, "/u", "/v", Some("/w"), false).unwrap();
        let mut lm = g.build_landmarks(8).unwrap();
        let (base_d, _) = g
            .shortest_path_bidirectional_alt(&lm, 0, 63)
            .unwrap()
            .unwrap();
        assert!((base_d - 140.0).abs() < 1e-9);

        assert_eq!(g.close_undirected_edge(0, 1).unwrap(), 2);
        assert_eq!(g.close_undirected_edge(0, 8).unwrap(), 2);
        assert!(g.shortest_path(0, 63).unwrap().is_none());
        assert!(g.shortest_path_bidirectional(0, 63).unwrap().is_none());
        assert!(g.shortest_path_alt(&lm, 0, 63).unwrap().is_none());
        assert!(
            g.shortest_path_bidirectional_alt(&lm, 0, 63)
                .unwrap()
                .is_none()
        );

        let (upd, rep) = g
            .set_undirected_edge_weight_with_landmarks(&mut lm, 0, 8, 35.0)
            .unwrap();
        assert_eq!((upd, rep), (2, 0));
        let (detour_d, _) = g
            .shortest_path_bidirectional_alt(&lm, 0, 63)
            .unwrap()
            .unwrap();
        let (exact_d, _) = g.shortest_path(0, 63).unwrap().unwrap();
        assert!((detour_d - 165.0).abs() < 1e-9);
        assert!((detour_d - exact_d).abs() < 1e-9);

        let (upd2, rep2) = g
            .set_undirected_edge_weight_with_landmarks(&mut lm, 8, 9, 1.0)
            .unwrap();
        assert_eq!(upd2, 2);
        assert!(rep2 > 0);
        let (fast_alt, _) = g
            .shortest_path_bidirectional_alt(&lm, 0, 63)
            .unwrap()
            .unwrap();
        let (fast_ref, _) = g.shortest_path(0, 63).unwrap().unwrap();
        assert!((fast_alt - fast_ref).abs() < 1e-9);
        assert!(fast_alt < detour_d);
        g.reset_dynamic_weights();
        assert!(!g.has_dynamic_mutations());

        // 2. Batch solvers, k-NN CSR, and Theorem-52 Hub-Rendezvous bounded OD join.
        let srcs = [0u32, 7, 18, 33, 56, 63];
        let dsts = [3u32, 12, 27, 44, 59, 63];
        let mut flat_od = vec![0.0_f64; srcs.len() * dsts.len()];
        g.od_cost_matrix_flat_into(&srcs, &dsts, 60.0, &mut flat_od)
            .unwrap();
        let rdv_od = g.od_cost_matrix_rendezvous(&srcs, &dsts, 60.0).unwrap();
        for i in 0..flat_od.len() {
            if flat_od[i].is_finite() || rdv_od[i].is_finite() {
                assert!(
                    (flat_od[i] - rdv_od[i]).abs() < 1e-9,
                    "idx={i} flat={} rdv={}",
                    flat_od[i],
                    rdv_od[i]
                );
            }
        }
        let knn = g.knn_csr(&srcs, 4, f64::INFINITY, false).unwrap();
        assert_eq!(knn.indptr.len(), srcs.len() + 1);
        assert_eq!(knn.indices.len(), srcs.len() * 4);

        let mut batch_d = vec![0.0_f64; 3 * (g.num_nodes() as usize)];
        g.solve_batch_into(&[0, 31, 63], &Options::default(), -1, &mut batch_d, None)
            .unwrap();
        assert!((batch_d[63] - 140.0).abs() < 1e-9);

        let mut batch_f32 = vec![0.0_f32; 3 * (g.num_nodes() as usize)];
        g.solve_batch_compact_into(&[0, 31, 63], -1, &mut batch_f32, None)
            .unwrap();
        assert!((batch_f32[63] - 140.0).abs() < 1e-4);

        // 3. Scale-calibrated Tesla Valve & radial Tesla Escape Field.
        let unscaled_phi: Vec<f64> = (0..64).map(|i| (i as f64) * 1_000_000.0).collect();
        let (g_cal1, _, st1) = g
            .tesla_valve_calibrated_graph(&unscaled_phi, &TeslaValveConfig::default())
            .unwrap();
        let tiny_phi: Vec<f64> = (0..64).map(|i| (i as f64) * 0.001).collect();
        let (g_cal2, _, st2) = g
            .tesla_valve_calibrated_graph(&tiny_phi, &TeslaValveConfig::default())
            .unwrap();
        assert!((st1.mean_rectified_diodicity - st2.mean_rectified_diodicity).abs() < 1e-9);
        let d_cal1 = g_cal1.shortest_path(63, 0).unwrap().unwrap().0;
        let d_cal2 = g_cal2.shortest_path(63, 0).unwrap().unwrap().0;
        assert!((d_cal1 - d_cal2).abs() < 1e-9);
        let esc = g
            .route_tesla_escape(&[27, 28, 35, 36], 27, 0, &TeslaValveConfig::default())
            .unwrap()
            .unwrap();
        assert!((esc.0 - 60.0).abs() < 1e-9);

        // 4. SignedJsonGraph (SPFA Bellman-Ford potentials + Johnson reweighting + negative cycle detection).
        let signed_nd = concat!(
            r#"{"s":"S","t":"A","w":4.0}"#,
            "\n",
            r#"{"s":"S","t":"B","w":5.0}"#,
            "\n",
            r#"{"s":"B","t":"A","w":-3.5}"#,
            "\n",
            r#"{"s":"A","t":"T","w":2.0}"#,
            "\n",
            r#"{"s":"B","t":"T","w":6.0}"#,
            "\n",
        );
        let sg = SignedJsonGraph::from_ndjson_edges(signed_nd, "/s", "/t", Some("/w")).unwrap();
        assert!(sg.has_negative_arcs());
        let (scost, spath) = sg.shortest_path_by_name("S", "T").unwrap().unwrap();
        assert!((scost - 3.5).abs() < 1e-9);
        assert_eq!(spath, vec!["S", "B", "A", "T"]);
        let slm = sg.build_landmarks(3).unwrap();
        let u_s = sg.node_id("S").unwrap();
        let u_t = sg.node_id("T").unwrap();
        let (salt_cost, _) = sg
            .shortest_path_bidirectional_alt(&slm, u_s, u_t)
            .unwrap()
            .unwrap();
        assert!((salt_cost - 3.5).abs() < 1e-9);

        let neg_cyc_nd = concat!(
            r#"{"u":0,"v":1,"w":1.0}"#,
            "\n",
            r#"{"u":1,"v":2,"w":-3.0}"#,
            "\n",
            r#"{"u":2,"v":0,"w":1.0}"#,
            "\n",
        );
        assert!(matches!(
            SignedJsonGraph::from_ndjson_u32_edges(neg_cyc_nd, "/u", "/v", Some("/w")),
            Err(GraphError::NegativeCycle)
        ));

        // 5. 1-Pass Dual NDJSON + Explicit Bi-MitM RCSPP + Lazy Implicit Bidirectional RCSPP.
        let dual_nd = concat!(
            r#"{"s":"A","t":"B","cost":1.0,"lat":5.0}"#,
            "\n",
            r#"{"s":"B","t":"D","cost":1.0,"lat":5.0}"#,
            "\n",
            r#"{"s":"A","t":"C","cost":4.0,"lat":1.0}"#,
            "\n",
            r#"{"s":"C","t":"D","cost":4.0,"lat":1.0}"#,
            "\n",
            r#"{"s":"B","t":"C","cost":1.0,"lat":1.0}"#,
            "\n",
        );
        let (g_cost, g_lat) =
            JsonGraph::from_ndjson_dual_edges(dual_nd, "/s", "/t", "/cost", "/lat", true).unwrap();
        let a = g_cost.node_id("A").unwrap();
        let d = g_cost.node_id("D").unwrap();
        let rc = g_cost
            .shortest_path_rcspp(&g_lat, a, d, 7.0)
            .unwrap()
            .unwrap();
        assert!((rc.cost - 6.0).abs() < 1e-9);
        assert!((rc.resource - 7.0).abs() < 1e-9);

        let imp = implicit_bidir_rcspp(
            &mut (),
            0i32,
            0.0,
            6i32,
            6.0,
            ImplicitRcsppOptions {
                max_peak: 7.0,
                max_resource: 8.0,
                max_states: 128,
            },
            |&x| x as u64,
            |_, &u, out| {
                for &(step, c, r) in &[(1, 3.0, 1.0), (2, 1.0, 3.0)] {
                    let v = u + step;
                    if v <= 8 {
                        out.push(ImplicitNeighbor {
                            state: v,
                            edge_cost: c,
                            edge_resource: r,
                            node_peak: v as f64,
                        });
                    }
                }
            },
            |_, &v, out| {
                for &(step, c, r) in &[(1, 3.0, 1.0), (2, 1.0, 3.0)] {
                    let u = v - step;
                    if u >= 0 {
                        out.push(ImplicitNeighbor {
                            state: u,
                            edge_cost: c,
                            edge_resource: r,
                            node_peak: u as f64,
                        });
                    }
                }
            },
        )
        .unwrap()
        .unwrap();
        assert!((imp.cost - 8.0).abs() < 1e-9);
        assert!((imp.resource - 8.0).abs() < 1e-9);
        assert_eq!(*imp.path.first().unwrap(), 0);
        assert_eq!(*imp.path.last().unwrap(), 6);

        // 6. HorizonVPAWS disjoint multi-flow routing & Algebraic MicroCDCL (3-XOR RREF + 1-UIP).
        let disj = g.route_disjoint_paths_vpaws(&[(0, 9), (0, 9)], 24).unwrap();
        assert!(disj.converged);
        assert_eq!(disj.remaining_excess, 0);
        assert_ne!(disj.paths[0], disj.paths[1]);

        let mut sat = MicroCDCL::new();
        let vars: Vec<i32> = (0..6).map(|_| sat.new_var()).collect();
        for bits in 0..8u8 {
            let s = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1);
            if s != 1 {
                let lit = |v: i32, b: u8| if b == 1 { v } else { -v };
                sat.add_clause(&[
                    lit(vars[0], 1 - (bits & 1)),
                    lit(vars[1], 1 - ((bits >> 1) & 1)),
                    lit(vars[2], 1 - ((bits >> 2) & 1)),
                ]);
            }
        }
        sat.encode_exact_k(&vars, 3);
        let (ok, cdcl_stats) = sat.solve_with_stats();
        assert!(ok);
        assert_eq!(cdcl_stats.xors_extracted, 1);
        assert!(sat.var_value(vars[0]) ^ sat.var_value(vars[1]) ^ sat.var_value(vars[2]));
        assert_eq!(vars.iter().filter(|&&v| sat.var_value(v)).count(), 3);
    }

    #[test]
    fn wave3_occ3_peel_ot_laguerre_3switch_graph6_motifs_pseudotime_and_geo_gjk() {
        // 1. Occ3Tree XOR-leaf singleton peeling: 4-cycle (0-1-2-3-0) + attached 3-node tail (3-4-5-6)
        let tailed_nd = concat!(
            "{\"u\":0,\"v\":1,\"w\":1.0}\n",
            "{\"u\":1,\"v\":2,\"w\":1.0}\n",
            "{\"u\":2,\"v\":3,\"w\":1.0}\n",
            "{\"u\":3,\"v\":0,\"w\":1.0}\n",
            "{\"u\":3,\"v\":4,\"w\":1.0}\n",
            "{\"u\":4,\"v\":5,\"w\":1.0}\n",
            "{\"u\":5,\"v\":6,\"w\":1.0}\n",
        );
        let gt =
            JsonGraph::from_ndjson_u32_edges(tailed_nd, "/u", "/v", Some("/w"), false).unwrap();
        let peel = gt.peel_leaf_trees();
        assert_eq!(peel.core_vertices, vec![0, 1, 2, 3]);
        assert_eq!(peel.peel_order, vec![6, 5, 4]);
        assert_eq!(peel.parent[6], 5);
        assert_eq!(peel.parent[5], 4);
        assert_eq!(peel.parent[4], 3);

        // 2. Canonical `graph6` round-trip & bit-parallel `POPCNT` motif audit (K4 complete graph: 4 triangles, 3 C4s!)
        let k4_nd = concat!(
            "{\"u\":0,\"v\":1}\n",
            "{\"u\":0,\"v\":2}\n",
            "{\"u\":0,\"v\":3}\n",
            "{\"u\":1,\"v\":2}\n",
            "{\"u\":1,\"v\":3}\n",
            "{\"u\":2,\"v\":3}\n",
        );
        let gk4 = JsonGraph::from_ndjson_u32_edges(k4_nd, "/u", "/v", None, false).unwrap();
        let g6 = gk4.to_graph6().unwrap();
        assert_eq!(g6, "C~");
        let gk4_dec = JsonGraph::from_graph6(&g6).unwrap();
        let mot1 = gk4.audit_motifs_bitparallel();
        let mot2 = gk4_dec.audit_motifs_bitparallel();
        assert_eq!(mot1, mot2);
        assert_eq!(mot1.undirected_edges, 6);
        assert_eq!(mot1.triangles, 4);
        assert_eq!(mot1.four_cycles, 3);
        assert_eq!(mot1.max_common_neighbors, 2);

        // 3. Wasserstein-1 OT, Multi-Portal Laguerre, Balanced 3-Switch Partition & Pseudotime on 8x8 Grid
        let mut grid_nd = String::new();
        for r in 0..8u32 {
            for c in 0..8u32 {
                let u = r * 8 + c;
                if c + 1 < 8 {
                    let _ = writeln!(grid_nd, "{{\"u\":{u},\"v\":{},\"w\":10.0}}", u + 1);
                }
                if r + 1 < 8 {
                    let _ = writeln!(grid_nd, "{{\"u\":{u},\"v\":{},\"w\":10.0}}", u + 8);
                }
            }
        }
        let g8 = JsonGraph::from_ndjson_u32_edges(&grid_nd, "/u", "/v", Some("/w"), false).unwrap();
        let v_masses = vec![1.0_f64; 64];
        let ot = g8
            .wasserstein1_ot(&[0, 63], &[32.0, 32.0], &v_masses, 32)
            .unwrap();
        assert!(ot.wasserstein1 > 0.0);
        assert!(ot.max_mass_error <= 4.0);

        let portals = [
            PortalSpec {
                anchors: &[0, 1, 8],
                entry_costs: &[0.0, 2.0, 2.0],
            },
            PortalSpec {
                anchors: &[63, 62, 55],
                entry_costs: &[0.0, 2.0, 2.0],
            },
        ];
        let mp_cone = g8
            .multi_portal_laguerre(&portals, None, None, false)
            .unwrap();
        let mp_snap = g8
            .multi_portal_laguerre(&portals, None, None, true)
            .unwrap();
        assert!(mp_cone.peak_anchor_load < mp_snap.peak_anchor_load);

        let part = g8
            .balanced_partition(
                Some(&[0, 7, 56, 63]),
                4,
                None,
                Some(&[16.0, 16.0, 16.0, 16.0]),
                DistrictMode::Horizon3Switch,
            )
            .unwrap();
        assert!(part.stats.max_overload <= 1e-6);
        assert_eq!(part.cell_loads, vec![16.0, 16.0, 16.0, 16.0]);

        let pt_f64 = g8
            .pseudotime(0, 8, PseudotimePrecision::F64, 30, 1e-6)
            .unwrap();
        let pt_f32 = g8
            .pseudotime(0, 8, PseudotimePrecision::F32, 30, 1e-6)
            .unwrap();
        assert!(pt_f64.pseudotime[0].abs() < 1e-9);
        assert!((pt_f64.pseudotime[63] - 1.0).abs() < 0.05);
        assert!((pt_f64.pseudotime[63] - pt_f32.pseudotime[63]).abs() < 1e-3);

        // 4. GeoJSON Exact StackExpansion Point-in-Polygon & SV-GJK++ DSS Spatial Query
        let geojson = r#"{
            "type": "FeatureCollection",
            "features": [
                { "type": "Feature", "geometry": { "type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 10.0], [11.0, 10.0]] } }
            ]
        }"#;
        let gg = JsonGraph::from_geojson_linestrings(geojson, GeoMetric::Euclidean, false).unwrap();
        let poly = [[-0.5, -0.5], [1.5, -0.5], [1.5, 0.5], [-0.5, 0.5]];
        let inside = gg.nodes_in_polygon_exact(&poly, true).unwrap();
        assert_eq!(inside.len(), 2);
        let (gjk_hits, dss_exits) = gg.nodes_within_convex_polygon_gjk(&poly, 0.0).unwrap();
        assert_eq!(gjk_hits.len(), 2);
        assert!(dss_exits >= 1);
    }
}
