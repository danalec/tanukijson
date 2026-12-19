// SPDX-License-Identifier: Apache-2.0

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
#[cfg(feature = "graph-simd")]
pub use bpath_simd as backend;

#[cfg(feature = "graph-simd")]
pub use bpath_simd::{Kernel, detected_kernel};

pub use backend::{
    BiCsrGraph, BoundMode, BpathError, CompactGraph, CompactSettledEntry, CompactWorkspace,
    CsrGraph, Edge, Executor, Landmarks, NO_NODE, Options, PiecewiseLinearProfile, SettledEntry,
    SolveResult, TargetStop, TurnRule, TurnTable, Workspace, driving_distance_compact,
    shortest_path_alt, shortest_path_astar, shortest_path_bidirectional,
    shortest_path_bidirectional_alt, shortest_path_compact, shortest_path_time_dependent,
    shortest_path_with_turns, solve, solve_compact, solve_time_dependent, sssp_compact,
    voronoi_compact,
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
use std::collections::HashMap;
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

/// Immutable CSR graph projected directly from NDJSON, [`VenturiStore`], or GeoJSON without
/// building an intermediate DOM.
#[derive(Clone, Debug)]
pub struct JsonGraph {
    csr: CsrGraph,
    node_names: Vec<String>,
    name_to_id: HashMap<String, u32>,
    directed: bool,
    coords: Option<Vec<(f64, f64)>>,
    coord_index: Option<HashMap<(i64, i64), u32>>,
    geo_metric: Option<GeoMetric>,
    geo_h_scale: f64,
    lazy_geo_names: OnceLock<(Vec<String>, HashMap<String, u32>)>,
    bi_csr: OnceLock<BiCsrGraph>,
    compact_csr: OnceLock<Result<CompactGraph, BpathError>>,
}

fn build_csr_from_chunks(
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
            let du = &mut offset[u as usize + 1];
            *du = du.checked_add(1).ok_or(BpathError::VertexOutOfBounds)?;
            if !directed {
                let dv = &mut offset[v as usize + 1];
                *dv = dv.checked_add(1).ok_or(BpathError::VertexOutOfBounds)?;
            }
        }
    }
    let mut acc = 0u32;
    for slot in &mut offset {
        acc = acc
            .checked_add(*slot)
            .ok_or(BpathError::VertexOutOfBounds)?;
        *slot = acc;
    }
    let mut head = offset[..nu].to_vec();
    let mut edges = vec![Edge { w: 0.0, v: 0 }; acc as usize];
    for chunk in chunks {
        for &(u, v, w) in chunk {
            let pu = head[u as usize];
            head[u as usize] = pu + 1;
            edges[pu as usize] = Edge { w, v };
            if !directed {
                let pv = head[v as usize];
                head[v as usize] = pv + 1;
                edges[pv as usize] = Edge { w, v: u };
            }
        }
    }
    CsrGraph::from_raw_csr(n, offset, edges)
}

#[inline]
fn is_valid_bit(valid: &[u64], row: usize) -> bool {
    let wi = row >> 6;
    wi < valid.len() && ((valid[wi] >> (row & 63)) & 1) != 0
}

#[inline]
fn extract_label(col: &ColumnData, valid: &[u64], row: usize, buf: &mut String) -> bool {
    if !is_valid_bit(valid, row) {
        return false;
    }
    buf.clear();
    match col {
        ColumnData::DictStr { codes, dict, .. } => {
            buf.push_str(&dict[codes.get_usize(row)]);
            true
        }
        ColumnData::RawStr { spans, bytes } => {
            let (s, e) = spans[row];
            let raw = &bytes[s as usize..e as usize];
            let stripped = if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
                &raw[1..raw.len() - 1]
            } else {
                raw
            };
            if let Ok(s) = core::str::from_utf8(stripped) {
                buf.push_str(s);
                true
            } else {
                false
            }
        }
        ColumnData::U64(v) => {
            use fmt::Write;
            let _ = write!(buf, "{}", v[row]);
            true
        }
        ColumnData::I64(v) => {
            use fmt::Write;
            let _ = write!(buf, "{}", v[row]);
            true
        }
        ColumnData::F64(v) => {
            use fmt::Write;
            let _ = write!(buf, "{}", v[row]);
            true
        }
        ColumnData::Bool(words) => {
            let b = ((words[row >> 6] >> (row & 63)) & 1) != 0;
            buf.push_str(if b { "true" } else { "false" });
            true
        }
    }
}

#[inline]
fn extract_weight(col: Option<&ColumnData>, valid: Option<&[u64]>, row: usize) -> f64 {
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

#[inline]
fn intern_node(
    name: &str,
    node_names: &mut Vec<String>,
    name_to_id: &mut HashMap<String, u32>,
) -> Result<u32, GraphError> {
    if let Some(&id) = name_to_id.get(name) {
        return Ok(id);
    }
    let id = u32::try_from(node_names.len())
        .map_err(|_| GraphError::Bpath(BpathError::VertexOutOfBounds))?;
    if id == NO_NODE {
        return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
    }
    let owned = name.to_owned();
    node_names.push(owned.clone());
    name_to_id.insert(owned, id);
    Ok(id)
}

#[inline]
fn haversine_meters(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    const EARTH_R: f64 = 6_371_008.8;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let la1 = lat1.to_radians();
    let la2 = lat2.to_radians();
    let s1 = (dlat * 0.5).sin();
    let s2 = (dlon * 0.5).sin();
    let a = (s1 * s1 + la1.cos() * la2.cos() * s2 * s2).clamp(0.0, 1.0);
    2.0 * EARTH_R * a.sqrt().asin()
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

#[inline]
fn geo_edge_weight(a: (f64, f64), b: (f64, f64), metric: GeoMetric) -> (f64, f64) {
    let exact = geo_exact_distance(a, b, metric);
    let w = match metric {
        GeoMetric::Euclidean | GeoMetric::HaversineMeters => exact,
        GeoMetric::HaversineMetersInt => exact.round().max(0.0),
    };
    (w, exact)
}

struct GeoBuilder {
    coord_to_id: HashMap<(i64, i64), u32>,
    coords: Vec<(f64, f64)>,
    arcs: Vec<(u32, u32, f64)>,
    metric: GeoMetric,
    h_scale: f64,
}

impl GeoBuilder {
    fn new(metric: GeoMetric) -> Self {
        Self {
            coord_to_id: HashMap::new(),
            coords: Vec::new(),
            arcs: Vec::new(),
            metric,
            h_scale: 1.0 - 1e-12,
        }
    }

    #[inline]
    fn push_geo_arc(&mut self, u: u32, a: (f64, f64), v: u32, b: (f64, f64)) {
        let (w, exact) = geo_edge_weight(a, b, self.metric);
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
        if let Some(&id) = self.coord_to_id.get(&key) {
            return Ok(id);
        }
        let id = u32::try_from(self.coords.len())
            .map_err(|_| GraphError::Bpath(BpathError::VertexOutOfBounds))?;
        if id == NO_NODE {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        self.coords.push((lon, lat));
        self.coord_to_id.insert(key, id);
        Ok(id)
    }

    fn ingest_linestring_coords(
        &mut self,
        arr: &mut ArrayCursor<'_, '_, '_>,
    ) -> Result<(), GraphError> {
        let mut prev: Option<(u32, (f64, f64))> = None;
        let mut err: Option<GraphError> = None;
        arr.for_each_f64_pair(|lon, lat| {
            if err.is_some() {
                return;
            }
            match self.intern_coord(lon, lat) {
                Ok(id) => {
                    if let Some((pu, pc)) = prev
                        && pu != id
                    {
                        self.push_geo_arc(pu, pc, id, (lon, lat));
                    }
                    prev = Some((id, (lon, lat)));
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
                                LineFirst(u32, (f64, f64)),
                            }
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
                                                let mut prev = (id0, (lon0, lat0));
                                                let mut err: Option<GraphError> = None;
                                                sub.for_each_f64_pair(|lon, lat| {
                                                    if err.is_some() {
                                                        return;
                                                    }
                                                    match self.intern_coord(lon, lat) {
                                                        Ok(id) => {
                                                            if prev.0 != id {
                                                                self.push_geo_arc(
                                                                    prev.0,
                                                                    prev.1,
                                                                    id,
                                                                    (lon, lat),
                                                                );
                                                            }
                                                            prev = (id, (lon, lat));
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
                                                FirstKind::LineFirst(id0, (lon0, lat0))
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
                                                if prev.0 != id {
                                                    self.push_geo_arc(
                                                        prev.0,
                                                        prev.1,
                                                        id,
                                                        (lon, lat),
                                                    );
                                                }
                                                prev = (id, (lon, lat));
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
            name_to_id: HashMap::new(),
            directed,
            coords: Some(self.coords),
            coord_index: Some(self.coord_to_id),
            geo_metric: Some(self.metric),
            geo_h_scale: self.h_scale.max(0.0),
            lazy_geo_names: OnceLock::new(),
            bi_csr: OnceLock::new(),
            compact_csr: OnceLock::new(),
        })
    }
}

impl JsonGraph {
    fn ensure_geo_names(&self) -> Option<&(Vec<String>, HashMap<String, u32>)> {
        let coords = self.coords.as_ref()?;
        Some(self.lazy_geo_names.get_or_init(|| {
            let mut names = Vec::with_capacity(coords.len());
            let mut map = HashMap::with_capacity(coords.len());
            for (i, &(lon, lat)) in coords.iter().enumerate() {
                let label = format!("{lon:.6},{lat:.6}");
                map.insert(label.clone(), i as u32);
                names.push(label);
            }
            (names, map)
        }))
    }

    /// Wrap a pre-built [`CsrGraph`] directly with numeric string node labels (`"0"`, `"1"`, ...).
    pub fn from_csr(csr: CsrGraph, directed: bool) -> Self {
        let n = csr.num_nodes() as usize;
        let mut node_names = Vec::with_capacity(n);
        let mut name_to_id = HashMap::with_capacity(n);
        for i in 0..n {
            let s = i.to_string();
            name_to_id.insert(s.clone(), i as u32);
            node_names.push(s);
        }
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
        }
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
        let mut scratch = ParserScratch::for_tokens(16 * 1024);
        let mut batch = ColumnBatch::with_capacity(&plan, 4096);
        let mut node_names = Vec::new();
        let mut name_to_id = HashMap::new();
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut sbuf = String::with_capacity(32);
        let mut dbuf = String::with_capacity(32);
        let mut build_err: Option<GraphError> = None;

        let mut on_batch = |b: &ColumnBatch| {
            if build_err.is_some() {
                return;
            }
            let w_col = b.cols.get(2);
            let w_val = b.validity.get(2).map(Vec::as_slice);
            for row in 0..b.len() {
                if !extract_label(&b.cols[0], &b.validity[0], row, &mut sbuf)
                    || !extract_label(&b.cols[1], &b.validity[1], row, &mut dbuf)
                {
                    continue;
                }
                let u = match intern_node(&sbuf, &mut node_names, &mut name_to_id) {
                    Ok(id) => id,
                    Err(e) => {
                        build_err = Some(e);
                        return;
                    }
                };
                let v = match intern_node(&dbuf, &mut node_names, &mut name_to_id) {
                    Ok(id) => id,
                    Err(e) => {
                        build_err = Some(e);
                        return;
                    }
                };
                arcs.push((u, v, extract_weight(w_col, w_val, row)));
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
        Ok(Self {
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
        })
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
        Ok(Self {
            csr,
            node_names: Vec::new(),
            name_to_id: HashMap::new(),
            directed,
            coords: None,
            coord_index: None,
            geo_metric: None,
            geo_h_scale: 0.0,
            lazy_geo_names: OnceLock::new(),
            bi_csr: OnceLock::new(),
            compact_csr: OnceLock::new(),
        })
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
        let mut name_to_id = HashMap::new();
        let mut arcs: Vec<(u32, u32, f64)> = Vec::new();
        let mut sbuf = String::with_capacity(32);
        let mut dbuf = String::with_capacity(32);
        let mut build_err: Option<GraphError> = None;

        store.for_each_projected_stripe(&specs, |n_rows, cols, vals| {
            if build_err.is_some() {
                return Ok(());
            }
            let w_col = cols.get(2);
            let w_val = vals.get(2).map(Vec::as_slice);
            for row in 0..n_rows {
                if !extract_label(&cols[0], &vals[0], row, &mut sbuf)
                    || !extract_label(&cols[1], &vals[1], row, &mut dbuf)
                {
                    continue;
                }
                let u = match intern_node(&sbuf, &mut node_names, &mut name_to_id) {
                    Ok(id) => id,
                    Err(e) => {
                        build_err = Some(e);
                        return Ok(());
                    }
                };
                let v = match intern_node(&dbuf, &mut node_names, &mut name_to_id) {
                    Ok(id) => id,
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
        let csr = build_csr_from_chunks(n, &[arcs], directed)?;
        Ok(Self {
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
        })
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

    /// Access the underlying immutable `bpath` [`CsrGraph`].
    #[inline]
    pub fn csr(&self) -> &CsrGraph {
        &self.csr
    }

    /// Lazily build and cache a bidirectional [`BiCsrGraph`] (forward + transposed reverse CSR)
    /// for bidirectional Dijkstra and ALT (`A*` + Landmarks + Triangle inequality) queries.
    #[inline]
    pub fn bi_csr(&self) -> &BiCsrGraph {
        self.bi_csr
            .get_or_init(|| BiCsrGraph::from_csr(self.csr.clone()))
    }

    /// Lazily build and cache an 8-byte/arc `f32` [`CompactGraph`] (`50%` lower arc memory
    /// footprint than [`CsrGraph`]).
    #[inline]
    pub fn compact_csr(&self) -> Result<&CompactGraph, GraphError> {
        match self
            .compact_csr
            .get_or_init(|| CompactGraph::from_csr(&self.csr))
        {
            Ok(cg) => Ok(cg),
            Err(e) => Err(GraphError::Bpath(e.clone())),
        }
    }

    /// Precompute `k` farthest-point ALT [`Landmarks`] over [`JsonGraph::bi_csr`] using
    /// vertex-major cache-local tables (`[v * k + l]`) for 256-bit SIMD lower-bound reductions.
    pub fn build_landmarks(&self, k: usize) -> Result<Landmarks, GraphError> {
        let bi = self.bi_csr();
        with_workspace(|ws| Ok(Landmarks::build(ws, bi, k)?))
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
            return self.name_to_id.get(name).copied();
        }
        self.ensure_geo_names()
            .and_then(|(_, map)| map.get(name).copied())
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
        self.coord_index.as_ref().and_then(|m| m.get(&key).copied())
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
    /// search using the thread-local [`Workspace`]).
    pub fn shortest_path(&self, src: u32, dst: u32) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        with_workspace(|ws| Ok(backend::shortest_path(ws, &self.csr, src, dst)?))
    }

    /// Sublinear generation-stamped bidirectional Dijkstra over [`JsonGraph::bi_csr`].
    pub fn shortest_path_bidirectional(
        &self,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let bi = self.bi_csr();
        with_workspace(|ws| Ok(backend::shortest_path_bidirectional(ws, bi, src, dst)?))
    }

    /// Unidirectional ALT (`A*` + [`Landmarks`] + Triangle inequality) point-to-point shortest
    /// path using precomputed landmarks from [`JsonGraph::build_landmarks`].
    pub fn shortest_path_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        with_workspace(|ws| {
            Ok(backend::shortest_path_alt(
                ws, &self.csr, landmarks, src, dst,
            )?)
        })
    }

    /// Full-strength front-to-end bidirectional ALT point-to-point shortest path over
    /// [`JsonGraph::bi_csr`] + [`Landmarks`].
    pub fn shortest_path_bidirectional_alt(
        &self,
        landmarks: &Landmarks,
        src: u32,
        dst: u32,
    ) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        let bi = self.bi_csr();
        with_workspace(|ws| {
            Ok(backend::shortest_path_bidirectional_alt(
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
        with_workspace(|ws| {
            Ok(backend::shortest_path_astar(
                ws, &self.csr, src, dst, heuristic,
            )?)
        })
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
        with_workspace(|ws| {
            Ok(backend::shortest_path_with_turns(
                ws, &self.csr, turns, src, dst,
            )?)
        })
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
        with_workspace(|ws| {
            Ok(backend::shortest_path_time_dependent(
                ws,
                &self.csr,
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
        let n = self.csr.num_nodes() as usize;
        if arrival_out.len() < n || pr_out.as_ref().is_some_and(|p| p.len() < n) {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::solve_time_dependent(
                ws,
                &self.csr,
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
        let mut out = Vec::new();
        let res =
            with_workspace(|ws| backend::driving_distance(ws, &self.csr, seeds, budget, &mut out))?;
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
        let mut out = Vec::with_capacity(k as usize);
        let opts = Options {
            budget,
            max_settled: k,
            ..Options::default()
        };
        let res = with_workspace(|ws| {
            backend::query_sparse(ws, &self.csr, seeds, None, &opts, &mut out)
        })?;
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
        let n = self.csr.num_nodes() as usize;
        let can_dense_u32 = !max_cost.is_finite()
            && self.csr.all_integer_weights()
            && self.csr.max_weight() <= u32::MAX as f64
            && seed_potentials.is_none_or(|sd| {
                sd.iter().all(|&x| {
                    x.is_finite() && x >= 0.0 && x <= u32::MAX as f64 && (x as u32 as f64) == x
                })
            });
        if can_dense_u32 {
            return with_dense_tls(n, |ws, d, pr, root| {
                let res = backend::solve(
                    ws,
                    &self.csr,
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
            backend::query_sparse(ws, &self.csr, seeds, seed_potentials, &opts, &mut out)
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
        let n = self.csr.num_nodes() as usize;
        if d_out.len() < n || root_out.len() < n {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::solve(
                ws,
                &self.csr,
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
        let n = self.csr.num_nodes() as usize;
        if d_out.len() < n || pr_out.as_ref().is_some_and(|p| p.len() < n) {
            return Err(GraphError::InvalidSpec("output slice length < num_nodes"));
        }
        with_workspace(|ws| {
            Ok(backend::sssp(
                ws,
                &self.csr,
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
        if goal >= self.csr.num_nodes() {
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
            backend::query_sparse(ws, &self.csr, seeds, None, &opts, &mut settled)?;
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
        let n = self.csr.num_nodes();
        if src >= n || targets.iter().any(|&t| t >= n) {
            return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
        }
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        let can_dense_u32 = !budget.is_finite()
            && self.csr.all_integer_weights()
            && self.csr.max_weight() <= u32::MAX as f64;
        if can_dense_u32 {
            with_dense_tls(n as usize, |ws, d_buf, _, _| {
                backend::solve(
                    ws,
                    &self.csr,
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
                backend::query_sparse(ws, &self.csr, &[src], None, &opts, &mut settled)?;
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
        Ok(backend::query_sparse(
            ws, &self.csr, seeds, seed_d, opts, out,
        )?)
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
        let n = self.csr.num_nodes();
        for &t in targets {
            if t >= n {
                return Err(GraphError::Bpath(BpathError::VertexOutOfBounds));
            }
        }
        let nu = n as usize;
        let can_dense_u32 = !budget.is_finite()
            && self.csr.all_integer_weights()
            && self.csr.max_weight() <= u32::MAX as f64;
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
                    &self.csr,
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
            backend::query_sparse(ws, &self.csr, &[src], None, &opts, buf)?;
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
}

/// Exact Hamming distance between two 512-bit trigram signatures (`0..=512`).
#[inline(always)]
fn sig512_hamming(a: &JsonSig512, b: &JsonSig512) -> u32 {
    let aw = a.as_words();
    let bw = b.as_words();
    let mut d = 0u32;
    for i in 0..8 {
        d += (aw[i] ^ bw[i]).count_ones();
    }
    d
}

/// Fold a 512-bit [`JsonSig512`] into a locality-preserving 64-bit Gray-coded key via SWAR
/// byte-nonzero detection across all eight `u64` words.
#[inline(always)]
fn fold_sig_gray64(sig: &JsonSig512) -> u64 {
    let words = sig.as_words();
    let mut key = 0u64;
    for (lane, &w) in words.iter().enumerate() {
        let hi = ((w & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | w;
        let bits8 = (((hi >> 7) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080)) >> 56;
        key |= bits8 << (lane * 8);
    }
    key ^ (key >> 1)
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

        // 1. Compute 512-bit trigram signatures + 64-bit Gray-coded locality keys (parallel!).
        let sigs: Vec<(JsonSig512, u64)> = if n >= 2048 && crate::pool::effective_threads() > 1 {
            let s_ref = spans.as_slice();
            crate::pool::global_pool().par_map_indexed(n, 256, &|i, _: &mut ()| {
                let (off, len) = s_ref[i];
                let sig = build_sig512(&ndjson[off..off + len]);
                let key = fold_sig_gray64(&sig);
                (sig, key)
            })
        } else {
            spans
                .iter()
                .map(|&(off, len)| {
                    let sig = build_sig512(&ndjson[off..off + len]);
                    let key = fold_sig_gray64(&sig);
                    (sig, key)
                })
                .collect()
        };

        // 2. Sort document indices by Gray-coded signature key so structurally similar docs are
        //    adjacent in `order`.
        let mut order: Vec<u32> = (0..nu32).collect();
        order.sort_unstable_by_key(|&i| sigs[i as usize].1);

        // 3. Build the symmetric k-NN Hamming CSR graph directly in Gray-sorted vertex coordinates
        //    `0..n` using exact analytical degrees and `CsrGraph::from_raw_csr`.
        const K_NBR: usize = 4;
        let mut offset = Vec::with_capacity(n + 1);
        let mut acc = 0u32;
        offset.push(0);
        for p in 0..n {
            let deg = (p.min(K_NBR) + (n - 1 - p).min(K_NBR)) as u32;
            acc = acc
                .checked_add(deg)
                .ok_or(GraphError::Bpath(BpathError::VertexOutOfBounds))?;
            offset.push(acc);
        }
        let mut head = offset[..n].to_vec();
        let mut edges = vec![Edge { w: 0.0, v: 0 }; acc as usize];
        for p in 0..n {
            let su = &sigs[order[p] as usize].0;
            let hi = (p + K_NBR + 1).min(n);
            for q in (p + 1)..hi {
                let d = sig512_hamming(su, &sigs[order[q] as usize].0) as f64;
                let hp = head[p];
                head[p] = hp + 1;
                edges[hp as usize] = Edge { w: d, v: q as u32 };
                let hq = head[q];
                head[q] = hq + 1;
                edges[hq as usize] = Edge { w: d, v: p as u32 };
            }
        }
        let csr = CsrGraph::from_raw_csr(nu32, offset, edges)?;

        // 4. Select K evenly spaced medoid seeds in `0..n` and run `bpath-simd`'s
        //    `run_dial_u32_dense_avx512` / `AVX2` kernel directly into TLS buffers.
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
            for (p, &doc_idx) in order.iter().enumerate() {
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

        // Shortest path A -> E: A -> C (2) -> B (3) -> D (8) -> E (9)
        let (cost, path) = g.shortest_path_by_name("A", "E").unwrap().unwrap();
        assert_eq!(cost, 9.0);
        assert_eq!(path, vec!["A", "C", "B", "D", "E"]);

        // Driving distance from A with budget 3.5 -> {A(0), C(2), B(3)}
        let a = g.node_id("A").unwrap();
        let e = g.node_id("E").unwrap();
        let (res, dd) = g.driving_distance(&[a], 3.5).unwrap();
        assert_eq!(res.settled_count, 3);
        assert_eq!(dd.len(), 3);

        // k-NN (k = 2) from A -> A(0), C(2)
        let (kres, knn) = g.k_nearest(&[a], 2, f64::INFINITY).unwrap();
        assert_eq!(kres.settled_count, 2);
        assert_eq!(knn[0].v, a);
        assert_eq!(knn[1].v, g.node_id("C").unwrap());

        // Weighted Voronoi with negative seed potential on E (undirected)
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

        // Parallel OD matrix
        let mat = g
            .od_cost_matrix_par(&[a, e], &[a, e], f64::INFINITY)
            .unwrap();
        assert_eq!(mat[0][0], 0.0);
        assert_eq!(mat[0][1], 9.0);
        assert_eq!(mat[1][0], f64::INFINITY);
        assert_eq!(mat[1][1], 0.0);

        // VenturiStore -> JsonGraph parity
        let mut store = VenturiStore::new();
        store.ingest_ndjson(ndjson).unwrap();
        let gv = JsonGraph::from_venturi_store(&store, "/src", "/dst", Some("/w"), true).unwrap();
        let (vcost, vpath) = gv.shortest_path_by_name("A", "E").unwrap().unwrap();
        assert_eq!(vcost, cost);
        assert_eq!(vpath, path);

        // Ultra-fast u32 NDJSON path
        let u32_nd =
            "{\"u\":0,\"v\":1,\"w\":3}\n{\"u\":1,\"v\":2,\"w\":4}\n{\"u\":0,\"v\":2,\"w\":10}\n";
        let gi = JsonGraph::from_ndjson_u32_edges(u32_nd, "/u", "/v", Some("/w"), true).unwrap();
        let (ic, ip) = gi.shortest_path(0, 2).unwrap().unwrap();
        assert_eq!(ic, 7.0);
        assert_eq!(ip, vec![0, 1, 2]);
    }

    #[test]
    fn geojson_linestrings_and_auto_clustered_pack_pruning() {
        // 1. GeoJSON FeatureCollection with intersecting LineStrings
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

        // HaversineMetersInt triggers exact integer Dial2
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

        // 2. PackBuilder::add_ndjson_auto_clustered (Voronoi auto-clustering without route_key!)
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
        // 1. &[u8] constructors for labeled edges and u32 edges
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

        // 2. sssp_into parity with sssp
        let (res_s, d_s, pr_s) = gu.sssp(0).unwrap();
        let mut d_into = vec![0.0; gu.num_nodes() as usize];
        let mut pr_into = vec![NO_NODE; gu.num_nodes() as usize];
        let res_into = gu.sssp_into(0, &mut d_into, Some(&mut pr_into)).unwrap();
        assert_eq!(res_into.settled_count, res_s.settled_count);
        assert_eq!(d_into, d_s);
        assert_eq!(pr_into, pr_s);
        assert!(gu.sssp_into(0, &mut [0.0; 2], None).is_err());

        // 3. voronoi, voronoi_into, voronoi_partitions parity
        let (vres, vlist) = gu.voronoi(&[0, 3], None, f64::INFINITY).unwrap();
        let (pres, pd, proot) = gu.voronoi_partitions(&[0, 3], None).unwrap();
        assert_eq!(vres.settled_count, pres.settled_count);
        for e in &vlist {
            assert_eq!(pd[e.v as usize], e.d);
            assert_eq!(proot[e.v as usize], e.root);
        }

        // 4. nearest_seed & multi_target_costs
        let (win, ncost, npath) = gu.nearest_seed(&[0, 3], 2, f64::INFINITY).unwrap().unwrap();
        assert_eq!(win, 3);
        assert_eq!(ncost, 2.0);
        assert_eq!(npath, vec![3, 2]);
        let mt = gu.multi_target_costs(0, &[1, 2, 3], f64::INFINITY).unwrap();
        assert_eq!(mt, vec![5.0, 11.0, 13.0]);

        // 5. GeoJSON bytes constructor + lazy names + O(1) coordinate routing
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

        // 5b. bpath v0.2.0 suite: BiCsrGraph, Landmarks/ALT, Bi-ALT, GeoJSON A*, CompactGraph,
        // TurnTable, and FIFO PiecewiseLinearProfile time-dependent routing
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

        // Turn restriction forbidding 0 -> 1 -> 2 forces the direct 0 -> 3 (cost 99) edge
        let turns = TurnTable::new([TurnRule::forbidden(0, 1, 2)], f64::INFINITY).unwrap();
        let (tcost, tpath) = gu.shortest_path_with_turns(&turns, 0, 3).unwrap().unwrap();
        assert_eq!(tcost, 99.0);
        assert_eq!(tpath, vec![0, 3]);

        // FIFO periodic time-dependent routing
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

        // 6. Verify SWAR byte-nonzero mask inside fold_sig_gray64 against scalar bit-test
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
}
