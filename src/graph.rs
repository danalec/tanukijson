// SPDX-License-Identifier: Apache-2.0

//! Zero-DOM JSON / GeoJSON / Venturi graph engine powered by `bpath` / `bpath-simd`.
//!
//! Enabled via optional Cargo features (leaving default `tanukijson` builds 100% zero-dependency):
//! - `graph`: portable `bpath` (`Swar`, `SwarPipe`, `Simd128`, 100% AVX2-free)
//! - `graph-simd`: adaptive runtime SIMD auto-detecting `bpath-simd`
//!   (`AVX-512` -> `AVX2` -> `SSE2`/`NEON` -> `SWAR`)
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
    BoundMode, BpathError, CsrGraph, Edge, Executor, NO_NODE, Options, SettledEntry, SolveResult,
    TargetStop, Workspace,
};

use crate::tesla::ngram::{JsonSig512, build_sig512};
use crate::tesla::store::PackBuilder;
use crate::token_ondemand::{ArrayCursor, TokenOndemand, TokenValue};
use crate::venturi::{
    ColKind, ColSpec, ColumnBatch, ColumnData, PlanError, ProjectionPlan, ProjectorConfig,
    StoreError, VenturiStore, project_ndjson, project_ndjson_par,
};
use crate::{JsonParseError, ParserScratch};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;

std::thread_local! {
    static TLS_BPATH_WS: RefCell<Workspace> = RefCell::new(Workspace::new());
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
    TLS_BPATH_WS.with(|cell| f(&mut cell.borrow_mut()))
}

/// Release memory held by the current thread's reusable [`Workspace`].
pub fn clear_tls_workspace() {
    TLS_BPATH_WS.with(|cell| {
        *cell.borrow_mut() = Workspace::new();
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
fn geo_edge_weight(a: (f64, f64), b: (f64, f64), metric: GeoMetric) -> f64 {
    match metric {
        GeoMetric::Euclidean => (b.0 - a.0).hypot(b.1 - a.1),
        GeoMetric::HaversineMeters => haversine_meters(a.0, a.1, b.0, b.1),
        GeoMetric::HaversineMetersInt => haversine_meters(a.0, a.1, b.0, b.1).round().max(0.0),
    }
}

struct GeoBuilder {
    coord_to_id: HashMap<(i64, i64), u32>,
    coords: Vec<(f64, f64)>,
    arcs: Vec<(u32, u32, f64)>,
    metric: GeoMetric,
}

impl GeoBuilder {
    fn new(metric: GeoMetric) -> Self {
        Self {
            coord_to_id: HashMap::new(),
            coords: Vec::new(),
            arcs: Vec::new(),
            metric,
        }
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
                        let w = geo_edge_weight(pc, (lon, lat), self.metric);
                        self.arcs.push((pu, id, w));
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
                                                                let w = geo_edge_weight(
                                                                    prev.1,
                                                                    (lon, lat),
                                                                    self.metric,
                                                                );
                                                                self.arcs.push((prev.0, id, w));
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
                                                    let w = geo_edge_weight(
                                                        prev.1,
                                                        (lon, lat),
                                                        self.metric,
                                                    );
                                                    self.arcs.push((prev.0, id, w));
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
        let csr = if directed {
            CsrGraph::from_directed(n, self.arcs)?
        } else {
            CsrGraph::from_undirected(n, self.arcs)?
        };
        let mut node_names = Vec::with_capacity(self.coords.len());
        let mut name_to_id = HashMap::with_capacity(self.coords.len());
        for (i, &(lon, lat)) in self.coords.iter().enumerate() {
            let label = format!("{lon:.6},{lat:.6}");
            name_to_id.insert(label.clone(), i as u32);
            node_names.push(label);
        }
        Ok(JsonGraph {
            csr,
            node_names,
            name_to_id,
            directed,
            coords: Some(self.coords),
        })
    }
}

impl JsonGraph {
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

        project_ndjson(input, &plan, &mut scratch, &mut batch, |b| {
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
        })?;
        if let Some(e) = build_err {
            return Err(e);
        }
        let n = node_names.len() as u32;
        let csr = if directed {
            CsrGraph::from_directed(n, arcs)?
        } else {
            CsrGraph::from_undirected(n, arcs)?
        };
        Ok(Self {
            csr,
            node_names,
            name_to_id,
            directed,
            coords: None,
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
            let chunks =
                project_ndjson_par(input, &plan, &ProjectorConfig::default(), extract_batch)?;
            let total_arcs: usize = chunks
                .iter()
                .filter_map(|r| r.as_ref().ok())
                .map(|(v, _)| v.len())
                .sum();
            arcs.reserve(total_arcs);
            for r in chunks {
                let (part, hi) = r?;
                if let Some(h) = hi {
                    max_node = Some(max_node.map_or(h, |m| m.max(h)));
                }
                arcs.extend(part);
            }
        } else {
            let mut scratch = ParserScratch::for_tokens(16 * 1024);
            let mut batch = ColumnBatch::with_capacity(&plan, 4096);
            let mut err: Option<BpathError> = None;
            project_ndjson(input, &plan, &mut scratch, &mut batch, |b| {
                if err.is_some() {
                    return;
                }
                match extract_batch(b) {
                    Ok((part, hi)) => {
                        if let Some(h) = hi {
                            max_node = Some(max_node.map_or(h, |m| m.max(h)));
                        }
                        arcs.extend(part);
                    }
                    Err(e) => err = Some(e),
                }
            })?;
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
        let csr = if directed {
            CsrGraph::from_directed(n, arcs)?
        } else {
            CsrGraph::from_undirected(n, arcs)?
        };
        Ok(Self {
            csr,
            node_names: Vec::new(),
            name_to_id: HashMap::new(),
            directed,
            coords: None,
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
        let csr = if directed {
            CsrGraph::from_directed(n, arcs)?
        } else {
            CsrGraph::from_undirected(n, arcs)?
        };
        Ok(Self {
            csr,
            node_names,
            name_to_id,
            directed,
            coords: None,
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
        let mut builder = GeoBuilder::new(metric);
        let mut kbuf = Vec::with_capacity(64);
        let mut vbuf = Vec::with_capacity(64);
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return builder.finish(directed);
        }
        let mut scratch = ParserScratch::for_tokens(trimmed.len().min(64 * 1024));
        let mut ingest_one = |b: &mut GeoBuilder, text: &str| -> Result<(), GraphError> {
            let mut inner_err: Option<GraphError> = None;
            TokenOndemand::with_scratch(text, &mut scratch, |doc| {
                let root = doc.root()?;
                if let Err(e) = b.ingest_feature_or_doc(root, &mut kbuf, &mut vbuf) {
                    inner_err = Some(e);
                }
                Ok(())
            })?;
            if let Some(e) = inner_err {
                return Err(e);
            }
            Ok(())
        };

        if trimmed.contains('\n') && trimmed.lines().filter(|l| !l.trim().is_empty()).count() > 1 {
            if ingest_one(&mut builder, trimmed).is_err() {
                builder = GeoBuilder::new(metric);
                for line in trimmed.lines() {
                    let l = line.trim();
                    if l.is_empty() {
                        continue;
                    }
                    ingest_one(&mut builder, l)?;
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
        self.name_to_id.get(name).copied()
    }

    /// Look up the original string node name for a vertex ID (when built with named nodes).
    #[inline]
    pub fn node_name(&self, id: u32) -> Option<&str> {
        self.node_names.get(id as usize).map(String::as_str)
    }

    /// Look up `(lon, lat)` coordinates for a vertex ID (populated by GeoJSON constructors).
    #[inline]
    pub fn node_coord(&self, id: u32) -> Option<(f64, f64)> {
        self.coords
            .as_ref()
            .and_then(|c| c.get(id as usize).copied())
    }

    /// Exact shortest path between two vertex IDs (`O(|V_B| + |E_B|)` generation-stamped sparse
    /// search using the thread-local [`Workspace`]).
    pub fn shortest_path(&self, src: u32, dst: u32) -> Result<Option<(f64, Vec<u32>)>, GraphError> {
        with_workspace(|ws| Ok(backend::shortest_path(ws, &self.csr, src, dst)?))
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
    pub fn voronoi(
        &self,
        seeds: &[u32],
        seed_potentials: Option<&[f64]>,
        max_cost: f64,
    ) -> Result<(SolveResult, Vec<SettledEntry>), GraphError> {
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

    /// Full single-source shortest paths returning `(SolveResult, distances, predecessors)`.
    pub fn sssp(&self, src: u32) -> Result<(SolveResult, Vec<f64>, Vec<u32>), GraphError> {
        let n = self.csr.num_nodes() as usize;
        let mut d = vec![f64::INFINITY; n];
        let mut pr = vec![NO_NODE; n];
        let res = with_workspace(|ws| backend::sssp(ws, &self.csr, src, &mut d, Some(&mut pr)))?;
        Ok((res, d, pr))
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
    /// worker thread and `TargetStop::All` early termination.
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
        let solve_one = |src: u32,
                         ws: &mut Workspace,
                         buf: &mut Vec<SettledEntry>|
         -> Result<Vec<f64>, GraphError> {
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
                &|i, tls: &mut Option<(Workspace, Vec<SettledEntry>)>| {
                    let (ws, buf) = tls.get_or_insert_with(|| (Workspace::new(), Vec::new()));
                    solve_one(sources[i], ws, buf)
                },
            );
            results.into_iter().collect()
        } else {
            with_workspace(|ws| {
                let mut buf = Vec::new();
                sources
                    .iter()
                    .map(|&s| solve_one(s, ws, &mut buf))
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

/// Fold a 512-bit [`JsonSig512`] into a locality-preserving 64-bit Gray-coded key so documents
/// sharing frequent JSON trigrams land close together when sorted.
#[inline(always)]
fn fold_sig_gray64(sig: &JsonSig512) -> u64 {
    let words = sig.as_words();
    let mut key = 0u64;
    for bit in 0..64u32 {
        let w = bit as usize;
        let lane = w & 7;
        let shift = (w >> 3) * 8;
        let byte = ((words[lane] >> shift) & 0xFF) as u8;
        if byte != 0 {
            key |= 1u64 << bit;
        }
    }
    key ^ (key >> 1)
}

impl PackBuilder {
    /// Automatically cluster an NDJSON stream into signature-coherent `.tvj` blocks WITHOUT a
    /// manual `route_key` function, using `bpath`'s exact integer `Dial2` Voronoi partitioning
    /// over a sparse Hamming-distance similarity graph of 512-bit [`JsonSig512`] signatures.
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
            let nl = memchr_nl(ndjson, pos);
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
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by_key(|&i| sigs[i as usize].1);

        // 3. Build a sparse symmetric k-NN Hamming-distance CSR graph (`k = 4`, integer weights
        //    in `0..=512`, triggering `bpath`'s exact `u32` `Dial2` integer fast path!).
        const K_NBR: usize = 4;
        let mut arcs: Vec<(u32, u32, f64)> = Vec::with_capacity(n * K_NBR * 2);
        for pos_i in 0..n {
            let u = order[pos_i];
            let su = &sigs[u as usize].0;
            let hi = (pos_i + K_NBR + 1).min(n);
            for &v in &order[pos_i + 1..hi] {
                let d = sig512_hamming(su, &sigs[v as usize].0) as f64;
                arcs.push((u, v, d));
                arcs.push((v, u, d));
            }
        }
        let csr = CsrGraph::from_directed(n as u32, arcs)?;

        // 4. Select K evenly spaced medoid seeds along `order` and run `bpath::voronoi`.
        let k_clusters = (total_bytes.div_ceil(target)).clamp(1, n);
        let mut seeds: Vec<u32> = Vec::with_capacity(k_clusters);
        let mut seed_to_cluster: HashMap<u32, usize> = HashMap::with_capacity(k_clusters);
        for c in 0..k_clusters {
            let idx = (c * n + n / 2) / k_clusters;
            let s = order[idx.min(n - 1)];
            if seed_to_cluster.insert(s, seeds.len()).is_none() {
                seeds.push(s);
            }
        }
        let num_clusters = seeds.len();
        let mut settled = Vec::with_capacity(n);
        with_workspace(|ws| backend::voronoi(ws, &csr, &seeds, f64::INFINITY, &mut settled))?;

        // 5. Assign every document to its Voronoi root cluster (preserving Gray order within
        //    each cluster for maximal intra-block trigram coherence!).
        let mut cluster_of = vec![num_clusters; n];
        for e in &settled {
            if let Some(&cid) = seed_to_cluster.get(&e.root) {
                cluster_of[e.v as usize] = cid;
            }
        }
        let total_buckets = num_clusters + 1;
        let mut arena = crate::bpath_prim::SwarBucketArena::with_buckets(total_buckets, n);
        for &doc_idx in &order {
            let cid = cluster_of[doc_idx as usize];
            arena.push_fifo(cid, doc_idx);
        }
        let ordered: Vec<usize> = (0..total_buckets).collect();
        self.commit_clustered_spans(ndjson, &spans, &arena, &ordered, target);
        Ok(num_clusters)
    }
}

#[inline]
fn memchr_nl(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    bytes.len()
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
}
